"""Flask entry point: pages, input validation, background jobs and JSON APIs.

Forecasting mathematics lives in engine.py. Browser interactions live in
static/app.js. Run this module for local use; Gunicorn imports `app` in Docker.
"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from uuid import uuid4
from flask import Flask, render_template, request, jsonify, session
import os
from engine import load_csv, live_data, analyze, advise, COINS

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or os.urandom(32)
app.config.update(
    MAX_CONTENT_LENGTH=10 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)
if os.environ.get("PRODUCTION") == "1":
    app.config["SESSION_COOKIE_SECURE"] = True
# Keep one worker because jobs live in this process, not in a shared database.
# The lock protects the dictionary when HTTP and training threads access it.
MAX_RETAINED_JOBS = 12
MAX_PENDING_JOBS = 3
ALLOWED_YEARS = (1, 2, 3, 5, 10)
jobs = OrderedDict()
lock = Lock()
pool = ThreadPoolExecutor(max_workers=1)


@app.get("/")
def index():
    return render_template("index.html", coins=COINS)


@app.get("/health")
def health():
    return jsonify(status="ok")


def work(job_id, raw, filename, symbol, years):
    """Run expensive training outside the HTTP request and record its outcome."""
    try:
        df, asset = live_data(symbol) if symbol else load_csv(raw, filename)
        result = analyze(df, asset, years)
        with lock:
            jobs[job_id].update(status="complete", result=result)
    except Exception as exc:
        with lock:
            jobs[job_id].update(status="failed", error=str(exc))


@app.post("/api/predict")
def predict():
    """Validate one request, queue training, and return a job ID immediately.

    HTTP 202 means accepted, not completed. The browser polls /api/jobs/<id>
    for the eventual result while this route stays free to serve other users.
    """
    try:
        years = int(request.form.get("years", 2))
        if years not in ALLOWED_YEARS:
            raise ValueError("Choose a valid prediction period.")
        mode = request.form.get("mode")
        symbol = request.form.get("coin") if mode == "live" else None
        upload = request.files.get("file")
        if mode not in ["live", "csv"]:
            raise ValueError("Choose a data mode.")
        if mode == "live" and symbol not in COINS:
            raise ValueError("Select a cryptocurrency.")
        if mode == "csv" and (
            not upload or not upload.filename.lower().endswith(".csv")
        ):
            raise ValueError("Upload a CSV dataset.")
        owner = session.setdefault("owner", uuid4().hex)
        with lock:
            if any(
                j["owner"] == owner and j["status"] == "running" for j in jobs.values()
            ):
                return jsonify(error="A forecast is already running. Please wait."), 409
            if sum(j["status"] == "running" for j in jobs.values()) >= MAX_PENDING_JOBS:
                return (
                    jsonify(error="Training queue is full. Please try again shortly."),
                    429,
                )
            while len(jobs) >= MAX_RETAINED_JOBS:
                old = next(
                    (k for k, v in jobs.items() if v["status"] != "running"), None
                )
                if old is None:
                    break
                del jobs[old]
            jid = uuid4().hex
            jobs[jid] = {"owner": owner, "status": "running"}
        pool.submit(
            work,
            jid,
            upload.read() if upload else None,
            upload.filename if upload else "",
            symbol,
            years,
        )
        return jsonify(job=jid), 202
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400


@app.get("/api/jobs/<jid>")
def job(jid):
    """Return progress/results only to the browser session that owns the job."""
    with lock:
        record = jobs.get(jid)
        if not record or record["owner"] != session.get("owner"):
            return jsonify(error="Forecast not found. Generate a new forecast."), 404
        return jsonify({k: v for k, v in record.items() if k != "owner"})


@app.post("/api/advice/<jid>")
def advice(jid):
    """Reuse a completed forecast to evaluate a new investor profile quickly."""
    with lock:
        record = jobs.get(jid)
    if (
        not record
        or record["owner"] != session.get("owner")
        or record["status"] != "complete"
    ):
        return jsonify(error="Generate predictions before using the robo-adviser."), 400
    try:
        return jsonify(advise(record["result"], request.get_json() or {}))
    except (ValueError, KeyError, TypeError, OverflowError):
        return jsonify(error="Enter valid investment parameters."), 400


@app.errorhandler(413)
def too_large(exc):
    return jsonify(error="Upload a CSV smaller than 10 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
