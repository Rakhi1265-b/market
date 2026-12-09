import unittest
import numpy as np
import pandas as pd
import io
import time
from engine import load_csv, analyze, advise
from app import app, jobs


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        cls.df = pd.DataFrame(
            {
                "date": pd.date_range("2021-01-01", periods=150, tz="UTC"),
                "close": 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, 150))),
            }
        )
        cls.result = analyze(cls.df, "Test asset", 2)

    def test_models_and_metrics(self):
        r = self.result
        self.assertEqual(len(r["models"]), 7)
        self.assertEqual(r["best"], min(r["models"], key=lambda x: x["rmse"])["name"])
        self.assertEqual(len(r["actual"]), 27)
        for m in r["models"]:
            self.assertEqual(len(m["predicted"]), len(r["actual"]))
            self.assertAlmostEqual(
                m["rmse"],
                np.sqrt(np.mean((np.array(m["predicted"]) - r["actual"]) ** 2)),
            )
        self.assertEqual(r["scenario"]["median"][0], r["prices"][-1])

    def test_csv_cleaning_and_rejection(self):
        raw = (
            self.df.rename(columns={"date": "Date", "close": "Close"})
            .to_csv(index=False)
            .encode()
        )
        frame, asset = load_csv(raw, "bitcoin.csv")
        self.assertEqual(len(frame), 150)
        self.assertEqual(asset, "Bitcoin")
        with self.assertRaises(ValueError):
            load_csv(b"bad,data\n1,2")
        with self.assertRaises(ValueError):
            load_csv(b"Date,Close\n2020-01-01,10")

    def test_advisor_math_and_rules(self):
        r = dict(self.result, annual_return=-0.1)
        a = advise(r, dict(horizon=5, amount=10000, target=8, risk=5))
        self.assertEqual(a["action"], "SELL")
        self.assertEqual(a["future_value"], 10000)
        r.update(annual_return=0.2, volatility=0.2)
        a = advise(r, dict(horizon=5, amount=10000, target=8, risk=10))
        self.assertEqual(a["action"], "BUY")
        self.assertAlmostEqual(a["future_value"], 10000 * 1.16**5)
        with self.assertRaises(ValueError):
            advise(r, dict(horizon=0, amount=-1, target=8, risk=5))

    def test_routes_and_session_isolation(self):
        client = app.test_client()
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(
            client.post("/api/predict", data={"mode": "bad"}).status_code, 400
        )
        jobs["private-test"] = {
            "owner": "someone-else",
            "status": "complete",
            "result": self.result,
        }
        self.assertEqual(client.get("/api/jobs/private-test").status_code, 404)
        self.assertEqual(
            client.post("/api/advice/private-test", json={}).status_code, 400
        )
        del jobs["private-test"]

    def test_upload_to_recommendation(self):
        client = app.test_client()
        raw = (
            self.df.rename(columns={"date": "Date", "close": "Close"})
            .to_csv(index=False)
            .encode()
        )
        response = client.post(
            "/api/predict",
            data={"mode": "csv", "years": "2", "file": (io.BytesIO(raw), "test.csv")},
        )
        self.assertEqual(response.status_code, 202)
        jid = response.json["job"]
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            state = client.get("/api/jobs/" + jid).json
            if state["status"] != "running":
                break
            time.sleep(0.2)
        self.assertEqual(state["status"], "complete", state.get("error"))
        response = client.post(
            "/api/advice/" + jid,
            json={"horizon": 5, "amount": 10000, "target": 8, "risk": 5},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json["action"], ["BUY", "HOLD", "SELL"])


if __name__ == "__main__":
    unittest.main()
