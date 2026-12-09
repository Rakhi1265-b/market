// Page state: the last completed forecast, its server job ID, and report metadata.
let result,
  jobId,
  investorType = "Individual";
// Short helper for looking up controls by their HTML id.
const $ = (id) => document.getElementById(id);
const money = (n) =>
  new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 2,
  }).format(n);
// Dataset names can come from uploads: escape text before inserting HTML.
const escapeHTML = (s) =>
  String(s).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
function show(view) {
  document.querySelectorAll(".view").forEach((v) => (v.hidden = v.id !== view));
  $("error").hidden = true;
  window.scrollTo(0, 0);
}
function error(message) {
  $("error").textContent = message;
  $("error").hidden = false;
}
// Convert HTTP failures into messages that the page can display.
async function json(response) {
  let data;
  try {
    data = await response.json();
  } catch {
    throw Error(
      "The server returned an unexpected response. Please restart the application.",
    );
  }
  if (!response.ok) throw Error(data.error || "Request failed.");
  return data;
}
document.querySelectorAll("[data-view]").forEach(
  (b) =>
    (b.onclick = () => {
      if (b.dataset.view !== "dashboard" && !result)
        return error("Generate predictions first.");
      show(b.dataset.view);
    }),
);
document
  .querySelectorAll(".print")
  .forEach((b) => (b.onclick = () => window.print()));
$("mode").onchange = () => {
  const csv = $("mode").value === "csv",
    live = $("mode").value === "live";
  $("csv-fields").hidden = !csv;
  $("coin-fields").hidden = !live;
  $("file").required = csv;
  $("coin").required = live;
};
// Training runs in the Flask background worker. Poll until it succeeds or fails.
async function waitForForecast(id) {
  const pollingIntervalMs = 1600;
  while (true) {
    await new Promise((resolve) => setTimeout(resolve, pollingIntervalMs));
    const job = await json(await fetch(`/api/jobs/${id}`));
    if (job.status === "failed") throw Error(job.error);
    if (job.status === "complete") return job.result;
  }
}

// Upload form -> job ID -> completed forecast -> result charts.
$("predict-form").onsubmit = async (event) => {
  event.preventDefault();
  $("error").hidden = true;
  $("generate").disabled = true;
  $("progress").hidden = false;
  try {
    const data = await json(
      await fetch("/api/predict", {
        method: "POST",
        body: new FormData(event.target),
      }),
    );
    jobId = data.job;
    result = await waitForForecast(jobId);
    renderResults();
    show("results");
  } catch (e) {
    error(e.message);
  } finally {
    $("generate").disabled = false;
    $("progress").hidden = true;
  }
};
function stat(value, label) {
  return `<div class="stat"><strong>${escapeHTML(value)}</strong><span>${escapeHTML(label)}</span></div>`;
}
// Dependency-free SVG charts, with point tooltips and expandable model cards.
function chart(series, labels, title) {
  const w = 700,
    h = 285,
    l = 66,
    r = 18,
    t = 24,
    b = 44;
  const values = series.flatMap((s) => s.values).filter(Number.isFinite);
  let min = Math.min(...values),
    max = Math.max(...values);
  const pad = (max - min) * 0.08 || 1;
  min = Math.max(0, min - pad);
  max += pad;
  const count = Math.max(...series.map((s) => s.values.length)),
    x = (i) => l + (i / Math.max(1, count - 1)) * (w - l - r),
    y = (v) => h - b - ((v - min) / (max - min)) * (h - t - b);
  let svg = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${escapeHTML(title)}"><title>${escapeHTML(title)}</title>`;
  for (let i = 0; i < 5; i++) {
    const v = min + ((max - min) * i) / 4,
      yy = y(v);
    svg += `<path d="M${l} ${yy}H${w - r}" stroke="#e1e6ed" stroke-width="1"/><text x="${l - 8}" y="${yy + 4}" fill="#526177" font-size="11" text-anchor="end">${new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(v)}</text>`;
  }
  for (let i = 0; i < 5; i++) {
    let index = Math.round((i * (count - 1)) / 4);
    svg += `<text x="${x(index)}" y="${h - 15}" fill="#526177" font-size="10" text-anchor="middle">${escapeHTML(labels[index] ?? "")}</text>`;
  }
  for (const s of series) {
    const step = Math.max(1, Math.ceil(s.values.length / 550));
    const points = [];
    for (let i = 0; i < s.values.length; i += step)
      points.push([i, s.values[i]]);
    if (points.at(-1)?.[0] !== s.values.length - 1)
      points.push([s.values.length - 1, s.values.at(-1)]);
    svg += `<polyline points="${points.map(([i, v]) => `${x(i)},${y(v)}`).join(" ")}" stroke="${s.color}" stroke-width="1.8" fill="none" ${s.dash ? 'stroke-dasharray="5 4"' : ""}/>`;
    for (const [i, v] of points)
      svg += `<circle cx="${x(i)}" cy="${y(v)}" r="5" fill="transparent"><title>${escapeHTML(s.name)} · ${escapeHTML(labels[i])}: ${money(v)}</title></circle>`;
  }
  return `<div class="plot">${svg}</svg><div class="legend">${series.map((s) => `<span style="color:${s.color}">━ ${escapeHTML(s.name)}</span>`).join("")}</div></div>`;
}
function renderResults() {
  const best = result.models.find((m) => m.name === result.best);
  $("dataset-info").textContent =
    `${result.asset} · ${result.rows.toLocaleString()} observations · ${result.dates[0]} to ${result.dates.at(-1)} · ${result.years}-year scenario`;
  $("summary").innerHTML =
    stat(result.models.length, "Models") +
    stat(best.r2.toFixed(4), "Best model R²") +
    stat(best.rmse.toFixed(2), "Lowest RMSE ($)") +
    stat((result.volatility * 100).toFixed(1) + "%", "Annualized volatility");
  $("model-grid").innerHTML = result.models
    .map(
      (m) =>
        `<article class="panel model-card"><button class="expand" aria-label="Expand ${escapeHTML(m.name)} chart">⛶</button><h2>${escapeHTML(m.name)}${m.name === result.best ? " · Best RMSE" : ""}</h2><div class="model-metrics">${stat(m.r2.toFixed(4), "R² score")}${stat(m.rmse.toFixed(4), "RMSE ($)")}</div>${chart(
          [
            { name: "Actual", values: result.actual, color: "#1985bb" },
            { name: "Model prediction", values: m.predicted, color: "#e28c37" },
          ],
          result.test_dates,
          m.name + " holdout predictions",
        )}</article>`,
    )
    .join("");
  document
    .querySelectorAll(".expand")
    .forEach(
      (b) =>
        (b.onclick = () => b.closest("article").classList.toggle("expanded")),
    );
  const s = result.scenario;
  $("scenario-chart").innerHTML =
    chart(
      [
        { name: "Median scenario", values: s.median, color: "#0a9b81" },
        {
          name: "Lower scenario",
          values: s.lower,
          color: "#7f93ad",
          dash: true,
        },
        {
          name: "Upper scenario",
          values: s.upper,
          color: "#cc8a3a",
          dash: true,
        },
      ],
      s.time.map((v) => v.toFixed(1) + " yr"),
      "Future price scenario",
    ) +
    `<p class="hint">Best model: ${escapeHTML(result.best)} · Last price: ${money(result.prices.at(-1))} · Persistence baseline RMSE: ${result.baseline_rmse.toFixed(4)}. Compare model RMSE against this simple previous-price baseline.</p>`;
}
$("risk").oninput = () => {
  let n = +$("risk").value;
  $("risk-label").textContent =
    `${n <= 3 ? "Conservative" : n <= 7 ? "Moderate" : "Aggressive"} (${n}/10)`;
};
document.querySelectorAll("[data-type]").forEach(
  (b) =>
    (b.onclick = () => {
      investorType = b.dataset.type;
      document.querySelectorAll("[data-type]").forEach((t) => {
        t.classList.toggle("selected", t === b);
        t.setAttribute("aria-pressed", t === b);
      });
    }),
);
$("advice-form").onsubmit = async (event) => {
  event.preventDefault();
  try {
    let a = await json(
      await fetch(`/api/advice/${jobId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          horizon: $("horizon").value,
          amount: $("amount").value,
          target: $("target").value,
          risk: $("risk").value,
          investor_type: investorType,
        }),
      }),
    );
    const cards = [
      [
        "Expected Future Value",
        money(a.future_value),
        "PROJECTED PORTFOLIO VALUE",
      ],
      [
        "Investor Type",
        a.risk_profile,
        investorType + " · RISK PROFILE CLASSIFICATION",
      ],
      ["Investment Decision", a.decision, a.action + " · RECOMMENDED ACTION"],
      [
        "Expected Return",
        a.annual_return.toFixed(2) + "%",
        "ANNUALIZED ASSET SCENARIO",
      ],
    ];
    $("advice-cards").innerHTML = cards
      .map(
        (c) =>
          `<article class="advice-card"><h3>${escapeHTML(c[0])}</h3><strong>${escapeHTML(c[1])}</strong><span>${escapeHTML(c[2])}</span></article>`,
      )
      .join("");
    $("explanation").textContent =
      `${a.explanation} Suggested allocation: ${a.allocation.toFixed(1)}% ${result.asset}, ${a.reserve.toFixed(1)}% cash reserve. Portfolio scenario return: ${a.portfolio_return.toFixed(2)}% annually over ${a.horizon} years.`;
    show("recommendation");
  } catch (e) {
    error(e.message);
  }
};
$("export").onclick = () => {
  if (!result) return;
  const csv =
    "Model,R2,RMSE_USD\n" +
    result.models.map((m) => `${m.name},${m.r2},${m.rmse}`).join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = "forecast_metrics.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
