"""Chronological, next-observation forecasting and risk-based decision support."""

import io
import json
import urllib.request
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor, AdaBoostRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
import torch
from torch import nn

COINS = {
    "BTC-USD": "Bitcoin",
    "ETH-USD": "Ethereum",
    "SOL-USD": "Solana",
    "BNB-USD": "BNB",
    "XRP-USD": "XRP",
    "DOGE-USD": "Dogecoin",
}

# A fixed seed makes repeated demonstrations reproducible on the same runtime.
RANDOM_SEED = 31
LOOKBACK_OBSERVATIONS = 15
TRAIN_FRACTION = 0.8
LSTM_HIDDEN_UNITS = 24
LSTM_EPOCHS = 24
LSTM_BATCH_SIZE = 128


def load_csv(raw, filename="dataset.csv"):
    """Return a date-sorted, single-asset price frame and a display name.

    The input is CSV bytes, not a filesystem path. Invalid rows are removed;
    one asset with at least 100 valid observations is required.
    """
    df = pd.read_csv(io.BytesIO(raw))
    cols = {
        str(c).strip().lower().replace(" ", "").replace("_", ""): c for c in df.columns
    }
    date = next(
        (cols[k] for k in ["date", "timestamp", "snappedat", "time"] if k in cols), None
    )
    close = next(
        (cols[k] for k in ["close", "adjclose", "price", "closingprice"] if k in cols),
        None,
    )
    if date is None or close is None:
        raise ValueError("CSV needs Date (or Timestamp) and Close (or Price) columns.")
    dates = df[date]
    if pd.api.types.is_numeric_dtype(dates):
        dates = pd.to_datetime(
            dates,
            unit="ms" if dates.median() > 1e11 else "s",
            utc=True,
            errors="coerce",
        )
    else:
        dates = pd.to_datetime(dates, utc=True, errors="coerce", format="mixed")
    prices = pd.to_numeric(
        df[close]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False),
        errors="coerce",
    )
    clean = (
        pd.DataFrame({"date": dates, "close": prices})
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    clean = (
        clean[clean.close > 0]
        .sort_values("date")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    if len(clean) < 100:
        raise ValueError(
            "At least 100 valid dated, positive price observations are required."
        )
    if len(clean) > 12000:
        raise ValueError(
            "Please upload at most 12,000 observations for local training."
        )
    asset = filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()
    for key in ["name", "symbol", "coin", "asset"]:
        if key in cols and df[cols[key]].dropna().nunique() > 1:
            raise ValueError(
                "The CSV contains multiple assets. Upload one asset at a time."
            )
        if key in cols and len(df[cols[key]].dropna()):
            asset = str(df[cols[key]].dropna().iloc[0])
            break
    return clean, asset


def live_data(symbol):
    """Download daily Yahoo prices and apply the same cleaning as CSV uploads."""
    if symbol not in COINS:
        raise ValueError("Choose a supported cryptocurrency.")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=5y&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=25) as response:
            result = json.load(response)["chart"]["result"][0]
        df = pd.DataFrame(
            {
                "Date": pd.to_datetime(result["timestamp"], unit="s", utc=True),
                "Close": result["indicators"]["quote"][0]["close"],
            }
        )
        return load_csv(df.to_csv(index=False).encode(), COINS[symbol] + ".csv")
    except Exception as exc:
        raise ValueError(
            "Live provider is unavailable or rate-limited. Try again or upload a historical CSV."
        ) from exc


class LSTMRegressor:
    """Small recurrent model exposing the same fit/predict interface as sklearn.

    Each example contains 15 earlier prices. The recurrent layer reads them
    in order, and the linear head converts its final state into one price.
    Both scalers learn only from the data passed to fit().
    """

    def fit(self, x, y):
        torch.manual_seed(RANDOM_SEED)
        torch.set_num_threads(2)
        self.xscale = StandardScaler().fit(x)
        self.yscale = StandardScaler().fit(y.reshape(-1, 1))
        self.net = nn.LSTM(1, LSTM_HIDDEN_UNITS, batch_first=True)
        self.head = nn.Linear(LSTM_HIDDEN_UNITS, 1)
        optimizer = torch.optim.Adam(
            list(self.net.parameters()) + list(self.head.parameters()), lr=0.008
        )
        # LSTM input shape: (number of examples, sequence length, features).
        sequences = torch.tensor(
            self.xscale.transform(x), dtype=torch.float32
        ).unsqueeze(-1)
        targets = torch.tensor(
            self.yscale.transform(y.reshape(-1, 1)), dtype=torch.float32
        )
        for _ in range(LSTM_EPOCHS):
            for start in range(0, len(sequences), LSTM_BATCH_SIZE):
                stop = start + LSTM_BATCH_SIZE
                optimizer.zero_grad()
                hidden_states, _ = self.net(sequences[start:stop])
                predictions = self.head(hidden_states[:, -1])
                loss = nn.functional.mse_loss(predictions, targets[start:stop])
                loss.backward()
                optimizer.step()
        return self

    def predict(self, x):
        with torch.no_grad():
            h, _ = self.net(
                torch.tensor(self.xscale.transform(x), dtype=torch.float32).unsqueeze(
                    -1
                )
            )
            return self.yscale.inverse_transform(self.head(h[:, -1]).numpy()).ravel()


def make_training_examples(prices):
    """Use prices 1..15 to predict price 16, then slide forward one observation.

    Returns feature rows and their targets. No row includes its target price.
    """
    windows = np.lib.stride_tricks.sliding_window_view(prices, LOOKBACK_OBSERVATIONS)
    return windows[:-1].copy(), prices[LOOKBACK_OBSERVATIONS:]


def create_models():
    """Build fresh models for one training run; ARIMA is evaluated separately."""
    return {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "SGD Regressor": make_pipeline(
            StandardScaler(),
            SGDRegressor(max_iter=2500, tol=1e-4, random_state=RANDOM_SEED),
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=70, max_depth=12, random_state=RANDOM_SEED, n_jobs=2
        ),
        "Bagging Regressor": BaggingRegressor(
            n_estimators=25, random_state=RANDOM_SEED, n_jobs=2
        ),
        "AdaBoost": AdaBoostRegressor(n_estimators=60, random_state=RANDOM_SEED),
        "LSTM": LSTMRegressor(),
    }


def evaluate_arima(prices, split, test_targets):
    """Predict each test price BEFORE revealing it to the fitted ARIMA model.

    Parameters stay fixed during this expanding-history evaluation. This is
    one-step evaluation, not a prediction of the entire test period at once.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        training_end = LOOKBACK_OBSERVATIONS + split
        fitted = ARIMA(prices[:training_end], order=(2, 1, 1)).fit()
        predictions = []
        for observed_price in test_targets:
            predictions.append(float(fitted.forecast(1)[0]))
            fitted = fitted.append([observed_price], refit=False)
        return predictions, float(fitted.forecast(1)[0])


def analyze(df, asset, years):
    """Compare seven models and return the JSON-ready results used by the UI.

    1. Build past-price windows and split them chronologically.
    2. Measure one-step predictions on the final 20% of observations.
    3. Refit sklearn/LSTM models on all data for the next-price signal.
    4. Select by holdout RMSE and construct an illustrative long-range scenario.

    The holdout is used for model selection, so it is not an independent final
    test of the selected model. Scenario returns are assumptions, not accuracy.
    """
    prices = df.close.to_numpy(float)
    x, y = make_training_examples(prices)
    split = int(len(y) * TRAIN_FRACTION)
    models = create_models()
    results = []
    for name in [
        "Ridge Regression",
        "SGD Regressor",
        "Random Forest",
        "Bagging Regressor",
        "AdaBoost",
        "ARIMA",
        "LSTM",
    ]:
        if name == "ARIMA":
            preds, next_price = evaluate_arima(prices, split, y[split:])
        else:
            # Evaluation comes before refitting; test targets never fit scalers.
            model = models[name].fit(x[:split], y[:split])
            preds = model.predict(x[split:])
            model.fit(x, y)
            next_price = float(
                model.predict(prices[-LOOKBACK_OBSERVATIONS:].reshape(1, -1))[0]
            )
        r2 = float(r2_score(y[split:], preds))
        rmse = float(np.sqrt(mean_squared_error(y[split:], preds)))
        if not np.isfinite([r2, rmse, next_price]).all():
            raise ValueError(
                f"{name} produced unstable results. Check the price scale and dataset."
            )
        results.append(
            {
                "name": name,
                "r2": r2,
                "rmse": rmse,
                "predicted": np.asarray(preds).tolist(),
                "next_price": max(0.000001, next_price),
            }
        )
    best = min(results, key=lambda r: r["rmse"])
    cadence = float(df.date.diff().dt.total_seconds().dropna().median() / 86400)
    periods = 365.25 / max(cadence, 1 / 24)
    returns = np.diff(np.log(prices))[-365:]
    volatility = float(np.std(returns) * np.sqrt(periods))
    # Long-range paths are explicit scenarios, not held-out model predictions.
    signal = float(np.clip(np.log(best["next_price"] / prices[-1]), -0.05, 0.05))
    drift = float(np.clip((0.9 * np.mean(returns) + 0.1 * signal) * periods, -0.7, 0.7))
    times = np.linspace(0, years, 61)
    median = prices[-1] * np.exp(drift * times)
    spread = 1.645 * volatility * np.sqrt(times)
    return {
        "asset": asset,
        "years": years,
        "rows": len(df),
        "dates": df.date.dt.strftime("%Y-%m-%d").tolist(),
        "prices": prices.tolist(),
        "test_dates": df.date.iloc[LOOKBACK_OBSERVATIONS + split :]
        .dt.strftime("%Y-%m-%d")
        .tolist(),
        "actual": y[split:].tolist(),
        "models": results,
        "best": best["name"],
        "volatility": volatility,
        "annual_return": float(np.expm1(drift)),
        "cadence_days": cadence,
        "scenario": {
            "time": times.tolist(),
            "median": median.tolist(),
            "lower": (median * np.exp(-spread)).tolist(),
            "upper": (median * np.exp(spread)).tolist(),
        },
        "baseline_rmse": float(np.sqrt(mean_squared_error(y[split:], x[split:, -1]))),
    }


def advise(result, profile):
    """Apply educational Buy/Hold/Sell rules to a forecast and investor inputs.

    The decision is rule-based, not a trained advisory model. Amount and time
    change the compounded portfolio value; target and risk change the decision.
    Cash reserves assume zero return. Investor category is display metadata.
    """
    years = float(profile["horizon"])
    amount = float(profile["amount"])
    target = float(profile["target"]) / 100
    risk = int(profile["risk"])
    if not (
        1 <= years <= 30
        and 0 < amount <= 1e12
        and -100 < target <= 1000
        and 1 <= risk <= 10
    ):
        raise ValueError(
            "Check the investment amount, horizon, target, and risk values."
        )
    rate = result["annual_return"]
    vol = result["volatility"]
    label = "Conservative" if risk <= 3 else "Moderate" if risk <= 7 else "Aggressive"
    allocation = min(0.8, risk / 10 * 0.8) * min(1.0, 0.5 / max(vol, 0.01))
    if rate < -0.02:
        action = "SELL"
        allocation = 0
    elif rate >= target and vol <= 0.25 + risk * 0.12:
        action = "BUY"
    else:
        action = "HOLD"
        allocation *= 0.5
    portfolio_rate = rate * allocation
    return {
        "risk_profile": label,
        "action": action,
        "decision": (
            "RECOMMENDED"
            if action == "BUY"
            else "NOT RECOMMENDED" if action == "SELL" else "HOLD / REVIEW"
        ),
        "future_value": amount * (1 + portfolio_rate) ** years,
        "annual_return": rate * 100,
        "portfolio_return": portfolio_rate * 100,
        "allocation": allocation * 100,
        "reserve": (1 - allocation) * 100,
        "horizon": years,
        "amount": amount,
        "explanation": f"{result['best']} has the lowest holdout RMSE. The scenario return is {rate:.1%}, versus your {target:.1%} target; historical annualized volatility is {vol:.1%}. The remaining allocation is an uninvested cash reserve with 0% assumed return.",
    }
