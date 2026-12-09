# Crypto Price Prediction with AI-Based Robo Advisor

New to the code? Read [the code guide](CODE_GUIDE.md) for the application flow, model explanations, adviser formulas and suggested improvements.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Rakhi1265-b/market)

For public web hosting, use the deployment button and the included `render.yaml`. See [deployment notes](DEPLOYMENT.md). The default configuration requests Render's free plan; seven-model training may exceed its memory limits with larger datasets.

Local Flask implementation of the supplied thesis, extension, slides, and navy/cyan screenshots. Includes CSV upload and Yahoo Finance cryptocurrency history, Ridge, SGD, Random Forest, Bagging, AdaBoost, ARIMA, a real PyTorch LSTM, comparative charts, a future price scenario, and risk-based Buy / Hold / Sell decision support.

## Run on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python app.py
```

Open http://127.0.0.1:5000. If dependencies are already installed, `python app.py` or `run.bat` also works. Training runs in the background; keep the page open. The first import of PyTorch can take a little time.

## Demonstrate

1. Choose **Upload Dataset Mode** and upload `static/sample_bitcoin.csv`, or your own Kaggle CSV. The bundled sample is explicitly synthetic, not real Bitcoin history.
2. Select a prediction period and generate predictions.
3. Compare all seven models, expand charts, inspect the future scenario, export metrics, or print.
4. Open **Robo-Adviser**, enter investment parameters and risk tolerance, and generate a recommendation. Adjust parameters or print the report.

Live mode supports BTC, ETH, SOL, BNB, XRP and DOGE, using five years of daily Yahoo Finance prices. Network access and provider availability are required; provider errors are displayed, never replaced with synthetic live data. Uploaded prices are assumed to be USD, as in the reference screens.

## Data and evaluation

CSV requires `Date` / `Timestamp` / `Time` / `snapped_at` and `Close` / `Adj Close` / `Price` / `Closing Price`. Unix seconds and milliseconds are accepted. Asset names come from a single-valued Name / Symbol / Coin / Asset column, otherwise the filename. Multi-asset CSVs must be separated. Invalid dates, missing and nonpositive prices are removed; dates are sorted and deduplicated. Minimum 100, maximum 12,000 valid observations; upload limit 10 MB.

Each target uses the preceding 15 observed closing prices. The first 80% of windows train the model; the final 20% evaluate one-step predictions. Scalers fit only training data during evaluation. ARIMA uses expanding observed history with fixed trained parameters. The persistence baseline uses the previous observed close. The selected model minimizes chronological holdout RMSE; selection uses the holdout, so this is a model comparison rather than an independent final evaluation. Models are refit on all observations for the next-step signal. LSTM trains for 24 epochs with 24 hidden units and a fixed seed.

R² is **not accuracy** and may be negative. Scores are calculated from each dataset, never copied from screenshots. The thesis example scores cannot be reproduced without its original dataset and exact training configuration.

The long-range scenario combines historical log returns (90%) and the selected model's clipped one-step log-price signal (10%), annualized using median observation spacing. Annual log drift is capped at ±0.7. Its median and illustrative 90% envelope use historical volatility; they are scenario assumptions, not validated multi-year predictions or guarantees. Irregularly sampled datasets should be resampled to a regular cadence before upload.

## Adviser rules

Risk 1–3 is conservative, 4–7 moderate, 8–10 aggressive. A scenario return below -2% produces Sell; a return meeting the user's target and volatility threshold produces Buy; otherwise Hold. Crypto allocation is limited by risk and historical volatility, capped at 80%; Hold halves this allocation and Sell sets it to zero. The remaining amount is a cash reserve with 0% assumed return. Future portfolio value compounds the allocation-weighted scenario return over the user horizon. Investor category is report metadata; the same risk rules apply to individuals and institutions. This is educational decision support and places no trades.

## Validation

```powershell
python -m unittest discover -s tests -v
```

The application binds only to localhost. Jobs are session-owned, stored in memory, limited to 12 retained jobs, and lost on restart. One worker trains models at a time, with up to three jobs queued/running. Use a production server, persistent storage, authentication, and a durable job queue before deployment.
