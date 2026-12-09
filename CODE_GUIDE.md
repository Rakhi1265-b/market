# Understanding the project

Read this guide alongside the source code. Start with `app.py`, then `engine.py`, and finally `static/app.js`.

## The whole application in one diagram

```mermaid
flowchart TD
    A[Browser: choose CSV or live crypto] --> B[POST /api/predict]
    B --> C[Validate input and create a job]
    C --> D[Background worker]
    D --> E[Clean and sort prices]
    E --> F[Create 15-price input windows]
    F --> G[Chronological train / holdout split]
    G --> H[Evaluate seven models]
    H --> I[Select lowest RMSE and calculate scenario]
    I --> J[Store completed result in memory]
    C --> K[Return job ID immediately]
    K --> L[Browser polls GET /api/jobs/id]
    J --> L
    L --> M[Render metrics and charts]
    M --> N[POST /api/advice/id with investor profile]
    N --> O[Apply risk rules and show recommendation]
```

## Where each responsibility lives

| File | Purpose | Start reading here |
| --- | --- | --- |
| `app.py` | Flask routes, session ownership, queue limits, background jobs | `predict()`, then `work()` |
| `engine.py` | Data cleaning, model training, evaluation, scenarios, adviser rules | `analyze()`, then its helpers |
| `templates/index.html` | Four screens and their form controls | `dashboard`, `results`, `advisor`, `recommendation` sections |
| `static/app.js` | Form submissions, polling, charts, screen changes | Prediction form handler, `waitForForecast()`, `renderResults()` |
| `static/style.css` | Colors, spacing, mobile layout, print layout | `:root`, `.panel`, media queries |
| `tests/test_project.py` | Model metrics, bad inputs, adviser arithmetic, session isolation, full workflow | `ProjectTests` |
| `Dockerfile` | Builds the production image and starts Gunicorn | Final `CMD` |
| `render.yaml` | Describes the optional one-click Render service | `services` |

## Follow one request

1. A user selects CSV mode and submits the prediction form.
2. JavaScript sends a `FormData` request to `POST /api/predict`.
3. Flask validates the mode, years and file, assigns the browser a session owner ID, and records a new job.
4. `pool.submit(work, ...)` queues the expensive work. The HTTP response returns immediately with status 202 and a job ID.
5. `work()` reads the CSV or downloads live data, then calls `analyze()`.
6. The browser's `waitForForecast()` asks for the job status every 1.6 seconds. It displays an error if training fails.
7. Once complete, `renderResults()` draws the metrics and SVG charts.
8. Changing an investor profile calls `advise()` using the existing forecast. It does not train seven models again.

`jobs`, `lock` and `pool` are different things: `jobs` stores status/results, `lock` protects access from multiple threads, and `pool` runs the training work. A job marked `running` may still be waiting for the single worker.

## Understand the model inputs

Suppose the closing prices are:

```text
Day:      1    2    3   ...   15   16   17
Price:  100  102  101   ...  110  112  111
```

The first training example is prices from days 1–15, with day 16's price as its target. The next example is days 2–16, with day 17's price as its target. A target is never included in its own input window.

Common variable names in `engine.py`:

| Name | Meaning |
| --- | --- |
| `df` | Cleaned table with `date` and `close` columns |
| `prices` | One-dimensional array of closing prices |
| `x` | Input matrix; one row contains 15 earlier prices |
| `y` | Target vector; one next observed price per row |
| `split` | Boundary between the first 80% and final 20% of examples |
| `preds` | Model predictions for holdout examples |
| `next_price` | Price signal for the observation after the dataset ends |
| `cadence` | Median number of days between observations |
| `volatility` | Historical log-return variability, annualized |
| `drift` | Assumed annual log-price growth used by the scenario |

Training scalers see only the training partition during evaluation. The holdout uses earlier actual prices as they become available: it measures one-step prediction, not a forecast of all future prices made on the first test day.

## Understand the seven models

| Model | Basic idea |
| --- | --- |
| Ridge Regression | A linear relationship with a penalty that discourages extreme coefficients |
| SGD Regressor | A linear model trained through iterative gradient updates |
| Random Forest | Average predictions from many decision trees |
| Bagging Regressor | Train regressors on resampled examples and combine them |
| AdaBoost | Combine weak regressors while emphasizing harder training examples |
| ARIMA | Model price changes and their time dependence; update observed history during evaluation |
| LSTM | Read a sequence of prices through a recurrent neural network and predict one next price |

`create_models()` constructs fresh sklearn/LSTM models. `evaluate_arima()` handles ARIMA separately because it consumes a time series rather than the same feature matrix.

Inside LSTM training, each batch follows: clear previous gradients -> run the sequence through the network -> calculate squared-error loss -> calculate gradients -> update weights. `predict()` disables gradient tracking because inference does not update weights.

## Interpret the outputs correctly

- **RMSE:** square root of the average squared price error. Lower is better, and its units match the uploaded prices.
- **R²:** goodness of fit against predicting the holdout mean. It can be negative. A score of 0.96 does not mean a 96% probability of a correct future prediction.
- **Persistence baseline:** predict the next price using the previous observed price. Models should be compared with this simple baseline.
- **Best model:** lowest RMSE on the comparison holdout. Since selection uses this holdout, it is not an untouched final test of the chosen model.
- **Future scenario:** a separate calculation mixing historical log returns and the selected model's next-price signal. The band uses historical volatility and assumptions; it is not a measured multi-year prediction accuracy.

The scenario is an analytical log-price calculation, not a Monte Carlo simulation. The current adviser is a rule engine, not a learned investment policy.

## Understand the adviser

`advise(result, profile)` first validates horizon, amount, target return and risk. It then classifies risk and sets a crypto allocation.

1. If the asset scenario return is below -2%, select **Sell** and set the crypto allocation to zero.
2. Otherwise, if the return meets the target and volatility is within the risk threshold, select **Buy**.
3. Otherwise select **Hold** and halve the initial allocation.

The cash reserve assumes 0% return. The projected portfolio value is:

```text
portfolio_return = asset_scenario_return * crypto_allocation
future_value = investment_amount * (1 + portfolio_return) ** years
```

An investor's Individual/Institutional choice is report metadata. It does not change these rules. A Sell recommendation does not automatically place a trade.

## Make a small change yourself

| Desired change | Code to inspect |
| --- | --- |
| Adjust how many earlier prices form each input | `LOOKBACK_OBSERVATIONS` in `engine.py` |
| Change LSTM size or training duration | `LSTM_HIDDEN_UNITS`, `LSTM_EPOCHS`, `LSTM_BATCH_SIZE` |
| Change the model comparison split | `TRAIN_FRACTION`; also update UI/README labels and tests |
| Add a supported cryptocurrency | `COINS`; check that the data provider supports the symbol |
| Change adviser thresholds | `advise()`; update the explanation and arithmetic tests |
| Add a new prediction period | `ALLOWED_YEARS` and the years options in the template |
| Change the interface colors | CSS variables under `:root` |

After changes, run:

```powershell
python -m unittest discover -s tests -v
node --check static/app.js
```

## Suggested improvements, in priority order

1. **Stronger evaluation:** introduce training, validation and untouched test periods; use rolling evaluations across several market regimes. Select models on validation, then report final test metrics and baseline performance.
2. **More careful scenarios:** use a longer-horizon forecasting method and check how often its intervals contain actual future values. Avoid treating one next-price signal as dependable evidence for years of growth; show sensitivity to different assumptions.
3. **Reliable data handling:** show removed-row counts, flag irregular observation spacing, cache provider responses and offer retry handling for rate limits. Correctly handle dataset currency and sampling frequency.
4. **Persistent jobs:** move job state/results into a database and training into a durable queue, so restarts and multiple server processes do not lose results. Add limits per visitor and job expiry before wider public use.
5. **Explainable reports:** show why Buy/Hold/Sell was chosen, how changing risk changes allocation, and whether the selected model beats persistence. Include dataset dates, model settings and scenario assumptions in exports.
6. **Maintainable delivery:** pin tested dependencies, add automated checks in GitHub, and monitor failed training jobs and memory use. A charting module and separate adviser/data modules would help once those areas grow.

These are proposed future changes. This readability update preserves the current forecasting formulas and model settings.
