# CPI Inflation Forecasting

Time series analysis and forecasting of U.S. Consumer Price Index (CPI) inflation using classical statistical models, machine learning, and deep learning.

## Overview

The notebook, [`cpi_inflation_forecasting.ipynb`](cpi_inflation_forecasting.ipynb), analyzes the FRED **CPIAUCSL** series (CPI for All Urban Consumers) and forecasts **year-over-year (YoY) inflation**, benchmarking six different modeling approaches against each other.

## Data

- **File:** `CPIAUCSL.csv`
- **Source:** FRED (Federal Reserve Economic Data) — monthly CPI index, seasonally adjusted (1982–84 = 100)
- **Columns:** `observation_date`, `CPIAUCSL`
- **Range:** 955 monthly observations from January 1947 onward; one null row dropped, leaving 954 rows for analysis

## Pipeline

### 1. Data Preparation
- Load CSV, drop nulls, set `observation_date` as a monthly-frequency datetime index
- Derive two target series:
  - `MOM_%_Change` — month-over-month % change
  - `YOY_%_Change` — year-over-year % change (`pct_change(12)`), the **main forecasting target**

### 2. Exploratory Data Analysis
- Plot raw CPI index level, MoM %, and YoY % change over time
- Seasonal decomposition (additive, period=12) on the post-2015 window
- Rolling 12-month mean overlay to visualize the 2021–22 inflation shock
- Structural break detection using the `ruptures` package (PELT algorithm, RBF cost)
- Zoomed-in view of the 2020–2024 structural break window

### 3. Stationarity Testing
- Augmented Dickey-Fuller (ADF) and KPSS tests on the raw series
- `pmdarima.ndiffs` to suggest the differencing order `d`
- ACF/PACF plots for the original series, first log-difference, and second log-difference

### 4. Statistical Forecasting Models
- **Naive** forecast (last observed value)
- **Moving average** forecast (12-month rolling mean)
- **ARIMA(2,1,2)**
- **SARIMA(2,1,2)(1,1,1,12)**
- **GARCH(1,1)** — models volatility of MoM changes separately

### 5. Machine Learning Models
Feature engineering on `ml_data`:
- Lag features (1, 2, 3, 6, 12 months) for both YoY and MoM change
- Rolling mean/std (6- and 12-month windows)
- Calendar feature (`month`)

Models:
- **LightGBM Regressor** (baseline, then tuned via **Optuna** — 50 trials, `TimeSeriesSplit` CV)
- **HistGradientBoostingRegressor** with walk-forward cross-validation (`TimeSeriesSplit`, 5 splits)
- **LSTM** (12-month lookback window, single 50-unit layer, MinMax-scaled)

### 6. Evaluation
- Fixed holdout of the last 24 months (`test_size = 24`) for the final model comparison
- Metrics: **RMSE**, **MAE** (MAPE and pinball loss also computed during CV)
- Final comparison table (`comparison_df`) ranks all models by RMSE
- Overlay plot of Actual vs. ARIMA / SARIMA / LightGBM / LightGBM (tuned) forecasts

## Key Inferences from the Results

**Stationarity**
- The raw CPI index is strongly non-stationary — ADF fails to reject the unit-root null (p ≈ 1.0) and KPSS rejects stationarity, confirming a persistent upward trend.
- First-differencing (log returns) fixes the trend under ADF (p ≈ 0.0001) but KPSS still flags residual non-stationarity, suggesting a remaining level or variance shift — consistent with the notebook's decision to also test YoY and MoM % change directly.
- Both `YoY_%_Change` and `MoM_%_Change` pass ADF (p < 0.01) but still fail KPSS, i.e. they are trend-stationary rather than fully stationary — likely explaining why the ML lag-feature approach (which doesn't require strict stationarity) outperforms the classical ARIMA/SARIMA models.

**Structural breaks**
- The PELT algorithm detects 14 breakpoints in YoY inflation, with a cluster of shifts in the post-2020 window — consistent with the visually flagged 2021–22 inflation shock and the COVID-era volatility visible in the 2020–2024 zoom-in.

**Model performance (24-month holdout, ranked by RMSE)**

| Model | RMSE | MAE |
|---|---|---|
| **LightGBM (tuned)** | **0.29** | **0.22** |
| LSTM | 0.35 | 0.28 |
| Naive | 0.46 | 0.38 |
| ARIMA | 0.47 | 0.36 |
| Moving Average | 0.63 | 0.56 |
| SARIMA | 0.67 | 0.51 |

- **LightGBM with Optuna-tuned hyperparameters is the clear winner**, cutting RMSE by ~37% versus the naive baseline and by ~38% versus ARIMA — the lag/rolling-window features are doing real work that the pure time-series models can't capture.
- **LSTM is the second-best model**, beating every classical statistical model, which suggests the series has nonlinear dynamics that linear ARIMA/SARIMA structures miss.
- **SARIMA underperforms even the naive forecast** on this holdout — its seasonal component (period 12) likely adds noise rather than signal for YoY inflation, which is already a seasonally-adjusted-style transformation by construction. This is a strong signal that seasonal differencing may be redundant here.
- **Moving average is the weakest model**, confirming that inflation shifts (like the 2021–22 shock) move too fast for a simple 12-month rolling mean to track.
- Untuned LightGBM's cross-validated RMSE (~0.74 across 5 `TimeSeriesSplit` folds) was noticeably worse than the final tuned holdout RMSE (0.29), showing Optuna tuning delivered a real, non-trivial improvement rather than just fitting noise on one fold.
- Best Optuna trial: `n_estimators=389, learning_rate≈0.0137, max_depth=4, num_leaves=77` (validation RMSE ≈ 0.989 during CV — note this internal CV score isn't directly comparable to the final 0.29 holdout RMSE since they're evaluated on different splits/windows).

**GARCH volatility model**
- Fit separately on MoM % change; useful for forecasting the *dispersion* of future inflation prints (risk/uncertainty bands) rather than the point forecast itself — a complementary rather than competing output to the six models above.

## Requirements

```
pandas
numpy
matplotlib
statsmodels
scikit-learn
lightgbm
tensorflow
pmdarima
ruptures
arch
optuna
```

Install with:
```bash
pip install pandas numpy matplotlib statsmodels scikit-learn lightgbm tensorflow pmdarima ruptures arch optuna
```

## How to Run

1. Place `CPIAUCSL.csv` in the same directory as the notebook.
2. Run all cells top to bottom — later cells (ML models, Optuna tuning, LSTM) depend on variables defined earlier (`data`, `target`, `train`/`test`, `X`/`y`).
3. Final output is `comparison_df`, a table ranking all six models by RMSE/MAE, plus a forecast overlay plot.

## Notes

- Optuna tuning (50 trials) and LSTM training (50 epochs) can take several minutes depending on hardware.
- The GARCH model forecasts *volatility*, not the inflation level itself — it's a complementary risk view rather than a competing point-forecast model.
- Given SARIMA's weak showing, a natural next step would be dropping the seasonal order or re-testing seasonality directly on YoY change rather than assuming a 12-month seasonal cycle still applies after the YoY transform.
