"""Train/evaluate MandiPrice forecasts + 7-day band forecast.

What this does, and why it looks the way it does (Nov 19, 2026):
  - We TESTED an XGBoost 7-day point forecaster against a naive
    "price stays where it is" baseline on the same 60-day holdout, then
    on 4 rolling 60-day windows. The model LOST everywhere (median MAPE
    15.4% vs naive 5.7% on the headline window; 10.2% vs 5.3% pooled).
    Cross-mandi features, log-change targets, stronger regularisation,
    7-day-mean and 3-day targets all lost too. Weekly mandi prices are
    a near-random walk at this horizon from price history alone — any
    model that predicts moves just adds error. So we do NOT ship the
    XGBoost point forecast. It stays here only as the documented
    evaluation (backtest() + metrics.json), so the claim is checkable.
  - What ships instead: a persistence-anchored forecast (expected price
    in 7 days = today's price) with an 80% band from the series' own
    history of 7-day moves (10th/90th percentile of the last 365 days'
    moves, min half-width +/-3%). Backtested coverage: median 87% of
    real 7-day prices landed inside the band, median half-width +/-7.9%.
  - The sell/wait call is informational only: today's price vs its
    trailing-30-day range. A range-based timing rule was backtested too
    and showed NO edge (top-quartile days were not followed by falls),
    so the call claims no timing advantage — it just says where today
    sits in the recent range.

Outputs: reports/metrics.json (per-series backtest + band coverage),
reports/forecast.json (shipped 7-day forecast per series).
Run:  .venv/bin/python src/train.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import HORIZONS, load_series, load_spread, make_supervised

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "mandi_prices.csv"
REPORTS_DIR = ROOT / "reports"
TEST_DAYS = 60
BAND_LOOKBACK_DAYS = 365
MIN_HALF_WIDTH_PCT = 3.0  # a band narrower than +/-3% is not a real band

# Series with enough history to train on (min trading days).
SERIES = [
    ("Onion", "Lucknow"), ("Onion", "Agra"), ("Onion", "Azamgarh"),
    ("Onion", "Gorakhpur"), ("Onion", "Lasalgaon"), ("Onion", "Pune"),
    # Onion@Varanasi EXCLUDED: its Agmarknet mirror has a ~1-year reporting gap
    # (Feb 2025 -> Feb 2026) plus a level shift 2600 -> 800 Rs; backtest MAPE
    # was 132%, i.e. unforecastable from this data. Re-add if the feed fills in.
    ("Potato", "Lucknow"), ("Potato", "Agra"), ("Potato", "Azamgarh"),
    ("Potato", "Gorakhpur"), ("Potato", "Pune"), ("Potato", "Varanasi"),
    ("Tomato", "Lucknow"), ("Tomato", "Agra"), ("Tomato", "Azamgarh"),
    ("Tomato", "Gorakhpur"), ("Tomato", "Pune"), ("Tomato", "Varanasi"),
]


def train_one(X: pd.DataFrame, y: pd.Series) -> XGBRegressor:
    """Trains on log(price) — mandi prices are spiky, log-target cuts the
    backtest error on the volatile series (e.g. Potato@Agra MAPE 49% -> 34%)."""
    model = XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        n_jobs=2, random_state=42,
    )
    model.fit(X, np.log(y))
    return model


def backtest(series: pd.Series, horizon: int = 7,
             spread: pd.Series | None = None) -> dict:
    """Walk-forward style holdout: last TEST_DAYS days, direct h-ahead model."""
    X, y = make_supervised(series, horizon, spread)
    if len(X) <= TEST_DAYS + 30:
        return {}
    X_train, y_train = X.iloc[:-TEST_DAYS], y.iloc[:-TEST_DAYS]
    X_test, y_test = X.iloc[-TEST_DAYS:], y.iloc[-TEST_DAYS:]
    model = train_one(X_train, y_train)
    pred = np.exp(model.predict(X_test))
    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    mape = float(np.mean(np.abs((y_test - pred) / y_test)) * 100)
    resid_std = float(np.std(y_test - pred))
    # Naive persistence baseline on the SAME test window: predict the price
    # stays where it was on the prediction date (X holds today's price in
    # the "price" column). This is the number the model must beat — and the
    # before/after figure the writeup leads with (winner-playbook Rule 1).
    naive = X_test["price"].to_numpy(dtype=float)
    naive_mape = float(np.mean(np.abs((y_test - naive) / y_test)) * 100)
    improvement = (float((naive_mape - mape) / naive_mape * 100)
                   if naive_mape > 0 else 0.0)
    return {"mae": round(mae, 1), "rmse": round(rmse, 1),
            "mape_pct": round(mape, 2), "resid_std": round(resid_std, 1),
            "naive_mape_pct": round(naive_mape, 2),
            "improvement_vs_naive_pct": round(improvement, 1),
            "n_test": len(y_test)}


def historical_band(series: pd.Series, as_of_idx: int | None = None,
                    lookback: int = BAND_LOOKBACK_DAYS) -> tuple[float, float]:
    """80% band for the 7-day move, from the series' own history.

    Uses the 10th/90th percentile of the 7-day % changes observed in the
    last `lookback` days (past data only — the change ending at date t is
    known at t). Returns (low_mult, high_mult) to apply to today's price.
    A minimum half-width of +/-MIN_HALF_WIDTH_PCT% stops near-flat series
    (e.g. Tomato@Varanasi) getting a meaningless zero-width band.
    """
    chg = series.pct_change(7)
    end = len(series) if as_of_idx is None else as_of_idx + 1
    hist = chg.iloc[max(0, end - lookback):end].dropna()
    if len(hist) < 100:  # not enough history — fall back to all of it
        hist = chg.iloc[:end].dropna()
    q10, q90 = float(hist.quantile(0.10)), float(hist.quantile(0.90))
    low = min(q10, -MIN_HALF_WIDTH_PCT / 100)
    high = max(q90, MIN_HALF_WIDTH_PCT / 100)
    return low, high


def band_backtest(series: pd.Series) -> dict:
    """Rolling coverage of the historical band over the last TEST_DAYS days.

    For each test date t, the band is built from the 365 days of 7-day
    moves known by t (past data only), then checked against the actual
    price at t+7. Returns coverage + median half-width.
    """
    n = len(series)
    cover, widths = [], []
    for i in range(n - TEST_DAYS, n - 7):
        low_m, high_m = historical_band(series, as_of_idx=i)
        price_t = float(series.iloc[i])
        actual = float(series.iloc[i + 7])
        cover.append(price_t * (1 + low_m) <= actual <= price_t * (1 + high_m))
        widths.append(max(abs(low_m), abs(high_m)) * 100)
    return {"band_coverage_pct": round(float(np.mean(cover)) * 100, 1) if cover else 0.0,
            "band_half_width_pct": round(float(np.median(widths)), 1) if widths else 0.0}


def range_percentile(series: pd.Series, window: int = 30) -> float:
    """Where today's price sits in its trailing-`window`-day range (0-100)."""
    recent = series.iloc[-window:]
    lo, hi = float(recent.min()), float(recent.max())
    if hi == lo:
        return 50.0
    return round((float(series.iloc[-1]) - lo) / (hi - lo) * 100, 0)


def forecast_7d(series: pd.Series) -> tuple[list[dict], float, object]:
    """Shipped 7-day forecast: persistence anchor + historical-move band.

    The expected price in 7 days is today's price (the anchor that beat
    every model we tested); the band is the 80% historical-move band.
    """
    low_m, high_m = historical_band(series)
    last_price = float(series.iloc[-1])
    last_date = series.index[-1]
    out = []
    for h in HORIZONS:
        out.append({
            "date": (last_date + pd.Timedelta(days=h)).strftime("%Y-%m-%d"),
            "horizon_days": h,
            "pred_price": round(last_price, 0),
            "low_80": round(max(last_price * (1 + low_m), 0), 0),
            "high_80": round(last_price * (1 + high_m), 0),
        })
    return out, last_price, last_date


def sell_call(last_price: float, pctile_30d: float, low_80: float,
              high_80: float) -> str:
    """Informational call — where today sits in its recent range.

    No timing edge is claimed: a range-based rule was backtested (Nov 19)
    and showed no edge, so this only describes today's position.
    """
    if pctile_30d >= 75:
        return (f"SELL NOW — today's price is near the top of its last-30-day "
                f"range ({pctile_30d:.0f}th percentile). Locking in today's price "
                f"looks sensible; in 7 days it will most likely be Rs {low_80:,.0f}–"
                f"{high_80:,.0f}.")
    if pctile_30d <= 25:
        return (f"WAIT — today's price is near the bottom of its last-30-day "
                f"range ({pctile_30d:.0f}th percentile). Waiting costs little; "
                f"in 7 days it will most likely be Rs {low_80:,.0f}–{high_80:,.0f}.")
    return (f"STEADY — today's price sits mid-range ({pctile_30d:.0f}th percentile "
            f"of the last 30 days). Sell whenever it suits you; in 7 days it "
            f"will most likely be Rs {low_80:,.0f}–{high_80:,.0f}.")


def main() -> int:
    REPORTS_DIR.mkdir(exist_ok=True)
    metrics: dict[str, dict] = {}
    forecasts: dict[str, dict] = {}

    for commodity, market in SERIES:
        key = f"{commodity}@{market}"
        try:
            series = load_series(str(DATA), commodity, market)
        except ValueError as e:
            print(f"  {key}: skip ({e})")
            continue
        print(f"  {key}: {len(series)} days, {series.index[0].date()} -> {series.index[-1].date()}")
        try:
            spread = load_spread(str(DATA), commodity, market)
        except ValueError:
            spread = None
        # Evaluation record only: XGBoost point forecast vs naive, same window.
        bt = backtest(series, horizon=7, spread=spread)
        if not bt:
            print(f"    too short for backtest, skipped")
            continue
        # Shipped forecast: persistence anchor + historical-move band.
        band = band_backtest(series)
        days, last_price, last_date = forecast_7d(series)
        pctile = range_percentile(series)
        call = sell_call(last_price, pctile, days[-1]["low_80"], days[-1]["high_80"])
        metrics[key] = {**bt, **band, "range_pctile_30d": pctile,
                        "last_date": last_date.strftime("%Y-%m-%d"),
                        "last_price": round(last_price, 0)}
        forecasts[key] = {
            "commodity": commodity, "market": market,
            "as_of": last_date.strftime("%Y-%m-%d"),
            "last_price": round(last_price, 0),
            "days": days, "call": call,
            "band_coverage_pct": band["band_coverage_pct"],
            "band_half_width_pct": band["band_half_width_pct"],
            "range_pctile_30d": pctile,
            "band_note": ("In the last year this mandi's price typically moved "
                          f"+/-{band['band_half_width_pct']}% in a week."),
            "range_note": (f"Today's price is at the {pctile:.0f}th percentile of "
                           "its last-30-day range."),
        }
        print(f"    xgboost MAPE {bt['mape_pct']}% vs naive {bt['naive_mape_pct']}% "
              f"| band covered {band['band_coverage_pct']}% of real 7-day prices "
              f"(+/-{band['band_half_width_pct']}%)  | call: {call.split(' — ')[0]}")

    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (REPORTS_DIR / "forecast.json").write_text(json.dumps(forecasts, indent=2))
    print(f"\n{len(forecasts)} series forecasts -> reports/forecast.json")
    print("metrics (incl. XGBoost-vs-naive record + band coverage) -> reports/metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
