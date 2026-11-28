"""Feature engineering for daily mandi price series.

For one (commodity, market) series we build a supervised frame where each row
is one trading day and the target is the modal price `h` days ahead
(direct multi-horizon forecasting, h = 1..7).

Features (all knowable at prediction time, no leakage):
  - lags of modal price: 1, 2, 3, 7, 14, 21, 28 days
  - rolling mean / std of modal price over 7, 14, 28 days
  - momentum: price vs 7 days ago, vs 28 days ago (pct change)
  - daily spread (max-min)/modal — a volatility proxy
  - calendar: day of week, month, sin/cos of day-of-year
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAG_DAYS = [1, 2, 3, 7, 14, 21, 28]
ROLL_WINDOWS = [7, 14, 28]
HORIZONS = [1, 2, 3, 4, 5, 6, 7]


def load_series(csv_path: str, commodity: str, market: str) -> pd.Series:
    """Daily modal-price series (Rs/quintal) for one commodity+market."""
    df = pd.read_csv(csv_path, parse_dates=["date"])
    sub = df[(df["commodity"] == commodity) & (df["market"] == market)].copy()
    if sub.empty:
        raise ValueError(f"no rows for {commodity} @ {market}")
    sub = sub.sort_values("date").drop_duplicates("date")
    s = sub.set_index("date")["modal_price"].astype(float)
    # Daily calendar; short gaps (mandi closed / no report) interpolated,
    # longer gaps forward-filled so the series stays continuous.
    s = s.asfreq("D")
    s = s.interpolate(limit=3).ffill().bfill()
    return s


def load_spread(csv_path: str, commodity: str, market: str) -> pd.Series:
    """Daily within-day price spread (max-min)/modal for one commodity+market
    — a volatility proxy. Same calendar alignment as load_series so the two
    series line up row-for-row."""
    df = pd.read_csv(csv_path, parse_dates=["date"])
    sub = df[(df["commodity"] == commodity) & (df["market"] == market)].copy()
    if sub.empty:
        raise ValueError(f"no rows for {commodity} @ {market}")
    sub = sub.sort_values("date").drop_duplicates("date")
    s = ((sub["max_price"] - sub["min_price"]) / sub["modal_price"]).astype(float)
    s.index = sub["date"]
    s = s.asfreq("D")
    s = s.interpolate(limit=3).ffill().bfill()
    return s


def build_features(series: pd.Series, spread: pd.Series | None = None) -> pd.DataFrame:
    """Feature frame indexed by date; includes lag/rolling/calendar features.

    Spread features (when `spread` is given) use only past values: today's
    spread is shifted by 1 day, so nothing leaks the target day's prices.
    """
    df = pd.DataFrame({"price": series})
    for lag in LAG_DAYS:
        df[f"lag_{lag}d"] = df["price"].shift(lag)
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}d"] = df["price"].shift(1).rolling(w).mean()
        df[f"roll_std_{w}d"] = df["price"].shift(1).rolling(w).std()
    df["mom_7d"] = df["price"].shift(1) / df["price"].shift(8) - 1
    df["mom_28d"] = df["price"].shift(1) / df["price"].shift(29) - 1
    if spread is not None:
        df["spread_1d"] = spread.shift(1)
        df["roll_spread_7d"] = spread.shift(1).rolling(7).mean()
    df["dow"] = df.index.dayofweek
    df["month"] = df.index.month
    df["doy_sin"] = np.sin(2 * np.pi * df.index.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df.index.dayofyear / 365.25)
    return df


def make_supervised(series: pd.Series, horizon: int,
                    spread: pd.Series | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """X, y for predicting the price `horizon` days ahead."""
    feats = build_features(series, spread)
    feats["target"] = series.shift(-horizon)
    feats = feats.dropna()
    y = feats.pop("target")
    return feats, y


FEATURE_NAMES = None  # filled by make_supervised on first use (column order)


def plain_factor_names(importance: dict[str, float], top_n: int = 3) -> list[str]:
    """Translate the top model features into plain words for a farmer."""
    labels = {
        "price": "today's price",
        "lag_1d": "yesterday's price",
        "lag_2d": "the price 2 days ago",
        "lag_3d": "the price 3 days ago",
        "lag_7d": "the price a week ago",
        "lag_14d": "the price 2 weeks ago",
        "lag_21d": "the price 3 weeks ago",
        "lag_28d": "the price 4 weeks ago",
        "roll_mean_7d": "the average price of the last 7 days",
        "roll_mean_14d": "the average price of the last 2 weeks",
        "roll_mean_28d": "the average price of the last 4 weeks",
        "roll_std_7d": "how jumpy prices were in the last 7 days",
        "roll_std_14d": "how jumpy prices were in the last 2 weeks",
        "roll_std_28d": "how jumpy prices were in the last 4 weeks",
        "mom_7d": "whether prices rose or fell in the last week",
        "mom_28d": "whether prices rose or fell in the last month",
        "spread_1d": "how much prices swung within yesterday",
        "roll_spread_7d": "how jumpy prices were within each day last week",
        "dow": "the day of the week",
        "month": "the month of the year",
        "doy_sin": "the time of year (season)",
        "doy_cos": "the time of year (season)",
    }
    ranked = sorted(importance.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    return [labels.get(name, name) for name, _ in ranked if importance.get(name, 0) > 0]
