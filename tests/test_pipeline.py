"""Smoke tests for the MandiPrice pipeline (no network needed).

Run: .venv/bin/python -m pytest tests/ -q   (or: .venv/bin/python tests/test_pipeline.py)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "mandi_prices.csv"


def test_data_file():
    df = pd.read_csv(DATA, parse_dates=["date"])
    assert len(df) > 5000, f"too few rows: {len(df)}"
    assert set(df["commodity"].unique()) >= {"Onion", "Potato", "Tomato"}
    assert df["modal_price"].min() > 0
    assert df["date"].max() >= pd.Timestamp("2026-01-01"), "data should reach into 2026"
    print(f"  data ok: {len(df):,} rows, {df['date'].min().date()} -> {df['date'].max().date()}")


def test_features_build():
    from features import HORIZONS, load_series, make_supervised
    s = load_series(str(DATA), "Onion", "Lucknow")
    assert len(s) > 500
    X, y = make_supervised(s, 7)
    assert len(X) > 400 and len(y) == len(X)
    assert not X.isna().any().any()
    assert set(HORIZONS) == {1, 2, 3, 4, 5, 6, 7}
    print(f"  features ok: {len(X)} supervised rows, {X.shape[1]} features")


def test_reports_exist():
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    forecast = json.loads((ROOT / "reports" / "forecast.json").read_text())
    assert len(metrics) >= 10 and len(forecast) >= 10
    for key, m in metrics.items():
        assert 0 < m["mape_pct"] < 100, f"{key} MAPE out of range: {m['mape_pct']}"
        assert "naive_mape_pct" in m and 0 < m["naive_mape_pct"] < 200, \
            f"{key} missing/out-of-range naive baseline"
        # The shipped band must be real: coverage in a sane range, width > 0.
        assert 0.5 <= m["band_coverage_pct"] / 100 <= 1.0, \
            f"{key} band coverage implausible: {m['band_coverage_pct']}"
        assert m["band_half_width_pct"] >= 3.0, \
            f"{key} band too narrow (floor is +/-3%): {m['band_half_width_pct']}"
    for key, f in forecast.items():
        assert len(f["days"]) == 7
        assert f["call"].split(" ")[0] in ("WAIT", "SELL", "STEADY")
        # Shipped forecast is the persistence anchor: day-7 price == today.
        for d in f["days"]:
            assert d["pred_price"] == f["last_price"], f"{key} forecast is not the anchor"
            assert 0 < d["low_80"] < d["pred_price"] < d["high_80"], f"{key} bad band"
    med = pd.Series([m["mape_pct"] for m in metrics.values()]).median()
    naive_med = pd.Series([m["naive_mape_pct"] for m in metrics.values()]).median()
    cov_med = pd.Series([m["band_coverage_pct"] for m in metrics.values()]).median()
    width_med = pd.Series([m["band_half_width_pct"] for m in metrics.values()]).median()
    print(f"  reports ok: {len(metrics)} series, XGBoost median MAPE {med:.1f}% "
          f"vs naive {naive_med:.1f}%; band coverage median {cov_med:.0f}% "
          f"at +/-{width_med:.1f}%")


def test_forecast_cli_runs():
    import subprocess
    r = subprocess.run(
        [sys.executable, str(ROOT / "src" / "forecast.py"), "Onion", "Lucknow"],
        capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert "7-day forecast" in r.stdout
    print("  forecast CLI ok")


def test_compare_cli_runs():
    import subprocess
    r = subprocess.run(
        [sys.executable, str(ROOT / "src" / "compare.py"), "Onion"],
        capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert "Best bet" in r.stdout
    assert "Lucknow" in r.stdout
    # Every mandi in the forecast for this crop must appear in the ranking.
    forecast = json.loads((ROOT / "reports" / "forecast.json").read_text())
    n_mandis = sum(1 for f in forecast.values() if f["commodity"] == "Onion")
    assert r.stdout.count("Rs ") >= n_mandis, "compare table is missing mandis"
    print(f"  compare CLI ok ({n_mandis} Onion mandis ranked)")


if __name__ == "__main__":
    test_data_file()
    test_features_build()
    test_reports_exist()
    test_forecast_cli_runs()
    test_compare_cli_runs()
    print("ALL TESTS PASSED")
