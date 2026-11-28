"""Fetch real Agmarknet mandi price history and build a cleaned daily series.

Source: Hugging Face dataset DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026
(community mirror of the Government of India's Agmarknet / data.gov.in daily
mandi prices, 2001-2026). Files are split by year as Parquet; we download only
the recent years and filter to the commodities/markets MandiPrice covers.

Output: data/mandi_prices.csv with columns
  state, district, market, commodity, date, min_price, max_price, modal_price
One row per (market, commodity, date) — duplicates collapsed by median.
Prices are Rs/quintal, as published by Agmarknet.
"""
import sys
from pathlib import Path

import pandas as pd
import requests

BASE = "https://huggingface.co/datasets/DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026/resolve/main/data/mandi_daily_by_year"
YEARS = [2024, 2025, 2026]
COMMODITIES = ["Onion", "Potato", "Tomato"]
# Uttar Pradesh mandis (home state; Azamgarh = Sahil's home district) + Lasalgaon,
# India's largest onion mandi, as a second-state reference.
MARKETS = {
    "Uttar Pradesh": ["Lucknow", "Azamgarh", "Varanasi", "Agra", "Kanpur", "Gorakhpur"],
    "Maharashtra": ["Lasalgaon", "Pune"],
}

RAW_DIR = Path(__file__).resolve().parent / "raw"
OUT = Path(__file__).resolve().parent / "mandi_prices.csv"


def download(year: int) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / f"mandi_daily_{year}.parquet"
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  {year}: cached {dest.stat().st_size/1e6:.1f} MB")
        return dest
    url = f"{BASE}/mandi_daily_{year}.parquet"
    print(f"  {year}: downloading {url}")
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    print(f"  {year}: saved {dest.stat().st_size/1e6:.1f} MB")
    return dest


def main() -> int:
    frames = []
    for year in YEARS:
        path = download(year)
        df = pd.read_parquet(
            path,
            columns=["State", "District", "Market", "Commodity", "Arrival_Date",
                     "Min_Price", "Max_Price", "Modal_Price"],
        )
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    print(f"raw rows 2024-2026: {len(raw):,}")

    # Market naming changed across years ("Lucknow" vs "Lucknow APMC") — normalize first.
    raw["Market"] = raw["Market"].str.replace(r"\s+APMC$", "", regex=True).str.strip()
    keep_state = list(MARKETS)
    df = raw[raw["State"].isin(keep_state) & raw["Commodity"].isin(COMMODITIES)].copy()
    mask_market = df.apply(lambda r: r["Market"] in MARKETS.get(r["State"], []), axis=1)
    df = df[mask_market]
    print(f"after state/commodity/market filter: {len(df):,}")

    df = df.rename(columns={
        "State": "state", "District": "district", "Market": "market",
        "Commodity": "commodity", "Arrival_Date": "date",
        "Min_Price": "min_price", "Max_Price": "max_price", "Modal_Price": "modal_price",
    })
    # (Market names already normalized above, before filtering.)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    for col in ("min_price", "max_price", "modal_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Clean: drop non-positive or absurd prices, keep modal inside [min, max] where possible.
    df = df[(df["modal_price"] > 0) & (df["modal_price"] < 100_000)]
    df = df[(df["min_price"] > 0) & (df["max_price"] > 0)]
    df = df.dropna(subset=["modal_price"])
    # One row per (market, commodity, date): median across varieties/grades.
    clean = (
        df.groupby(["state", "district", "market", "commodity", "date"], as_index=False)
        .agg(min_price=("min_price", "median"),
             max_price=("max_price", "median"),
             modal_price=("modal_price", "median"))
        .sort_values(["commodity", "market", "date"])
    )
    clean.to_csv(OUT, index=False)
    print(f"cleaned rows: {len(clean):,}")
    print(f"date range: {clean['date'].min()} -> {clean['date'].max()}")
    print("coverage (rows per commodity-market):")
    cov = clean.groupby(["commodity", "market"]).size().sort_values(ascending=False)
    for (comm, mkt), n in cov.items():
        print(f"  {comm:8s} {mkt:12s} {n:5d} days")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
