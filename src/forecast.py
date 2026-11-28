"""Print MandiPrice's 7-day forecast for one crop + mandi.

Usage:
  .venv/bin/python src/forecast.py                # Onion @ Lucknow (default)
  .venv/bin/python src/forecast.py Potato Agra
  .venv/bin/python src/forecast.py Tomato Azamgarh
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORECAST = ROOT / "reports" / "forecast.json"


def main(argv: list[str]) -> int:
    commodity = argv[1] if len(argv) > 1 else "Onion"
    market = argv[2] if len(argv) > 2 else "Lucknow"
    data = json.loads(FORECAST.read_text())
    key = f"{commodity}@{market}"
    if key not in data:
        print(f"No forecast for {key}. Available: {', '.join(sorted(data))}")
        return 1
    f = data[key]
    print(f"\nMandiPrice AI — {f['commodity']} @ {f['market']} mandi")
    print(f"Last reported price: Rs {f['last_price']:,.0f}/quintal (as of {f['as_of']})")
    print("7-day forecast (Rs/quintal, 80% band):")
    for d in f["days"]:
        print(f"  {d['date']}  Rs {d['pred_price']:>7,.0f}   "
              f"({d['low_80']:,.0f} - {d['high_80']:,.0f})")
    print(f"\nCall: {f['call']}")
    print(f["band_note"])
    print(f["range_note"])
    print("\nNote: expected price in 7 days is today's price — weekly mandi "
          "prices track their current level (we tested an XGBoost forecaster "
          "against this and it lost, so we ship the honest version). The band "
          f"caught {f['band_coverage_pct']:.0f}% of real 7-day prices in "
          "backtest. Prices move with arrivals and weather — guidance, not "
          "a guarantee.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
