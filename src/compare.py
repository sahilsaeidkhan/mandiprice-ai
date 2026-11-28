"""Compare mandis for one crop — where does selling fetch more today, and
what is the likely range if you wait a week?

Reads the forecasts (reports/forecast.json) and ranks every mandi for the
crop by TODAY's observed price (the honest anchor — our tests showed no
model beats it for 7-day prices), showing each mandi's 80% 7-day band, so
a farmer can see whether hauling to a nearby mandi pays off.

Usage:
  .venv/bin/python src/compare.py                # Onion (default)
  .venv/bin/python src/compare.py Potato
  .venv/bin/python src/compare.py Tomato
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORECAST = ROOT / "reports" / "forecast.json"


def compare(commodity: str) -> list[dict]:
    """Rank mandis for `commodity` by today's observed price (highest first)."""
    data = json.loads(FORECAST.read_text())
    rows = []
    for key, f in data.items():
        if f["commodity"] != commodity:
            continue
        day7 = f["days"][-1]
        rows.append({
            "market": f["market"],
            "last_price": f["last_price"],
            "as_of": f["as_of"],
            "low_80": day7["low_80"],
            "high_80": day7["high_80"],
            "call": f["call"].split(" — ")[0],
        })
    rows.sort(key=lambda r: r["last_price"], reverse=True)
    return rows


def main(argv: list[str]) -> int:
    commodity = argv[1] if len(argv) > 1 else "Onion"
    rows = compare(commodity)
    if not rows:
        print(f"No forecasts for {commodity}. Try Onion, Potato or Tomato.")
        return 1
    best = rows[0]
    print(f"\nMandiPrice AI — where to sell {commodity} (today's price + 7-day band)")
    print(f"{'Mandi':<12} {'Today':>10} {'In 7 days (80% band)':>22}  Call")
    for r in rows:
        print(f"{r['market']:<12} Rs {r['last_price']:>7,.0f} "
              f"Rs {r['low_80']:>7,.0f} - {r['high_80']:>7,.0f}  {r['call']}")
    print(f"\nBest bet: {best['market']} — Rs {best['last_price']:,.0f}/quintal today, "
          f"likely Rs {best['low_80']:,.0f}–{best['high_80']:,.0f} in 7 days.")
    print("Note: prices are today's reported Agmarknet prices; the band is the "
          "likely 7-day range, not a guarantee. Check transport cost before "
          "hauling to a farther mandi.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
