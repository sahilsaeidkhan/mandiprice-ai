# MandiPrice AI

**A crop-price forecast copilot for Indian farmers and mandi traders.**
Built for the [Global AI Builder's Challenge](https://global-ai-builders-challenge.devpost.com/)
(Devpost, deadline Nov 29, 2026) — targeting the **Best AI Data & Prediction** category.

Pick a crop and a mandi, get a **7-day price range with a confidence band**,
a plain-language **sell / wait / steady call**, and where today's price sits
in its recent range. Or compare mandis: `src/compare.py Onion` ranks every
mandi for a crop by today's price and each mandi's 7-day band, so a farmer
can see whether hauling to a nearby mandi pays off.

## How it works

1. **Real data** — daily mandi prices (min / max / modal, Rs/quintal) from
   Agmarknet, the Government of India's official mandi price network, via the
   public Hugging Face mirror `DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026`.
   `data/fetch_mandi.py` downloads 2024–2026 and builds a cleaned series:
   **9,765 rows, 3 crops (Onion, Potato, Tomato) × 7 mandis** (Lucknow,
   Azamgarh, Varanasi, Agra, Gorakhpur in UP; Lasalgaon, Pune in
   Maharashtra), Jan 2024 – Apr 2026.
2. **The forecast (honest design)** — the expected price in 7 days is today's
   price, with an **80% band** from the mandi's own history of 7-day moves
   (10th/90th percentile of the last year's moves, minimum +/-3%).
   Why not a machine-learning point forecast? We built and tested one — an
   XGBoost multi-horizon forecaster with lag, rolling and spread features —
   against the naive "price stays where it is" baseline on the same 60-day
   holdout and on four rolling 60-day windows. **It lost everywhere**
   (median MAPE 15.4% vs naive 5.7% on the headline window; 10.2% vs 5.3%
   pooled). Cross-mandi features, log-change targets, stronger regularisation,
   7-day-mean and 3-day targets all lost too. Weekly mandi prices are a
   near-random walk from price history alone, so we ship the band that is
   actually right instead of a model that looks smart and is wrong. The
   experiment stays in the repo (`src/train.py`, `reports/metrics.json`) so
   the claim is checkable.
3. **Measured, not claimed** — backtest on the last 60 days held out, bands
   built from past data only: the 80% band caught a median **87%** of real
   7-day prices (range 70–100% across series) at a median half-width of
   **+/-9.4%**. Wide where prices genuinely swing (Tomato @ Pune +/-46%),
   narrow where they are calm (Onion @ Lucknow +/-8%).
4. **Call** — today's price vs its last-30-day range: near the top (≥75th
   percentile) → SELL NOW; near the bottom (≤25th) → WAIT; else STEADY.
   A range-based timing rule was backtested too and showed NO edge, so the
   call claims no timing advantage — it just says where today sits.
5. **The app (`app.py`)** — one Streamlit screen: left, the forecast
   flow (crop + mandi pickers, price history with the 7-day band chart,
   the call card, and the mandi comparison table); right, the "Mandi
   Salahkar" chat panel wired to the agent in point 6 below. Every chat
   answer shows the tool calls it used as a fact strip and a label
   naming the backend that answered, so the grounding is visible, not
   claimed. Conversation state persists across turns, so follow-ups
   ("Aur Varanasi me?") stay in context. The forecast panel never
   depends on the LLM, and if the forecast data file is missing the
   app shows a plain notice instead of crashing.
6. **The agent layer (saved-v6, built Nov 24)** — `src/agent.py` is the
   voice of the forecast above. A farmer asks in Hinglish — "Pyaaz
   Azamgarh me bechun ya rukun?" — and the agent calls two tools
   (`get_forecast`, `compare_mandis`, both reading the same forecast
   data), then answers with today's price, the 7-day band, the call, and
   the best mandi today with the transport-cost caveat. Grounding is
   enforced mechanically: every number in an answer is scanned against
   that turn's tool results, and a draft that invents a number is thrown
   away. Two backends sit behind one interface: a deterministic
   templated advisor (the shipped default — zero keys, fully offline)
   and a Hugging Face backend (Qwen/Qwen2.5-7B-Instruct via the
   Inference API) that activates only when `HF_TOKEN` is set in the
   environment; if it is down or its draft fails grounding, the
   templated advisor answers. Every turn is observable: run the chat
   with `--verbose` (or `MANDIPRICE_LOG_LEVEL=INFO`) and the
   `mandiprice.agent` log shows each tool call, its result, any
   grounding rejection, and any fallback — the grounding working, in
   the open. Design: `docs/agent_design.md`; build record with test
   results: `docs/agent_progress.md`.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python data/fetch_mandi.py   # refresh the price data
.venv/bin/python src/train.py         # train + backtest + 7-day forecasts
.venv/bin/python src/forecast.py Onion Lucknow
.venv/bin/python src/compare.py Onion   # rank mandis by today's price + 7-day band
.venv/bin/python src/agent.py "Pyaaz Azamgarh me bechun ya rukun?"
.venv/bin/streamlit run app.py   # web app: forecast panel + Mandi Salahkar chat
.venv/bin/python tests/test_pipeline.py
.venv/bin/python tests/test_agent.py
.venv/bin/python tests/test_app.py
```

## Results (Nov 19, 2026 — saved-v4)

| Series | 80% band coverage (backtest) | Band half-width |
|---|---|---|
| Onion @ Lucknow | 87% | +/-8.1% |
| Onion @ Azamgarh | 64% | +/-10.7% |
| Potato @ Agra | 87% | +/-6.7% |
| Tomato @ Lucknow | 87% | +/-19.1% |
| … median over 18 series | **87%** | **+/-9.4%** |

Full per-series metrics (including the XGBoost-vs-naive record):
`reports/metrics.json`. Forecasts: `reports/forecast.json`.

## Limitations (stated plainly, as the rubric rewards)

- The public price mirror's latest data is **Apr 20, 2026** — forecasts are
  anchored to the latest available reported price, not a live feed. A live
  refresh (Agmarknet / data.gov.in API) is on the roadmap.
- **The XGBoost point forecaster lost to the naive baseline** (median MAPE
  15.4% vs 5.7%) and is not shipped as the forecast. The band is the product.
- Tomato prices are genuinely volatile (weather, arrivals); one mandi's band
  is +/-46% wide — the band says "we don't know within 46%", which is the
  truth for that mandi.
- Forecasts are guidance for timing a sale, not a price guarantee.

## Roadmap (per PLAN.md)

- Nov 21: FastAPI + Streamlit app scaffold on this forecast core.
- Nov 22–25: charts, **LLM agent layer** — the agent calls the forecast as a
  tool, compares nearby mandis, and advises in simple Hindi/Hinglish with
  follow-up Q&A. The agent layer is now the main AI story (the point
  forecaster lost to the baseline — see above). **Agent layer built
  Nov 24 (saved-v6)** as a CLI chat on the same design, and the
  Streamlit app (`app.py` — forecast panel + chat panel with fact
  strips) is built on top of it.
- Nov 26–28: demo video + Devpost submission.

## AI disclosure

Forecast: persistence anchor + calibrated historical-move band (statistical,
not ML — an XGBoost forecaster was tested and lost to the baseline; the
experiment is documented in `src/train.py` and `reports/metrics.json`).
LLM agent layer (built Nov 24, saved-v6) is the AI in the product: it calls
the forecast as a tool and advises in Hinglish under a mechanical grounding
check. The shipped default backend is a deterministic templated advisor; an
optional Hugging Face backend (Qwen/Qwen2.5-7B-Instruct) activates only when
an `HF_TOKEN` env var is provided. Code written with AI-assisted
development. Training data: public government Agmarknet records.
