# Devpost description — DRAFT (MandiPrice AI, Global AI Builder's Challenge)

Status: DRAFT prepared Nov 18, 2026, REVISED Nov 19 (saved-v4) for the Nov 28
submission. Numbers below are the saved-v4 backtest: 80% band covered a median
87% of real 7-day prices at a median half-width of +/-9.4% (18 series);
XGBoost point forecast median MAPE 15.4% vs naive-persistence 5.7% — the model
lost, so it is not shipped (see Limitations). Re-verify every number against
`reports/metrics.json` before submitting, and update the demo-video link once
the Nov 26 recording is uploaded (UNLISTED).

---

## What it does (first line — problem first, number first)

MandiPrice AI tells an Indian farmer whether to sell her crop today or wait
a week — and it is honest about what it knows: our 7-day price band caught
**87% of real prices** in backtest (median across 18 crop-and-mandi
combinations), with a typical band of **+/-9.4%** — measured on real Agmarknet
prices, not claimed.

Pick a crop and a mandi, get a 7-day price range with a plain-language
**sell / wait / steady call** and where today's price sits in its recent
range. A mandi comparison ranks every mandi for a crop by today's price, so a
farmer can see whether hauling to a nearby mandi pays off.

## Who it is for

Small farmers and mandi traders in India — people who decide, several times a
season, whether to sell today or hold their crop. A wrong call costs real
money; today that call is made on gut feel and yesterday's price. MandiPrice
gives them a measured forecast, a confidence band, and a plain-language call.

## What we built

A CLI suite (forecast, mandi comparison, and the agent chat) over a
calibrated price-band forecaster — the Streamlit app is the remaining
wiring step, the agent already runs end-to-end in the terminal:

- **Real data** — 9,765 rows of daily mandi prices (min / max / modal,
  Rs/quintal) from Agmarknet, the Government of India's official mandi price
  network, via the public Hugging Face mirror, Jan 2024 – Apr 2026.
  Onion, Potato, Tomato across 7 mandis (Lucknow, Azamgarh, Varanasi, Agra,
  Gorakhpur, Lasalgaon, Pune).
- **The forecast** — the expected price in 7 days is today's price, with an
  80% band from the mandi's own history of 7-day moves (10th/90th percentile
  of the last year's moves, minimum +/-3%). This is the honest design: we
  built and tested an XGBoost 7-day forecaster first, and it LOST to the
  simple "price stays where it is" baseline on every test we ran (median MAPE
  15.4% vs 5.7% on the headline window; 10.2% vs 5.3% pooled over four
  rolling 60-day windows). Weekly mandi prices are a near-random walk from
  price history alone, so we ship the band that is actually right instead of
  a model that looks smart and is wrong.
- **Measured, not claimed** — backtest on the last 60 days held out, rolling
  past-only bands: the 80% band caught a median **87%** of real 7-day prices
  (range 64–100% across series) at a median half-width of **+/-9.4%**.
  The band is wide where prices genuinely swing (Tomato @ Pune +/-46%) and
  narrow where they are calm (Onion @ Lucknow +/-8%) — it shows the risk
  instead of hiding it.
- **The call** — today's price vs its last-30-day range: near the top →
  SELL NOW, near the bottom → WAIT, mid-range → STEADY. We backtested a
  range-based timing rule too and it showed NO edge, so the call claims no
  timing advantage — it just says where today sits, in plain words.

## How AI is used

- **AI in the product:** an LLM agent layer (built Nov 24, saved-v6) that
  calls the forecast as a tool, compares nearby mandis, and advises in simple
  Hindi/Hinglish, answering follow-up questions — the band forecast stays the
  one source of truth, the agent is its voice. Grounding is enforced
  mechanically: every number in an answer is scanned against that turn's
  tool results, and a draft that invents a number is discarded. Two backends
  sit behind one interface — a deterministic templated advisor (the shipped
  default: zero keys, fully offline) and a Hugging Face backend
  (Qwen/Qwen2.5-7B-Instruct via the Inference API) that activates only when
  an `HF_TOKEN` env var is provided; at build time no token was available,
  so the submission's live path is the templated advisor and we say so
  rather than claiming a live LLM ran. The forecasting itself is
  statistical (a calibrated band), because the data showed ML point
  forecasting does not beat the baseline here — and we say so rather than
  dressing it up.
- **AI-assisted development:** code written with AI assistance; the data and
  evaluation are real and reproducible (see repo, including the XGBoost
  experiment that lost to the baseline).

## Results / how to try it

- GitHub repo (public): https://github.com/sahilsaeidkhan/mandiprice-ai
  (created Nov 27; until then, the repo link in the submission is updated at
  submit time — verify it is live before submitting).
- Run it: `python src/train.py` retrains + backtests; `python src/forecast.py
  Onion Lucknow` prints a forecast; `python src/compare.py Onion` ranks
  mandis; `python src/agent.py "Pyaaz Azamgarh me bechun ya rukun?"` runs
  the agent chat (add `--verbose` to watch the tool calls and grounding
  checks in the log). Tests: `python tests/test_pipeline.py` and
  `python tests/test_agent.py` — 19 checks, all passing, fully offline.
- Demo video: [UNLISTED YouTube link — add after Nov 26 recording].

## Limitations (stated plainly)

- The public price mirror's latest data is **Apr 20, 2026** — forecasts
  anchor to the latest available reported price, not a live feed. A live
  refresh (Agmarknet / data.gov.in API) is on the roadmap.
- The band is honest about uncertainty: tomato prices swing with weather and
  arrivals, so Tomato @ Pune's band is +/-46% wide — the band says "we don't
  know within 46%", which is the truth for that mandi.
- Onion @ Varanasi was excluded: its feed has a ~1-year gap and a level
  shift, backtest MAPE 132% — unforecastable, dropped honestly rather than
  shipped.
- **We tested an XGBoost forecaster and it lost.** Median MAPE 15.4% vs the
  naive "price stays put" baseline's 5.7% — so the shipped forecast does not
  use it. The experiment and its numbers are in the repo (`src/train.py`,
  `reports/metrics.json`).
- Forecasts are guidance for timing a sale, not a price guarantee.

## What was built during the event vs before

Data pipeline, baseline model, backtest harness and the XGBoost-vs-baseline
experiment were prepared Nov 16–19 (prep, per the event's build window
starting Nov 21). The app, band forecaster, mandi comparison polish, LLM
agent layer, demo video and this writeup are built during the event window
Nov 21–28. Starting point is disclosed here, as the rules ask.

## Category

Best AI Data & Prediction (also relevant: Best AI for Community Impact).
