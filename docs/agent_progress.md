# Agent layer — build progress (saved-v6)

Built Nov 23–24, 2026, implementing `docs/agent_design.md` (the Nov 24–25
build slot, started the night before). Milestone tag: **saved-v6**.

## What was built

- **`src/agent.py`** — the MandiPrice Salahkar, one file in the project's
  existing style (like `forecast.py` / `compare.py`):
  - **Tools** — `get_forecast(commodity, market)` returns exactly the JSON
    shape the design pins (last_price, as_of, day7_low_80, day7_high_80,
    band_coverage_pct, call, call_note) from `reports/forecast.json`;
    `compare_mandis(commodity)` wraps `src/compare.py:compare()` unchanged.
  - **Parser** — crop/mandi extraction from the farmer's message. The
    pyaaz→Onion mapping lives here and nowhere else (unit-tested).
    Unsupported crops (gehun etc.) are named, never mapped. Follow-ups
    reuse the conversation state's crop/mandi.
  - **Grounding, enforced mechanically** — `numbers_are_grounded()` scans
    every answer against that turn's tool results. An LLM draft that
    states any number the tools did not return is thrown away and the
    templated answer is sent instead. Guards run before any backend:
    unknown crop → supported list; tool returns nothing → "uplabdh nahi"
    + the mandis that ARE covered; weather/off-topic → plain refusal.
  - **Backends** behind the design's `complete(system_prompt, messages,
    tools) -> {text, tool_calls}` interface:
    - *Templated advisor* (default, ships): deterministic Hinglish
      templates filled only with tool results. Zero keys, fully offline.
    - *HF backend*: Hugging Face Inference API (router chat-completions),
      model **Qwen/Qwen2.5-7B-Instruct**, token read from the `HF_TOKEN`
      env var at call time — never printed, logged or stored. Any failure
      raises `BackendDown` and the templated advisor answers.
  - **CLI chat** — `python src/agent.py "Pyaaz Azamgarh me bechun ya
    rukun?"` or interactive. Every answer prints with its fact strip
    (the tool results it used) and the backend label, like the design's
    UI panel.
- **`tests/test_agent.py`** — the design's 6 golden cases (stub LLM
  backend, no network) plus three extra checks: the hallucinated-draft
  fallback, the weather-question refusal, and the parser mapping.

## Test results (real runs, Nov 24)

`python3 tests/test_pipeline.py` — **ALL TESTS PASSED** (unchanged 5/5):
data 9,765 rows (2024-01-01 → 2026-04-20); features 802 supervised rows;
reports 18 series, XGBoost median MAPE 15.4% vs naive 5.7%, band coverage
median 87% at ±9.4%; forecast CLI ok; compare CLI ok (6 Onion mandis).

`python3 tests/test_agent.py` — **ALL AGENT TESTS PASSED** (8/8):
- golden 1: "Pyaaz Azamgarh me bechun ya rukun?" → get_forecast +
  compare_mandis called; answer carries the real Rs 1,350 and the
  Rs 1,241–1,454 band from `reports/forecast.json`.
- golden 2: "Lucknow me aalu ka bhav?" → get_forecast(Potato, Lucknow)
  only, Rs 1,100.
- golden 3: "Gehun ka bhav batao" → no tool call, supported crops listed,
  no price anywhere in the reply.
- golden 4: follow-up "Aur Varanasi me?" → get_forecast(Onion, Varanasi)
  called, returns nothing (series excluded), agent says so and lists the
  covered Onion mandis.
- golden 5: backend down → templated advisor answers with the same
  numbers; same for no-backend (no HF_TOKEN) runs.
- golden 6: the checker itself flags an invented Rs 9,999; a stub LLM
  draft containing Rs 9,999 is rejected and replaced by the templated
  answer.
- weather: "Kal baarish hogi kya?" mid-conversation → plain refusal, no
  forecast dressed up as an answer.
- parser: pyaaz→Onion, aalu→Potato, tamatar→Tomato, gehun flagged.

HF wiring check: with a bogus `HF_TOKEN` in the environment the agent
attempted the backend, failed cleanly (~30 s timeout/HTTP error →
`BackendDown`), and answered templated with the same numbers. The token
value never appears in any output.

## Production hardening — same night, saved-v6 (quality bar raised)

The bar for this project is production level (it is headed for the Devpost
Global AI Builder's Challenge), so the layer was hardened in the same run:

- **Logging / observability.** The `mandiprice.agent` logger records every
  tool call with its arguments and a one-line result summary, every
  grounding rejection (WARNING), every fallback to the templated advisor,
  guard hits, and HF call/failure. Off by default; on via the CLI
  `--verbose` flag or `MANDIPRICE_LOG_LEVEL`. The token is never logged.
- **Bad data cannot crash the agent.** `reports/forecast.json` is loaded
  once, cached, and validated; a missing/corrupt/malformed file raises
  `DataUnavailable`, and the agent answers "data uplabdh nahi hai" with
  backend `none` — no traceback, verified by test (the file is temporarily
  renamed and restored by the test itself).
- **Unsupported-mandi guard.** A message naming a market the dataset does
  not cover (Delhi, Kanpur, Mumbai, …) gets the honest covered-mandi list
  with no tool call — previously such a question could be silently
  answered for the wrong mandi.
- **Tool-call validation.** `run_tool` rejects unknown tools and missing
  arguments instead of raising; empty/whitespace/gibberish messages are
  handled without crashing.
- **Edge tests added (14 agent tests total, all passing):** missing mandi
  named in the question; unsupported crop; weather refusal; follow-up to an
  uncovered series; a mandi where another market wins vs. one where the
  home mandi wins even after transport cost (both branches of the
  comparison advice); the as-of date disclosed in the answer (stale-data
  transparency); missing data file degrading gracefully; empty messages;
  fallback actually being logged (capture-handler assertions on the log
  lines).
- **Reproducibility.** `requirements.txt` is now complete and
  range-pinned (numpy was imported by the code but missing from the file;
  pytest is not required — the suites run as plain scripts). `.gitignore`
  already excludes `.venv/` and `.env`.
- **Docs synced to reality.** README documents `--verbose`; the Devpost
  draft no longer calls the agent "in progress" and states plainly that
  the shipped default backend is the templated advisor; the demo script
  now names the agent turn (question, tool-call fact strip, "Aur Varanasi
  me?" follow-up) with shot-list checkboxes.
- **Fresh-clone verification (done, Nov 24).** A clean `.venv` was built
  from `requirements.txt` alone (`pip check`: no broken requirements;
  numpy 2.5.5, pandas 2.3.3, scikit-learn 1.9.1, xgboost 2.1.4,
  pyarrow 19.0.1, requests 2.34.2), and under that interpreter both test
  suites pass and the forecast / compare / agent commands all run as
  documented. One environment note: xgboost 2.x pulls a large
  nvidia-nccl wheel on Linux and needs a temp dir bigger than ~512 MB to
  unpack — on this sandbox `/tmp` is 512 MB, so the install was run with
  `TMPDIR` pointed at the project dir; a normal laptop is unaffected.
  A review pass also caught the deterministic path bypassing the logging
  dispatcher — it now routes through `run_tool` like the LLM path, and a
  test asserts the default path logs its tool calls.

## Not done / deviations from the design doc

- **Streamlit chat panel not built** (at saved-v6 tag time). The
  design's UI section assumes the Nov 21 app scaffold; this repo had no
  app file (CLI only). **Built later the same day — see the addendum
  below.**
- **HF backend not run live.** No HF_TOKEN exists in the build
  environment and none was invented. The live path is wired and
  failure-tested only. Per the design doc this is flagged for Sahil: a
  free Hugging Face token (huggingface.co/settings/tokens, ~2 minutes)
  would let the demo show a real LLM calling the tools. His call — the
  build did not wait for it, and the Devpost draft now states plainly
  that the shipped default is the templated advisor.
- Demo video (Nov 26) and Devpost submission (Nov 28) are separate steps,
  not part of this build.

## Addendum — Streamlit app (Nov 24)

`app.py` at the project root is the app the demo video is shot against
(`docs/demo_script.md`). Run: `.venv/bin/streamlit run app.py`.

- **Layout, per the design's UI section.** Left: the forecast flow —
  crop + mandi pickers (options come from the agent module's own
  `supported_commodities()` / `supported_markets()`, so the pickers can
  never offer a series the tools do not cover), today's price and the
  day-7 band as metrics with the as-of date and this series' backtest
  coverage, the call as a coloured banner (SELL NOW / WAIT / STEADY)
  with its range note, a chart of the last 30 reported prices plus the
  7 forecast days (expected + band low/high), and the `compare_mandis`
  ranking table with the transport-cost caveat. Right: the "Mandi
  Salahkar" chat panel.
- **Chat panel.** The `Agent` object lives in `st.session_state`, so
  its conversation state persists across turns and follow-ups work.
  Each assistant answer renders (a) the answer, (b) a bordered fact
  strip with one line per tool call — `get_forecast(Onion, Azamgarh) →
  Rs 1,350/quintal, band Rs 1,241–1,454, call WAIT` — formatted by
  `app.fact_strip()` from that turn's `tool_calls` / `tool_results`,
  and (c) a caption naming the backend that answered
  (`app.backend_label()`). When no `HF_TOKEN` is set the panel carries
  the design's note ("LLM band nahi hai — ye salah tools se bani hai");
  with the HF backend on, the caption says so and notes the templated
  fallback. Three example-question buttons (the demo's exact questions)
  feed the same code path as typed input — one clean click per question
  while recording.
- **Degradation.** Importing `app.py` is side-effect free (UI only runs
  under `streamlit run`, which executes the module as `__main__`). All
  paths are relative to the app file — no absolute paths. If
  `reports/forecast.json` is missing or malformed, the forecast panel
  shows a plain notice (run `src/train.py`) and the chat still answers
  through the agent's own `DataUnavailable` degradation; a missing
  price CSV only drops the chart's history line. An unexpected agent
  exception is caught and shown as a plain retry message, never a
  traceback.
- **Dependencies.** `streamlit>=1.37,<2.0` added to
  `requirements.txt`; installed version here is 1.67.0 and
  `pip check` is clean. Known cosmetic note: streamlit 1.67 logs a
  `use_container_width` deprecation warning (the parameter still works
  across the whole pinned range; its replacement `width='stretch'`
  needs a newer floor, so the older spelling stays for now).
- **Verification (Nov 24, real runs).**
  - `tests/test_pipeline.py` — 5/5 pass; `tests/test_agent.py` —
    14/14 pass (unchanged suites, still green after the app landed).
  - `tests/test_app.py` (new) — 4/4 pass: clean import, fact-strip
    formatting for forecast + compare lines, the not-covered line, and
    the backend labels.
  - Streamlit AppTest drove the real app in-process: first render has
    both panels, pickers, metrics and the compare table with no
    exceptions; typing `Pyaaz Azamgarh me bechun ya rukun?` produced
    the grounded answer (Rs 1,350, band Rs 1,241–1,454, WAIT) with
    both tool calls in the fact strip and backend "templated"; the
    follow-up `Aur Varanasi me?` reused the crop and answered honestly
    (not covered + the covered mandis); an example-button click ran
    the same path.
  - Headless launch exactly as the README documents
    (`.venv/bin/streamlit run app.py --server.headless true`): HTTP
    200 within ~3 s, no errors or tracebacks in the server log.
