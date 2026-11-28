# LLM Agent Layer — Design (prep for the Nov 24–25 build)

Status: DESIGN ONLY (Nov 20, 2026). No event code is written before Nov 21
per PLAN.md. This doc pins the design so the Nov 24–25 build is a straight
implementation, not another design round.

## Why this layer exists

The forecast core is honest but not ML: the XGBoost point forecaster lost to
naive persistence on every backtest (median MAPE 15.4% vs 5.7%), so the
shipped forecast is a persistence anchor + calibrated 80% band (median
coverage 87% at +/-9.4%). That honesty is a strength for Problem Value and
Functionality — but the rubric's **AI Integration & Development (30/100)**
needs a real AI story. This agent layer is it: an LLM agent that calls the
forecast as a tool, compares mandis, and advises a farmer in simple
Hindi/Hinglish. It is the voice of the ONE forecast flow (playbook Rule 2) —
not a second product.

## The one user path (playbook Rule 2)

One farmer, one question, one visible result:

> "Mere paas pyaaz hai. Azamgarh mein bechun ya rukun?"

1. Agent parses crop + mandi from the message (Onion, Azamgarh).
2. Agent calls `get_forecast(Onion, Azamgarh)` and `compare_mandis(Onion)`.
3. Agent answers in simple Hinglish: today's price, the 7-day band, the
   sell/wait/steady call, whether a nearby mandi pays better after transport,
   and what could change the picture. Follow-up questions stay in the same
   thread ("Aur Lucknow mein kya bhav hai?" → one more tool call, short answer).

If the farmer asks something the tools cannot answer (e.g. "kal baarish
hogi?"), the agent says so plainly and offers what it CAN answer. It never
invents a price, a mandi, or a weather fact.

## Tools (exact interfaces — reuse the saved-v4 code, do not rewrite it)

Both tools read `reports/forecast.json` (18 series: Onion/Potato/Tomato ×
Lucknow, Azamgarh, Varanasi, Agra, Kanpur, Gorakhpur, Lasalgaon, Pune —
minus the excluded Onion@Varanasi and other unforecastable series).

### `get_forecast(commodity, market)`
Wraps `src/forecast.py`'s data. Returns JSON:

```json
{
  "commodity": "Onion", "market": "Azamgarh",
  "last_price": 800, "as_of": "2026-04-18",
  "day7_low_80": 757, "day7_high_80": 853,
  "band_coverage_pct": 87, "call": "STEADY",
  "call_note": "today's price vs its last-30-day range"
}
```

- `last_price` is the anchor: expected price in 7 days = today's price.
- The band is the 10th/90th percentile of that series' own 7-day moves over
  the last year (min half-width +/-3%).
- `call`: SELL NOW (today ≥ 75th pct of 30-day range) / WAIT (≤ 25th pct) /
  STEADY. Informational only — the range-timing rule showed NO edge in
  backtest, so the agent must never claim timing skill.

### `compare_mandis(commodity)`
Wraps `src/compare.py:compare()`. Returns the mandis ranked by today's
observed price, each with `last_price`, `low_80`, `high_80` (day 7) and
`call`. The agent uses it only to answer "kahan bechna behtar hai" and must
always add the transport-cost caveat: a farther mandi's higher price is only
worth it after the truck cost.

### Tool-call rules (grounding — non-negotiable)
- Every number in an answer MUST come from a tool result in the same turn.
  No price, band, or call is ever stated from memory or from the LLM's own
  knowledge.
- Unknown crop/mandi → the agent lists the supported crops and mandis and
  asks the farmer to pick one. It never guesses a mapping (e.g. never maps
  "pyaaz" to anything but Onion — that mapping is in the parser, tested).
- If a tool errors or returns nothing, the agent says the forecast is not
  available for that crop/mandi and shows the supported list.

## LLM backend (pluggable, honest about keys)

- **Backend interface:** one function, `complete(system_prompt, messages,
  tools) -> {text, tool_calls}`. The agent logic (parse → call tools →
  compose answer) never depends on which backend is behind it.
- **Preferred backend:** Hugging Face serverless Inference API with a small
  open-weight chat model (e.g. Qwen2.5-7B-Instruct class), token from the
  `HF_TOKEN` env var only — never in the repo, never in code. Free tier is
  enough for a demo; the model only needs tool-calling + short Hinglish.
- **Fallback backend (ships by default):** a deterministic templated advisor.
  Same tools, same grounding rules, answers composed from fixed Hinglish
  templates filled with tool results. The app works with zero keys and the
  demo never depends on a live model. The UI labels which backend answered.
- **Decision for the Nov 24 build:** implement the interface + the templated
  fallback first (it is testable offline), then wire the HF backend behind
  the env var. If no token is available by Nov 25, the submission ships the
  templated advisor and the Devpost writeup says exactly that — the agent
  architecture is the AI story, and the backend is swappable. Do NOT invent
  an HF token, and do NOT claim a live LLM ran if it did not.
- **Note for Sahil (flag in the run report, not a blocker):** a free
  Hugging Face token would let the demo show a real LLM calling the tools.
  Creating one is a 2-minute step on huggingface.co/settings/tokens and is
  his call; the build does not wait for it.

## System prompt (draft — the build copies this in)

> You are MandiPrice's mandi advisor. You help Indian farmers decide when
> and where to sell Onion, Potato or Tomato. You have two tools:
> get_forecast and compare_mandis. Always call a tool before answering any
> price question. Answer in simple Hinglish (Hindi words, Roman script),
> short lines, no big words. State today's price, the 7-day range, and the
> call. Say the band is a likely range, not a guarantee. Never invent a
> price. If you do not know, say so and offer what you can answer. Never
> give medical, legal or loan advice. Keep answers under 6 short lines
> unless the farmer asks for more.

## UI placement (Streamlit, Nov 21 scaffold)

- Left: crop + mandi pickers, forecast chart + band, call card (the existing
  forecast flow — unchanged).
- Right (or below on mobile): "Mandi Salahkar — chat" panel. The agent's
  answers appear there, and every answer shows the tool results it used
  (price, band, call) as a small fact strip, so a judge can see the grounding.
- If the LLM backend is down or unset, the panel shows the templated
  advisor with a one-line note ("LLM band nahi hai — ye salah tools se bani
  hai"). The forecast itself never depends on the LLM.

## Test plan (Nov 24–25, before tagging)

Golden cases in `tests/test_agent.py` (stub LLM backend — no network):
1. "Pyaaz Azamgarh me bechun ya rukun?" → calls get_forecast(Onion,
   Azamgarh) + compare_mandis(Onion); answer contains the real last price
   and band from `reports/forecast.json`.
2. "Lucknow me aalu ka bhav?" → get_forecast(Potato, Lucknow) only.
3. "Gehun ka bhav batao" → no tool call with a fake price; lists supported
   crops and asks to pick one.
4. Follow-up "Aur Varanasi me?" after case 1 → reuses crop Onion, calls
   get_forecast(Onion, Varanasi).
5. Backend-down run → templated advisor answers with the same numbers.
6. No answer may contain a price that is not in the tool result for that
   turn (asserted by scanning the answer against the tool JSON).

## Demo-script hook (Nov 26)

The demo shows the chat first: farmer types the question, agent calls the
tools (show the tool strip), answer appears in Hinglish with the band. That
is the 30-point AI Integration evidence — the video must show a tool call
happening, not just a chat box. Update `docs/demo_script.md` at build time
to name the agent turn explicitly.

## What this doc deliberately does NOT decide

- The exact HF model (pick at build time from what the free Inference API
  serves then; record the model id in the README + Devpost draft).
- Whether the agent gets a third tool (e.g. price-history chart data) — only
  if the Nov 24 build has time after the two-tool version is tagged; the
  two-tool version is the shippable one.
