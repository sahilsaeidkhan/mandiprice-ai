# Demo script — MandiPrice AI (Global AI Builder's Challenge)

Target: 2–4 min screen recording of the running Streamlit app (Nov 26).
Record AFTER the Nov 21–25 app build. If the app is not ready, record the
same flow in the CLI (`src/forecast.py` + `src/compare.py`) — the words below
work for either; the visuals change, the story does not.

## Rules this script follows (winner playbook)

- **Numbers first (Rule 1):** the backtest number is in the first 15 seconds.
- **One narrow flow (Rule 2):** one farmer, one crop, one decision — sell or wait.
- **Problem first, one sentence (Rule 4).** **Honest limits (Rule 7).**
- **Rubric-mapped (Rule 5):** every rubric point is visibly covered —
  Problem Value (20) · AI Integration (30) · Functionality (30) · Design/UX (20).

## Script (spoken, ~2:30–3:00)

**[0:00–0:15 — Problem, one sentence + the number]**
"MandiPrice AI tells a farmer whether to sell her crop today or wait a week.
Our 7-day price band caught 87 out of 100 real prices in backtest — measured
on 18 crop-and-mandi combinations, not claimed, measured."

**[0:15–0:45 — Trigger: one farmer, one question]**
"Meet a farmer in Azamgarh with a truckload of onions. Today the mandi pays
about Rs 1,350 a quintal. She has one question: sell now, or wait?"
(On screen: type Onion, Azamgarh, press Forecast.)

**[0:45–1:30 — The forecast: aha moment]**
"Here is the answer. In 7 days the price will most likely be between Rs 1,241
and Rs 1,454 — that is the band, built from how this mandi's price actually
moved over the last year. And the call is WAIT — today's price is near the
bottom of its last-30-day range, so waiting costs little."
(On screen: forecast table + band + WAIT call + range percentile.)

**[1:30–2:15 — The second question: where to sell]**
"But wait — is Azamgarh even the best mandi? One click compares every mandi
for onions, by today's real price and each mandi's band. Lucknow pays less
today than Azamgarh — so the farmer can decide whether the extra trip is
worth it."
(On screen: `compare.py` ranking / app comparison view.)

**[2:15–2:45 — How it works, briefly + THE AGENT TURN]**
"Underneath: real government mandi prices — 9,765 rows, no made-up data. We
first built an XGBoost forecaster, tested it honestly against the simple
'price stays where it is' baseline, and it lost — so we ship the band that is
actually right, not a model that looks smart and is wrong."
(On screen: the band chart / metrics.)

Then the agent turn, shown live — this is the AI Integration evidence, and
the camera must catch a tool call happening, not just a chat box:
"And the farmer does not have to read charts. She just asks."
(On screen: type into the agent chat — `Pyaaz Azamgarh me bechun ya rukun?`
The fact strip appears: get_forecast(Onion, Azamgarh) → Rs 1,350, band
Rs 1,241–1,454, call WAIT; compare_mandis → Azamgarh ranked first. The
answer lands in simple Hinglish with the band and the WAIT call.)
"Every number in that answer came from a tool call you just saw — the agent
cannot invent a price; a checker scans each answer against the tool results
and throws away any draft that does. A follow-up stays in the same thread:"
(On screen: type `Aur Varanasi me?` — the agent answers honestly that
Onion @ Varanasi is not covered and lists the mandis that are.)

**[2:45–3:00 — Honest limits + close]**
"Limits, honestly: the public price feed ends in April 2026, so forecasts
anchor to the latest reported price — a live feed is next. And tomato prices
swing with weather; one mandi's band is 46% wide, and the band says so instead
of hiding it. MandiPrice AI — a sell-or-wait answer a farmer can actually use."

## Shot list (check off while recording)

- [ ] App open, crop + mandi entered, forecast visible
- [ ] 7-day table + confidence band on screen
- [ ] WAIT / SELL NOW call + range percentile in plain words visible
- [ ] Mandi comparison ranking visible
- [ ] Agent turn: farmer's Hinglish question typed, tool-call fact strip visible, Hinglish answer with band on screen
- [ ] Agent follow-up "Aur Varanasi me?" answered honestly (not covered + list)
- [ ] No terminal errors, no dead clicks — one clean take per section

## Rubric coverage check

| Rubric point | Where the video covers it |
|---|---|
| Problem Value & Practicality (20) | 0:00–0:45 — a real farmer decision, real mandis |
| AI Integration & Development (30) | 2:15–2:45 — agent layer + the tested-and-rejected XGBoost experiment; band method |
| Functionality & Reliability (30) | 0:45–2:15 — full flow runs end-to-end, band coverage measured |
| Design Quality & UX (20) | Whole video — one screen, one question, plain words |

## Voiceover

ElevenLabs "Roger" voice (standing rule: all voice work uses ElevenLabs).
Keep narration in the simple, plain style above — no corporate words.
