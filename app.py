"""MandiPrice AI — Streamlit app.

Left: the forecast flow (crop + mandi pickers, 7-day band chart, the
sell / wait / steady call card, and the mandi comparison table).
Right: "Mandi Salahkar" — the chat panel for src/agent.py. Every agent
answer shows the tool results it used as a fact strip, so the grounding
is visible on screen, and a label says which backend answered.

The forecast never depends on the LLM: if the agent's data file is
missing, the chat still answers (the agent degrades to a plain "data
uplabdh nahi hai" reply) and the forecast panel shows a notice instead
of crashing.

Run: .venv/bin/streamlit run app.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import agent as agent_mod  # noqa: E402
from agent import Agent  # noqa: E402

FORECAST_FILE = ROOT / "reports" / "forecast.json"
PRICES_FILE = ROOT / "data" / "mandi_prices.csv"

EXAMPLE_QUESTIONS = [
    "Pyaaz Azamgarh me bechun ya rukun?",
    "Lucknow me aalu ka bhav?",
    "Aur Varanasi me?",
]


# ---------------------------------------------------------------------------
# Pure helpers (covered by tests/test_app.py)
# ---------------------------------------------------------------------------
def fact_strip(result: dict) -> str:
    """One line per tool call in a turn — the same facts the CLI prints,
    formatted for the chat panel. Empty string when no tool ran."""
    lines = []
    for call, res in zip(result.get("tool_calls", []),
                         result.get("tool_results", [])):
        name = call.get("name", "")
        args = call.get("arguments") or {}
        if name == "get_forecast" and isinstance(res, dict) \
                and "error" not in res:
            lines.append(
                f"get_forecast({res['commodity']}, {res['market']}) → "
                f"Rs {res['last_price']:,.0f}/quintal, band "
                f"Rs {res['day7_low_80']:,.0f}–{res['day7_high_80']:,.0f}, "
                f"call {res['call']}")
        elif name == "compare_mandis" and isinstance(res, list) and res:
            lines.append(
                f"compare_mandis({args.get('commodity', '')}) → best "
                f"{res[0]['market']} Rs {res[0]['last_price']:,.0f}/quintal "
                f"({len(res)} mandis ranked)")
        elif name == "get_forecast":
            lines.append(
                f"get_forecast({args.get('commodity', '')}, "
                f"{args.get('market', '')}) → not covered")
        else:
            lines.append(f"{name} → no result")
    return "\n".join(lines)


def backend_label(backend: str) -> str:
    """Human label for the backend that produced one answer."""
    return {
        "templated": "Templated advisor (offline — salah tools se bani)",
        "huggingface": "LLM — Hugging Face (Qwen/Qwen2.5-7B-Instruct)",
        "none": "Data uplabdh nahi",
    }.get(backend, backend)


# ---------------------------------------------------------------------------
# Data for the forecast panel (same reports/forecast.json the tools read)
# ---------------------------------------------------------------------------
def _load_series(commodity: str, market: str) -> dict | None:
    """The full forecast series (all 7 days) for the chart, or None.
    Raises agent.DataUnavailable when the file is missing/malformed —
    the same failure the agent reports."""
    try:
        data = json.loads(FORECAST_FILE.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise agent_mod.DataUnavailable(
            f"forecast file unavailable: {exc}") from exc
    if not isinstance(data, dict):
        raise agent_mod.DataUnavailable("forecast file is malformed")
    return data.get(f"{commodity}@{market}")


@st.cache_data(show_spinner=False)
def _recent_prices(commodity: str, market: str) -> pd.DataFrame:
    """Last 30 reported modal prices for the chart's history line.
    Empty frame when the price CSV is missing — the chart then shows
    the forecast band alone."""
    try:
        df = pd.read_csv(PRICES_FILE, parse_dates=["date"])
    except (OSError, ValueError):
        return pd.DataFrame(columns=["date", "modal_price"])
    df = df[(df["commodity"] == commodity) & (df["market"] == market)]
    return df.sort_values("date").tail(30)[["date", "modal_price"]]


def _chart_frame(commodity: str, market: str,
                 series: dict) -> pd.DataFrame:
    hist = _recent_prices(commodity, market).rename(
        columns={"modal_price": "Actual price"})
    hist = hist.set_index("date")
    fc = pd.DataFrame(series["days"]).rename(columns={
        "pred_price": "Expected", "low_80": "Band low",
        "high_80": "Band high"})
    fc["date"] = pd.to_datetime(fc["date"])
    fc = fc.set_index("date")[["Expected", "Band low", "Band high"]]
    return pd.concat([hist, fc]).sort_index()


# ---------------------------------------------------------------------------
# Left panel — the forecast flow (unchanged core, now on screen)
# ---------------------------------------------------------------------------
def render_forecast_panel() -> None:
    st.subheader("Forecast — fasal aur mandi chunein")
    try:
        commodities = agent_mod.supported_commodities()
    except agent_mod.DataUnavailable:
        st.warning(
            "Forecast data uplabdh nahi hai — pehle terminal me "
            "`.venv/bin/python src/train.py` chalayein. "
            "Chat panel phir bhi chalega.")
        return
    commodity = st.selectbox("Crop (Fasal)", commodities)
    market = st.selectbox("Mandi", agent_mod.supported_markets(commodity))

    try:
        forecast = agent_mod.get_forecast(commodity, market)
        series = _load_series(commodity, market)
    except agent_mod.DataUnavailable:
        st.warning("Forecast data padha nahi ja saka — "
                   "`reports/forecast.json` dobara banayein "
                   "(`.venv/bin/python src/train.py`).")
        return
    if forecast is None or series is None:
        st.info(f"{commodity} @ {market} ke liye forecast uplabdh nahi hai.")
        return

    col1, col2 = st.columns(2)
    col1.metric("Aaj ka bhav (Rs/quintal)",
                f"Rs {forecast['last_price']:,.0f}")
    col2.metric("7 din ka band (Rs/quintal)",
                f"Rs {forecast['day7_low_80']:,.0f} – "
                f"{forecast['day7_high_80']:,.0f}")
    st.caption(f"Data {forecast['as_of']} tak ka hai. Band ek sambhavit "
               f"range hai, guarantee nahi — backtest me is band ne "
               f"{forecast['band_coverage_pct']:.0f}% baar asli bhav pakda.")

    call = forecast["call"]
    banner = {"SELL NOW": st.success, "WAIT": st.warning}.get(call, st.info)
    banner(f"**Call: {call}** — {forecast['call_note']}")

    st.line_chart(_chart_frame(commodity, market, series))

    st.markdown(f"**Sab mandis me {commodity} — kahan bhav sabse achha?**")
    try:
        rows = agent_mod.compare_mandis(commodity)
    except agent_mod.DataUnavailable:
        rows = []
    if rows:
        table = pd.DataFrame([{
            "Mandi": r["market"],
            "Aaj ka bhav (Rs/q)": f"{r['last_price']:,.0f}",
            "Band low": f"{r['low_80']:,.0f}",
            "Band high": f"{r['high_80']:,.0f}",
            "Call": r["call"],
        } for r in rows])
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption("Door ki mandi ka zyada bhav tabhi faydemand hai jab "
                   "truck ka kharcha nikaal ke bhi bache — pehle hisaab "
                   "kar lein.")


# ---------------------------------------------------------------------------
# Right panel — Mandi Salahkar chat (src/agent.py)
# ---------------------------------------------------------------------------
def _get_agent() -> Agent:
    if "agent" not in st.session_state:
        st.session_state["agent"] = Agent()
    return st.session_state["agent"]


def _handle_question(text: str) -> None:
    """One chat turn: store the question, ask the agent, store the
    answer with its fact strip and backend label. The Agent object
    lives in session state, so its conversation state (crop/mandi)
    survives across turns — follow-ups like 'Aur Varanasi me?' work."""
    st.session_state.setdefault("turns", []).append(
        {"role": "user", "content": text})
    try:
        result = _get_agent().ask(text)
    except Exception:  # agent.ask already degrades known failures
        logging.getLogger("mandiprice.app").exception("agent turn failed")
        result = {"answer": "Kuch gadbad ho gayi — dobara koshish karein.",
                  "backend": "none", "tool_calls": [], "tool_results": []}
    st.session_state["turns"].append({
        "role": "assistant",
        "content": result["answer"],
        "strip": fact_strip(result),
        "backend": result["backend"],
    })


def render_chat_panel() -> None:
    st.subheader("Mandi Salahkar — chat")
    salahkar = _get_agent()
    if salahkar.backend is None:
        st.caption("LLM band nahi hai — ye salah tools se bani hai "
                   "(templated advisor).")
    else:
        st.caption("Hugging Face LLM on hai "
                   "(Qwen/Qwen2.5-7B-Instruct) — LLM fail ho to "
                   "templated salah milegi, bhav hamesha tools se aayega.")

    # Example-question buttons feed the same path as typed questions
    # (handy for the demo recording: one clean click per question).
    pending = st.session_state.pop("pending_question", None)
    if pending:
        _handle_question(pending)

    turns = st.session_state.setdefault("turns", [])
    if not turns:
        with st.chat_message("assistant"):
            st.markdown(
                "Namaste! Main aapko bata sakta hoon ki fasal aaj bechein "
                "ya ruk jayein. Poochhein — jaise: *Pyaaz Azamgarh me "
                "bechun ya rukun?*")
    for turn in turns:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn["role"] == "assistant" and turn.get("strip"):
                with st.container(border=True):
                    st.markdown("**Tool calls — is jawab ke peeche ke "
                                "facts:**")
                    st.markdown("  \n".join(
                        f"`{line}`" for line in turn["strip"].splitlines()))
            if turn["role"] == "assistant":
                st.caption(f"Backend: {backend_label(turn['backend'])}")

    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for col, question in zip(cols, EXAMPLE_QUESTIONS):
        if col.button(question, use_container_width=True):
            st.session_state["pending_question"] = question
            st.rerun()

    if prompt := st.chat_input(
            "Apna sawaal likhein — e.g. Pyaaz Azamgarh me bechun ya "
            "rukun?"):
        _handle_question(prompt)
        st.rerun()


# ---------------------------------------------------------------------------
def main() -> None:
    if os.environ.get("MANDIPRICE_LOG_LEVEL"):
        logging.basicConfig(level=os.environ["MANDIPRICE_LOG_LEVEL"])
    st.set_page_config(page_title="MandiPrice AI", page_icon="🌾",
                       layout="wide")
    st.title("🌾 MandiPrice AI")
    st.markdown(
        "**Bechun ya rukun?** Ek kisan ke liye 7 din ka bhav-band aur "
        "saaf salah. Backtest me is band ne 100 me se **87** baar asli "
        "bhav pakda (18 fasal–mandi series ka median) — naapa hua hai, "
        "daawa nahi.")
    left, right = st.columns(2)
    with left:
        render_forecast_panel()
    with right:
        render_chat_panel()
    st.caption("Data: Agmarknet (Govt. of India) ke public bhav, "
               "Jan 2024 – Apr 2026. Band ek sambhavit range hai, "
               "guarantee nahi. MandiPrice AI — Global AI Builder's "
               "Challenge.")


if __name__ == "__main__":
    main()
