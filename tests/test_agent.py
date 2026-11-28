"""Golden tests for the MandiPrice agent layer (docs/agent_design.md).

Runs fully offline: the LLM is a stub backend that decides tool calls
with the shared parser and phrases answers from the tool results, the
way a real LLM is asked to. No network, no HF_TOKEN needed.

Run: .venv/bin/python -m pytest tests/test_agent.py -q
     (or: .venv/bin/python tests/test_agent.py)
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import agent as agent_mod
from agent import (Agent, BackendDown, compose_answer, numbers_are_grounded,
                   parse_message, reply_forecast_not_available)

ROOT = Path(__file__).resolve().parent.parent
FORECASTS = json.loads((ROOT / "reports" / "forecast.json").read_text())


def fmt(value: float) -> str:
    return f"{value:,.0f}"


def day7(key: str) -> dict:
    return FORECASTS[key]["days"][-1]


# ---------------------------------------------------------------------------
# Stub backends (no network)
# ---------------------------------------------------------------------------
class StubBackend:
    """A fake LLM: first call returns the tool calls the question needs
    (decided with the shared parser, state recovered from history), the
    call after tool results phrases the answer from those results only."""
    name = "stub"

    def complete(self, system_prompt, messages, tools):
        last_user = max(i for i, m in enumerate(messages)
                        if m["role"] == "user")
        segment = messages[last_user + 1:]
        tool_msgs = [m for m in segment if m["role"] == "tool"]
        if tool_msgs:
            calls = []
            for m in segment:
                calls.extend(m.get("tool_calls") or [])
            forecast, rows, intent = None, None, {"commodity": None}
            for call, tm in zip(calls, tool_msgs):
                result = json.loads(tm["content"])
                intent["commodity"] = call["arguments"]["commodity"]
                if call["name"] == "get_forecast":
                    if isinstance(result, dict) and "error" not in result:
                        forecast = result
                    else:
                        return {"text": reply_forecast_not_available(
                            call["arguments"]["commodity"],
                            call["arguments"]["market"]), "tool_calls": []}
                elif call["name"] == "compare_mandis":
                    rows = result
            return {"text": compose_answer(intent, forecast, rows),
                    "tool_calls": []}
        state = {}
        for m in messages[:last_user]:
            for call in m.get("tool_calls") or []:
                if call["name"] == "get_forecast":
                    state = {"commodity": call["arguments"]["commodity"],
                             "market": call["arguments"]["market"]}
        intent = parse_message(messages[last_user]["content"], state)
        calls = []
        if intent["market"]:
            calls.append({"name": "get_forecast",
                          "arguments": {"commodity": intent["commodity"],
                                        "market": intent["market"]}})
        if intent["want_compare"] or intent["market"] is None:
            calls.append({"name": "compare_mandis",
                          "arguments": {"commodity": intent["commodity"]}})
        return {"text": None, "tool_calls": calls}


class DownBackend:
    """A backend that is down: every call fails, like a network outage."""
    name = "down"

    def complete(self, system_prompt, messages, tools):
        raise BackendDown("simulated outage")


class HallucinatingBackend(StubBackend):
    """Calls the right tools, then drafts an answer with an invented
    price. The agent must reject the draft and answer from the tools."""
    name = "hallucinating"

    def complete(self, system_prompt, messages, tools):
        out = super().complete(system_prompt, messages, tools)
        if out.get("text"):
            out = {"text": "Pakka khabar hai: Azamgarh me pyaaz kal "
                           "Rs 9,999/quintal bikega, aaj hi bech do.",
                   "tool_calls": []}
        return out


def call_names(result) -> list[str]:
    return [c["name"] for c in result["tool_calls"]]


# ---------------------------------------------------------------------------
# Golden cases (numbered as in docs/agent_design.md)
# ---------------------------------------------------------------------------
def test_golden_1_sell_or_wait_calls_both_tools():
    f = FORECASTS["Onion@Azamgarh"]
    result = Agent(backend=StubBackend()).ask(
        "Pyaaz Azamgarh me bechun ya rukun?")
    assert call_names(result) == ["get_forecast", "compare_mandis"], result
    assert result["tool_calls"][0]["arguments"] == {
        "commodity": "Onion", "market": "Azamgarh"}
    assert result["tool_calls"][1]["arguments"] == {"commodity": "Onion"}
    answer = result["answer"]
    # The real last price and day-7 band from reports/forecast.json.
    assert fmt(f["last_price"]) in answer, answer
    assert fmt(day7("Onion@Azamgarh")["low_80"]) in answer, answer
    assert fmt(day7("Onion@Azamgarh")["high_80"]) in answer, answer
    assert f["call"].split(" — ")[0] in answer, answer
    assert numbers_are_grounded(answer, result["tool_results"])
    print(f"  golden 1 ok: both tools called, real price "
          f"Rs {fmt(f['last_price'])} + band in the answer")


def test_golden_2_price_question_forecast_only():
    f = FORECASTS["Potato@Lucknow"]
    result = Agent(backend=StubBackend()).ask("Lucknow me aalu ka bhav?")
    assert call_names(result) == ["get_forecast"], result
    assert result["tool_calls"][0]["arguments"] == {
        "commodity": "Potato", "market": "Lucknow"}
    assert fmt(f["last_price"]) in result["answer"], result["answer"]
    assert numbers_are_grounded(result["answer"], result["tool_results"])
    print(f"  golden 2 ok: forecast only, Potato @ Lucknow "
          f"Rs {fmt(f['last_price'])}")


def test_golden_3_unknown_crop_lists_supported():
    result = Agent(backend=StubBackend()).ask("Gehun ka bhav batao")
    assert result["tool_calls"] == [], result
    answer = result["answer"]
    for name in ("Pyaaz", "Aalu", "Tamatar"):
        assert name in answer, answer
    assert not any(ch.isdigit() for ch in answer), \
        f"unsupported-crop reply must not carry any price: {answer}"
    print("  golden 3 ok: no tool call, supported crops listed, no price")


def test_golden_4_followup_reuses_crop():
    ag = Agent(backend=StubBackend())
    ag.ask("Pyaaz Azamgarh me bechun ya rukun?")
    result = ag.ask("Aur Varanasi me?")
    assert call_names(result) == ["get_forecast"], result
    assert result["tool_calls"][0]["arguments"] == {
        "commodity": "Onion", "market": "Varanasi"}
    # Onion@Varanasi is excluded from the forecasts: the tool returns
    # nothing and the agent must say so, listing where Onion IS covered.
    assert result["tool_results"] == [None], result
    assert "uplabdh nahi" in result["answer"], result["answer"]
    assert "Lucknow" in result["answer"], result["answer"]
    assert numbers_are_grounded(result["answer"], result["tool_results"])
    print("  golden 4 ok: follow-up reused Onion, Varanasi honestly "
          "reported as not covered")


def test_golden_5_backend_down_templated_answers():
    f = FORECASTS["Onion@Azamgarh"]
    result = Agent(backend=DownBackend()).ask(
        "Pyaaz Azamgarh me bechun ya rukun?")
    assert result["backend"] == "templated", result
    assert call_names(result) == ["get_forecast", "compare_mandis"], result
    assert fmt(f["last_price"]) in result["answer"], result["answer"]
    assert fmt(day7("Onion@Azamgarh")["low_80"]) in result["answer"]
    assert numbers_are_grounded(result["answer"], result["tool_results"])
    # And with no backend at all (no HF_TOKEN in env) the same holds.
    saved = os.environ.pop("HF_TOKEN", None)
    try:
        plain = Agent()
        assert plain.backend is None
        result2 = plain.ask("Pyaaz Azamgarh me bechun ya rukun?")
    finally:
        if saved is not None:
            os.environ["HF_TOKEN"] = saved
    assert result2["backend"] == "templated"
    assert result2["answer"] == result["answer"]
    print("  golden 5 ok: backend down -> templated advisor, same numbers")


def test_golden_6_no_ungrounded_numbers():
    # Every answer above is scanned against its own turn's tool results
    # (asserted inline); here the checker itself and the fallback:
    real = FORECASTS["Onion@Azamgarh"]
    tool_result = {"last_price": real["last_price"],
                   "day7_low_80": day7("Onion@Azamgarh")["low_80"],
                   "day7_high_80": day7("Onion@Azamgarh")["high_80"]}
    invented = "Azamgarh me pyaaz Rs 9,999/quintal bik raha hai."
    assert numbers_are_grounded(invented, [tool_result]) is False
    # An LLM draft with an invented price must be thrown away: the final
    # answer is the templated one, built from the tool results.
    result = Agent(backend=HallucinatingBackend()).ask(
        "Pyaaz Azamgarh me bechun ya rukun?")
    assert "9,999" not in result["answer"], result["answer"]
    assert fmt(real["last_price"]) in result["answer"], result["answer"]
    assert result["backend"] == "templated", result
    assert numbers_are_grounded(result["answer"], result["tool_results"])
    print("  golden 6 ok: invented price caught by the checker; "
          "hallucinated draft replaced by the templated answer")


def test_weather_question_gets_plain_refusal():
    # Design: a question the tools cannot answer ("kal baarish hogi?")
    # gets a plain refusal + an offer of what the agent CAN answer —
    # even mid-conversation, it must not be answered with a forecast.
    ag = Agent(backend=StubBackend())
    ag.ask("Lucknow me aalu ka bhav?")
    result = ag.ask("Kal baarish hogi kya?")
    assert result["tool_calls"] == [], result
    assert "jawab mere paas nahi hai" in result["answer"], result["answer"]
    assert "Rs" not in result["answer"], result["answer"]
    print("  weather ok: plain refusal, no forecast dressed up as an answer")


def test_missing_mandi_named_gets_honest_list():
    # A mandi the dataset does not cover, named outright: the agent must
    # say so and list the covered mandis — never borrow another mandi's
    # price, and never call a tool with a made-up mapping.
    result = Agent(backend=StubBackend()).ask("Delhi me pyaaz ka bhav?")
    assert result["tool_calls"] == [], result
    assert "Delhi" in result["answer"], result["answer"]
    assert "Lucknow" in result["answer"], result["answer"]
    assert "Rs" not in result["answer"], result["answer"]
    # Tool level: uncovered pairs return nothing, unknown crops rank empty.
    assert agent_mod.get_forecast("Onion", "Kanpur") is None
    assert agent_mod.get_forecast("Onion", "Delhi") is None
    assert agent_mod.compare_mandis("Wheat") == []
    print("  missing mandi ok: named-but-uncovered mandi gets the honest "
          "list; tools return nothing for uncovered pairs")


def test_other_mandi_wins_and_home_mandi_wins():
    # Onion: Azamgarh (Rs 1,350) beats Lucknow (Rs 1,000) today. Asked
    # from Lucknow, the answer must name Azamgarh AND carry the
    # transport-cost caveat; asked from Azamgarh, it must say home wins.
    from_lucknow = Agent(backend=StubBackend()).ask(
        "Lucknow me pyaaz bechun ya rukun?")
    assert "Azamgarh" in from_lucknow["answer"], from_lucknow["answer"]
    assert "truck kharche" in from_lucknow["answer"], from_lucknow["answer"]
    assert numbers_are_grounded(from_lucknow["answer"],
                                 from_lucknow["tool_results"])
    from_azamgarh = Agent(backend=StubBackend()).ask(
        "Pyaaz Azamgarh me bechun ya rukun?")
    assert "sabse zyada" in from_azamgarh["answer"], from_azamgarh["answer"]
    assert "truck kharche" in from_azamgarh["answer"]
    print("  compare edges ok: other mandi wins -> named + transport "
          "caveat; home mandi wins -> stated plainly")


def test_answer_discloses_data_date():
    # The price data is a snapshot (latest report Apr 2026). Every
    # forecast answer must disclose the as-of date it is anchored to, so
    # stale data never passes as live.
    f = FORECASTS["Onion@Azamgarh"]
    result = Agent(backend=StubBackend()).ask(
        "Pyaaz Azamgarh me bechun ya rukun?")
    assert f["as_of"] in result["answer"], result["answer"]
    print(f"  stale-data ok: answer discloses as-of date {f['as_of']}")


def test_missing_data_file_degrades_gracefully():
    # No forecast file -> DataUnavailable from the tool, and the agent
    # answers plainly instead of crashing with a traceback.
    import tempfile
    saved = agent_mod.FORECAST
    agent_mod.FORECAST = Path(tempfile.gettempdir()) / "no_such_forecast.json"
    try:
        try:
            agent_mod.get_forecast("Onion", "Lucknow")
            raise AssertionError("expected DataUnavailable")
        except agent_mod.DataUnavailable:
            pass
        result = Agent(backend=None).ask("Pyaaz Lucknow ka bhav?")
        assert result["backend"] == "none", result
        assert "uplabdh nahi" in result["answer"], result["answer"]
        assert result["tool_calls"] == [], result
    finally:
        agent_mod.FORECAST = saved
    print("  missing data ok: DataUnavailable raised by the tool, agent "
          "answers 'data uplabdh nahi' without crashing")


def test_empty_and_unrelated_messages_do_not_crash():
    ag = Agent(backend=StubBackend())
    for message in ("", "hello bhai", "namaste"):
        result = ag.ask(message)
        assert result["tool_calls"] == [], (message, result)
        assert "Pyaaz" in result["answer"], (message, result["answer"])
    print("  empty/unrelated ok: no crash, no tool calls, crops offered")


def test_fallback_is_logged():
    # Observability: a rejected LLM draft and the templated fallback
    # must be visible in the mandiprice.agent log.
    import logging
    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = logging.getLogger("mandiprice.agent")
    handler = _Capture(level=logging.DEBUG)
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        Agent(backend=HallucinatingBackend()).ask(
            "Pyaaz Azamgarh me bechun ya rukun?")
        mark = len(records)
        Agent().ask("Pyaaz Azamgarh me bechun ya rukun?")
        plain_text = "\n".join(records[mark:])
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
    text = "\n".join(records)
    assert "tool_call get_forecast" in text, text
    assert "REJECTED by grounding check" in text, text
    assert "fallback" in text, text
    # The deterministic (default) path — the one the demo shows — must
    # log its tool calls and results too, not just the LLM path.
    assert "tool_call get_forecast" in plain_text, plain_text
    assert "tool_result get_forecast" in plain_text, plain_text
    print("  logging ok: tool calls, grounding rejection and fallback "
          "all appear in the agent log")


def test_parser_crop_mapping():
    # The mapping lives in the parser and nowhere else (design rule).
    assert parse_message("pyaaz ka bhav")["commodity"] == "Onion"
    assert parse_message("aalu ka bhav")["commodity"] == "Potato"
    assert parse_message("tamatar ka bhav")["commodity"] == "Tomato"
    assert parse_message("gehun ka bhav")["unsupported_crop"] is not None
    assert agent_mod.CROP_WORDS["pyaaz"] == "Onion"
    print("  parser ok: pyaaz->Onion, aalu->Potato, tamatar->Tomato, "
          "gehun flagged unsupported")


if __name__ == "__main__":
    test_golden_1_sell_or_wait_calls_both_tools()
    test_golden_2_price_question_forecast_only()
    test_golden_3_unknown_crop_lists_supported()
    test_golden_4_followup_reuses_crop()
    test_golden_5_backend_down_templated_answers()
    test_golden_6_no_ungrounded_numbers()
    test_weather_question_gets_plain_refusal()
    test_missing_mandi_named_gets_honest_list()
    test_other_mandi_wins_and_home_mandi_wins()
    test_answer_discloses_data_date()
    test_missing_data_file_degrades_gracefully()
    test_empty_and_unrelated_messages_do_not_crash()
    test_fallback_is_logged()
    test_parser_crop_mapping()
    print("ALL AGENT TESTS PASSED")
