"""Smoke tests for the Streamlit app module (app.py).

Importing app.py must be side-effect free (the UI runs only under
`streamlit run`, which executes the module as __main__), and the two
pure helpers the chat panel renders with — fact_strip and
backend_label — must format the agent's turn results correctly.
No network, no Streamlit server needed.

Run: .venv/bin/python -m pytest tests/test_app.py -q
     (or: .venv/bin/python tests/test_app.py)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app  # noqa: E402


def _forecast_result():
    return {
        "answer": "…", "backend": "templated",
        "tool_calls": [
            {"name": "get_forecast",
             "arguments": {"commodity": "Onion", "market": "Azamgarh"}},
            {"name": "compare_mandis",
             "arguments": {"commodity": "Onion"}},
        ],
        "tool_results": [
            {"commodity": "Onion", "market": "Azamgarh",
             "last_price": 1350.0, "as_of": "2026-04-18",
             "day7_low_80": 1241.0, "day7_high_80": 1454.0,
             "band_coverage_pct": 87, "call": "WAIT", "call_note": "…"},
            [{"market": "Azamgarh", "last_price": 1350.0},
             {"market": "Lucknow", "last_price": 1000.0}],
        ],
    }


def test_app_imports_cleanly():
    # The import at the top of this file already proves the module loads
    # without a Streamlit runtime; the UI entry point and helpers exist.
    assert callable(app.main)
    assert callable(app.fact_strip)
    assert callable(app.backend_label)
    print("  app import ok (no UI side effects, helpers present)")


def test_fact_strip_shows_tool_facts():
    strip = app.fact_strip(_forecast_result())
    assert "get_forecast(Onion, Azamgarh)" in strip
    assert "Rs 1,350" in strip
    assert "Rs 1,241–1,454" in strip
    assert "call WAIT" in strip
    assert "compare_mandis(Onion)" in strip
    assert "best Azamgarh" in strip
    assert "2 mandis ranked" in strip
    print("  fact strip ok (forecast + compare lines, real numbers)")


def test_fact_strip_not_covered_and_empty():
    result = {"tool_calls": [{"name": "get_forecast",
                              "arguments": {"commodity": "Onion",
                                            "market": "Varanasi"}}],
              "tool_results": [None]}
    strip = app.fact_strip(result)
    assert "get_forecast(Onion, Varanasi)" in strip
    assert "not covered" in strip
    assert app.fact_strip({"tool_calls": [], "tool_results": []}) == ""
    print("  fact strip ok (not-covered line, empty turn -> empty strip)")


def test_backend_labels():
    assert "Templated" in app.backend_label("templated")
    assert "Hugging Face" in app.backend_label("huggingface")
    assert app.backend_label("none") == "Data uplabdh nahi"
    print("  backend labels ok")


if __name__ == "__main__":
    test_app_imports_cleanly()
    test_fact_strip_shows_tool_facts()
    test_fact_strip_not_covered_and_empty()
    test_backend_labels()
    print("ALL TESTS PASSED")
