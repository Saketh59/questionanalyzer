import os

import pytest

import langchain_analyzer
from llm_provider import validate_gemini_api_key


def _has_real_gemini_key() -> bool:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return False
    try:
        validate_gemini_api_key(key)
        return True
    except Exception:
        return False


@pytest.mark.skipif(
    not _has_real_gemini_key(),
    reason="No valid GEMINI_API_KEY configured in environment; skipping live Gemini API test.",
)
def test_live_gemini_structured_output_integration(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    langchain_analyzer.reset_llm_cache()

    result = langchain_analyzer.analyze_question_structured(
        "Compare B-Tree and Hash indexing for range queries in relational databases.",
        provider="gemini",
    )
    assert result["difficulty"] in ("Easy", "Medium", "Hard")
    assert result["bloom"] in ("Recall", "Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create")
    assert result["co_mapping"] in ("CO1", "CO2", "CO3", "CO4")
