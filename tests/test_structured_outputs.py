from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llm_provider import ProviderAuthenticationError, StructuredOutputError
from structured_outputs import (
    BloomClassification,
    DifficultyClassification,
    QuestionAnalysisStructured,
    ValidationCritiqueResponse,
    invoke_structured_output,
)


class _DummyPlainLLM:
    """Minimal LLM without with_structured_output to test JSON parsing & retry flow."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def invoke(self, prompt):
        self.calls.append(prompt)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return SimpleNamespace(content=nxt)


def test_native_with_structured_output_happy_path():
    expected = BloomClassification(bloom="Analyze", reasoning="Requires comparing two indexing structures.")
    structured_runnable = MagicMock()
    structured_runnable.invoke.return_value = expected

    llm = MagicMock()
    llm.with_structured_output.return_value = structured_runnable

    result = invoke_structured_output(llm, "Classify this question", BloomClassification)
    assert isinstance(result, BloomClassification)
    assert result.bloom == "Analyze"
    llm.with_structured_output.assert_called_once_with(BloomClassification)


def test_structured_output_invalid_json_then_retry_succeeds():
    llm = _DummyPlainLLM(
        [
            "not valid json at all",
            '{"difficulty": "Hard", "explanation": "Requires deriving time complexity bounds."}',
        ]
    )

    result = invoke_structured_output(llm, "Analyze difficulty", DifficultyClassification, max_retries=2)
    assert result.difficulty == "Hard"
    assert len(llm.calls) == 2
    assert "Validation/Parse Error" in llm.calls[1]


def test_structured_output_schema_validation_error_then_retry_succeeds():
    # First response has invalid difficulty enum ("Extreme"), second response fixes it.
    llm = _DummyPlainLLM(
        [
            '{"difficulty": "Extreme", "explanation": "Very tough"}',
            '{"difficulty": "Medium", "explanation": "Standard application problem."}',
        ]
    )

    result = invoke_structured_output(llm, "Analyze difficulty", DifficultyClassification, max_retries=2)
    assert result.difficulty == "Medium"
    assert len(llm.calls) == 2


def test_structured_output_exhausted_retries_raises_clear_error():
    llm = _DummyPlainLLM(["{broken", "{still broken", "{always broken"])

    with pytest.raises(StructuredOutputError, match="Failed to obtain valid structured output"):
        invoke_structured_output(llm, "Analyze bloom", BloomClassification, max_retries=2)

    assert len(llm.calls) == 3


def test_structured_output_does_not_mask_auth_failures():
    structured_runnable = MagicMock()
    structured_runnable.invoke.side_effect = RuntimeError("401 Unauthorized: Invalid API key")

    llm = MagicMock()
    llm.with_structured_output.return_value = structured_runnable

    with pytest.raises(ProviderAuthenticationError):
        invoke_structured_output(llm, "Classify", BloomClassification)


def test_question_analysis_structured_schema_validation():
    payload = {
        "question_text": "Compare B-Trees and Hash Indexing for range queries.",
        "difficulty": "medium",
        "difficulty_reasoning": "Requires comparative understanding of index behavior.",
        "bloom": "analyze",
        "bloom_reasoning": "Asks learners to compare two mechanisms.",
        "subject": "DBMS",
        "topic": "Indexing",
        "subtopic": "B-Trees vs Hashing",
        "keywords": ["B-Tree", "Hashing", "Range Queries"],
        "co_mapping": "co3",
        "po_mapping": "po2",
        "marks": 10,
        "estimated_time_minutes": 15,
        "question_type": "Theory",
        "improvement_suggestions": ["Specify workload read/write ratio."],
    }
    parsed = QuestionAnalysisStructured.model_validate(payload)
    assert parsed.difficulty == "Medium"
    assert parsed.bloom == "Analyze"
    assert parsed.co_mapping == "CO3"
    assert parsed.po_mapping == "PO2"


def test_validation_critique_schema_range_check():
    with pytest.raises(Exception):
        ValidationCritiqueResponse.model_validate(
            {
                "quality_score": 150,  # invalid > 100
                "critique": {},
                "valid": True,
                "feedback": "Looks good",
            }
        )
