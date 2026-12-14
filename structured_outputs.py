"""Pydantic schemas and reliable structured JSON output handling for QP Analyzer."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Literal, Optional, Type, TypeVar

from pydantic import BaseModel, Field, ValidationError, field_validator

from llm_provider import (
    LLMProviderError,
    ProviderAuthenticationError,
    ProviderNetworkError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    StructuredOutputError,
    classify_provider_error,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def parse_json_robust(raw_output: str) -> Any:
    """Robustly extracts and parses JSON from LLM output, handling markdown code blocks."""
    if not isinstance(raw_output, str):
        raise ValueError(f"Expected string output for JSON parsing, got {type(raw_output).__name__}")

    clean_text = raw_output.strip()
    if not clean_text:
        raise ValueError("Empty LLM response; cannot parse JSON.")

    try:
        return json.loads(clean_text)
    except Exception:
        pass

    match = re.search(r"```(?:json)?\s*(.*?)\s*```", clean_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except Exception:
            pass

    start = clean_text.find("{")
    end = clean_text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(clean_text[start : end + 1])
        except Exception:
            pass

    raise ValueError(f"Failed to parse JSON from raw text: {raw_output[:300]}")


def _normalize_bloom(value: str) -> str:
    cleaned = (value or "").strip().capitalize()
    aliases = {
        "Remember": "Remember",
        "Recall": "Recall",
        "Understand": "Understand",
        "Comprehension": "Understand",
        "Apply": "Apply",
        "Application": "Apply",
        "Analyze": "Analyze",
        "Analyse": "Analyze",
        "Analysis": "Analyze",
        "Evaluate": "Evaluate",
        "Evaluation": "Evaluate",
        "Create": "Create",
        "Synthesis": "Create",
    }
    return aliases.get(cleaned, cleaned)


def _normalize_difficulty(value: str) -> str:
    cleaned = (value or "").strip().capitalize()
    if cleaned in ("Easy", "Medium", "Hard"):
        return cleaned
    return cleaned


class BloomClassification(BaseModel):
    bloom: Literal["Recall", "Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
    reasoning: str = Field(min_length=1, description="Concise explanation of Bloom classification.")

    @field_validator("bloom", mode="before")
    @classmethod
    def normalize_bloom_level(cls, value: Any) -> Any:
        return _normalize_bloom(str(value)) if value is not None else value


class DifficultyClassification(BaseModel):
    difficulty: Literal["Easy", "Medium", "Hard"]
    explanation: str = Field(min_length=1, description="Concise explanation of difficulty level.")

    @field_validator("difficulty", mode="before")
    @classmethod
    def normalize_diff(cls, value: Any) -> Any:
        return _normalize_difficulty(str(value)) if value is not None else value


class TopicClassification(BaseModel):
    subject: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    subtopic: str = Field(default="General")
    keywords: List[str] = Field(default_factory=list)


class COPOMapping(BaseModel):
    co: Literal["CO1", "CO2", "CO3", "CO4"]
    po: Literal["PO1", "PO2", "PO3", "PO4"]

    @field_validator("co", "po", mode="before")
    @classmethod
    def normalize_upper(cls, value: Any) -> Any:
        return str(value).strip().upper() if value is not None else value


class MarksTimeEstimate(BaseModel):
    marks: int = Field(ge=1, le=100)
    duration_minutes: int = Field(ge=1, le=240)


class QuestionTypeClassification(BaseModel):
    question_type: Literal["MCQ", "Fill-in-the-blank", "Short Q", "Theory", "Coding", "Case study"]


class BlueprintSection(BaseModel):
    section_name: str = Field(min_length=1)
    question_type: str = Field(min_length=1)
    count: int = Field(ge=1, le=100)
    marks_per_question: int = Field(ge=1, le=100)


class AssessmentBlueprint(BaseModel):
    blueprint_title: str = Field(min_length=1)
    sections: List[BlueprintSection] = Field(min_length=1)


class AnswerExplanation(BaseModel):
    answer: str = Field(min_length=1)


class GeneratedQuestionItem(BaseModel):
    text: str = Field(min_length=5)
    difficulty: Literal["Easy", "Medium", "Hard"]
    bloom: Literal["Recall", "Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
    explanation: str = Field(default="")
    marks: int = Field(default=5, ge=1, le=100)
    estimated_time: int = Field(default=10, ge=1, le=240)

    @field_validator("difficulty", mode="before")
    @classmethod
    def norm_diff(cls, value: Any) -> Any:
        return _normalize_difficulty(str(value)) if value is not None else value

    @field_validator("bloom", mode="before")
    @classmethod
    def norm_bloom(cls, value: Any) -> Any:
        return _normalize_bloom(str(value)) if value is not None else value


class GeneratedQuestionsResponse(BaseModel):
    questions: List[GeneratedQuestionItem] = Field(min_length=1)


class RAGQuestionItem(BaseModel):
    text: str = Field(min_length=5)
    difficulty: Literal["Easy", "Medium", "Hard"]
    bloom: Literal["Recall", "Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]

    @field_validator("difficulty", mode="before")
    @classmethod
    def norm_diff(cls, value: Any) -> Any:
        return _normalize_difficulty(str(value)) if value is not None else value

    @field_validator("bloom", mode="before")
    @classmethod
    def norm_bloom(cls, value: Any) -> Any:
        return _normalize_bloom(str(value)) if value is not None else value


class RAGQuestionsResponse(BaseModel):
    questions: List[RAGQuestionItem] = Field(min_length=1)


class CritiqueDetails(BaseModel):
    fact_checker: str = Field(default="Reviewed")
    bloom_verifier: str = Field(default="Reviewed")
    answerability: str = Field(default="Reviewed")
    difficulty_verifier: str = Field(default="Reviewed")
    duplicate_checker: str = Field(default="Reviewed")
    bias_ambiguity: str = Field(default="Reviewed")


class ValidationCritiqueResponse(BaseModel):
    quality_score: int = Field(ge=0, le=100)
    critique: CritiqueDetails
    valid: bool
    feedback: str = Field(min_length=1)


class SupervisorDecision(BaseModel):
    action: Literal["generate_paper", "analyze_paper", "compare_papers", "set_preference", "general_chat"]
    extracted_parameters: Dict[str, Any] = Field(default_factory=dict)
    response: str = Field(default="")


class QuestionAnalysisStructured(BaseModel):
    """Comprehensive structured analysis schema for a single academic question."""

    question_text: str = Field(min_length=3)
    difficulty: Literal["Easy", "Medium", "Hard"]
    difficulty_reasoning: str = Field(min_length=1)
    bloom: Literal["Recall", "Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
    bloom_reasoning: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    subtopic: str = Field(default="General")
    keywords: List[str] = Field(default_factory=list)
    co_mapping: Literal["CO1", "CO2", "CO3", "CO4"]
    po_mapping: Literal["PO1", "PO2", "PO3", "PO4"]
    marks: int = Field(ge=1, le=100)
    estimated_time_minutes: int = Field(ge=1, le=240)
    question_type: Literal["MCQ", "Fill-in-the-blank", "Short Q", "Theory", "Coding", "Case study"]
    improvement_suggestions: List[str] = Field(default_factory=list)

    @field_validator("difficulty", mode="before")
    @classmethod
    def norm_diff(cls, value: Any) -> Any:
        return _normalize_difficulty(str(value)) if value is not None else value

    @field_validator("bloom", mode="before")
    @classmethod
    def norm_bloom(cls, value: Any) -> Any:
        return _normalize_bloom(str(value)) if value is not None else value

    @field_validator("co_mapping", "po_mapping", mode="before")
    @classmethod
    def norm_outcome(cls, value: Any) -> Any:
        return str(value).strip().upper() if value is not None else value


def _extract_raw_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(response)


def _coerce_structured_candidate(raw_result: Any, schema: Type[T]) -> T:
    if isinstance(raw_result, schema):
        return raw_result
    if isinstance(raw_result, BaseModel):
        return schema.model_validate(raw_result.model_dump())
    if isinstance(raw_result, dict):
        return schema.model_validate(raw_result)
    raw_text = _extract_raw_text(raw_result)
    parsed = parse_json_robust(raw_text)
    return schema.model_validate(parsed)


def _is_transport_or_auth_failure(exc: Exception) -> bool:
    classified = classify_provider_error(exc)
    return isinstance(
        classified,
        (
            ProviderAuthenticationError,
            ProviderRateLimitError,
            ProviderTimeoutError,
            ProviderNetworkError,
        ),
    )


def invoke_structured_output(
    llm: Any,
    prompt: str,
    schema: Type[T],
    max_retries: int = 2,
    prefer_native_structured: bool = True,
) -> T:
    """Invokes an LLM and returns a validated Pydantic model instance.

    1. Attempts native `with_structured_output(schema)` if available.
    2. Falls back to raw `llm.invoke()` + `parse_json_robust()` + Pydantic validation.
    3. On JSON or schema validation errors, retries up to `max_retries` times with
       a targeted correction prompt containing the validation error details.
    4. Propagates provider/auth/rate-limit/network errors immediately without masking.
    """
    last_error: Optional[Exception] = None
    last_raw: str = ""

    if prefer_native_structured and hasattr(llm, "with_structured_output"):
        try:
            structured_runnable = llm.with_structured_output(schema)
            native_result = structured_runnable.invoke(prompt)
            return _coerce_structured_candidate(native_result, schema)
        except LLMProviderError:
            raise
        except Exception as exc:
            if _is_transport_or_auth_failure(exc):
                raise classify_provider_error(exc) from exc
            last_error = exc
            logger.debug(
                "Native with_structured_output failed for %s (%s); falling back to JSON + retry.",
                schema.__name__,
                exc,
            )

    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    current_prompt = prompt

    for attempt in range(max_retries + 1):
        try:
            response = llm.invoke(current_prompt)
            last_raw = _extract_raw_text(response)
            parsed = parse_json_robust(last_raw)
            return schema.model_validate(parsed)
        except LLMProviderError:
            raise
        except (ValueError, json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            logger.warning(
                "Structured output validation failed for %s (attempt %d/%d): %s",
                schema.__name__,
                attempt + 1,
                max_retries + 1,
                exc,
            )
            if attempt >= max_retries:
                break
            current_prompt = (
                f"Your previous response did not match the required JSON schema for {schema.__name__}.\n"
                f"Validation/Parse Error: {exc}\n\n"
                f"Previous invalid output:\n{last_raw[:1500]}\n\n"
                f"Required JSON Schema:\n{schema_json}\n\n"
                "Return ONLY a valid raw JSON object conforming strictly to the schema above. "
                "Do not include markdown code fences or commentary."
            )
        except Exception as exc:
            if _is_transport_or_auth_failure(exc):
                raise classify_provider_error(exc) from exc
            last_error = exc
            break

    raise StructuredOutputError(
        f"Failed to obtain valid structured output for {schema.__name__} after {max_retries + 1} attempt(s): {last_error}"
    )
