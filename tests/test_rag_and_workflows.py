import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

import app as flask_app
import langchain_analyzer
from structured_outputs import (
    AnswerExplanation,
    AssessmentBlueprint,
    BloomClassification,
    BlueprintSection,
    COPOMapping,
    CritiqueDetails,
    DifficultyClassification,
    GeneratedQuestionItem,
    GeneratedQuestionsResponse,
    MarksTimeEstimate,
    QuestionTypeClassification,
    RAGQuestionItem,
    RAGQuestionsResponse,
    TopicClassification,
    ValidationCritiqueResponse,
)


def _mock_rag_llm():
    def _with_structured(schema):
        runnable = MagicMock()
        if schema is RAGQuestionsResponse:
            runnable.invoke.return_value = RAGQuestionsResponse(
                questions=[
                    RAGQuestionItem(
                        text="Explain how B+ Trees support efficient range queries.",
                        difficulty="Medium",
                        bloom="Understand",
                    )
                ]
            )
        return runnable

    llm = MagicMock()
    llm.with_structured_output.side_effect = _with_structured
    return llm


def test_rag_compatible_with_both_ollama_and_gemini(monkeypatch):
    fake_store = MagicMock()
    fake_store.similarity_search.return_value = [
        Document(page_content="B+ Trees store all keys in leaf nodes linked sequentially.", metadata={"source": "dbms_notes.pdf"})
    ]

    # Test with Ollama
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    with patch("langchain_analyzer.get_vector_store", return_value=fake_store), patch(
        "langchain_ollama.ChatOllama", return_value=_mock_rag_llm()
    ):
        ollama_res = langchain_analyzer.generate_questions_rag("B+ Trees", 1)

    assert ollama_res["retrieval_empty"] is False
    assert ollama_res["retrieved_sources"] == ["dbms_notes.pdf"]
    assert len(ollama_res["questions"]) == 1

    # Switch to Gemini without changing RAG code
    langchain_analyzer.reset_llm_cache()
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-rag-gemini-key-123456")
    with patch("langchain_analyzer.get_vector_store", return_value=fake_store), patch(
        "langchain_google_genai.ChatGoogleGenerativeAI", return_value=_mock_rag_llm()
    ):
        gemini_res = langchain_analyzer.generate_questions_rag("B+ Trees", 1)

    assert gemini_res["retrieval_empty"] is False
    assert gemini_res["retrieved_sources"] == ["dbms_notes.pdf"]
    assert len(gemini_res["questions"]) == 1


def test_rag_handles_empty_retrieval_cleanly(monkeypatch):
    fake_store = MagicMock()
    fake_store.similarity_search.return_value = [
        Document(page_content="Question Paper Intelligence Platform initialized.", metadata={})
    ]

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    with patch("langchain_analyzer.get_vector_store", return_value=fake_store), patch(
        "langchain_ollama.ChatOllama", return_value=_mock_rag_llm()
    ):
        res = langchain_analyzer.generate_questions_rag("Unknown Topic", 1)

    assert res["retrieval_empty"] is True
    assert res["retrieved_sources"] == []


def test_langgraph_analyze_workflow_with_gemini_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-langgraph-gemini-key-1234")

    def _with_structured(schema):
        runnable = MagicMock()
        mapping = {
            BloomClassification: BloomClassification(bloom="Analyze", reasoning="Compares two index structures."),
            DifficultyClassification: DifficultyClassification(difficulty="Medium", explanation="Requires comparative reasoning."),
            TopicClassification: TopicClassification(subject="DBMS", topic="Indexing", subtopic="B-Trees", keywords=["index", "b-tree"]),
            COPOMapping: COPOMapping(co="CO3", po="PO2"),
            MarksTimeEstimate: MarksTimeEstimate(marks=10, duration_minutes=12),
            QuestionTypeClassification: QuestionTypeClassification(question_type="Theory"),
        }
        runnable.invoke.return_value = mapping[schema]
        return runnable

    mock_llm = MagicMock()
    mock_llm.with_structured_output.side_effect = _with_structured

    fake_store = MagicMock()
    fake_store.similarity_search_with_relevance_scores.return_value = []

    with patch("langchain_google_genai.ChatGoogleGenerativeAI", return_value=mock_llm), patch(
        "langchain_analyzer.get_vector_store", return_value=fake_store
    ):
        result = langchain_analyzer.analyze_question_langchain("Compare B-Trees and Hash Indexing.")

    assert result["bloom"] == "Analyze"
    assert result["difficulty"] == "Medium"


def test_flask_api_status_and_gemini_error_surfacing(monkeypatch):
    client = flask_app.app.test_client()

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    status_resp = client.get("/api/llm/status")
    assert status_resp.status_code == 200
    status_data = status_resp.get_json()
    assert status_data["configured_provider"] == "gemini"
    assert status_data["gemini_api_key_configured"] is False
    assert status_data["config_valid"] is False

    # Hosted Gemini failure must NOT silently pretend success with heuristics
    analyze_resp = client.post("/api/analyze", json={"question": "What is SQL?"})
    assert analyze_resp.status_code == 401
    err_data = analyze_resp.get_json()
    assert err_data["error_type"] == "missing_api_key"
    assert err_data["provider"] == "gemini"


def test_flask_structured_analysis_endpoint(monkeypatch):
    client = flask_app.app.test_client()
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-flask-structured-key-99999")

    expected = {
        "question_text": "Explain ACID properties in DBMS.",
        "difficulty": "Easy",
        "difficulty_reasoning": "Core conceptual definition.",
        "bloom": "Understand",
        "bloom_reasoning": "Explains foundational concepts.",
        "subject": "DBMS",
        "topic": "Transactions",
        "subtopic": "ACID",
        "keywords": ["Atomicity", "Consistency", "Isolation", "Durability"],
        "co_mapping": "CO1",
        "po_mapping": "PO1",
        "marks": 5,
        "estimated_time_minutes": 8,
        "question_type": "Theory",
        "improvement_suggestions": ["Ask for a concrete transaction failure example."],
        "provider_status": {"active_provider": "gemini"},
    }

    with patch("langchain_analyzer.analyze_question_structured", return_value=expected):
        resp = client.post("/api/analyze/structured", json={"question": "Explain ACID properties in DBMS."})

    assert resp.status_code == 200
    data = resp.get_json()
    assert data["bloom"] == "Understand"
    assert data["co_mapping"] == "CO1"


def test_flask_agent_chat_tool_invocation_route(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    test_engine = create_engine("sqlite:///:memory:", future=True)
    flask_app.Base.metadata.create_all(test_engine)
    TestSession = sessionmaker(bind=test_engine, expire_on_commit=False)

    monkeypatch.setattr(flask_app, "SessionLocal", TestSession)
    client = flask_app.app.test_client()
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-agent-tool-key-123456")

    fake_tool_result = {
        "answer": "Retrieved 2 normalization questions from dbms_notes.pdf.",
        "tool_calls_executed": [
            {"tool": "search_question_bank", "args": {"query": "normalization"}, "output": "{}"}
        ],
        "iterations": 2,
    }
    with patch("langchain_analyzer.ask_agent_with_tools", return_value=fake_tool_result):
        resp = client.post("/api/agent/chat", json={"query": "Search uploaded papers for normalization"})

    assert resp.status_code == 200
    data = resp.get_json()
    assert "dbms_notes.pdf" in data["response"]
    assert "search_question_bank" in data["response"]


def test_flask_rag_generate_surfaces_gemini_rate_limit(monkeypatch):
    client = flask_app.app.test_client()
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-rag-rate-limit-key-1234")

    from llm_provider import ProviderRateLimitError

    with patch(
        "langchain_analyzer.generate_questions_rag",
        side_effect=ProviderRateLimitError("429 Quota exceeded", provider="gemini"),
    ):
        resp = client.post("/api/rag/generate", json={"query": "Indexing", "count": 2})

    assert resp.status_code == 429
    data = resp.get_json()
    assert data["error_type"] == "rate_limit_error"
    assert data["provider"] == "gemini"
