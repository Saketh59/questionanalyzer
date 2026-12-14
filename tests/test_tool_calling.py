import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from agent_tools import (
    analyze_question_tool,
    get_curriculum_prerequisites,
    get_qp_tools,
    run_tool_calling_agent,
    search_question_bank,
)


def test_tool_calling_agent_actually_invokes_faiss_tool():
    fake_docs = [
        (Document(page_content="Explain Third Normal Form (3NF) with an example.", metadata={"source": "dbms_midterm.pdf"}), 0.91)
    ]
    fake_store = MagicMock()
    fake_store.similarity_search_with_relevance_scores.return_value = fake_docs

    first_ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_question_bank",
                "args": {"query": "normalization", "k": 2},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    )
    second_ai_msg = AIMessage(
        content="Found 1 relevant question from dbms_midterm.pdf asking to explain Third Normal Form (3NF)."
    )

    bound_model = MagicMock()
    bound_model.invoke.side_effect = [first_ai_msg, second_ai_msg]

    llm = MagicMock()
    llm.bind_tools.return_value = bound_model

    with patch("langchain_analyzer.get_vector_store", return_value=fake_store):
        result = run_tool_calling_agent("Search uploaded papers for normalization", llm=llm)

    llm.bind_tools.assert_called_once()
    assert len(result["tool_calls_executed"]) == 1
    executed = result["tool_calls_executed"][0]
    assert executed["tool"] == "search_question_bank"
    assert executed["args"] == {"query": "normalization", "k": 2}
    assert "dbms_midterm.pdf" in executed["output"]
    assert "Third Normal Form" in result["answer"]

    # Verify ToolMessage was passed back to the model in second turn
    second_turn_messages = bound_model.invoke.call_args_list[1].args[0]
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "call_1" for m in second_turn_messages)


def test_search_question_bank_handles_empty_retrieval():
    fake_store = MagicMock()
    fake_store.similarity_search_with_relevance_scores.return_value = [
        (Document(page_content="Question Paper Intelligence Platform initialized.", metadata={}), 0.12)
    ]

    with patch("langchain_analyzer.get_vector_store", return_value=fake_store):
        raw = search_question_bank.invoke({"query": "quantum gravity", "k": 3})

    parsed = json.loads(raw)
    assert parsed["status"] == "empty"
    assert parsed["results"] == []


def test_curriculum_prerequisites_tool_reuses_knowledge_graph():
    raw = get_curriculum_prerequisites.invoke({"topic": "normalization"})
    parsed = json.loads(raw)
    assert "functional dependencies" in parsed["curriculum_info"].lower()


def test_analyze_question_tool_returns_metrics():
    fake_store = MagicMock()
    fake_store.similarity_search_with_relevance_scores.return_value = []

    with patch("langchain_analyzer.get_vector_store", return_value=fake_store):
        raw = analyze_question_tool.invoke({"question_text": "Compare B-Trees and Hash Indexing."})

    parsed = json.loads(raw)
    assert parsed["status"] == "ok"
    assert parsed["bloom_heuristic"] in ("Recall", "Apply", "Analyze")
    assert parsed["difficulty_heuristic"] in ("Easy", "Medium", "Hard")
    assert isinstance(parsed["readability_score"], int)


def test_get_qp_tools_exports_non_empty_tool_list():
    tools = get_qp_tools()
    names = {t.name for t in tools}
    assert {"search_question_bank", "get_curriculum_prerequisites", "analyze_question_tool"} <= names
