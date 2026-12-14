"""LangChain tool definitions and framework tool-calling execution loop for QP Analyzer."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool

from llm_provider import (
    LLMProviderError,
    get_chat_model,
    invoke_with_provider_policy,
)

logger = logging.getLogger(__name__)

_FAISS_PLACEHOLDER_TEXT = "Question Paper Intelligence Platform initialized."


@tool
def search_question_bank(query: str, k: int = 4) -> str:
    """Search uploaded question papers and indexed study materials in the FAISS vector store.

    Use this tool when the user asks to search uploaded papers, find stored questions,
    retrieve context on a topic from indexed documents, or check existing material in FAISS.
    """
    from langchain_analyzer import get_vector_store

    if not query or not query.strip():
        return json.dumps({"status": "empty", "results": [], "message": "Query cannot be empty."})

    top_k = max(1, min(int(k), 10))
    try:
        store = get_vector_store()
        results_with_scores = store.similarity_search_with_relevance_scores(query.strip(), k=top_k)
    except Exception as exc:
        logger.warning("FAISS search failed in search_question_bank tool: %s", exc)
        return json.dumps({"status": "error", "results": [], "message": f"FAISS search failed: {exc}"})

    matches: List[Dict[str, Any]] = []
    for doc, score in results_with_scores or []:
        content = (doc.page_content or "").strip()
        if not content or content == _FAISS_PLACEHOLDER_TEXT:
            continue
        matches.append(
            {
                "content": content,
                "source": (doc.metadata or {}).get("source", "unknown"),
                "relevance_score": round(float(score), 4),
            }
        )

    if not matches:
        return json.dumps(
            {
                "status": "empty",
                "results": [],
                "message": f"No relevant documents or questions found in FAISS for query: {query}",
            }
        )

    return json.dumps({"status": "ok", "count": len(matches), "results": matches})


@tool
def get_curriculum_prerequisites(topic: str) -> str:
    """Retrieve prerequisite concepts and related curriculum topics from the Curriculum Knowledge Graph."""
    from langchain_analyzer import query_curriculum_graph

    result = query_curriculum_graph(topic)
    return json.dumps({"topic": topic, "curriculum_info": result})


@tool
def analyze_question_tool(question_text: str) -> str:
    """Analyze a question's readability, heuristic Bloom/difficulty level, and FAISS similarity overlap."""
    from app import classify_bloom_heuristic, predict_difficulty_heuristic, readability_score
    from langchain_analyzer import get_vector_store

    if not question_text or not question_text.strip():
        return json.dumps({"status": "error", "message": "Question text cannot be empty."})

    cleaned = question_text.strip()
    similar_matches: List[Dict[str, Any]] = []
    try:
        store = get_vector_store()
        for doc, score in store.similarity_search_with_relevance_scores(cleaned, k=2):
            content = (doc.page_content or "").strip()
            if content and content != _FAISS_PLACEHOLDER_TEXT and float(score) > 0.75:
                similar_matches.append(
                    {
                        "content": content[:200],
                        "source": (doc.metadata or {}).get("source", "unknown"),
                        "similarity": round(float(score), 4),
                    }
                )
    except Exception as exc:
        logger.debug("FAISS duplicate check skipped in analyze_question_tool: %s", exc)

    return json.dumps(
        {
            "status": "ok",
            "question": cleaned,
            "bloom_heuristic": classify_bloom_heuristic(cleaned),
            "difficulty_heuristic": predict_difficulty_heuristic(cleaned),
            "readability_score": readability_score(cleaned),
            "similar_existing_items": similar_matches,
        }
    )


def get_qp_tools() -> List[BaseTool]:
    """Returns the standard set of QP Analyzer tools available for LLM tool calling."""
    return [search_question_bank, get_curriculum_prerequisites, analyze_question_tool]


def _extract_ai_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def run_tool_calling_agent(
    query: str,
    llm: Optional[BaseChatModel] = None,
    tools: Optional[Sequence[BaseTool]] = None,
    chat_history: Optional[str] = None,
    max_iterations: int = 4,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs a LangChain tool-calling loop where the LLM selects and invokes real tools.

    Works uniformly with any provider supporting `bind_tools` (Ollama, Gemini).
    """
    active_tools = list(tools) if tools is not None else get_qp_tools()
    tool_map: Dict[str, BaseTool] = {t.name: t for t in active_tools}

    system_prompt = (
        "You are the QP Analyzer Research & Assessment Assistant. "
        "You have access to real application tools to search uploaded question papers in FAISS, "
        "inspect curriculum prerequisites, and analyze question metrics. "
        "When a user asks about uploaded papers, stored questions, topic context, prerequisites, "
        "or question metrics, invoke the appropriate tool(s) and base your final answer strictly on the tool output. "
        "Do not fabricate retrieved documents or scores if a tool returns empty results."
    )

    user_content = query
    if chat_history:
        user_content = f"Recent conversation:\n{chat_history}\n\nCurrent request: {query}"

    def _execute(chat_model: BaseChatModel) -> Dict[str, Any]:
        if not hasattr(chat_model, "bind_tools"):
            raise LLMProviderError("Active chat model does not support bind_tools().")

        bound_model = chat_model.bind_tools(active_tools)
        messages: List[BaseMessage] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_content),
        ]
        tool_calls_executed: List[Dict[str, Any]] = []

        for step in range(max_iterations):
            ai_msg = bound_model.invoke(messages)
            if not isinstance(ai_msg, AIMessage):
                ai_msg = AIMessage(content=_extract_ai_text(ai_msg))
            messages.append(ai_msg)

            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                return {
                    "answer": _extract_ai_text(ai_msg),
                    "tool_calls_executed": tool_calls_executed,
                    "iterations": step + 1,
                }

            for idx, tc in enumerate(tool_calls):
                tc_name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")
                tc_args = tc.get("args", {}) if isinstance(tc, dict) else getattr(tc, "args", {})
                tc_id = (
                    (tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None))
                    or f"call_{step}_{idx}"
                )

                tool_obj = tool_map.get(tc_name)
                if tool_obj is None:
                    tool_output = json.dumps({"status": "error", "message": f"Unknown tool: {tc_name}"})
                else:
                    try:
                        tool_output = tool_obj.invoke(tc_args or {})
                    except Exception as exc:
                        tool_output = json.dumps({"status": "error", "message": f"Tool '{tc_name}' failed: {exc}"})

                tool_calls_executed.append(
                    {
                        "tool": tc_name,
                        "args": tc_args,
                        "output": tool_output,
                    }
                )
                messages.append(
                    ToolMessage(
                        content=str(tool_output),
                        tool_call_id=str(tc_id),
                        name=tc_name,
                    )
                )

        # Final synthesis pass if max_iterations reached right after tool outputs
        final_msg = chat_model.invoke(messages)
        return {
            "answer": _extract_ai_text(final_msg),
            "tool_calls_executed": tool_calls_executed,
            "iterations": max_iterations,
        }

    if llm is not None:
        return invoke_with_provider_policy(_execute, provider=provider, llm_override=llm)

    if provider is not None:
        resolved = get_chat_model(provider=provider)
        return invoke_with_provider_policy(_execute, provider=provider, llm_override=resolved)

    return invoke_with_provider_policy(_execute)
