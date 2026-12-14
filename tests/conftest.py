import os
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Prevent unit tests from mutating qa.db or sending LangSmith telemetry
os.environ["QA_DB_URL"] = "sqlite:///:memory:"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.pop("LANGCHAIN_API_KEY", None)


@pytest.fixture(autouse=True)
def clean_provider_env(monkeypatch):
    """Ensures isolated environment variables and clean provider caches per test."""
    import langchain_analyzer

    for var in (
        "LLM_PROVIDER",
        "EMBEDDING_PROVIDER",
        "OLLAMA_MODEL",
        "OLLAMA_BASE_URL",
        "OLLAMA_EMBEDDING_MODEL",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_EMBEDDING_MODEL",
        "FAISS_INDEX_DIR",
        "RENDER",
        "FLASK_DEBUG",
        "LLM_FALLBACK_TO_OLLAMA",
        "LLM_TIMEOUT_SECONDS",
        "LLM_MAX_RETRIES",
        "LLM_TEMPERATURE",
        "LANGCHAIN_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")

    langchain_analyzer.reset_llm_cache()
    yield
    langchain_analyzer.reset_llm_cache()
