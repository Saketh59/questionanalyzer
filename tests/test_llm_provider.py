from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import langchain_analyzer
import llm_provider
from llm_provider import (
    ConfigurationError,
    LLMConfig,
    MissingAPIKeyError,
    ProviderAuthenticationError,
    ProviderNetworkError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    get_chat_model,
    get_provider_status,
    invoke_with_provider_policy,
    sanitize_secret_text,
)


def test_ollama_provider_default_initialization(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    mock_chat_ollama = MagicMock(return_value=MagicMock(model="qwen2.5:7b"))

    with patch("ollama.list", return_value={"models": [{"name": "qwen2.5:7b"}]}), patch(
        "langchain_ollama.ChatOllama", mock_chat_ollama
    ):
        llm = get_chat_model()

    assert llm is not None
    mock_chat_ollama.assert_called_once()
    kwargs = mock_chat_ollama.call_args.kwargs
    assert kwargs["model"] == "qwen2.5:7b"
    assert kwargs["num_ctx"] == 8192


def test_ollama_provider_respects_env_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")

    mock_chat_ollama = MagicMock(return_value=MagicMock(model="qwen2.5:3b"))
    with patch("langchain_ollama.ChatOllama", mock_chat_ollama):
        get_chat_model()

    assert mock_chat_ollama.call_args.kwargs["model"] == "qwen2.5:3b"


def test_gemini_provider_initialization(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key-1234567890")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    mock_gemini_cls = MagicMock(return_value=MagicMock(model="gemini-2.5-flash"))
    with patch("langchain_google_genai.ChatGoogleGenerativeAI", mock_gemini_cls):
        llm = get_chat_model()

    assert llm is not None
    mock_gemini_cls.assert_called_once()
    kwargs = mock_gemini_cls.call_args.kwargs
    assert kwargs["model"] == "gemini-2.5-flash"
    assert kwargs["google_api_key"] == "test-gemini-key-1234567890"


def test_provider_switching_without_code_changes(monkeypatch):
    mock_ollama_cls = MagicMock(side_effect=lambda **kw: SimpleNamespace(provider="ollama", **kw))
    mock_gemini_cls = MagicMock(side_effect=lambda **kw: SimpleNamespace(provider="gemini", **kw))

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:1.5b")

    with patch("langchain_ollama.ChatOllama", mock_ollama_cls), patch(
        "langchain_google_genai.ChatGoogleGenerativeAI", mock_gemini_cls
    ):
        ollama_llm = langchain_analyzer.get_llm(force_refresh=True)
        assert ollama_llm.provider == "ollama"

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-switch-key-987654")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
        langchain_analyzer.reset_llm_cache()

        gemini_llm = langchain_analyzer.get_llm()
        assert gemini_llm.provider == "gemini"
        assert gemini_llm.model == "gemini-2.5-pro"


def test_missing_gemini_api_key_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY is missing"):
        get_chat_model()


def test_placeholder_gemini_api_key_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "your-gemini-api-key")

    with pytest.raises(MissingAPIKeyError):
        get_chat_model()


def test_invalid_provider_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "unknown_provider")
    with pytest.raises(ConfigurationError, match="Unsupported LLM_PROVIDER"):
        LLMConfig.from_env()


@pytest.mark.parametrize(
    "raw_exc,expected_cls",
    [
        (RuntimeError("401 API key not valid for request"), ProviderAuthenticationError),
        (RuntimeError("429 ResourceExhausted: quota exceeded"), ProviderRateLimitError),
        (TimeoutError("DeadlineExceeded: request timed out"), ProviderTimeoutError),
        (ConnectionError("Network unreachable / DNS lookup failed"), ProviderNetworkError),
    ],
)
def test_provider_failure_classification_no_silent_fallback(monkeypatch, raw_exc, expected_cls):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyDummySecretValueForTesting123456")
    monkeypatch.setenv("LLM_FALLBACK_TO_OLLAMA", "false")

    failing_gemini = MagicMock()
    failing_gemini.invoke.side_effect = raw_exc

    with patch("langchain_google_genai.ChatGoogleGenerativeAI", return_value=failing_gemini):
        with pytest.raises(expected_cls) as exc_info:
            invoke_with_provider_policy(lambda llm: llm.invoke("hello"))

    assert "AIzaSyDummySecretValueForTesting123456" not in str(exc_info.value)


def test_explicit_fallback_to_ollama_only_when_configured(monkeypatch, caplog):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key-abc12345")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    monkeypatch.setenv("LLM_FALLBACK_TO_OLLAMA", "true")

    failing_gemini = MagicMock()
    failing_gemini.invoke.side_effect = RuntimeError("429 rate limit exceeded")

    working_ollama = MagicMock()
    working_ollama.model = "qwen2.5:1.5b"
    working_ollama.invoke.return_value = SimpleNamespace(content="fallback-ok")

    with patch("langchain_google_genai.ChatGoogleGenerativeAI", return_value=failing_gemini), patch(
        "langchain_ollama.ChatOllama", return_value=working_ollama
    ):
        with caplog.at_level("WARNING"):
            result = invoke_with_provider_policy(lambda llm: llm.invoke("hello"))

    assert result.content == "fallback-ok"
    status = get_provider_status()
    assert status["fallback_used"] is True
    assert "rate_limit_error" in (status["fallback_reason"] or "")
    assert "Explicit fallback to Ollama triggered" in caplog.text


def test_secret_sanitization_and_status_safety(monkeypatch):
    secret = "AIzaSyVerySecretTestKey9876543210"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")

    cleaned = sanitize_secret_text(f"Error with key {secret}")
    assert secret not in cleaned
    assert "[REDACTED]" in cleaned

    status = get_provider_status()
    assert status["gemini_api_key_configured"] is True
    assert secret not in str(status)
