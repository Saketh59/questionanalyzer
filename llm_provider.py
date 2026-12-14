"""Multi-provider LLM abstraction for QP Analyzer.

Supports local Ollama (default) and hosted Google Gemini API through a unified
LangChain interface, with explicit configuration validation, error
classification, secret redaction, and opt-in fallback behavior.
"""

from __future__ import annotations

import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, TypeVar

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()

logger = logging.getLogger(__name__)

T = TypeVar("T")

DEFAULT_PROVIDER = "ollama"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODELS = ("qwen2.5:7b", "qwen2.5:3b", "qwen2.5:1.5b", "qwen2.5:latest")
DEFAULT_OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
SUPPORTED_PROVIDERS = ("ollama", "gemini")


class LLMProviderError(Exception):
    """Base exception for LLM provider initialization and runtime failures."""

    error_type: str = "provider_error"

    def __init__(self, message: str, provider: Optional[str] = None, error_type: Optional[str] = None):
        self.provider = provider
        if error_type:
            self.error_type = error_type
        super().__init__(sanitize_secret_text(message))


class ConfigurationError(LLMProviderError):
    error_type = "configuration_error"


class MissingAPIKeyError(ConfigurationError):
    error_type = "missing_api_key"


class ProviderAuthenticationError(LLMProviderError):
    error_type = "authentication_error"


class ProviderRateLimitError(LLMProviderError):
    error_type = "rate_limit_error"


class ProviderTimeoutError(LLMProviderError):
    error_type = "timeout_error"


class ProviderNetworkError(LLMProviderError):
    error_type = "network_error"


class StructuredOutputError(LLMProviderError):
    error_type = "structured_output_error"


def sanitize_secret_text(text: str) -> str:
    """Redacts known API keys or bearer tokens from logs and error messages."""
    if not text:
        return text
    sanitized = str(text)
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "LANGCHAIN_API_KEY"):
        secret = os.environ.get(env_var, "").strip()
        if secret and len(secret) >= 6:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    sanitized = re.sub(r"AIza[0-9A-Za-z\-_]{20,}", "[REDACTED_GEMINI_KEY]", sanitized)
    return sanitized


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _parse_float(value: Optional[str], default: float, name: str) -> float:
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigurationError(f"Invalid float value for {name}: {value!r}") from exc


def _parse_int(value: Optional[str], default: int, name: str) -> int:
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigurationError(f"Invalid integer value for {name}: {value!r}") from exc


@dataclass(frozen=True)
class LLMConfig:
    """Validated runtime configuration for LLM and embedding providers."""

    provider: str = DEFAULT_PROVIDER
    embedding_provider: str = DEFAULT_PROVIDER
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_model: Optional[str] = None
    ollama_embedding_model: str = DEFAULT_OLLAMA_EMBEDDING_MODEL
    gemini_api_key: Optional[str] = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_embedding_model: str = DEFAULT_GEMINI_EMBEDDING_MODEL
    fallback_to_ollama: bool = False
    timeout_seconds: float = 30.0
    max_retries: int = 2
    temperature: float = 0.7

    @classmethod
    def from_env(
        cls,
        provider_override: Optional[str] = None,
        model_override: Optional[str] = None,
        temperature_override: Optional[float] = None,
        embedding_provider_override: Optional[str] = None,
        embedding_model_override: Optional[str] = None,
    ) -> "LLMConfig":
        raw_provider = (
            provider_override
            if provider_override is not None
            else os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER)
        )
        provider = (raw_provider or DEFAULT_PROVIDER).strip().lower()
        if provider not in SUPPORTED_PROVIDERS:
            raise ConfigurationError(
                f"Unsupported LLM_PROVIDER={provider!r}. Supported providers: {', '.join(SUPPORTED_PROVIDERS)}.",
                provider=provider,
            )

        raw_emb_provider = (
            embedding_provider_override
            if embedding_provider_override is not None
            else os.environ.get("EMBEDDING_PROVIDER", provider)
        )
        embedding_provider = (raw_emb_provider or provider).strip().lower()
        if embedding_provider not in SUPPORTED_PROVIDERS:
            raise ConfigurationError(
                f"Unsupported EMBEDDING_PROVIDER={embedding_provider!r}. Supported providers: {', '.join(SUPPORTED_PROVIDERS)}.",
                provider=embedding_provider,
            )

        ollama_base_url = (
            os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip()
            or DEFAULT_OLLAMA_BASE_URL
        )
        env_ollama_model = os.environ.get("OLLAMA_MODEL", "").strip() or None
        env_ollama_emb_model = (
            os.environ.get("OLLAMA_EMBEDDING_MODEL", DEFAULT_OLLAMA_EMBEDDING_MODEL).strip()
            or DEFAULT_OLLAMA_EMBEDDING_MODEL
        )
        env_gemini_model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
        if not env_gemini_model:
            raise ConfigurationError("GEMINI_MODEL cannot be empty when configured.", provider="gemini")
        env_gemini_emb_model = os.environ.get(
            "GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL
        ).strip()
        if not env_gemini_emb_model:
            raise ConfigurationError(
                "GEMINI_EMBEDDING_MODEL cannot be empty when configured.", provider="gemini"
            )

        ollama_model = model_override if (provider == "ollama" and model_override) else env_ollama_model
        gemini_model = model_override if (provider == "gemini" and model_override) else env_gemini_model
        ollama_embedding_model = (
            embedding_model_override
            if (embedding_provider == "ollama" and embedding_model_override)
            else env_ollama_emb_model
        )
        gemini_embedding_model = (
            embedding_model_override
            if (embedding_provider == "gemini" and embedding_model_override)
            else env_gemini_emb_model
        )

        gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip() or None

        temperature = (
            temperature_override
            if temperature_override is not None
            else _parse_float(os.environ.get("LLM_TEMPERATURE"), 0.7, "LLM_TEMPERATURE")
        )
        timeout_seconds = _parse_float(
            os.environ.get("LLM_TIMEOUT_SECONDS"), 30.0, "LLM_TIMEOUT_SECONDS"
        )
        max_retries = _parse_int(os.environ.get("LLM_MAX_RETRIES"), 2, "LLM_MAX_RETRIES")
        fallback_to_ollama = _parse_bool(os.environ.get("LLM_FALLBACK_TO_OLLAMA"), False)

        return cls(
            provider=provider,
            embedding_provider=embedding_provider,
            ollama_base_url=ollama_base_url,
            ollama_model=ollama_model,
            ollama_embedding_model=ollama_embedding_model,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            gemini_embedding_model=gemini_embedding_model,
            fallback_to_ollama=fallback_to_ollama,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            temperature=temperature,
        )


def validate_gemini_api_key(api_key: Optional[str]) -> str:
    """Validates that a Gemini API key is present and non-placeholder."""
    if not api_key or not api_key.strip():
        raise MissingAPIKeyError(
            "GEMINI_API_KEY is missing. Set GEMINI_API_KEY in your environment or .env file to use LLM_PROVIDER=gemini.",
            provider="gemini",
        )
    cleaned = api_key.strip()
    placeholders = {"your-gemini-api-key", "your_api_key_here", "changeme", "replace-me"}
    if cleaned.lower() in placeholders:
        raise MissingAPIKeyError(
            "GEMINI_API_KEY contains a placeholder value. Provide a valid Gemini API key.",
            provider="gemini",
        )
    return cleaned


class BaseLLMProvider(ABC):
    """Abstract base class for chat LLM providers."""

    provider_name: str

    def __init__(self, config: LLMConfig):
        self.config = config

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured or resolved model name."""

    @abstractmethod
    def create_chat_model(self) -> BaseChatModel:
        """Creates and returns a LangChain BaseChatModel instance."""


class OllamaProvider(BaseLLMProvider):
    """Local Ollama provider using ChatOllama."""

    provider_name = "ollama"

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        self._resolved_model: Optional[str] = None

    def resolve_model_name(self) -> str:
        if self._resolved_model:
            return self._resolved_model

        if self.config.ollama_model:
            self._resolved_model = self.config.ollama_model
            return self._resolved_model

        import ollama

        available = []
        try:
            res = ollama.list()
            available = [
                m.get("name") or getattr(m, "model", "")
                for m in (res.get("models", []) if isinstance(res, dict) else getattr(res, "models", []))
            ]
            available = [m for m in available if m]
        except Exception as exc:
            logger.warning("Could not connect to local Ollama service: %s. Ensure Ollama is running.", exc)

        selected_model = None
        for target in DEFAULT_OLLAMA_MODELS:
            for av in available:
                if target in av or av.startswith(target):
                    selected_model = av
                    break
            if selected_model:
                break

        if not selected_model:
            if available:
                selected_model = available[0]
                logger.info("Using first available Ollama model: %s", selected_model)
            else:
                selected_model = "qwen2.5:1.5b"
                logger.info("No models detected in Ollama. Defaulting to reference: %s", selected_model)

        self._resolved_model = selected_model
        return selected_model

    @property
    def model_name(self) -> str:
        return self.resolve_model_name()

    def create_chat_model(self) -> BaseChatModel:
        from langchain_ollama import ChatOllama

        selected_model = self.resolve_model_name()
        logger.info("Initializing local ChatOllama with model: %s", selected_model)
        kwargs: Dict[str, Any] = {
            "model": selected_model,
            "temperature": self.config.temperature,
            "num_ctx": 8192,
        }
        if self.config.ollama_base_url and self.config.ollama_base_url != DEFAULT_OLLAMA_BASE_URL:
            kwargs["base_url"] = self.config.ollama_base_url
        return ChatOllama(**kwargs)


class GeminiProvider(BaseLLMProvider):
    """Hosted Google Gemini provider using ChatGoogleGenerativeAI."""

    provider_name = "gemini"

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        self._api_key = validate_gemini_api_key(config.gemini_api_key)

    @property
    def model_name(self) -> str:
        return self.config.gemini_model

    def create_chat_model(self) -> BaseChatModel:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ConfigurationError(
                "langchain-google-genai is not installed. Run 'pip install langchain-google-genai'.",
                provider="gemini",
            ) from exc

        logger.info("Initializing hosted ChatGoogleGenerativeAI with model: %s", self.model_name)
        return ChatGoogleGenerativeAI(
            model=self.model_name,
            google_api_key=self._api_key,
            temperature=self.config.temperature,
            timeout=self.config.timeout_seconds,
            max_retries=self.config.max_retries,
        )


def classify_provider_error(exc: Exception, provider: Optional[str] = None) -> LLMProviderError:
    """Maps raw SDK/network exceptions into typed LLMProviderError subclasses."""
    if isinstance(exc, LLMProviderError):
        return exc

    msg = sanitize_secret_text(str(exc) or exc.__class__.__name__)
    low = msg.lower()
    cls_name = exc.__class__.__name__.lower()

    if any(
        tok in low or tok in cls_name
        for tok in (
            "api key not valid",
            "invalid api key",
            "api_key_invalid",
            "unauthenticated",
            "unauthorized",
            "permissiondenied",
            "permission denied",
            "401",
            "403",
        )
    ):
        return ProviderAuthenticationError(
            f"Authentication failed for provider '{provider or 'unknown'}': {msg}",
            provider=provider,
        )

    if any(
        tok in low or tok in cls_name
        for tok in ("429", "rate limit", "ratelimit", "quota", "resourceexhausted", "resource exhausted", "too many requests")
    ):
        return ProviderRateLimitError(
            f"Rate limit or quota exceeded for provider '{provider or 'unknown'}': {msg}",
            provider=provider,
        )

    if any(
        tok in low or tok in cls_name
        for tok in ("timeout", "timed out", "deadlineexceeded", "deadline exceeded", "readtimeout", "connecttimeout")
    ):
        return ProviderTimeoutError(
            f"Request timed out for provider '{provider or 'unknown'}': {msg}",
            provider=provider,
        )

    if any(
        tok in low or tok in cls_name
        for tok in (
            "connection",
            "network",
            "dns",
            "name resolution",
            "unreachable",
            "serviceunavailable",
            "service unavailable",
            "503",
            "502",
            "econnrefused",
            "connectionerror",
        )
    ):
        return ProviderNetworkError(
            f"Network or service error for provider '{provider or 'unknown'}': {msg}",
            provider=provider,
        )

    return LLMProviderError(f"Provider '{provider or 'unknown'}' error: {msg}", provider=provider)


# Runtime cache & status tracking
_PROVIDER_CACHE: Dict[tuple, BaseChatModel] = {}
_EMBEDDINGS_CACHE: Dict[tuple, Any] = {}
_RUNTIME_STATUS: Dict[str, Any] = {
    "configured_provider": DEFAULT_PROVIDER,
    "active_provider": DEFAULT_PROVIDER,
    "active_model": None,
    "embedding_provider": DEFAULT_PROVIDER,
    "embedding_model": DEFAULT_OLLAMA_EMBEDDING_MODEL,
    "fallback_enabled": False,
    "fallback_used": False,
    "fallback_reason": None,
    "last_error": None,
}


def reset_provider_cache() -> None:
    """Clears cached provider model instances and resets fallback flags."""
    _PROVIDER_CACHE.clear()
    _EMBEDDINGS_CACHE.clear()
    _RUNTIME_STATUS.update(
        {
            "active_provider": DEFAULT_PROVIDER,
            "active_model": None,
            "embedding_provider": DEFAULT_PROVIDER,
            "embedding_model": DEFAULT_OLLAMA_EMBEDDING_MODEL,
            "fallback_used": False,
            "fallback_reason": None,
            "last_error": None,
        }
    )


def get_embeddings_model(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    force_refresh: bool = False,
) -> Any:
    """Returns a configured LangChain Embeddings instance (Ollama local or Google Gemini hosted)."""
    config = LLMConfig.from_env(
        embedding_provider_override=provider,
        embedding_model_override=model,
    )
    emb_provider = config.embedding_provider
    emb_model = (
        config.gemini_embedding_model
        if emb_provider == "gemini"
        else config.ollama_embedding_model
    )
    cache_key = (emb_provider, emb_model, config.ollama_base_url)

    _RUNTIME_STATUS["embedding_provider"] = emb_provider
    _RUNTIME_STATUS["embedding_model"] = emb_model

    if not force_refresh and cache_key in _EMBEDDINGS_CACHE:
        return _EMBEDDINGS_CACHE[cache_key]

    if emb_provider == "gemini":
        api_key = validate_gemini_api_key(config.gemini_api_key)
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
        except ImportError as exc:
            raise ConfigurationError(
                "langchain-google-genai is not installed. Run 'pip install langchain-google-genai'.",
                provider="gemini",
            ) from exc

        logger.info("Initializing hosted GoogleGenerativeAIEmbeddings with model: %s", emb_model)
        embeddings = GoogleGenerativeAIEmbeddings(
            model=emb_model,
            google_api_key=api_key,
        )
        _EMBEDDINGS_CACHE[cache_key] = embeddings
        return embeddings

    # Local Ollama embeddings (default for local development)
    import ollama
    from langchain_ollama import OllamaEmbeddings

    try:
        res = ollama.list()
        available = [
            m.get("name") or getattr(m, "model", "")
            for m in (res.get("models", []) if isinstance(res, dict) else getattr(res, "models", []))
        ]
        if emb_model == DEFAULT_OLLAMA_EMBEDDING_MODEL and not any(
            DEFAULT_OLLAMA_EMBEDDING_MODEL in m for m in available
        ):
            logger.info("%s embeddings model not found. Pulling from Ollama...", emb_model)
            ollama.pull(emb_model)
    except Exception as exc:
        logger.warning("Could not verify/pull Ollama embedding model %s: %s", emb_model, exc)

    kwargs: Dict[str, Any] = {"model": emb_model}
    if config.ollama_base_url and config.ollama_base_url != DEFAULT_OLLAMA_BASE_URL:
        kwargs["base_url"] = config.ollama_base_url
    embeddings = OllamaEmbeddings(**kwargs)
    _EMBEDDINGS_CACHE[cache_key] = embeddings
    return embeddings


def create_provider(config: LLMConfig) -> BaseLLMProvider:
    """Factory creating the configured BaseLLMProvider implementation."""
    if config.provider == "ollama":
        return OllamaProvider(config)
    if config.provider == "gemini":
        return GeminiProvider(config)
    raise ConfigurationError(f"Unsupported provider: {config.provider}", provider=config.provider)


def get_chat_model(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    force_refresh: bool = False,
) -> BaseChatModel:
    """Returns a cached or newly initialized LangChain chat model for the active provider."""
    config = LLMConfig.from_env(
        provider_override=provider,
        model_override=model,
        temperature_override=temperature,
    )
    cache_key = (
        config.provider,
        config.gemini_model if config.provider == "gemini" else config.ollama_model,
        config.temperature,
        config.ollama_base_url,
    )

    _RUNTIME_STATUS["configured_provider"] = config.provider
    _RUNTIME_STATUS["fallback_enabled"] = config.fallback_to_ollama

    if not force_refresh and cache_key in _PROVIDER_CACHE:
        cached = _PROVIDER_CACHE[cache_key]
        _RUNTIME_STATUS["active_provider"] = config.provider
        model_attr = getattr(cached, "model", None) or getattr(cached, "model_name", None)
        _RUNTIME_STATUS["active_model"] = (
            model_attr if isinstance(model_attr, str) else (config.gemini_model if config.provider == "gemini" else config.ollama_model)
        )
        return cached

    provider_impl = create_provider(config)
    chat_model = provider_impl.create_chat_model()
    _PROVIDER_CACHE[cache_key] = chat_model
    _RUNTIME_STATUS["active_provider"] = provider_impl.provider_name
    _RUNTIME_STATUS["active_model"] = provider_impl.model_name
    _RUNTIME_STATUS["last_error"] = None
    return chat_model


def invoke_with_provider_policy(
    operation: Callable[[BaseChatModel], T],
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    llm_override: Optional[BaseChatModel] = None,
) -> T:
    """Executes an LLM operation with typed error handling and explicit opt-in fallback."""
    config = LLMConfig.from_env(
        provider_override=provider,
        model_override=model,
        temperature_override=temperature,
    )
    _RUNTIME_STATUS["configured_provider"] = config.provider
    _RUNTIME_STATUS["fallback_enabled"] = config.fallback_to_ollama
    _RUNTIME_STATUS["fallback_used"] = False
    _RUNTIME_STATUS["fallback_reason"] = None

    try:
        llm = llm_override if llm_override is not None else get_chat_model(
            provider=config.provider,
            model=model,
            temperature=temperature,
        )
        result = operation(llm)
        _RUNTIME_STATUS["last_error"] = None
        return result
    except Exception as exc:
        classified = classify_provider_error(exc, provider=config.provider)
        _RUNTIME_STATUS["last_error"] = str(classified)

        # Fallback only happens when Gemini fails AND LLM_FALLBACK_TO_OLLAMA is explicitly enabled.
        if config.provider == "gemini" and config.fallback_to_ollama and not isinstance(exc, StructuredOutputError):
            reason = f"Gemini failed ({classified.error_type}): {classified}"
            logger.warning("Explicit fallback to Ollama triggered. %s", reason)
            _RUNTIME_STATUS["fallback_used"] = True
            _RUNTIME_STATUS["fallback_reason"] = reason
            fallback_llm = get_chat_model(provider="ollama", temperature=temperature)
            _RUNTIME_STATUS["active_provider"] = "ollama"
            return operation(fallback_llm)

        raise classified from exc


def get_provider_status() -> Dict[str, Any]:
    """Returns non-sensitive provider configuration and runtime status."""
    is_render = _parse_bool(os.environ.get("RENDER"), False)
    status: Dict[str, Any] = {
        "supported_providers": list(SUPPORTED_PROVIDERS),
        "configured_provider": DEFAULT_PROVIDER,
        "active_provider": _RUNTIME_STATUS.get("active_provider"),
        "active_model": _RUNTIME_STATUS.get("active_model"),
        "embedding_provider": _RUNTIME_STATUS.get("embedding_provider", DEFAULT_PROVIDER),
        "embedding_model": _RUNTIME_STATUS.get("embedding_model", DEFAULT_OLLAMA_EMBEDDING_MODEL),
        "ollama_model": os.environ.get("OLLAMA_MODEL", "").strip() or "auto",
        "ollama_embedding_model": os.environ.get("OLLAMA_EMBEDDING_MODEL", DEFAULT_OLLAMA_EMBEDDING_MODEL).strip() or DEFAULT_OLLAMA_EMBEDDING_MODEL,
        "gemini_model": os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL,
        "gemini_embedding_model": os.environ.get("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL).strip() or DEFAULT_GEMINI_EMBEDDING_MODEL,
        "gemini_api_key_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "fallback_enabled": _parse_bool(os.environ.get("LLM_FALLBACK_TO_OLLAMA"), False),
        "fallback_used": _RUNTIME_STATUS.get("fallback_used", False),
        "fallback_reason": _RUNTIME_STATUS.get("fallback_reason"),
        "persistence_mode": "ephemeral" if is_render else "local",
        "last_error": _RUNTIME_STATUS.get("last_error"),
        "config_valid": True,
        "config_error": None,
    }
    try:
        cfg = LLMConfig.from_env()
        status["configured_provider"] = cfg.provider
        status["embedding_provider"] = cfg.embedding_provider
        status["embedding_model"] = (
            cfg.gemini_embedding_model if cfg.embedding_provider == "gemini" else cfg.ollama_embedding_model
        )
        status["fallback_enabled"] = cfg.fallback_to_ollama
        if cfg.provider == "gemini" or cfg.embedding_provider == "gemini":
            validate_gemini_api_key(cfg.gemini_api_key)
    except LLMProviderError as exc:
        status["config_valid"] = False
        status["config_error"] = str(exc)
    return status
