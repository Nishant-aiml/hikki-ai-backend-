"""Single LLM client wrapper.

Everything else in the app (graph nodes, services) talks to `get_chat_model()`
or `LLMClient` — never to concrete provider SDKs directly.
Swapping/adding a provider means editing this file only, never graph logic.

Provider is selected via `LLM_PROVIDER` env (see app/core/config.py):
  - "sarvam" (default): Sarvam 105B (`sarvam-105b-conversations`).
  - "gemini": Google Gemini (optional).
"""
import logging
from functools import lru_cache
from typing import Any, AsyncGenerator, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from app.core.config import Settings, get_settings

logger = logging.getLogger("app.llm")

T = TypeVar("T", bound=BaseModel)


class TokenUsage(BaseModel):
    """Per-call token accounting, surfaced to the client on chat responses.

    Falls back to zeros rather than failing the request if usage is unavailable.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


def _extract_text(content: Any) -> str:
    """`AIMessage.content` -> plain reply text.

    Found live (2026-09-24, while switching GEMINI_MODEL to gemini-3.6-flash
    after gemini-2.5-flash 404'd): newer Gemini models don't return a plain
    string here anymore — `.content` comes back as a list of content blocks,
    e.g. `[{"type": "text", "text": "...", "extras": {"signature": "..."}}]`,
    where "extras" carries an opaque internal signature blob that has nothing
    to do with the reply itself. The old `str(response.content)` fallback
    would have stringified that whole structure — signature blob included —
    straight into the persisted message and the API response. This pulls out
    only the actual text parts and joins them, silently dropping anything
    that isn't a text block (kept permissive rather than asserting an exact
    shape, since different models/providers format this differently and a
    shape LangChain changes again shouldn't hard-crash a chat turn)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def _extract_usage(message: BaseMessage) -> TokenUsage:
    usage = getattr(message, "usage_metadata", None)
    if not usage:
        return TokenUsage()
    return TokenUsage(
        input_tokens=usage.get("input_tokens", 0) or 0,
        output_tokens=usage.get("output_tokens", 0) or 0,
        total_tokens=usage.get("total_tokens", 0) or 0,
    )


def _build_chat_model(
    settings: Settings, provider: str | None = None, model: str | None = None, temperature: float | None = None
) -> Any:
    """Build a chat client/model for the requested provider (`sarvam` or `gemini`)."""
    provider = provider or settings.LLM_PROVIDER
    temperature = settings.LLM_TEMPERATURE if temperature is None else temperature

    if provider == "sarvam":
        from app.llm.sarvam_client import SarvamChatLLMClient

        return SarvamChatLLMClient(
            model=model or settings.SARVAM_LLM_MODEL,
            temperature=temperature,
            timeout_seconds=settings.SARVAM_LLM_TIMEOUT_SECONDS,
        )

    if provider == "gemini":
        if not settings.GEMINI_API_KEY:
            raise RuntimeError("LLM_PROVIDER=gemini but GEMINI_API_KEY is not set.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model or settings.GEMINI_MODEL,
            google_api_key=settings.GEMINI_API_KEY,
            temperature=temperature,
            convert_system_message_to_human=False,
        )

    raise RuntimeError(f"Unknown LLM provider: {provider!r}")


def _wrap_model(model_or_client: Any) -> Any:
    """If `_build_chat_model` returned an already-compatible client (Sarvam), return it directly."""
    if hasattr(model_or_client, "agenerate") and hasattr(model_or_client, "agenerate_structured"):
        return model_or_client
    return LLMClient(model=model_or_client)


@lru_cache
def get_chat_model() -> Any:
    """Cached singleton chat model, built from current env/config."""
    settings = get_settings()
    logger.info("Initializing LLM client: provider=%s", settings.LLM_PROVIDER)
    return _build_chat_model(settings)


@lru_cache
def get_private_chat_model() -> Any:
    """Cached singleton for private-mode fallback turns."""
    settings = get_settings()
    provider = settings.PRIVATE_LLM_PROVIDER or settings.LLM_PROVIDER
    logger.info(
        "Initializing PRIVATE LLM client: provider=%s model_override=%s", provider, settings.PRIVATE_LLM_MODEL
    )
    return _build_chat_model(settings, provider=provider, model=settings.PRIVATE_LLM_MODEL)


class LLMClient:
    """Thin async wrapper around the active chat model.

    Kept as a class (rather than a bare function) so graph nodes depend on
    an interface, not a concrete LangChain object — makes swapping providers
    or mocking in tests trivial.
    """

    def __init__(self, model: BaseChatModel | None = None):
        self._model = model or get_chat_model()

    async def agenerate(self, messages: list[BaseMessage], **kwargs: Any) -> tuple[str, TokenUsage]:
        response = await self._model.ainvoke(messages, **kwargs)
        text = _extract_text(response.content)
        return text, _extract_usage(response)

    async def astream_text(self, messages: list[BaseMessage], **kwargs: Any) -> AsyncGenerator[str, None]:
        """Stream a reply as plain-text deltas (2026-09-29, added for the Sarvam voice pipeline —
        app/voice/sarvam_session.py — which forwards each delta straight to Sarvam's TTS as it
        arrives, instead of waiting for the full reply like `agenerate` requires; Gemini Live's
        own path doesn't need this, it streams audio natively already).

        Token usage isn't returned here — LangChain's `BaseChatModel.astream` yields
        `AIMessageChunk`s and Gemini attaches `usage_metadata` only to the LAST chunk, so a
        caller that needs usage should accumulate the chunks itself (`chunk_a + chunk_b` merges
        both content and metadata) rather than this method trying to buffer and return it after
        the fact — that would defeat the point of streaming in the first place. Not verified
        live yet that Gemini's streaming usage_metadata behaves exactly this way for THIS
        specific model/version — confirm with a real streamed call before relying on it for
        accurate token accounting.
        """
        async for chunk in self._model.astream(messages, **kwargs):
            text = _extract_text(chunk.content)
            if text:
                yield text

    async def agenerate_structured(self, messages: list[BaseMessage], schema: type[T]) -> tuple[T, TokenUsage]:
        """Single call that returns a parsed instance of `schema` plus token usage."""
        structured_model = self._model.with_structured_output(schema, include_raw=True)
        raw_result = await structured_model.ainvoke(messages)

        parsed = raw_result.get("parsed")
        if parsed is None:
            raise ValueError(f"Structured output parsing failed: {raw_result.get('parsing_error')}")
        if not isinstance(parsed, schema):
            parsed = schema.model_validate(parsed)

        usage = _extract_usage(raw_result["raw"])
        return parsed, usage


@lru_cache
def get_side_chat_model() -> Any:
    """Cached model for the structured-output side calls."""
    settings = get_settings()
    provider = settings.SIDE_LLM_PROVIDER or settings.LLM_PROVIDER
    logger.info(
        "Initializing SIDE-CALL LLM client: provider=%s model=%s temperature=%s",
        provider, settings.SIDE_LLM_MODEL or "<provider default>", settings.SIDE_LLM_TEMPERATURE,
    )
    return _build_chat_model(
        settings, provider=provider, model=settings.SIDE_LLM_MODEL, temperature=settings.SIDE_LLM_TEMPERATURE
    )


def client_for_side_call(private: bool):
    """Selects the structured-output client for grading, image intent, notable-event, and private facts."""
    s = get_settings()
    if s.SIDE_LLM_PROVIDER == "runpod":
        return _pod_side_client(private)
    if s.SIDE_LLM_PROVIDER is None and s.SIDE_LLM_MODEL is None and s.SIDE_LLM_TEMPERATURE is None:
        return client_for_turn(private)

    primary = _wrap_model(get_side_chat_model())
    if s.SIDE_LLM_FALLBACK_PROVIDER == "runpod" and s.RUNPOD_LLM_POD_URL and s.RUNPOD_LLM_POD_API_KEY:
        from app.llm.runpod_client import PodStructuredLLM
        from app.llm.sarvam_client import FallbackLLMClient

        temp = 0.2 if s.SIDE_LLM_TEMPERATURE is None else s.SIDE_LLM_TEMPERATURE
        pod_fallback = PodStructuredLLM(None, s.SIDE_LLM_RUNPOD_TIMEOUT_SECONDS, temp)
        return FallbackLLMClient(primary, pod_fallback)
    if s.SIDE_LLM_FALLBACK_PROVIDER and s.SIDE_LLM_FALLBACK_PROVIDER not in ("runpod", s.SIDE_LLM_PROVIDER):
        from app.llm.sarvam_client import FallbackLLMClient

        return FallbackLLMClient(primary, _wrap_model(_side_fallback_model(s.SIDE_LLM_FALLBACK_PROVIDER)))
    return primary


@lru_cache
def _side_fallback_model(provider: str) -> Any:
    s = get_settings()
    return _build_chat_model(s, provider=provider, temperature=s.SIDE_LLM_TEMPERATURE)


def _pod_side_client(private: bool):
    """SIDE_LLM_PROVIDER=runpod: structured side calls on the Pod with fallback."""
    s = get_settings()
    fb_provider = s.SIDE_LLM_FALLBACK_PROVIDER
    if fb_provider == "runpod":
        fb_provider = None
    fallback = (
        _wrap_model(_side_fallback_model(fb_provider))
        if fb_provider
        else client_for_turn(private)
    )
    if not (s.RUNPOD_LLM_POD_URL and s.RUNPOD_LLM_POD_API_KEY):
        logger.warning("SIDE_LLM_PROVIDER=runpod but RUNPOD_LLM_POD_URL/API_KEY unset; using fallback")
        return fallback
    from app.llm.runpod_client import PodStructuredLLM  # lazy: runpod_client imports this module

    temperature = 0.2 if s.SIDE_LLM_TEMPERATURE is None else s.SIDE_LLM_TEMPERATURE
    return PodStructuredLLM(fallback, s.SIDE_LLM_RUNPOD_TIMEOUT_SECONDS, temperature)


def client_for_turn(private: bool):
    """Returns the configured turn client (`SarvamChatLLMClient` or `LLMClient`)."""
    return _wrap_model(get_private_chat_model()) if private else _wrap_model(get_chat_model())
