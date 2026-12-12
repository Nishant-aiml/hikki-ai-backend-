"""Sarvam 105B chat LLM client + generic primary/fallback wrapper.

Implements the same async interface as `LLMClient` (`agenerate`, `astream_text`,
`agenerate_structured`) against `AsyncSarvamAI.chat.completions` (`sarvam-105b` /
`sarvam-105b-conversations`), so graph nodes and voice sessions treat Sarvam
identically to any other chat provider.
"""
import asyncio
import inspect
import logging
import re
from collections.abc import AsyncGenerator
from typing import Any, TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from app.core.config import get_settings
from app.llm.client import TokenUsage, _extract_text

logger = logging.getLogger("app.llm.sarvam")

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<(?:antthinking|think|thinking|thought)>.*?</(?:antthinking|think|thinking|thought)>", re.IGNORECASE | re.DOTALL)
_THINK_TAG_RE = re.compile(r"</?(?:antthinking|think|thinking|thought)>", re.IGNORECASE)


def _strip_reasoning_tags(text: str) -> str:
    text = _THINK_BLOCK_RE.sub("", text)
    text = _THINK_TAG_RE.sub("", text)
    return text.lstrip()


class _StreamThinkFilter:
    """Drops <think>...</think> / </antthinking> blocks while streaming deltas immediately when absent."""

    _OPEN_TAGS = ("<antthinking>", "<think>", "<thinking>", "<thought>")
    _CLOSE_TAGS = ("</antthinking>", "</think>", "</thinking>", "</thought>")

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, delta: str) -> str:
        self._buf += delta
        out = []
        while self._buf:
            low = self._buf.lower()
            if self._in_think:
                end_pos = -1
                end_len = 0
                for tag in self._CLOSE_TAGS:
                    idx = low.find(tag)
                    if idx != -1 and (end_pos == -1 or idx < end_pos):
                        end_pos, end_len = idx, len(tag)
                if end_pos == -1:
                    if len(self._buf) > 16:
                        self._buf = self._buf[-16:]
                    break
                self._buf = self._buf[end_pos + end_len :]
                self._in_think = False
                continue

            lt = self._buf.find("<")
            if lt == -1:
                out.append(self._buf)
                self._buf = ""
                break
            if lt > 0:
                out.append(self._buf[:lt])
                self._buf = self._buf[lt:]
                low = self._buf.lower()
            matched_open = next((t for t in self._OPEN_TAGS if low.startswith(t)), None)
            if matched_open:
                self._buf = self._buf[len(matched_open) :]
                self._in_think = True
                continue
            matched_close = next((t for t in self._CLOSE_TAGS if low.startswith(t)), None)
            if matched_close:
                self._buf = self._buf[len(matched_close) :]
                continue
            if any(t.startswith(low) for t in self._OPEN_TAGS + self._CLOSE_TAGS):
                break
            out.append(self._buf[0])
            self._buf = self._buf[1:]
        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            self._in_think = False
            return ""
        rem, self._buf = self._buf, ""
        return _strip_reasoning_tags(rem)


def _to_sarvam_messages(messages: list[BaseMessage]) -> list[dict[str, str]]:
    """Convert LangChain messages to Sarvam chat-completions dicts, merging adjacent same-role turns."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    out: list[dict[str, str]] = []
    for msg in messages:
        role = role_map.get(getattr(msg, "type", ""), "user")
        content = msg.content if isinstance(msg.content, str) else _extract_text(msg.content)
        if out and out[-1]["role"] == role and role != "system":
            out[-1] = {"role": role, "content": out[-1]["content"] + "\n" + content}
        else:
            out.append({"role": role, "content": content})
    return out


def _usage_from_response(response: Any) -> TokenUsage:
    usage = getattr(response, "usage", None)
    if usage is None:
        return TokenUsage()
    return TokenUsage(
        input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        total_tokens=getattr(usage, "total_tokens", 0) or 0,
    )


class SarvamChatLLMClient:
    """Async chat client backed by Sarvam's `chat.completions` API."""

    def __init__(
        self,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
        client: Any = None,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            from sarvamai import AsyncSarvamAI

            settings = get_settings()
            if not settings.SARVAM_API_KEY:
                raise RuntimeError("SARVAM_API_KEY is not set.")
            self._client = AsyncSarvamAI(api_subscription_key=settings.SARVAM_API_KEY)
        return self._client

    def _params(self) -> tuple[str, float, float]:
        settings = get_settings()
        model = self._model or settings.SARVAM_LLM_MODEL
        temperature = settings.LLM_TEMPERATURE if self._temperature is None else self._temperature
        timeout = (
            settings.SARVAM_LLM_TIMEOUT_SECONDS if self._timeout_seconds is None else self._timeout_seconds
        )
        return model, temperature, timeout

    async def agenerate(self, messages: list[BaseMessage], **kwargs: Any) -> tuple[str, TokenUsage]:
        model, temperature, timeout = self._params()
        payload: dict[str, Any] = {
            "messages": _to_sarvam_messages(messages),
            "model": model,
            "temperature": temperature,
        }
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        payload.update(kwargs)

        response = await asyncio.wait_for(self._get_client().chat.completions(**payload), timeout=timeout)
        content = response.choices[0].message.content or ""
        return _strip_reasoning_tags(_extract_text(content)), _usage_from_response(response)

    async def astream_text(self, messages: list[BaseMessage], **kwargs: Any) -> AsyncGenerator[str, None]:
        model, temperature, _timeout = self._params()
        payload: dict[str, Any] = {
            "messages": _to_sarvam_messages(messages),
            "model": model,
            "temperature": temperature,
            "stream": True,
        }
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        payload.update(kwargs)

        stream = self._get_client().chat.completions(**payload)
        if inspect.isawaitable(stream):
            stream = await stream

        think_filter = _StreamThinkFilter()
        async for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            text = getattr(delta, "content", None) if delta is not None else None
            if text:
                if clean := think_filter.feed(text):
                    yield clean
        if rem := think_filter.flush():
            yield rem

    async def agenerate_structured(
        self, messages: list[BaseMessage], schema: type[T]
    ) -> tuple[T, TokenUsage]:
        model, temperature, timeout = self._params()
        payload: dict[str, Any] = {
            "messages": _to_sarvam_messages(messages),
            "model": model,
            "temperature": 0.2 if self._temperature is None else temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                },
            },
        }
        response = await asyncio.wait_for(self._get_client().chat.completions(**payload), timeout=timeout)
        raw_content = _extract_text(response.choices[0].message.content or "").strip()
        cleaned = _CODE_FENCE_RE.sub("", raw_content).strip()
        parsed = schema.model_validate_json(cleaned)
        return parsed, _usage_from_response(response)


class FallbackLLMClient:
    """Runs `primary` first and delegates to `fallback` on pre-output error/timeout."""

    def __init__(self, primary: Any, fallback: Any | None, first_token_timeout: float | None = None) -> None:
        self._primary = primary
        self._fallback = fallback
        self._first_token_timeout = first_token_timeout

    async def agenerate(self, messages: list[BaseMessage], **kwargs: Any) -> tuple[str, TokenUsage]:
        try:
            return await self._primary.agenerate(messages, **kwargs)
        except Exception as exc:
            if self._fallback is None:
                raise
            logger.warning("Primary LLM agenerate failed (%s: %s), using fallback", type(exc).__name__, exc)
            return await self._fallback.agenerate(messages, **kwargs)

    async def agenerate_structured(
        self, messages: list[BaseMessage], schema: type[T]
    ) -> tuple[T, TokenUsage]:
        try:
            return await self._primary.agenerate_structured(messages, schema)
        except Exception as exc:
            if self._fallback is None:
                raise
            logger.warning(
                "Primary LLM structured call (%s) failed (%s: %s), using fallback",
                schema.__name__,
                type(exc).__name__,
                exc,
            )
            return await self._fallback.agenerate_structured(messages, schema)

    async def astream_text(self, messages: list[BaseMessage], **kwargs: Any) -> AsyncGenerator[str, None]:
        started = False
        try:
            stream = self._primary.astream_text(messages, **kwargs)
            if self._first_token_timeout is None:
                async for delta in stream:
                    if delta:
                        started = True
                        yield delta
            else:
                it = stream.__aiter__()
                while True:
                    try:
                        pending = it.__anext__()
                        delta = await (
                            pending if started else asyncio.wait_for(pending, self._first_token_timeout)
                        )
                    except StopAsyncIteration:
                        break
                    if delta:
                        started = True
                        yield delta
            if started:
                return
            reason = "stream ended with no text"
        except Exception as exc:
            if started:
                raise
            reason = f"{type(exc).__name__}: {exc}"

        if self._fallback is None:
            raise RuntimeError(f"Primary stream failed with no fallback ({reason})")
        logger.warning("Primary voice stream missed (%s), using fallback", reason)
        async for delta in self._fallback.astream_text(messages, **kwargs):
            yield delta
