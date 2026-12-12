"""Direct RunPod HTTP client for the self-hosted private-chat LLM (2026-10-02).

NOT a LangChain BaseChatModel, deliberately — this worker only takes a flat "prompt" string
and returns plain text_completion-shaped output (confirmed via a real live call, see
docs/runpod-integration-notes.txt and scripts/try_runpod_chat.py), not a messages array, and
has no tool-calling/structured-output support. Used ONLY for private-mode's plain persona
reply (app/graph/nodes/generate_response.py) — grade_engagement.py/detect_image_intent.py
stay on client_for_turn's Groq/Gemini model regardless of RUNPOD_PRIVATE_LLM_ENABLED, since
those need structured output this endpoint genuinely cannot do.

Design (RunPod is tried FIRST every private turn, not "starts on Groq, switches to RunPod"):
  - generate_with_fallback() races a RunPod call against RUNPOD_LLM_TIMEOUT_SECONDS. On a
    real reply, returns it. On timeout/error, returns (None, False) and the CALLER
    (generate_response.py) falls back to its own normal client for that turn only.
  - A timed-out call is NOT cancelled (asyncio.shield) — it keeps running as a tracked
    background task so the worker finishes warming for the NEXT turn instead of the attempt
    being wasted.
  - fire_warm_up() is a cheap (max_tokens=1), best-effort ping fired when a user enters
    private mode (POST .../private-session, app/api/routes/conversations.py) — a head start
    on cold-start latency before their first real message even arrives. Purely an
    optimization; private chat works identically (just slower on message 1) if this is never
    called or the endpoint is unconfigured.
"""
import asyncio
import json
import logging
import re
import time

import httpx

from app.core.config import get_settings
from app.llm.client import LLMClient, TokenUsage, _extract_text

logger = logging.getLogger("app.llm.runpod")

RUNPOD_BASE = "https://api.runpod.ai/v2"
POLL_INTERVAL_SECONDS = 3

# Strong references for fire-and-forget tasks (warm-up pings, timed-out-but-still-running
# replies) so they aren't garbage-collected mid-flight — same pattern as
# app/api/websockets/voice_ws.py's turn-persistence background tasks.
_background_tasks: set[asyncio.Task] = set()
_shared_pod_client: httpx.AsyncClient | None = None


def _get_pod_client() -> httpx.AsyncClient:
    """Shared keep-alive HTTP client for RunPod Pod calls so TCP+TLS handshakes are reused across turns."""
    global _shared_pod_client
    if _shared_pod_client is None or _shared_pod_client.is_closed:
        _shared_pod_client = httpx.AsyncClient(
            timeout=httpx.Timeout(100.0, connect=5.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
    return _shared_pod_client


async def warm_runpod_pod() -> None:
    """Best-effort TCP+TLS keep-alive warm-up for the RunPod Pod so the first turn avoids a cold handshake."""
    s = get_settings()
    if not s.RUNPOD_LLM_POD_URL:
        return
    headers = {"Authorization": f"Bearer {s.RUNPOD_LLM_POD_API_KEY}"} if s.RUNPOD_LLM_POD_API_KEY else {}
    try:
        await _get_pod_client().get(f"{s.RUNPOD_LLM_POD_URL.rstrip('/')}/v1/models", headers=headers, timeout=5.0)
    except Exception:
        pass


def _track_background(task: asyncio.Task, label: str) -> None:
    _background_tasks.add(task)

    def _on_done(t: asyncio.Task) -> None:
        _background_tasks.discard(t)
        if t.cancelled():
            return
        exc = t.exception()
        if exc:
            logger.warning("%s finished in background with an error: %s", label, exc)
        else:
            logger.info("%s finished in the background.", label)

    task.add_done_callback(_on_done)


# Matches a trailing "User" or "User:" (with/without preceding newline/whitespace), with or
# without the colon, anchored at the END of the string — real live call (2026-10-02) showed the
# `stop=["User:"]` input param does NOT reliably suppress this: the model drifted into writing
# the next conversational turn and generation ended at a token boundary mid-way through "User:"
# (e.g. "...going?\nUser" — no colon), so the server-side stop string never fully matched. Raw
# completion models (this is NOT a chat-tuned endpoint) do this naturally since nothing stops
# them "staying in character" the way a chat-completions API's turn structure would — can't be
# fully trusted to the server-side stop param alone, so this is a client-side safety net on top,
# same philosophy as app/core/chunking.py's as_readable_text() being a floor regardless of why a
# model emits something it shouldn't.
_TRAILING_NEXT_TURN_RE = re.compile(r"\s*\n?\s*User:?\s*$")

# Raw completion models also echo the prompt's own scaffolding back into the reply (seen live
# 2026-10-04: "--- Conversation so far ---", "// user input here", "// end of user input", a
# stray leading ":" or ">" before the "//"). Everything from the first such line onward is
# scaffold, never reply text, so cut there rather than trying to strip each marker individually.
_SCAFFOLD_LINE_RE = re.compile(
    r"(?im)^[\s:>\-\*]*(?://|---|user\s*:|user input|end of |conversation so far|\(?system\)?\s*:).*$"
)


_STRAY_TAG_RE = re.compile(r"</?\s*(?:assistant|user|system|s)\s*>|<\|(?:eot_id|end_of_text|im_end|im_start)\|>", re.I)


# A parenthesised stage note a model sometimes appends ("(Note: You are now texting in Marathi.)",
# seen live 2026-10-22). Never part of the message.
_META_NOTE_RE = re.compile(r"\s*\((?:note|nb|translation|translated|english)\b[^)]*\)", re.I)


def _strip_runaway_continuation(text: str) -> str:
    # The raw ChatML path sometimes ends a reply with a literal "</assistant>" (seen live,
    # 2026-10-14) - a format artifact, never part of the message.
    text = _STRAY_TAG_RE.sub("", text)
    text = _META_NOTE_RE.sub("", text)
    match = _SCAFFOLD_LINE_RE.search(text)
    if match:
        text = text[: match.start()]
    return _TRAILING_NEXT_TURN_RE.sub("", text).rstrip()


def _extract_text_and_usage(data: dict) -> tuple[str | None, TokenUsage]:
    """Defensive parser for this endpoint's real confirmed shape — `output` is a LIST whose
    first element IS a full vLLM/OpenAI text_completion response object
    (`choices[0].text`, `usage.{prompt,completion,total}_tokens`), not the text directly.
    Kept permissive (several shapes tried) rather than asserting the exact one, same reasoning
    as app/llm/client.py's _extract_text — a worker/template change shouldn't hard-crash a
    chat turn. Returns (None, zero-usage) rather than raising when nothing matches, so the
    caller can decide how to handle/report it."""
    output = data.get("output")
    usage = TokenUsage()
    if output is None:
        return None, usage

    candidate: dict | None = None
    if isinstance(output, list) and output and isinstance(output[0], dict):
        candidate = output[0]
    elif isinstance(output, dict):
        candidate = output
    elif isinstance(output, str):
        return output, usage
    elif isinstance(output, list) and output and isinstance(output[0], str):
        return output[0], usage

    if candidate is None:
        return None, usage

    raw_usage = candidate.get("usage")
    if isinstance(raw_usage, dict):
        usage = TokenUsage(
            input_tokens=raw_usage.get("prompt_tokens", 0) or 0,
            output_tokens=raw_usage.get("completion_tokens", 0) or 0,
            total_tokens=raw_usage.get("total_tokens", 0) or 0,
        )

    choices = candidate.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        c0 = choices[0]
        value = c0.get("text")
        if isinstance(value, str):
            return value, usage
        message = c0.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"], usage

    for key in ("text", "generated_text", "response", "result"):
        value = candidate.get(key)
        if isinstance(value, str):
            return value, usage

    return None, usage


async def _submit_and_poll(
    endpoint_id: str, api_key: str, prompt: str, max_tokens: int, max_wait_seconds: float
) -> tuple[str, TokenUsage]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=30) as client:
        # /run (async submit, returns immediately) — NOT /runsync, which held the connection
        # open past a client timeout in a real test against this exact endpoint (cold start).
        #
        # Generation params MUST be nested under "sampling_params" — this endpoint is RunPod's
        # official vLLM worker image, which silently ignores a flat top-level "max_tokens"/
        # "stop"/"temperature" and falls back to its own internal default (confirmed live,
        # 2026-10-02: a flat max_tokens=200 produced exactly 16 completion_tokens every time;
        # nesting under sampling_params produced exactly the requested count, verified twice at
        # two different values). Getting this flat was the root cause of every reply being cut
        # off mid-sentence/mid-word.
        #
        # stop=["User:", f"{avatar_name}:", "\n\n"] is a best-effort nudge, NOT fully trusted —
        # a live test with this exact nesting still let one reply run past 80 tokens without any
        # stop phrase firing. _strip_runaway_continuation() below is the real backstop for the
        # "User:" case specifically; there is currently no backstop for a reply that's simply
        # longer/more rambling than this app's established short WhatsApp-style house style
        # (see TEXT_CHUNKING_ADDENDUM in app/graph/persona_prompt.py) — this is a raw completion
        # model with no chat template, not a chat-tuned one, and it shows.
        r = await client.post(
            f"{RUNPOD_BASE}/{endpoint_id}/run",
            headers=headers,
            json={
                "input": {
                    "prompt": prompt,
                    "sampling_params": {"max_tokens": max_tokens, "temperature": 0.8, "stop": ["<|im_end|>", "<|im_start|>"]},
                }
            },
        )
        r.raise_for_status()
        data = r.json()

        # Poll on anything that isn't COMPLETED yet, not just IN_QUEUE — a real run can come
        # back IN_PROGRESS instead (docs/runpod-integration-notes.txt §1).
        waited = 0.0
        while data.get("status") not in (None, "COMPLETED", "FAILED", "CANCELLED"):
            if waited >= max_wait_seconds:
                raise RuntimeError(
                    f"RunPod job {data.get('id')} exceeded {max_wait_seconds}s (status={data.get('status')})"
                )
            await asyncio.sleep(POLL_INTERVAL_SECONDS)
            waited += POLL_INTERVAL_SECONDS
            poll = await client.get(f"{RUNPOD_BASE}/{endpoint_id}/status/{data['id']}", headers=headers, timeout=15)
            poll.raise_for_status()
            data = poll.json()

    if data.get("status") in ("FAILED", "CANCELLED"):
        raise RuntimeError(f"RunPod job {data.get('status')}: {data.get('error', data)}")

    text, usage = _extract_text_and_usage(data)
    if text is None:
        raise RuntimeError(f"Could not find reply text in RunPod response: {json.dumps(data)[:500]}")
    return _strip_runaway_continuation(text.strip()), usage


def _top_p_param() -> dict:
    top_p = get_settings().RUNPOD_LLM_POD_TOP_P
    return {"top_p": top_p} if top_p is not None else {}


async def _pod_request(path: str, payload: dict) -> tuple[str, TokenUsage]:
    """One request/response against the Pod's vLLM OpenAI-compatible server. Generation params
    are flat in `payload` — the "sampling_params" nesting is a quirk of RunPod's Serverless
    worker wrapper only, not of vLLM's own OpenAI server."""
    settings = get_settings()
    # RunPod's HTTP proxy (Cloudflare) drops connections silent for >100s, so never wait longer.
    timeout = min(settings.RUNPOD_LLM_MAX_WAIT_SECONDS, 100.0)
    headers = {"Content-Type": "application/json"}
    if settings.RUNPOD_LLM_POD_API_KEY:
        headers["Authorization"] = f"Bearer {settings.RUNPOD_LLM_POD_API_KEY}"
    client = _get_pod_client()
    r = await client.post(
        f"{settings.RUNPOD_LLM_POD_URL.rstrip('/')}{path}",
        headers=headers,
        json={"model": settings.RUNPOD_LLM_POD_MODEL, "cache_prompt": True, **payload},
        timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    text, usage = _extract_text_and_usage({"output": [data]})
    if text is None:
        raise RuntimeError(f"Could not find reply text in Pod response: {json.dumps(data)[:500]}")
    return _strip_runaway_continuation(text.strip()), usage


async def _pod_chat_complete(messages: list[dict], max_tokens: int) -> tuple[str, TokenUsage]:
    """Preferred Pod path: /v1/chat/completions with a plain role/content messages list, so vLLM
    applies the model's OWN chat template (Llama-3 for Lexi). This app never writes any
    model-specific turn markers on this path, which is why a different model can be swapped in
    on the Pod without touching app code. Found live (2026-10-13): sending a hand-built ChatML
    string through /v1/completions instead made Lexi drift into repetition loops, because ChatML
    is not what it was trained on."""
    return await _pod_request(
        "/v1/chat/completions",
        {
            "messages": _merge_same_role(messages),
            "max_tokens": max_tokens,
            "temperature": get_settings().RUNPOD_LLM_POD_TEMPERATURE,
            **_top_p_param(),
        },
    )


async def _pod_complete(prompt: str, max_tokens: int) -> tuple[str, TokenUsage]:
    """Raw-prompt Pod path (/v1/completions), only used if a caller supplies no `messages`. The
    prompt must already carry whatever turn markers the served model expects."""
    return await _pod_request(
        "/v1/completions",
        {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": get_settings().RUNPOD_LLM_POD_TEMPERATURE,
            **_top_p_param(),
            "stop": ["<|im_end|>", "<|im_start|>"],
        },
    )


def _enabled() -> bool:
    """Either mode's RunPod routing flag is on (private chat and/or normal chat)."""
    s = get_settings()
    return bool(s.RUNPOD_PRIVATE_LLM_ENABLED or s.RUNPOD_NORMAL_LLM_ENABLED)


def _pod_mode(force: bool = False) -> bool:
    settings = get_settings()
    return bool((force or _enabled()) and settings.RUNPOD_LLM_POD_URL)


def _endpoint_and_key(force: bool = False) -> tuple[str, str] | None:
    settings = get_settings()
    if not force and not _enabled():
        return None
    endpoint_id = settings.RUNPOD_LLM_ENDPOINT_ID
    api_key = settings.RUNPOD_LLM_API_KEY or settings.RUNPOD_API_KEY
    if not endpoint_id or not api_key:
        return None
    return endpoint_id, api_key


def fire_warm_up() -> None:
    """Best-effort, fire-and-forget — call when a user enters private mode, before their first
    real message arrives. Never raises and never blocks the caller; a disabled/unconfigured
    endpoint is silently a no-op, same as this never being called at all. Also a no-op in Pod
    mode: an always-on Pod has nothing to warm."""
    if _pod_mode():
        return
    resolved = _endpoint_and_key()
    if resolved is None:
        return
    endpoint_id, api_key = resolved
    settings = get_settings()

    async def _run() -> None:
        await _submit_and_poll(
            endpoint_id, api_key, "Hello", max_tokens=1, max_wait_seconds=settings.RUNPOD_LLM_MAX_WAIT_SECONDS
        )

    _track_background(asyncio.create_task(_run()), "RunPod warm-up")


async def generate_with_fallback(
    prompt: str, timeout_seconds: float, messages: list[dict] | None = None
) -> tuple[str | None, TokenUsage, bool]:
    """`prompt` is the flat string the Serverless worker takes. `messages` (OpenAI-style
    [{"role", "content"}, ...]) is what Pod mode sends to /v1/chat/completions instead, so the
    model's own template is applied server-side; Serverless ignores it. Pass both.
    """
    return await _generate_runpod(prompt, timeout_seconds, messages=messages, force=False)


async def generate_runpod_fallback(
    prompt: str, timeout_seconds: float, messages: list[dict] | None = None
) -> tuple[str | None, TokenUsage, bool]:
    """Call RunPod as a fallback (even when RUNPOD_NORMAL_LLM_ENABLED=false) if configured."""
    return await _generate_runpod(prompt, timeout_seconds, messages=messages, force=True)


async def _generate_runpod(
    prompt: str, timeout_seconds: float, messages: list[dict] | None = None, force: bool = False
) -> tuple[str | None, TokenUsage, bool]:
    settings = get_settings()
    pod_active = _pod_mode(force=force)
    if pod_active:
        if messages and settings.RUNPOD_LLM_POD_API == "chat":
            task = asyncio.create_task(_pod_chat_complete(messages, settings.RUNPOD_LLM_MAX_TOKENS))
        else:
            task = asyncio.create_task(_pod_complete(prompt, settings.RUNPOD_LLM_MAX_TOKENS))
    else:
        resolved = _endpoint_and_key(force=force)
        if resolved is None:
            return None, TokenUsage(), False
        endpoint_id, api_key = resolved
        task = asyncio.create_task(
            _submit_and_poll(
                endpoint_id, api_key, prompt, settings.RUNPOD_LLM_MAX_TOKENS, settings.RUNPOD_LLM_MAX_WAIT_SECONDS
            )
        )
    started = time.monotonic()
    mode = "pod" if pod_active else "serverless"
    try:
        text, usage = await asyncio.wait_for(asyncio.shield(task), timeout=timeout_seconds)
        logger.info(
            "RunPod LLM reply OK (%s) in %.2fs, output_tokens=%d, chars=%d",
            mode, time.monotonic() - started, usage.output_tokens, len(text or ""),
        )
        return text, usage, True
    except asyncio.TimeoutError:
        logger.warning(
            "RunPod LLM (%s) did not answer within %.1fs, using fallback provider for this turn",
            mode, timeout_seconds,
        )
        _track_background(task, "RunPod reply (timed out, using fallback this turn)")
        return None, TokenUsage(), False
    except Exception as e:
        logger.warning("RunPod LLM (%s) call failed, using fallback provider for this turn: %s: %s",
                       mode, type(e).__name__, e)
        return None, TokenUsage(), False


# --- Streaming (voice) -----------------------------------------------------------------------
# The Sarvam voice pipeline (app/voice/sarvam_session.py) feeds each token delta straight into
# TTS as it arrives, so it needs a STREAMING reply, unlike private text chat's one-shot call
# above. This is a drop-in for LLMClient.astream_text() against the always-on Pod's vLLM server
# (SSE over /v1/chat/completions).


def _merge_same_role(messages: list[dict]) -> list[dict]:
    """Merge back-to-back messages from the same role into one (joined by a newline).

    Strict chat templates (Mistral's, among others) raise an error unless roles alternate, and
    this app's history legitimately contains consecutive user messages (a user sending two texts
    before the companion replies). Harmless for templates that don't care. The leading system
    message stays separate."""
    merged: list[dict] = []
    for m in messages:
        if merged and merged[-1]["role"] == m["role"] and m["role"] != "system":
            merged[-1] = {**merged[-1], "content": merged[-1]["content"] + chr(10) + m["content"]}
        else:
            merged.append(dict(m))
    # Gemma's template (and some others) also insist the first non-system message is from the user.
    # A voice call's history starts with the avatar's own greeting, which the opening instruction
    # that triggered it never stores, so the first real request was rejected with a 400 on Gemma
    # 3 (found live 2026-10-25). A neutral placeholder turn in front keeps the order valid.
    first_chat = next((i for i, m in enumerate(merged) if m["role"] != "system"), None)
    if first_chat is not None and merged[first_chat]["role"] == "assistant":
        merged.insert(first_chat, {"role": "user", "content": "(conversation started)"})
    return merged


def _to_openai_messages(messages: list) -> list[dict]:
    """LangChain SystemMessage/HumanMessage/AIMessage -> OpenAI-style role/content dicts."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    out: list[dict] = []
    for m in messages:
        content = m.content if isinstance(m.content, str) else _extract_text(m.content)
        out.append({"role": role_map.get(getattr(m, "type", ""), "user"), "content": content})
    return _merge_same_role(out)


class PodStreamingLLM:
    """Streams a reply from the Pod. If the stream fails to deliver its FIRST text within
    first_token_timeout (or errors/returns nothing before any text), that one turn falls back to
    `fallback`. Once text has started flowing it is committed to: switching providers mid-reply
    would restart or duplicate audio on a live call, so a later failure propagates to the caller
    (which already speaks a short apology instead of going silent)."""

    def __init__(self, fallback: LLMClient | None, first_token_timeout: float, transport: httpx.AsyncBaseTransport | None = None):
        self._fallback = fallback
        self._first_token_timeout = first_token_timeout
        self._transport = transport  # tests only

    async def astream_text(self, messages: list, **kwargs):
        started = False
        t0 = time.monotonic()
        try:
            async for delta in self._stream(messages):
                if not started:
                    logger.info("RunPod voice stream: first token after %.2fs", time.monotonic() - t0)
                started = True
                yield delta
            if started:
                logger.info("RunPod voice stream: finished in %.2fs", time.monotonic() - t0)
                return
            reason = "stream ended with no text"
        except Exception as e:
            if started:
                raise
            reason = f"{type(e).__name__}: {e}"

        if self._fallback is None:
            raise RuntimeError(f"Pod stream produced no reply and no fallback is configured ({reason})")
        logger.warning("Pod voice stream missed (%s), falling back for this turn", reason)
        async for delta in self._fallback.astream_text(messages, **kwargs):
            yield delta

    async def _stream(self, messages: list):
        s = get_settings()
        headers = {"Content-Type": "application/json"}
        if s.RUNPOD_LLM_POD_API_KEY:
            headers["Authorization"] = f"Bearer {s.RUNPOD_LLM_POD_API_KEY}"
        openai_msgs = _to_openai_messages(messages)
        if len(openai_msgs) > 15:
            sys_msgs = [m for m in openai_msgs if m["role"] == "system"]
            convo = [m for m in openai_msgs if m["role"] != "system"][-14:]
            if convo and convo[0]["role"] == "assistant":
                convo.insert(0, {"role": "user", "content": "(conversation started)"})
            openai_msgs = sys_msgs + convo
        payload = {
            "model": s.RUNPOD_LLM_POD_MODEL,
            "messages": openai_msgs,
            "max_tokens": min(s.RUNPOD_LLM_MAX_TOKENS, 140),
            "temperature": s.RUNPOD_LLM_POD_TEMPERATURE,
            "cache_prompt": True,
            **_top_p_param(),
            "stream": True,
        }
        started = False
        url = f"{s.RUNPOD_LLM_POD_URL.rstrip('/')}/v1/chat/completions"
        stream_timeout = httpx.Timeout(30.0, connect=5.0)
        if self._transport is not None:
            async with httpx.AsyncClient(timeout=stream_timeout, transport=self._transport) as client:
                async with client.stream("POST", url, headers=headers, json=payload) as r:
                    r.raise_for_status()
                    lines = r.aiter_lines().__aiter__()
                    while True:
                        try:
                            pending = lines.__anext__()
                            line = await (pending if started else asyncio.wait_for(pending, self._first_token_timeout))
                        except StopAsyncIteration:
                            return
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            return
                        try:
                            delta = json.loads(data)["choices"][0]["delta"].get("content")
                        except (ValueError, KeyError, IndexError):
                            continue
                        if delta:
                            started = True
                            yield delta
            return

        client = _get_pod_client()
        async with client.stream("POST", url, headers=headers, json=payload, timeout=stream_timeout) as r:
            r.raise_for_status()
            lines = r.aiter_lines().__aiter__()
            while True:
                try:
                    pending = lines.__anext__()
                    # Only the wait for the FIRST text is bounded; after that, tokens flow.
                    line = await (pending if started else asyncio.wait_for(pending, self._first_token_timeout))
                except StopAsyncIteration:
                    return
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    delta = json.loads(data)["choices"][0]["delta"].get("content")
                except (ValueError, KeyError, IndexError):
                    continue
                if delta:
                    started = True
                    yield delta


# --- Structured output (side calls) ------------------------------------------------------------
# grade_engagement / detect_image_intent / detect_notable_event / private-fact extraction call
# `agenerate_structured(messages, Schema)`. This is a drop-in for that method against the Pod,
# using vLLM's `response_format: json_schema` (guided decoding), so the server guarantees valid
# JSON for the schema - no tool-calling flags needed on the Pod. Selected with
# SIDE_LLM_PROVIDER=runpod (see client_for_side_call in app/llm/client.py).


class PodStructuredLLM:
    """Pod-backed structured side calls. ANY miss (timeout, HTTP error, bad/invalid JSON) falls
    back to `fallback` for that one call, so a Pod problem degrades to the previous behavior
    instead of failing grading/detection (these run before the reply is written)."""

    def __init__(
        self,
        fallback: LLMClient | None,
        timeout_seconds: float,
        temperature: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._fallback = fallback
        self._timeout = timeout_seconds
        self._temperature = temperature
        self._transport = transport  # tests only

    async def agenerate_structured(self, messages: list, schema):
        try:
            return await self._call(messages, schema)
        except Exception as e:
            if self._fallback is None:
                raise
            logger.warning(
                "Pod structured call for %s missed (%s: %s), using fallback for this call",
                schema.__name__, type(e).__name__, e,
            )
            return await self._fallback.agenerate_structured(messages, schema)

    async def agenerate(self, messages: list, **kwargs):
        if self._fallback is None:
            raise RuntimeError("PodStructuredLLM only does structured output and has no fallback")
        return await self._fallback.agenerate(messages, **kwargs)

    async def astream_text(self, messages: list, **kwargs):
        if self._fallback is None:
            raise RuntimeError("PodStructuredLLM only does structured output and has no fallback")
        async for delta in self._fallback.astream_text(messages, **kwargs):
            yield delta

    async def _call(self, messages: list, schema):
        s = get_settings()
        headers = {"Content-Type": "application/json"}
        if s.RUNPOD_LLM_POD_API_KEY:
            headers["Authorization"] = f"Bearer {s.RUNPOD_LLM_POD_API_KEY}"
        payload = {
            "model": s.RUNPOD_LLM_POD_MODEL,
            "messages": _to_openai_messages(messages),
            "temperature": self._temperature,
            "max_tokens": 400,
            "cache_prompt": True,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
            },
        }
        started = time.monotonic()
        url = f"{s.RUNPOD_LLM_POD_URL.rstrip('/')}/v1/chat/completions"
        if self._transport is not None:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
                r = await client.post(url, headers=headers, json=payload)
                r.raise_for_status()
                data = r.json()
        else:
            client = _get_pod_client()
            r = await client.post(url, headers=headers, json=payload, timeout=self._timeout)
            r.raise_for_status()
            data = r.json()
        content = data["choices"][0]["message"]["content"]
        parsed = schema.model_validate_json(content)  # raises on invalid -> fallback
        raw = data.get("usage") or {}
        usage = TokenUsage(
            input_tokens=raw.get("prompt_tokens", 0) or 0,
            output_tokens=raw.get("completion_tokens", 0) or 0,
            total_tokens=raw.get("total_tokens", 0) or 0,
        )
        logger.info(
            "Pod structured %s OK in %.2fs (out_tokens=%d)", schema.__name__, time.monotonic() - started,
            usage.output_tokens,
        )
        return parsed, usage


async def generate_from_messages(messages: list, timeout_seconds: float) -> tuple[str | None, TokenUsage]:
    """One-shot plain-text reply from the Pod for a caller that already has LangChain messages
    (e.g. the proactive follow-up writer). Pod mode only - Serverless needs the flat ChatML prompt
    string this has no model-specific way to build, so it returns (None, zero usage) there too.
    Never raises: any miss (not configured, timeout, HTTP error, empty reply) returns None and the
    caller uses its normal client."""
    if not _pod_mode():
        return None, TokenUsage()
    started = time.monotonic()
    try:
        text, usage = await asyncio.wait_for(
            _pod_chat_complete(_to_openai_messages(messages), get_settings().RUNPOD_LLM_MAX_TOKENS),
            timeout=timeout_seconds,
        )
    except Exception as e:
        logger.warning("RunPod LLM (pod) plain reply missed, caller will use its normal client: %s: %s",
                       type(e).__name__, e)
        return None, TokenUsage()
    if not text:
        return None, TokenUsage()
    logger.info("RunPod LLM plain reply OK (pod) in %.2fs, output_tokens=%d", time.monotonic() - started,
                usage.output_tokens)
    return text, usage
