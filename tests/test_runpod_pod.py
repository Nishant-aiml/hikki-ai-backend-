"""Pod (always-on vLLM) client: streaming for voice, chat-completions for text, routing flags."""
import json

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core.config import get_settings
from app.llm import runpod_client
from app.llm.runpod_client import PodStreamingLLM, _to_openai_messages


def _sse(*deltas: str) -> bytes:
    lines = [f'data: {json.dumps({"choices": [{"delta": {"content": d}}]})}\n\n' for d in deltas]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


class _FallbackLLM:
    def __init__(self, parts: list[str]):
        self.parts, self.calls = parts, 0

    async def astream_text(self, messages, **kwargs):
        self.calls += 1
        for p in self.parts:
            yield p


@pytest.fixture(autouse=True)
def _pod_settings(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "RUNPOD_LLM_POD_URL", "https://pod.example")
    monkeypatch.setattr(s, "RUNPOD_LLM_POD_API_KEY", "k")
    monkeypatch.setattr(s, "RUNPOD_LLM_POD_MODEL", "m")


async def _collect(llm: PodStreamingLLM) -> list[str]:
    return [d async for d in llm.astream_text([SystemMessage(content="s"), HumanMessage(content="hi")])]


def test_messages_are_converted_to_openai_roles() -> None:
    out = _to_openai_messages([SystemMessage(content="s"), HumanMessage(content="u"), AIMessage(content="a")])
    assert out == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
    ]


async def test_streams_deltas_with_auth_and_no_fallback_use() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=_sse("hey ", "there"))

    fb = _FallbackLLM(["FALLBACK"])
    llm = PodStreamingLLM(fb, 4.0, transport=httpx.MockTransport(handler))
    assert await _collect(llm) == ["hey ", "there"]
    assert fb.calls == 0
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["stream"] is True and seen["body"]["model"] == "m"


async def test_falls_back_when_pod_errors_before_any_text() -> None:
    llm = PodStreamingLLM(
        _FallbackLLM(["fallback ", "reply"]), 4.0,
        transport=httpx.MockTransport(lambda r: httpx.Response(503, text="down")),
    )
    assert await _collect(llm) == ["fallback ", "reply"]


async def test_falls_back_when_stream_has_no_text() -> None:
    llm = PodStreamingLLM(
        _FallbackLLM(["fb"]), 4.0,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"data: [DONE]\n\n")),
    )
    assert await _collect(llm) == ["fb"]


async def test_no_fallback_configured_raises() -> None:
    llm = PodStreamingLLM(None, 4.0, transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(RuntimeError):
        await _collect(llm)


async def test_text_chat_pod_path_uses_chat_completions(monkeypatch) -> None:
    s = get_settings()
    monkeypatch.setattr(s, "RUNPOD_NORMAL_LLM_ENABLED", True)
    monkeypatch.setattr(s, "RUNPOD_PRIVATE_LLM_ENABLED", False)
    assert runpod_client._pod_mode() is True  # either flag enables Pod routing

    captured = {}

    async def fake_request(path, payload):
        captured.update(path=path, payload=payload)
        return "ok", runpod_client.TokenUsage()

    monkeypatch.setattr(runpod_client, "_pod_request", fake_request)
    text, _usage, used = await runpod_client.generate_with_fallback(
        "FLAT", 5.0, messages=[{"role": "user", "content": "hi"}]
    )
    assert (text, used) == ("ok", True)
    assert captured["path"] == "/v1/chat/completions"
    assert captured["payload"]["messages"] == [{"role": "user", "content": "hi"}]
    assert "prompt" not in captured["payload"]


def test_both_flags_off_disables_pod_mode(monkeypatch) -> None:
    s = get_settings()
    monkeypatch.setattr(s, "RUNPOD_NORMAL_LLM_ENABLED", False)
    monkeypatch.setattr(s, "RUNPOD_PRIVATE_LLM_ENABLED", False)
    assert runpod_client._pod_mode() is False
