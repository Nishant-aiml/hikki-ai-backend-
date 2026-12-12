"""generate_from_messages: the Pod plain-text helper used by the proactive follow-up writer."""
import asyncio

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import get_settings
from app.llm import runpod_client
from app.llm.client import TokenUsage

MSGS = [SystemMessage(content="s"), HumanMessage(content="reach out first")]


def _pod_on(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "RUNPOD_NORMAL_LLM_ENABLED", True)
    monkeypatch.setattr(s, "RUNPOD_LLM_POD_URL", "https://pod.example")


async def test_returns_pod_text_when_available(monkeypatch) -> None:
    _pod_on(monkeypatch)
    seen = {}

    async def fake(messages, max_tokens):
        seen["messages"] = messages
        return "hey, how did the interview go?", TokenUsage(output_tokens=7)

    monkeypatch.setattr(runpod_client, "_pod_chat_complete", fake)
    text, usage = await runpod_client.generate_from_messages(MSGS, 5.0)
    assert text == "hey, how did the interview go?" and usage.output_tokens == 7
    assert seen["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "reach out first"}]


async def test_none_when_pod_mode_off(monkeypatch) -> None:
    s = get_settings()
    monkeypatch.setattr(s, "RUNPOD_NORMAL_LLM_ENABLED", False)
    monkeypatch.setattr(s, "RUNPOD_PRIVATE_LLM_ENABLED", False)
    text, _ = await runpod_client.generate_from_messages(MSGS, 5.0)
    assert text is None


async def test_none_on_error_and_on_timeout_never_raises(monkeypatch) -> None:
    _pod_on(monkeypatch)

    async def boom(messages, max_tokens):
        raise RuntimeError("pod down")

    async def slow(messages, max_tokens):
        await asyncio.sleep(1)
        return "late", TokenUsage()

    monkeypatch.setattr(runpod_client, "_pod_chat_complete", boom)
    assert (await runpod_client.generate_from_messages(MSGS, 5.0))[0] is None
    monkeypatch.setattr(runpod_client, "_pod_chat_complete", slow)
    assert (await runpod_client.generate_from_messages(MSGS, 0.05))[0] is None
