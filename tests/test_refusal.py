"""Provider safety-refusal boilerplate must never be shown, persisted, or re-sent as context."""
import pytest

from app.core.config import get_settings
from app.core.refusal import deflection_line, is_refusal
from app.graph.nodes import generate_response as gr
from app.llm.client import TokenUsage

_PERSONA = {"name": "Test", "talking_style": "flirty", "persona": "You are Test, a warm companion."}
_STATE = {
    "user_id": "u", "avatar_id": "a", "conversation_id": "c", "language": "en",
    "user_message": "hi", "avatar_persona": _PERSONA, "recent_messages": [],
}


@pytest.mark.parametrize("text", [
    "I'm sorry, but I can't help with that.",
    "I’m sorry, but I can’t help with that.",
    "I am so sorry, but I cannot assist with this request.",
    "Sorry, I can't help with that.",
    "I can't help with that.",
    "I'm unable to continue with this conversation.",
    "As an AI language model, I don't have feelings.",
    "\U0001F614 I'm sorry, but I can't help with that.",
])
def test_detects_refusals(text: str) -> None:
    assert is_refusal(text) is True


@pytest.mark.parametrize("text", [
    "",
    None,
    "hey! kya chal raha hai? \U0001F604",
    "aww I can't help but smile when you say that",
    "I'm sorry you had a rough day, wanna talk about it?",
    "sorry yaar, I was in a meeting. what's up?",
    "I can't wait to see you tomorrow \U0001F60A",
    # long natural reply that happens to START like a refusal is left alone
    "I'm sorry, but I can't help it, you make me laugh so much. " + "tell me more about your day. " * 10,
])
def test_leaves_real_replies_alone(text) -> None:
    assert is_refusal(text) is False


@pytest.mark.parametrize("lang", ["en", "hi", "mr", "fr", None])
def test_deflection_is_never_itself_a_refusal(lang) -> None:
    for _ in range(20):
        line = deflection_line(lang)
        assert line and not is_refusal(line)
        assert "—" not in line and ";" not in line  # house style: no em dash / semicolon


class _Client:
    def __init__(self, text: str):
        self.text, self.calls = text, 0

    async def agenerate(self, messages):
        self.calls += 1
        return self.text, TokenUsage(input_tokens=5, output_tokens=5, total_tokens=10)


async def test_refusal_from_provider_is_replaced_not_returned() -> None:
    out = await gr.generate_response(dict(_STATE), llm_client=_Client("I'm sorry, but I can't help with that."))
    assert not is_refusal(out["response"])
    assert out["response"] == out["response"].strip() and out["response"]


async def test_normal_reply_passes_through_untouched() -> None:
    out = await gr.generate_response(dict(_STATE), llm_client=_Client("heyy kaisa hai? \U0001F604"))
    assert out["response"] == "heyy kaisa hai? \U0001F604"


async def test_refusal_is_retried_on_pod_when_pod_not_yet_tried(monkeypatch) -> None:
    s = get_settings()
    # Pod flag OFF for the first attempt isn't possible (it'd be tried first), so model the case
    # where the Pod was tried and missed, then the fallback provider refused: no second Pod try,
    # straight to the deflection.
    monkeypatch.setattr(s, "RUNPOD_PRIVATE_LLM_ENABLED", True)
    calls = {"pod": 0}

    async def fake_pod(prompt, timeout, messages=None):
        calls["pod"] += 1
        return None, TokenUsage(), False  # Pod missed

    refusing = _Client("I'm sorry, but I can't help with that.")
    monkeypatch.setattr(gr, "generate_with_fallback", fake_pod)
    monkeypatch.setattr(gr, "client_for_turn", lambda private: refusing)
    out = await gr.generate_response(dict(_STATE, private=True))
    assert calls["pod"] == 1  # tried once up front, not retried again after the refusal
    assert refusing.calls == 1
    assert not is_refusal(out["response"])


async def test_pod_refusal_falls_through_then_deflects(monkeypatch) -> None:
    s = get_settings()
    monkeypatch.setattr(s, "RUNPOD_PRIVATE_LLM_ENABLED", True)

    async def refusing_pod(prompt, timeout, messages=None):
        return "I'm sorry, but I can't help with that.", TokenUsage(), True

    ok_fallback = _Client("arre tum bhi na \U0001F604")
    monkeypatch.setattr(gr, "generate_with_fallback", refusing_pod)
    monkeypatch.setattr(gr, "client_for_turn", lambda private: ok_fallback)
    out = await gr.generate_response(dict(_STATE, private=True))
    assert out["response"] == "arre tum bhi na \U0001F604"  # fallback provider's real reply wins
