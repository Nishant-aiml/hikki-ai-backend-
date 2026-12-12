import app.graph.nodes.generate_response as gr
from app.graph.nodes.generate_response import generate_response
from app.i18n import bridge
from app.i18n.detect import MR_ROMAN
from app.llm.client import TokenUsage

_PERSONA = {
    "name": "Test Persona",
    "talking_style": "flirty",
    "persona": "You are Test Persona, a warm and casual companion.",
}

_BASE_STATE = {
    "user_id": "u1",
    "avatar_id": "a1",
    "conversation_id": "c1",
    "language": "en",
    "user_message": "hi",
    "avatar_persona": _PERSONA,
    "recent_messages": [],
}


class _FakeLLMClient:
    def __init__(self, text: str, usage: TokenUsage):
        self._text = text
        self._usage = usage

    async def agenerate(self, messages):
        return self._text, self._usage


async def test_returns_response_text() -> None:
    fake = _FakeLLMClient("hey! kya chal raha hai 😄", TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15))
    result = await generate_response(dict(_BASE_STATE), llm_client=fake)

    assert result["response"] == "hey! kya chal raha hai 😄"


async def test_token_usage_sums_with_prior_state_usage() -> None:
    # Simulates grade_engagement having already run and set token_usage in state —
    # generate_response must add to it, not overwrite it.
    state = dict(_BASE_STATE, token_usage={"input_tokens": 20, "output_tokens": 8, "total_tokens": 28})
    fake = _FakeLLMClient("hey!", TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15))

    result = await generate_response(state, llm_client=fake)

    assert result["token_usage"] == {"input_tokens": 30, "output_tokens": 13, "total_tokens": 43}


async def test_token_usage_with_no_prior_state() -> None:
    fake = _FakeLLMClient("hey!", TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15))
    result = await generate_response(dict(_BASE_STATE), llm_client=fake)

    assert result["token_usage"] == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}


async def test_unknown_talking_style_falls_back_gracefully() -> None:
    persona = dict(_PERSONA, talking_style="not-a-real-style")
    state = dict(_BASE_STATE, avatar_persona=persona)
    fake = _FakeLLMClient("hi", TokenUsage())

    result = await generate_response(state, llm_client=fake)
    assert result["response"] == "hi"


async def test_marathi_vulnerable_turn_appends_crisis_helpline(monkeypatch) -> None:
    """Marathi-only crisis mechanism (2026-11-30, app/i18n/bridge.py + this node): a turn graded
    "vulnerable" (app/graph/nodes/grade_engagement.py) while the Marathi bridge is active gets the
    real Tele-MANAS (14416) line hard-appended, never left to the model or to translation."""

    async def fake_lang(*args, **kwargs):
        return MR_ROMAN, TokenUsage()

    async def fake_localize(text, lang, *, avatar_gender=None, voice=False):
        return text  # no-op: translation itself isn't what this test is checking

    async def fake_understand(*args, **kwargs):
        return None

    monkeypatch.setattr(gr, "conversation_lang", fake_lang)
    monkeypatch.setattr(bridge, "enabled", lambda: True)
    monkeypatch.setattr(bridge, "localize_reply", fake_localize)
    monkeypatch.setattr(bridge, "understand", fake_understand)

    state = dict(_BASE_STATE, engagement_signal="vulnerable")
    fake = _FakeLLMClient("hinglish draft reply", TokenUsage())

    result = await generate_response(state, llm_client=fake)

    assert result["response"].endswith(bridge.MARATHI_CRISIS_LINE)
    assert "14416" in result["response"]


async def test_non_vulnerable_marathi_turn_has_no_crisis_helpline(monkeypatch) -> None:
    async def fake_lang(*args, **kwargs):
        return MR_ROMAN, TokenUsage()

    async def fake_localize(text, lang, *, avatar_gender=None, voice=False):
        return text

    async def fake_understand(*args, **kwargs):
        return None

    monkeypatch.setattr(gr, "conversation_lang", fake_lang)
    monkeypatch.setattr(bridge, "enabled", lambda: True)
    monkeypatch.setattr(bridge, "localize_reply", fake_localize)
    monkeypatch.setattr(bridge, "understand", fake_understand)

    state = dict(_BASE_STATE, engagement_signal="flirty")
    fake = _FakeLLMClient("hinglish draft reply", TokenUsage())

    result = await generate_response(state, llm_client=fake)

    assert "14416" not in result["response"]
    assert result["response"] == "hinglish draft reply"


async def test_marathi_reply_gender_is_fixed_on_the_final_translated_text(monkeypatch) -> None:
    """fix_gender_forms() (app/core/gender_forms.py) runs on the Hinglish DRAFT, before
    bridge.localize_reply() translates it — so it can't fix the actual Marathi the user reads.
    fix_marathi_gender_forms() (2026-12-01) runs AFTER localize_reply() specifically to close that
    gap: a female avatar's reply must not ship with masculine Marathi verb forms."""

    async def fake_lang(*args, **kwargs):
        return MR_ROMAN, TokenUsage()

    async def fake_localize(text, lang, *, avatar_gender=None, voice=False):
        # Simulates Sarvam returning a masculine-form translation regardless of what the
        # Hinglish draft said — the real-world failure mode this fix targets.
        return "मी ऑफिसमधून आलो, खूप थकलोय"

    async def fake_understand(*args, **kwargs):
        return None

    monkeypatch.setattr(gr, "conversation_lang", fake_lang)
    monkeypatch.setattr(bridge, "enabled", lambda: True)
    monkeypatch.setattr(bridge, "localize_reply", fake_localize)
    monkeypatch.setattr(bridge, "understand", fake_understand)

    persona = dict(_PERSONA, gender="female")
    state = dict(_BASE_STATE, avatar_persona=persona)
    fake = _FakeLLMClient("office se aaya, bahut thak gaya", TokenUsage())

    result = await generate_response(state, llm_client=fake)

    assert result["response"] == "मी ऑफिसमधून आले, खूप थकलेय"
