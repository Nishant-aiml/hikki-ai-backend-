from contextlib import asynccontextmanager
from types import SimpleNamespace

from app.graph.nodes import detect_image_intent as node
from app.graph.persona_prompt import build_system_prompt
from app.llm.client import TokenUsage
from app.services import media_quota

_PERSONA = {"name": "Test", "talking_style": "flirty", "persona": "You are Test.", "gender": "female"}

_STATE = {
    "user_id": "5153bfbb-889a-4f69-a96f-00a5915c401a",
    "avatar_id": "a1",
    "conversation_id": "c1",
    "language": "hi",
    "user_message": "send me a pic",
    "avatar_persona": _PERSONA,
    "recent_messages": [],
    "private": False,
}


def test_decline_section_only_when_quota_exceeded() -> None:
    normal = build_system_prompt(_PERSONA, "hi")
    declined = build_system_prompt(_PERSONA, "hi", image_quota_exceeded=True)
    assert "You can't send a photo right now" not in normal
    assert "You can't send a photo right now" in declined
    # The decline must never be combined with the "you are sending one now" instruction.
    assert "About the photo you're about to send" not in declined


def test_decline_wins_over_image_intent() -> None:
    prompt = build_system_prompt(_PERSONA, "hi", image_intent=True, image_quota_exceeded=True)
    assert "You can't send a photo right now" in prompt
    assert "About the photo you're about to send" not in prompt


class _FakeClient:
    async def agenerate_structured(self, messages, schema):
        return schema(wants_image=True, image_prompt="a selfie at a cafe"), TokenUsage()


class _FakeDb:
    async def get(self, *_args):
        return None


@asynccontextmanager
async def _fake_session():
    yield _FakeDb()


def _patch(monkeypatch) -> None:
    settings = SimpleNamespace(IMAGE_GENERATION_ENABLED=True, IMAGE_PENDING_STALE_AFTER_SECONDS=600)
    monkeypatch.setattr(node, "get_settings", lambda: settings)
    monkeypatch.setattr(node, "AsyncSessionLocal", _fake_session)


async def test_image_not_allowed_blocks_generation_and_flags_decline(monkeypatch) -> None:
    _patch(monkeypatch)
    result = await node.detect_image_intent(dict(_STATE, image_allowed=False), llm_client=_FakeClient())
    assert result["image_intent"] is False
    assert result["image_prompt"] is None
    assert result["image_quota_exceeded"] is True


async def test_image_allowed_generation_proceeds(monkeypatch) -> None:
    _patch(monkeypatch)
    result = await node.detect_image_intent(dict(_STATE, image_allowed=True), llm_client=_FakeClient())
    assert result["image_intent"] is True
    assert result["image_prompt"] == "a selfie at a cafe"
    assert result["image_quota_exceeded"] is False


async def test_flag_missing_defaults_to_allowed(monkeypatch) -> None:
    _patch(monkeypatch)
    result = await node.detect_image_intent(dict(_STATE), llm_client=_FakeClient())
    assert result["image_intent"] is True
    assert result["image_quota_exceeded"] is False


async def test_explicit_endpoint_refused_when_not_allowed(monkeypatch) -> None:
    import uuid

    import pytest

    from app.core.exceptions import ImageQuotaExceededError
    from app.services import image_service

    class Db:
        async def get(self, model, _id):
            return SimpleNamespace(user_id=uid)

    uid = uuid.uuid4()
    monkeypatch.setattr(image_service, "get_settings", lambda: SimpleNamespace(IMAGE_GENERATION_ENABLED=True))
    with pytest.raises(ImageQuotaExceededError):
        await image_service.generate_image_message(Db(), uid, uuid.uuid4(), "a photo", image_allowed=False)


async def test_voice_ticket_refused_below_minimum(monkeypatch) -> None:
    async def fake_lock(db, user_id):
        return None

    async def fake_balance(db, user_id):
        return 5

    monkeypatch.setattr(media_quota, "_lock_user", fake_lock)
    monkeypatch.setattr(media_quota, "get_voice_balance_seconds", fake_balance)
    assert await media_quota.start_voice_call(object(), "u", min_seconds=10) is None
