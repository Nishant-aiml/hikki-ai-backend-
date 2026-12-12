"""WebSocket-level checks for voice quota: the error frame, the close code, the mid-call cut-off and
billing on hang-up. The voice provider and the database are stubbed, the handler itself is real."""
import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.api.websockets import voice_ws
from app.services import chat_service, media_quota
from app.services.media_quota import VoiceCallTicket

USER = SimpleNamespace(id=uuid.uuid4())
AVATAR = SimpleNamespace(
    id=uuid.uuid4(), is_active=True, name="Riya", persona="p", gender="female",
    talking_style=SimpleNamespace(value="flirty"),
)


class _Db:
    async def get(self, *_a):
        return AVATAR

    async def commit(self):
        pass


@asynccontextmanager
async def _session():
    yield _Db()


class _FakeVoice:
    created = 0
    reply_text = "hi"        # the avatar reply the fake call completes; "" = never delivers a reply
    fail_with = None         # raised by the provider right after the reply (or immediately if no reply)

    def __init__(self, *a, **k):
        _FakeVoice.created += 1

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def open_conversation(self):
        pass

    async def send_audio_chunk(self, chunk):
        pass

    async def receive(self):
        if self.reply_text:
            await asyncio.sleep(0.05)   # long enough for the clock to tick, so elapsed is never 0.0
            yield ("audio", b"\x00\x01")
            yield ("turn_complete", SimpleNamespace(user_text="", avatar_text=self.reply_text))
        if self.fail_with:
            raise self.fail_with
        await asyncio.sleep(3600)


@pytest.fixture
def harness(monkeypatch):
    calls = {"finished": [], "ticket": None}
    _FakeVoice.created = 0
    _FakeVoice.reply_text, _FakeVoice.fail_with = "hi", None

    async def persist(*a, **k):
        pass

    async def auth(token):
        return USER

    async def conv(db, user_id, avatar_id, language=None):
        return SimpleNamespace(id=uuid.uuid4())

    async def gender(user_id):
        return "male"

    async def start(db, user_id, min_seconds, now=None):
        return calls["ticket"]

    async def finish(db, user_id, session_id, elapsed, now=None):
        calls["finished"].append((session_id, elapsed))
        return int(elapsed)

    monkeypatch.setattr(voice_ws, "_authenticate", auth)
    monkeypatch.setattr(voice_ws, "AsyncSessionLocal", _session)
    monkeypatch.setattr(voice_ws, "VoiceSession", _FakeVoice)
    monkeypatch.setattr(voice_ws, "resolve_voice_name", lambda *a, **k: "Kore")
    monkeypatch.setattr(chat_service, "get_or_create_conversation", conv)
    monkeypatch.setattr(chat_service, "get_user_gender", gender)
    monkeypatch.setattr(chat_service, "persist_voice_turn", persist)
    monkeypatch.setattr(media_quota, "start_voice_call", start)
    monkeypatch.setattr(media_quota, "finish_voice_call", finish)
    settings = voice_ws.get_settings()
    monkeypatch.setattr(settings, "VOICE_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "MEDIA_QUOTA_ENFORCED", True)

    app = FastAPI()
    app.include_router(voice_ws.router)
    return TestClient(app), calls


def test_no_balance_sends_error_frame_then_closes_1008(harness) -> None:
    client, calls = harness
    calls["ticket"] = None
    with client.websocket_connect(f"/ws/voice/{AVATAR.id}?token=x") as ws:
        frame = ws.receive_json()
        assert frame["type"] == "error"
        assert frame["code"] == "voice_balance_exhausted"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
        assert closed.value.code == 1008
        assert closed.value.reason == "Voice balance exhausted"
    assert _FakeVoice.created == 0, "no provider session may be opened for a user with no balance"
    assert calls["finished"] == [], "a refused call must not be billed"


def test_balance_runs_out_mid_call(harness) -> None:
    client, calls = harness
    calls["ticket"] = VoiceCallTicket(session_id=7, max_seconds=1)
    with client.websocket_connect(f"/ws/voice/{AVATAR.id}?token=x") as ws:
        assert ws.receive_bytes() == b"\x00\x01"  # normal audio first
        frame = ws.receive_json()
        while frame.get("type") in ("ping", "transcript"):
            frame = ws.receive_json()
        assert frame["code"] == "voice_balance_exhausted"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
        assert closed.value.code == 1008
    assert [sid for sid, _ in calls["finished"]] == [7], "the call must be billed exactly once"
    assert 0 < calls["finished"][0][1] < 5


def test_hangup_bills_the_call(harness) -> None:
    client, calls = harness
    calls["ticket"] = VoiceCallTicket(session_id=9, max_seconds=600)
    with client.websocket_connect(f"/ws/voice/{AVATAR.id}?token=x") as ws:
        assert ws.receive_bytes() == b"\x00\x01"
    assert [sid for sid, _ in calls["finished"]] == [9]
    assert calls["finished"][0][1] > 0   # billed as a normal call


def test_billable_seconds_charges_only_what_worked():
    from app.api.websockets.voice_ws import _billable_seconds as b

    assert b(2.4, None, True) == 0 and b(120, None, False) == 0      # nothing delivered: free, failed or not
    assert b(300, 45.0, True) == 45.0                              # failed after a good reply: only up to it
    assert b(300, 45.0, False) == 300                              # normal hang-up: the whole call
    assert b(30, 45.0, True) == 30                                 # never more than the call lasted


def _call_and_hang_up(client, calls, session_id):
    calls["ticket"] = VoiceCallTicket(session_id=session_id, max_seconds=600)
    with client.websocket_connect(f"/ws/voice/{AVATAR.id}?token=x") as ws:
        if _FakeVoice.reply_text:
            ws.receive_bytes()
            ws.receive_json()          # the transcript frame: the reply is complete
        else:
            time.sleep(0.3)            # nothing will arrive; give the handler time to run
    for _ in range(40):                # billing happens after the hang-up is processed: wait for it
        if any(sid == session_id for sid, _ in calls["finished"]):
            break
        time.sleep(0.05)
    return next(elapsed for sid, elapsed in calls["finished"] if sid == session_id)


def test_call_where_no_reply_was_delivered_is_free(harness) -> None:
    client, calls = harness
    _FakeVoice.reply_text = ""
    assert _call_and_hang_up(client, calls, 11) == 0


def test_server_error_before_any_reply_is_free(harness) -> None:
    client, calls = harness
    _FakeVoice.reply_text, _FakeVoice.fail_with = "", RuntimeError("Sarvam credits exhausted")
    assert _call_and_hang_up(client, calls, 12) == 0


def test_server_error_after_a_good_reply_bills_only_up_to_it(harness) -> None:
    client, calls = harness
    _FakeVoice.fail_with = RuntimeError("provider died")
    billed = _call_and_hang_up(client, calls, 13)
    assert 0 < billed < 5
