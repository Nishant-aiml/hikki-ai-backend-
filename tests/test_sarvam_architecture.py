"""Tests for Sarvam 105B + RunPod fallback, zero Groq LLMs, explicit private mode, and voice fallbacks."""
import json
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from app.core.config import Settings, get_settings
from app.graph.nodes import generate_response as gr
from app.graph.persona_prompt import PRIVATE_EXPLICIT_ADDENDUM, build_system_prompt
from app.llm.client import TokenUsage
from app.llm.sarvam_client import FallbackLLMClient, SarvamChatLLMClient
from app.voice.fallbacks import GroqSttFallback, _strip_wav_header, groq_whisper_transcribe


class _DemoSchema(BaseModel):
    label: str
    score: int


def test_default_architecture_settings() -> None:
    s = Settings(_env_file=None)
    assert s.LLM_PROVIDER == "sarvam"
    assert s.SARVAM_LLM_MODEL == "sarvam-105b-conversations"
    assert s.SIDE_LLM_PROVIDER == "sarvam"
    assert s.SIDE_LLM_FALLBACK_PROVIDER == "runpod"
    assert s.RUNPOD_PRIVATE_LLM_ENABLED is True
    assert s.RUNPOD_NORMAL_LLM_ENABLED is False
    assert s.RUNPOD_LLM_POD_MODEL == "google/gemma-3-27b-it"
    assert s.VOICE_PROVIDER == "sarvam"
    assert s.VOICE_LLM_PROVIDER == "sarvam"
    assert s.VOICE_LLM_FALLBACK_PROVIDER == "runpod"
    assert s.SARVAM_STT_MODEL == "saaras:v4"
    assert s.SARVAM_TTS_MODEL == "bulbul:v4-flash"
    assert s.STT_FALLBACK_PROVIDER == "groq"
    assert s.GROQ_STT_MODEL == "whisper-large-v3-turbo"
    assert s.TTS_FALLBACK_PROVIDER == "gemini"


def test_groq_rejected_as_llm_provider(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


async def test_sarvam_client_agenerate_structured_and_stream() -> None:
    seen_calls = []

    class _FakeChat:
        async def completions(self, **kwargs):
            seen_calls.append(kwargs)
            if kwargs.get("stream"):
                async def _gen():
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hey "))])
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="yaar"))])
                return _gen()
            if "response_format" in kwargs:
                payload = json.dumps({"label": "flirty", "score": 9})
            else:
                payload = "arre kya haal hai"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14),
            )

    client = SarvamChatLLMClient(model="sarvam-105b-conversations", client=SimpleNamespace(chat=_FakeChat()))
    msgs = [SystemMessage(content="sys"), HumanMessage(content="hi")]

    text, usage = await client.agenerate(msgs)
    assert text == "arre kya haal hai"
    assert usage.total_tokens == 14

    parsed, s_usage = await client.agenerate_structured(msgs, _DemoSchema)
    assert parsed == _DemoSchema(label="flirty", score=9)
    assert s_usage.total_tokens == 14
    assert seen_calls[1]["response_format"]["type"] == "json_schema"

    chunks = [c async for c in client.astream_text(msgs)]
    assert chunks == ["hey ", "yaar"]


async def test_sarvam_client_strips_reasoning_tags_in_stream_and_agenerate() -> None:
    class _ThinkChat:
        async def completions(self, **kwargs):
            if kwargs.get("stream"):
                async def _gen():
                    for c in ("<antthin", "king>secret</antth", "inking>hey ", "</think>babe"):
                        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=c))])
                return _gen()
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="<think>plan</think>hello</antthinking>"))],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )

    client = SarvamChatLLMClient(model="sarvam-105b-conversations", client=SimpleNamespace(chat=_ThinkChat()))
    msgs = [HumanMessage(content="hi")]
    text, _ = await client.agenerate(msgs)
    assert text == "hello"
    chunks = [c async for c in client.astream_text(msgs)]
    assert "".join(chunks) == "hey babe"


async def test_fallback_llm_client_switches_on_error() -> None:
    class _Broken:
        async def agenerate(self, messages, **kwargs):
            raise RuntimeError("sarvam down")

        async def agenerate_structured(self, messages, schema):
            raise RuntimeError("sarvam down")

        async def astream_text(self, messages, **kwargs):
            raise RuntimeError("stream down")
            yield ""

    class _Backup:
        async def agenerate(self, messages, **kwargs):
            return "pod reply", TokenUsage(output_tokens=2)

        async def agenerate_structured(self, messages, schema):
            return _DemoSchema(label="ok", score=1), TokenUsage(output_tokens=1)

        async def astream_text(self, messages, **kwargs):
            yield "pod "
            yield "stream"

    fb = FallbackLLMClient(_Broken(), _Backup())
    msgs = [HumanMessage(content="hi")]
    assert (await fb.agenerate(msgs))[0] == "pod reply"
    assert (await fb.agenerate_structured(msgs, _DemoSchema))[0].label == "ok"
    assert [c async for c in fb.astream_text(msgs)] == ["pod ", "stream"]


def test_private_prompt_unlocks_explicit_except_professional() -> None:
    flirty = {"name": "Simran", "gender": "female", "talking_style": "flirty", "persona": "base"}
    mentor = {"name": "Rohan", "gender": "male", "talking_style": "professional", "persona": "base"}

    normal_prompt = build_system_prompt(flirty, "hi", private=False)
    private_prompt = build_system_prompt(flirty, "hi", private=True)
    mentor_private = build_system_prompt(mentor, "hi", private=True)

    assert "never crude" in normal_prompt
    assert PRIVATE_EXPLICIT_ADDENDUM.strip() not in normal_prompt
    assert PRIVATE_EXPLICIT_ADDENDUM.strip() in private_prompt
    assert "never crude" not in private_prompt
    assert PRIVATE_EXPLICIT_ADDENDUM.strip() not in mentor_private
    assert "No flirting" in mentor_private


async def test_normal_chat_falls_back_to_runpod_on_sarvam_error(monkeypatch) -> None:
    s = get_settings()
    monkeypatch.setattr(s, "RUNPOD_NORMAL_LLM_ENABLED", False)

    class _FailingClient:
        async def agenerate(self, messages):
            raise RuntimeError("503 sarvam outage")

    async def fake_runpod_fb(prompt, timeout, messages=None):
        return "pod saved the turn", TokenUsage(output_tokens=4), True

    monkeypatch.setattr(gr, "client_for_turn", lambda private: _FailingClient())
    monkeypatch.setattr(gr, "generate_runpod_fallback", fake_runpod_fb)

    state = {
        "user_id": "u1",
        "avatar_id": "a1",
        "conversation_id": "c1",
        "language": "en",
        "user_message": "hey",
        "avatar_persona": {"name": "Simran", "gender": "female", "talking_style": "flirty", "persona": "p"},
        "recent_messages": [],
        "private": False,
    }
    out = await gr.generate_response(state)
    assert out["response"] == "pod saved the turn"
    assert out["token_usage"]["output_tokens"] == 4


def test_strip_wav_header_preserves_raw_pcm() -> None:
    raw = b"\x01\x00\x02\x00"
    assert _strip_wav_header(raw) == raw
    wav = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20 + b"data\x04\x00\x00\x00" + raw
    assert _strip_wav_header(wav) == raw


async def test_groq_whisper_transcribe_posts_wav() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"text": "haan suno"})

    text = await groq_whisper_transcribe(
        b"\x01\x00" * 8000,
        "gsk_test",
        model="whisper-large-v3-turbo",
        language="hi",
        transport=httpx.MockTransport(handler),
    )
    assert text == "haan suno"
    assert seen["auth"] == "Bearer gsk_test"
    assert seen["url"].endswith("/audio/transcriptions")


async def test_sarvam_tts_falls_back_to_gemini_tts(monkeypatch) -> None:
    from app.voice import fallbacks as fb
    from app.voice import sarvam_session as ss

    class _BrokenTts:
        async def convert_stream(self, **kwargs):
            raise RuntimeError("sarvam tts 503")
            yield b""

    monkeypatch.setattr(ss, "AsyncSarvamAI", lambda **k: SimpleNamespace(text_to_speech=_BrokenTts()))
    s = get_settings()
    monkeypatch.setattr(s, "TTS_FALLBACK_PROVIDER", "gemini")
    monkeypatch.setattr(s, "GEMINI_API_KEY", "gem-key")

    async def fake_gem_tts(text, voice_name, api_key, model):
        assert voice_name == "Aoede"  # Riya's Gemini voice
        return b"\x02\x00" * 1200

    monkeypatch.setattr(ss, "gemini_tts_pcm", fake_gem_tts)
    sess = ss.SarvamVoiceSession(
        {"name": "Riya", "gender": "female", "persona": "p"}, "hi", "roopa_hi_companion", "male"
    )

    class _FakeLlm:
        async def astream_text(self, messages):
            yield "[soft] सुन रही हूँ।"

    sess._llm = _FakeLlm()
    sess._settings = sess._settings.model_copy(
        update={"TTS_FALLBACK_PROVIDER": "gemini", "GEMINI_API_KEY": "gem-key"}
    )
    await sess._run_turn("hello")

    items = []
    while not sess._queue.empty():
        items.append(sess._queue.get_nowait())
    assert any(kind == "audio" and len(data) == 2400 for kind, data in items)
    assert items[-1][0] == "turn_complete"
    assert fb._strip_wav_header(b"\x02\x00") == b"\x02\x00"


async def test_groq_stt_fallback_dispatches_utterance(monkeypatch) -> None:
    from app.voice import fallbacks as fb

    got = []

    async def fake_transcribe(pcm, api_key, model="whisper-large-v3-turbo", language=None, transport=None):
        return "kya haal hai"

    monkeypatch.setattr(fb, "groq_whisper_transcribe", fake_transcribe)
    stt = GroqSttFallback("gsk", "whisper-large-v3-turbo", lambda t: got.append(t), silence_ms=64)
    stt._vad = None  # force deterministic RMS VAD for unit test
    stt._is_speech = lambda chunk: chunk[0] != 0

    loud = b"\x7f\x3f" * 512
    quiet = b"\x00\x00" * 512
    for _ in range(10):
        stt.feed(loud)
    for _ in range(3):
        stt.feed(quiet)

    import asyncio
    await asyncio.sleep(0.05)
    await stt.close()
    assert got == ["kya haal hai"]
