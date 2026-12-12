"""Wraps a Sarvam AI STT+TTS pair for one voice call, with Gemini kept as a plain TEXT LLM in
between (2026-09-29) — the second, switchable voice pipeline alongside Gemini Live
(app/voice/live_session.py), for better Indian-language/dialect quality. See
C:\\Users\\prath\\.claude\\plans\\golden-crunching-pudding.md for the full design writeup.

Unlike Gemini Live's one integrated streaming session, this is THREE independent things this
module must orchestrate itself: a Sarvam STT streaming connection, a Gemini text LLM call per
turn, and one-or-more Sarvam TTS calls per turn — including turn-boundary detection and
interruption, both of which Gemini Live handles natively but Sarvam does not.

Real API details below were verified live (2026-09-29) against the actual installed `sarvamai`
SDK and a real API key, not guessed or copied from the (older, since-changed) sibling reference
repo's pinned config — see the dated comments on each surprising finding.

Audio format: same wire contract as live_session.py — input 16kHz mono PCM16 raw bytes from the
client, output 24kHz mono PCM16 raw bytes to the client. Sarvam TTS is asked to synthesize
directly at 24kHz (SARVAM_TTS_SAMPLE_RATE) so no resampling happens in this module either.

NOT YET LIVE-VERIFIED end-to-end (flagged here, not silently assumed working): whether the
Sarvam STT WebSocket session survives being reused for multiple turns in one call, or needs
reconnecting per turn (the live probe that validated everything else only ran ONE turn before
the server closed the connection) — this module currently keeps one STT connection open for the
whole call and reconnects only on an unexpected close; confirm with a real multi-turn call before
trusting that reconnect path is actually exercised correctly.
"""
import asyncio
import base64
import logging
import re
import time
import uuid
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sarvamai import AsyncSarvamAI  # pyright: ignore[reportMissingImports]

from app.core.config import get_settings
from app.core.gender_forms import fix_gender_forms, fix_marathi_gender_forms
from app.core.refusal import is_explicit_conversation, is_refusal
from app.core.reply_guard import REWRITE_NOTES, needs_rewrite
from app.graph.persona_prompt import build_voice_prompt, reply_example_lines
from app.i18n import bridge
from app.i18n.detect import EN, HINGLISH, MR_DEV, conversation_lang, is_marathi
from app.llm.client import LLMClient
from app.llm.runpod_client import PodStreamingLLM
from app.llm.sarvam_client import FallbackLLMClient, SarvamChatLLMClient, _strip_reasoning_tags
from app.voice import greetings, speech_text
from app.voice.barge_in import CallerLevel, ForegroundGate, InterruptionDetector, is_echo, is_filler
from app.voice.fallbacks import GroqSttFallback, gemini_tts_pcm
from app.voice.live_session import OPENING_TURN_TEXT, TurnTranscript, resolve_voice_name
from app.core.clock import now_ist

logger = logging.getLogger("app.voice.sarvam_session")

# Sarvam's own client-input rate; TTS output rate is SARVAM_TTS_SAMPLE_RATE (24kHz, matching the
# client wire protocol) — the two are independently configurable, verified live 2026-09-29.
STT_INPUT_SAMPLE_RATE = 16000

# Sarvam TTS's own real supported language_code set (confirmed via the installed SDK's
# convert_stream() signature, 2026-09-29 — see app/core/config.py's SARVAM_* settings history).
# STT's "unknown" auto-detect (2026-10-02) covers a broader Indian-language set than this (e.g.
# ur-IN, ne-IN, sa-IN among others are STT-only) — used to guard against passing TTS a code it
# would hard-reject with a 400, see _on_stt_message's "data" branch.
_SARVAM_TTS_LANGUAGE_CODES = frozenset(
    {"bn-IN", "en-IN", "gu-IN", "hi-IN", "kn-IN", "ml-IN", "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN"}
)

# Splits a completed LLM text stream into TTS-able chunks as soon as a sentence boundary is hit,
# so the first sentence can start playing while the rest of the reply is still generating -
# convert_stream() takes one complete text string per call (confirmed live 2026-09-29: this SDK
# version has no persistent bidirectional "send text incrementally" session the way the older,
# now-outdated Pipecat wrapper's raw-WebSocket approach assumed), so chunking here is what this
# app must do itself to get any streaming benefit at all. Includes the Hindi danda (।) alongside
# standard Latin sentence-enders since replies can be in Hindi.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?।])\s+")

# Spoken when _run_turn's LLM/TTS call fails outright (2026-10-01) - deliberately plain/generic,
# not in-character banter, so it reads honestly as "something broke" rather than risking sounding
# like a strange non-sequitur reply if it ever gets sent in a context where it doesn't quite fit.
_FALLBACK_ERROR_TEXT = {
    "en": "Sorry, I'm having a little trouble right now. Can you say that again in a moment?",
    "hi": "Sorry yaar, thoda issue ho raha hai abhi. Thodi der baad phir se bologe?",
}


_DEEP_TURN_HINTS = re.compile(
    r"\b(explain|story|advice|suggest|detail|why|how|describe|opinion|kya lagta|kyu|kyon|kaise|samjhao|kahani|poora|pura)\b",
    re.IGNORECASE,
)


def _turn_length_budget(user_text: str, configured_max: int, is_opener: bool) -> tuple[int, int]:
    """Adaptive spoken-length budget per turn so casual talk stays crisp (1-2 sentences) while
    deeper/emotional turns get enough room to feel complete."""
    if not configured_max or configured_max <= 2:
        words = 28 if configured_max else 0
        return configured_max, words
    if is_opener:
        return min(configured_max, 2), 26
    words = len(user_text.split())
    if words >= 18 or _DEEP_TURN_HINTS.search(user_text) or speech_text.caller_sounds_low(user_text):
        return min(configured_max, 5), min(configured_max * 24, 115)
    if words >= 9:
        return min(configured_max, 3), min(configured_max * 22, 60)
    return min(configured_max, 2), min(configured_max * 20, 32)


_HANGUP_RE = re.compile(
    r"\b(bye|byee+|good\s*bye|see\s*ya|ttyl|talk\s*to\s*you\s*later|gotta\s*go|got\s*to\s*go|"
    r"hang\s*up|end\s*(?:the\s*)?call|cut\s*(?:the\s*)?call|disconnect)\b"
    r"|(?:call\s*cut\s*kar|phone\s*(?:cut|rakh)|rakht[ia]\s*h|rakho\s*ab|baad\s*mein\s*baat|"
    r"chalta\s*h|chalti\s*h|बाय|अलविदा|कॉल\s*कट|फोन\s*रख|रखता\s*हूँ|रखती\s*हूँ|रखो\s*अब|बाद\s*में\s*बात)",
    re.IGNORECASE,
)


def _is_hangup_request(text: str) -> bool:
    return bool(_HANGUP_RE.search(text or ""))


def _idle_nudge_prompt(persona: dict, lang_name: str, nudge_num: int) -> str:
    style = (persona.get("talking_style") or "supportive").lower()
    style_hint = {
        "flirty": "teasingly ask why they went quiet ('ओहो, चुप क्यों हो गए? किसी और के बारे में सोच रहे हो क्या?')",
        "playful": "playfully poke them ('अरे hello? सो गए क्या? कुछ बोलो ना!')",
        "caring": "gently check in ('अरे, क्या हुआ? एकदम शांत हो गए, सब ठीक है ना?')",
        "supportive": "warmly reassure them ('मैं यहीं हूँ, आराम से बोलो... कुछ चल रहा है क्या?')",
        "dominant": "directly call them out ('hello? चुप क्यों हो, कुछ बोलो ना')",
        "professional": "politely check in ('सब ठीक है ना? बताओ, किस बारे में बात करनी है?')",
    }.get(style, "warmly ask why they went quiet")
    if nudge_num == 1:
        return (
            f"(The caller has been silent for several seconds. Stay strictly in character and respond in {lang_name} "
            f"matching your {style} style: {style_hint}. 1 to 2 crisp sentences. NEVER invent or hallucinate any past event or story.)"
        )
    return (
        f"(Still completely silent on the line. Say 1 short in-character line in {lang_name} matching your {style} style "
        "asking why they are quiet or if they are still there, without inventing any facts.)"
    )


def _is_synthesizable(text: str) -> bool:
    """Guards against sending Sarvam TTS a chunk it will reject outright - confirmed live
    2026-09-29 via a real 400 ("Text must contain at least one character from the allowed
    languages") on a sentence-boundary split that produced a symbol/punctuation-only fragment.
    `.strip()` alone isn't enough (e.g. "..." or "😊" both survive that), an actual letter or
    digit is required."""
    return any(c.isalnum() for c in text)


def _sentence_chunks(buffer: str, final: bool) -> tuple[list[str], str]:
    """Split `buffer` into complete sentences plus whatever incomplete remainder is left.
    `final=True` (end of the LLM stream) flushes the remainder as its own chunk too."""
    parts = _SENTENCE_BOUNDARY.split(buffer)
    if not final:
        # The last part might still be growing (more text could arrive) - hold it back.
        return parts[:-1], parts[-1] if parts else buffer
    return [p for p in parts if p.strip()], ""


# Emotion tag -> (pace multiplier, pitch added, loudness multiplier) applied on top of the avatar's
# base TTS values (2026-10-25). Sarvam TTS only sees text, so it can't hear the mood; the LLM names
# the mood in a leading tag ("[teasing] ...") and the voice's delivery is nudged to match. Reasoned
# from each parameter's documented range, not tuned by ear: adjust after listening.
VOICE_EMOTIONS: dict[str, tuple[float, float, float]] = {
    "warm": (1.00, 0.00, 1.00),
    "teasing": (1.05, 0.04, 1.04),
    "playful": (1.07, 0.05, 1.07),
    "excited": (1.10, 0.07, 1.12),
    "soft": (0.92, -0.05, 0.90),
    "sad": (0.89, -0.06, 0.88),
    "calm": (0.95, -0.02, 0.95),
}
# Consistent natural base cadence per companion (no sharp swings across turns).
_AVATAR_PROSODY: dict[str, tuple[float, float, float]] = {
    "meher": (1.04, 0.04, 1.02),   # playful: lively, bubbly college energy
    "diya": (0.99, 0.02, 0.99),    # caring: warm, bright
    "simran": (0.96, -0.02, 0.96), # flirty: closer, unhurried, husky-teasing
    "kavya": (1.02, -0.03, 1.03),  # dominant: crisp, confident, deeper
    "shweta": (0.98, 0.01, 0.95),  # caring: soft, gentle
    "anika": (0.97, -0.01, 0.97),  # supportive: calm, grounding
    "priya": (0.94, -0.04, 0.94),  # supportive: unhurried, warm late-night listener
    "arjun": (0.98, -0.02, 0.99),  # supportive male: warm, grounded
    "kabir": (1.01, 0.01, 1.00),   # flirty male: relaxed, teasing
    "rohan": (0.99, -0.01, 0.98),  # professional male: clear, steady
}
# bulbul:v3 ignores pitch and loudness (the SDK docs say "NOT supported"), so for v3 the mood can only
# move pace and temperature. Temperature is the randomness of the delivery: higher gives livelier,
# more varied intonation, lower gives steadier, quieter speech. Offsets from SARVAM_TTS_TEMPERATURE;
# reasoned from that description, not tuned by ear.
VOICE_EMOTION_TEMPERATURE_OFFSET: dict[str, float] = {
    "warm": 0.0, "teasing": 0.03, "playful": 0.05, "excited": 0.08, "soft": -0.08, "sad": -0.1, "calm": -0.08,
}
# Sarvam's v3 guide: 0.6 default, 0.7 to 0.8 for warmer personas, and higher "may introduce artifacts or
# errors". The first version of this table went up to 1.0 and the machine-like words in a live call
# (2026-10-31) were the sign of that, so the result is kept inside 0.4 to 0.8.
_TTS_TEMPERATURE_RANGE = (0.4, 0.8)


def tts_voice_params(model: str, pace: float, pitch: float, loudness: float, base_temperature: float, emotion: str | None) -> dict:
    """TTS keyword arguments the given model actually supports: v3 gets pace + an emotion-adjusted
    temperature, v2 and v4-flash get pace + pitch + loudness (v4-flash accepts all four but ignores
    temperature, per Sarvam's docs; checked live 2026-10-31 that none of them is rejected)."""
    if model == "bulbul:v2" or model.startswith("bulbul:v4"):
        return {"pace": pace, "pitch": pitch, "loudness": loudness}
    low, high = _TTS_TEMPERATURE_RANGE
    temperature = min(high, max(low, base_temperature + VOICE_EMOTION_TEMPERATURE_OFFSET.get(emotion or "", 0.0)))
    return {"pace": pace, "temperature": temperature}


_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿️]")
_MAX_TAG_LEN = 16
# Quotation marks go, but an apostrophe between two letters ("don't") stays.
_QUOTES_RE = re.compile("[\"“”«»]|(?<!\\w)['‘’]|['‘’](?!\\w)")


def clean_for_speech(text: str) -> str:
    """Drop reasoning tags, emoji, and quotation marks (nothing for a voice to do with them) and collapse whitespace."""
    text = _strip_reasoning_tags(text)
    return " ".join(_QUOTES_RE.sub("", _EMOJI.sub("", text)).split())


_STT_CALL_LANGUAGES = {"hi": "hi-IN", "mr": "mr-IN", "en": "en-IN"}


def stt_language_code(setting: str, call_language: str, explicit: bool = True) -> str:
    """The language code for the STT connection: "unknown" keeps Sarvam's auto-detect, "call" pins to
    the call's own language, and anything else is passed through as an explicit code such as "hi-IN".
    "call" only pins when the client really asked for a language (?language=...): the call's default
    is Hindi, and pinning that would make a Marathi speaker's words come out as Hindi (QA, 2026-10-31),
    so without an explicit choice it stays on auto-detect."""
    if setting == "call":
        return _STT_CALL_LANGUAGES.get(call_language, "unknown") if explicit else "unknown"
    return setting


def ensure_terminal_punctuation(text: str) -> str:
    """End a spoken reply with sentence punctuation: Sarvam and Cartesia both say a sentence without
    one is delivered flat or cut short. Devanagari text gets the danda, anything else a full stop."""
    text = text.rstrip()
    if not text or text[-1] in ".!?।…":
        return text
    return text + ("।" if "ऀ" <= text[-1] <= "ॿ" else ".")


class PcmAligner:
    """Re-frames a streamed PCM16 audio stream so every frame holds whole samples (an even number of
    bytes). Sarvam's TTS stream splits its audio at arbitrary byte positions: measured 2026-10-31, a
    2.3 s reply arrived as chunks like 8943 + 7775 bytes. A client that plays each frame on its own
    (the test page does `new Int16Array(frame)`) throws on an odd-length frame and drops it, so a
    word silently vanishes mid-reply. Small frames are also merged up to `min_frame` bytes (default
    40 ms at 24 kHz) so the client isn't scheduling hundreds of 10 ms buffers."""

    def __init__(self, min_frame: int = 1920) -> None:
        self._buf = bytearray()
        self._min = min_frame

    def feed(self, chunk: bytes) -> bytes:
        self._buf += chunk
        if len(self._buf) < self._min:
            return b""
        return self._take()

    def flush(self) -> bytes:
        return self._take()

    def _take(self) -> bytes:
        n = len(self._buf) - len(self._buf) % 2
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out


def dump_spoken_reply(directory: str, pcm: bytes, sample_rate: int, info: dict) -> None:
    """Debug aid (VOICE_DEBUG_DUMP_DIR): save one spoken reply as WAV plus a JSON describing it, with
    the loudness per 100 ms so a too-loud or too-long word, a clipped end or a rough start can be found
    without listening. Never raises: a debug failure must not break a call."""
    import array
    import json
    import wave
    from datetime import datetime
    from pathlib import Path

    try:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        stem = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        samples = array.array("h")
        samples.frombytes(pcm[: len(pcm) - len(pcm) % 2])
        step = sample_rate // 10
        rms_per_100ms = [
            round((sum(s * s for s in samples[i:i + step]) / max(1, len(samples[i:i + step]))) ** 0.5)
            for i in range(0, len(samples), step)
        ]
        info = {
            **info, "seconds": round(len(samples) / sample_rate, 2), "peak": max((abs(s) for s in samples), default=0),
            "clipped_samples": sum(1 for s in samples if abs(s) >= 32700), "rms_per_100ms": rms_per_100ms,
            "last_100ms_rms": rms_per_100ms[-1] if rms_per_100ms else 0,
        }
        with wave.open(str(out / f"{stem}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(pcm)
        (out / f"{stem}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        logger.warning("Voice debug dump failed", exc_info=True)


class _EmotionTagParser:
    """Strips a leading "[emotion]" tag from a streamed reply. feed() returns the text that is safe
    to pass on (empty while still deciding whether the start is a tag), flush() returns anything
    held back. `emotion` is the lower-cased tag name, or None when the reply had no tag."""

    def __init__(self) -> None:
        self.emotion: str | None = None
        self._head = ""
        self._done = False

    def feed(self, delta: str) -> str:
        if self._done:
            return delta
        self._head += delta
        stripped = self._head.lstrip()
        if not stripped:
            return ""
        if not stripped.startswith("["):
            self._done = True
            out, self._head = self._head, ""
            return out
        end = stripped.find("]")
        if end == -1:
            if len(stripped) > _MAX_TAG_LEN:   # a bracket that never closes is not a tag
                self._done = True
                out, self._head = self._head, ""
                return out
            return ""
        self.emotion = stripped[1:end].strip().lower() or None
        self._done = True
        self._head = ""
        return stripped[end + 1:].lstrip()

    def flush(self) -> str:
        out, self._head = self._head, ""
        self._done = True
        return out


async def _identity(value: str) -> str:
    return value


class _CopiedReply(Exception):
    """Raised inside a voice turn when the first sentence copies a prompt example or repeats an
    earlier avatar line, so the turn can regenerate with a note before anything is spoken."""

    def __init__(self, reason: str, sentence: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.sentence = sentence


class SarvamVoiceSession:
    """One Sarvam STT + Gemini text + Sarvam TTS call. Same external shape as
    app/voice/live_session.py's VoiceSession (async context manager; send_audio_chunk;
    receive() yielding the same ("audio", bytes) / ("turn_complete", TurnTranscript) /
    ("interrupted", None) tuples; open_conversation()) so app/api/websockets/voice_ws.py only
    branches on which class to construct, nothing else changes.
    """

    def __init__(
        self,
        persona: dict,
        language: str,
        voice_name: str | None,
        user_gender: str = "male",
        language_explicit: bool = False,
        history: list[tuple[str, str]] | None = None,
    ) -> None:
        self._persona = persona
        self._language = language
        self._language_explicit = language_explicit
        self._voice_name = voice_name
        self._user_gender = user_gender
        self._settings = get_settings()
        # Female-avatar-specific TTS tuning (2026-10-12, requested: sweeter/warmer/more
        # feminine) — computed once here from the AVATAR's own gender (persona["gender"]),
        # never the user's, and used at every convert_stream() call below instead of the flat
        # settings directly. Male avatars are untouched (fall through to the neutral base
        # values) — this was explicitly scoped to "feminine", not a global pitch/pace change.
        is_female_avatar = (persona.get("gender") or "").lower() == "female"
        self._is_female = is_female_avatar
        self._active_lang = language
        raw_name = (persona.get("name") or "").strip().lower().removesuffix(" (draft name)").strip()
        p_pace, p_pitch, p_loud = _AVATAR_PROSODY.get(raw_name, (1.0, 0.0, 1.0))
        self._tts_pitch = (
            self._settings.SARVAM_TTS_PITCH_FEMALE if is_female_avatar else self._settings.SARVAM_TTS_PITCH
        ) + p_pitch
        self._tts_pace = (
            self._settings.SARVAM_TTS_PACE_FEMALE if is_female_avatar else self._settings.SARVAM_TTS_PACE
        ) * p_pace
        self._tts_loudness = (
            self._settings.SARVAM_TTS_LOUDNESS_FEMALE if is_female_avatar else self._settings.SARVAM_TTS_LOUDNESS
        ) * p_loud
        self._client = AsyncSarvamAI(api_subscription_key=self._settings.SARVAM_API_KEY)
        # A dedicated model instance, NOT app.llm.client.get_chat_model()'s shared/cached one —
        # thinking_budget=0 (2026-09-29) cut Gemini Live's first-audio latency from ~2.9-3.9s to
        # ~1.0-1.2s (see live_session.py) and live-measured ~4.95s here before this fix, so it's
        # very likely the same win applies to this plain-text streaming call too. Deliberately
        # NOT applied to the shared text-chat model in app/llm/client.py — that model's reply
        # quality was tuned/probe-tested (Milestone 1) WITH default thinking behavior, and
        # disabling it globally would be a cross-cutting change to text chat this app hasn't
        # asked for or tested, not just a voice-latency fix. Always Gemini here regardless of
        # LLM_PROVIDER, per this pipeline's own explicit design (Sarvam STT/TTS, Gemini text).
        #
        # max_retries/timeout (2026-10-01, found live on the actual deployment): the SDK's own
        # default retry/backoff on a 429/503 waits as long as the error's own suggested
        # retry-after, seen in real logs sitting on one call for 40+ seconds before finally
        # giving up - a user on a live call won't wait that long in silence either way, so
        # retrying for that long only delays the fallback in _run_turn below without actually
        # helping. Fails fast instead: at most 1 retry, 12s each. NOT 8s - that was tried first
        # and broke immediately with a real 400 ("Manually set deadline 8s is too short. Minimum
        # allowed deadline is 10s."), caught live the same day; 12s gives a small margin above
        # that documented floor rather than sitting exactly on it. Worst case ~24s total, still
        # far below the default's tens-of-seconds budget. The actual
        # root cause behind the failures that surfaced this (confirmed from a real deployment's
        # logs the same day): the live Google Cloud project is still on the Gemini free tier -
        # "limit: 5" generate_content requests/minute, shared between text chat and this voice
        # pipeline's own per-turn calls - trivially exhausted under any real concurrent use, not
        # something a code change here can fix. Needs billing enabled on that project; flagged,
        # not silently worked around.
        self._llm = self._build_voice_llm()

        # Multi-turn context: Gemini Live gets this for free from its own native session state;
        # a fresh Gemini text call per turn here needs it maintained explicitly instead.
        self._history: list[tuple[str, str]] = list(history or [])
        self._rolling_summary: str = ""
        self._summarized_count: int = 0
        self._summary_task: asyncio.Task | None = None

        self._queue: asyncio.Queue = asyncio.Queue()
        self._stt_ctx = None
        self._stt_socket = None
        self._stt_fallback: GroqSttFallback | None = None
        self._listen_task: asyncio.Task | None = None
        self._turn_task: asyncio.Task | None = None
        self._reconnect_lock = asyncio.Lock()
        self._stt_needs_reconnect = False

        # Turn-boundary state, rebuilt from Sarvam STT's own VAD signals (START_SPEECH/
        # END_SPEECH) — Sarvam's equivalent of Gemini Live's automatic_activity_detection, see
        # the live probe notes above for why this needed an explicit flush() to actually fire.
        self._transcript_buffer = ""
        self._end_speech_seen = False
        self._end_speech_flush_task: asyncio.Task | None = None
        self._avatar_speaking = False
        self._avatar_speaking_since: float | None = None
        # Mic audio is DROPPED (not forwarded to Sarvam STT) while True or until this deadline -
        # see send_audio_chunk() and the comment there for why (a real, live-confirmed feedback
        # loop: the avatar's own TTS audio being picked up by the mic and transcribed back as if
        # the user said it, 2026-10-02).
        self._mute_mic_until: float = 0.0
        # When the caller should have heard everything sent so far (2026-12-05). Audio is sent much
        # faster than it plays, so "finished sending" reopened the mic while she was still talking.
        self._playback_until: float = 0.0
        self._detector = self._build_interruption_detector()
        self._caller = self._build_caller_level()
        self._gate = self._build_foreground_gate()
        self._listening_muted = False
        self._after_barge_in = False
        self._turn_text = ""     # what the running turn is answering
        self._reply_text = ""    # what she is saying, to recognise her own voice coming back
        self._last_user_activity: float = time.monotonic()
        self._idle_nudges_sent: int = 0
        self._idle_task: asyncio.Task | None = None

        # Debug aid (VOICE_DEBUG_DUMP_DIR): everything the mic sent, plus when the server muted it and
        # what each side said, saved when the call ends. See save_call_debug().
        self._debug_dir = self._settings.VOICE_DEBUG_DUMP_DIR
        self._debug_t0 = time.monotonic()
        self._debug_mic = bytearray()
        self._debug_events: list[dict] = []
        self._debug_muted: bool | None = None

        # (2026-10-02, changed) Was a fixed code derived once from the conversation's stored
        # default language - locked the avatar to only that one language all call long, even if
        # the user actually spoke the other. STT now runs on "unknown" (auto-detect, confirmed
        # live to work correctly) instead, so it correctly recognizes whichever of Sarvam's
        # supported languages the user actually speaks turn-by-turn, not just the conversation's
        # stored default. TTS still needs an explicit code per call (no auto mode exists for
        # synthesis - it has to be told what to pronounce), so _detected_language_code tracks
        # STT's own most recent per-message detection and TTS uses THAT instead of a fixed value
        # - see _on_stt_message's "data" branch and synthesize() below. Starts at the
        # conversation's configured language purely as the opening greeting's fallback, before
        # any real user speech has been heard yet to detect anything from.
        self._tts_language_code = {"hi": "hi-IN"}.get(self._language, "en-IN")
        self._detected_language_code = self._tts_language_code

    def _build_interruption_detector(self) -> InterruptionDetector | None:
        s = self._settings
        if not s.VOICE_BARGE_IN_ENABLED:
            return None
        try:
            return InterruptionDetector(s.VOICE_BARGE_IN_THRESHOLD, s.VOICE_BARGE_IN_MIN_MS)
        except Exception as exc:      # missing onnxruntime or model: the call works, just uninterruptible
            logger.warning("Interrupting is off, Silero VAD could not load: %s: %s", type(exc).__name__, exc)
            return None

    def _build_caller_level(self) -> CallerLevel | None:
        if not self._settings.VOICE_BACKGROUND_FILTER_ENABLED:
            return None
        try:
            return CallerLevel()
        except Exception as exc:
            logger.warning("Background voice filter is off, Silero VAD could not load: %s: %s", type(exc).__name__, exc)
            return None

    def _build_foreground_gate(self) -> ForegroundGate | None:
        if not self._settings.VOICE_BACKGROUND_FILTER_ENABLED or self._caller is None:
            return None
        try:
            return ForegroundGate(self._caller)
        except Exception as exc:
            logger.warning("Foreground gate is off, Silero VAD could not load: %s: %s", type(exc).__name__, exc)
            return None

    def set_calibrated_floor(self, usual_db: float) -> None:
        if self._caller is None:
            return
        self._caller.set_calibrated(usual_db)
        if self._gate is not None:
            self._gate.reset()
        logger.info("Caller voice floor locked: usual=%.1f dB, floor=%.1f dB", self._caller.usual, self._caller.floor())

    async def flush_ptt(self) -> None:
        if self._stt_socket is not None:
            try:
                await self._stt_socket.transcribe(
                    audio=base64.b64encode(b"\x00" * (STT_INPUT_SAMPLE_RATE * 2)).decode(),
                    encoding="audio/wav",
                    sample_rate=STT_INPUT_SAMPLE_RATE,
                )
            except Exception:
                pass
        if self._transcript_buffer.strip():
            self._flush_stt_transcript()

    def _audible(self) -> bool:
        """Is she being heard right now (or about to be)?"""
        heard_until = self._playback_until + self._settings.VOICE_PLAYBACK_TAIL_SECONDS
        return self._avatar_speaking or time.monotonic() < max(self._mute_mic_until, heard_until)

    def _stop_speaking(self) -> None:
        """Drop what has not been sent yet and consider her silent. The caller cancels the turn."""
        waiting = []
        while not self._queue.empty():
            item = self._queue.get_nowait()
            if item[0] != "audio":
                waiting.append(item)
        for item in waiting:
            self._queue.put_nowait(item)
        self._avatar_speaking = False
        self._avatar_speaking_since = None
        self._playback_until = self._mute_mic_until = 0.0

    async def interrupt(self) -> None:
        """Cut her off: the caller spoke over her, or the client says it stopped playback itself."""
        task = self._turn_task
        if task and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            # A cancelled turn records nothing; keep what was said so the next reply knows it.
            if self._turn_text:
                self._history.append(("user", self._turn_text))
            if self._reply_text:
                self._history.append(("assistant", self._reply_text.strip()))
        self._stop_speaking()
        if self._gate is not None:
            self._gate.reset()
        self._queue.put_nowait(("interrupted", None))

    def _start_turn(self, user_text: str) -> None:
        """A finished piece of the caller's speech: answer it, join it to the answer being prepared,
        or ignore it."""
        level = self._caller.take_utterance() if self._caller else None
        if self._after_barge_in:
            self._after_barge_in = False
            if is_echo(user_text, self._reply_text):
                logger.warning("The interruption was her own voice coming back; no more interrupting on this call")
                self._detector = None
                return
        elif self._caller and not self._caller.is_caller(level):
            logger.info("Not answering speech far quieter than the caller (%.0f dB, floor %.0f)", level, self._caller.floor())
            self._debug_event("background_voice", level=round(level), floor=round(self._caller.floor()))
            return
        if self._caller:
            self._caller.heard(level)
        self._last_user_activity = time.monotonic()
        self._idle_nudges_sent = 0
        if self._turn_task and not self._turn_task.done():
            # They added something before the answer finished: one reply for all of it, not two.
            if is_filler(user_text):
                return
            self._turn_task.cancel()
            if self._audible():
                self._stop_speaking()
                self._queue.put_nowait(("interrupted", None))
            user_text = f"{self._turn_text} {user_text}".strip()
        self._turn_text = user_text
        self._turn_task = asyncio.create_task(self._run_turn(user_text))

    def _build_voice_llm(self):
        """The text LLM for this call: Sarvam 105B primary with RunPod Pod fallback."""
        s = self._settings

        def build(provider: str):
            if provider == "sarvam":
                return SarvamChatLLMClient(
                    model=s.SARVAM_LLM_MODEL,
                    temperature=s.LLM_TEMPERATURE,
                    timeout_seconds=s.SARVAM_LLM_TIMEOUT_SECONDS,
                )
            if provider == "runpod":
                if not (s.RUNPOD_LLM_POD_URL and s.RUNPOD_LLM_POD_API_KEY):
                    return None
                return PodStreamingLLM(None, s.VOICE_RUNPOD_FIRST_TOKEN_TIMEOUT_SECONDS)
            if provider == "gemini":
                from langchain_google_genai import ChatGoogleGenerativeAI

                return LLMClient(model=ChatGoogleGenerativeAI(
                    model=s.GEMINI_MODEL,
                    google_api_key=s.GEMINI_API_KEY,
                    temperature=s.LLM_TEMPERATURE,
                    thinking_budget=0,
                    max_retries=1,
                    timeout=12,
                ))
            raise RuntimeError(f"Unknown VOICE_LLM_PROVIDER: {provider!r}")

        provider = s.VOICE_LLM_PROVIDER
        fb_provider = s.VOICE_LLM_FALLBACK_PROVIDER

        if provider == "runpod":
            try:
                fallback = build(fb_provider) if fb_provider != "runpod" else None
            except Exception as exc:
                logger.warning("Voice LLM fallback (%s) unavailable: %s", fb_provider, exc)
                fallback = None
            if not (s.RUNPOD_LLM_POD_URL and s.RUNPOD_LLM_POD_API_KEY):
                logger.warning("VOICE_LLM_PROVIDER=runpod but RUNPOD_LLM_POD_URL/API_KEY unset; using %s", fb_provider)
                if fallback is None:
                    raise RuntimeError("Voice LLM: Pod not configured and fallback unavailable")
                return fallback
            logger.info("Voice LLM provider: runpod (fallback %s)", fb_provider)
            return PodStreamingLLM(fallback, s.VOICE_RUNPOD_FIRST_TOKEN_TIMEOUT_SECONDS)

        primary = build(provider)
        fallback = None
        if fb_provider and fb_provider != provider:
            try:
                fallback = build(fb_provider)
            except Exception as exc:
                logger.warning("Voice LLM fallback (%s) unavailable: %s", fb_provider, exc)
        if fallback is not None:
            logger.info("Voice LLM provider: %s (fallback %s)", provider, fb_provider)
            return FallbackLLMClient(primary, fallback, first_token_timeout=3.5)
        logger.info("Voice LLM provider: %s", provider)
        return primary

    async def __aenter__(self) -> "SarvamVoiceSession":
        await self._connect_stt()
        if getattr(self._settings, "VOICE_PROACTIVE_INITIATE_SECONDS", 9.0) > 0:
            self._idle_task = asyncio.create_task(self._idle_nudge_loop())
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.save_call_debug()
        for task in (self._idle_task, self._end_speech_flush_task, self._turn_task, self._listen_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        if self._stt_fallback is not None:
            await self._stt_fallback.close()
        if self._stt_ctx is not None:
            try:
                await self._stt_ctx.__aexit__(None, None, None)
            except Exception:
                logger.debug("Error closing Sarvam STT connection", exc_info=True)

    async def _idle_nudge_loop(self) -> None:
        base_wait = float(getattr(self._settings, "VOICE_PROACTIVE_INITIATE_SECONDS", 9.0) or 9.0)
        try:
            while True:
                await asyncio.sleep(1.0)
                if self._idle_nudges_sent >= 2 or not self._history:
                    continue
                if self._audible() or (self._turn_task and not self._turn_task.done()):
                    continue
                if (self._gate is not None and self._gate.is_open) or self._transcript_buffer.strip():
                    continue
                idle_anchor = max(
                    self._last_user_activity,
                    self._playback_until + float(getattr(self._settings, "VOICE_PLAYBACK_TAIL_SECONDS", 0.35)),
                )
                wait_for = base_wait if self._idle_nudges_sent == 0 else base_wait * 2.0
                if time.monotonic() - idle_anchor < wait_for:
                    continue
                self._idle_nudges_sent += 1
                self._last_user_activity = time.monotonic()
                lang_name = {"en": "English", "mr": "Marathi", "hi": "Hinglish"}.get(self._active_lang, "Hinglish")
                nudge_prompt = _idle_nudge_prompt(self._persona, lang_name, self._idle_nudges_sent)
                logger.info("Initiating proactive voice check-in #%d (%s)", self._idle_nudges_sent, self._active_lang)
                self._turn_task = asyncio.create_task(self._run_turn(nudge_prompt, is_opener=True))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Idle nudge loop ended", exc_info=True)

    def _activate_stt_fallback(self, reason: str) -> None:
        s = self._settings
        if self._stt_fallback is not None:
            return
        if s.STT_FALLBACK_PROVIDER != "groq" or not s.GROQ_API_KEY:
            logger.warning("Sarvam STT failed (%s) and Groq STT fallback is unconfigured", reason)
            return
        logger.warning("Activating Groq Whisper STT fallback (%s): %s", s.GROQ_STT_MODEL, reason)
        self._stt_socket = None
        self._stt_fallback = GroqSttFallback(
            api_key=s.GROQ_API_KEY,
            model=s.GROQ_STT_MODEL,
            on_transcript=self._on_fallback_transcript,
            language=self._language if self._language_explicit else None,
        )

    def _on_fallback_transcript(self, text: str) -> None:
        clean = text.strip()
        if clean:
            self._debug_event("stt_final_fallback", text=clean)
            self._start_turn(clean)

    async def _connect_stt(self) -> None:
        try:
            self._stt_ctx = self._client.speech_to_text_streaming.connect(
                language_code=stt_language_code(self._settings.SARVAM_STT_LANGUAGE, self._language, self._language_explicit),
                model=self._settings.SARVAM_STT_MODEL,
                mode=self._settings.SARVAM_STT_MODE,
                sample_rate=str(STT_INPUT_SAMPLE_RATE),
                input_audio_codec=self._settings.SARVAM_STT_INPUT_CODEC,
                vad_signals="true",
                flush_signal="true",
            )
            self._stt_socket = await self._stt_ctx.__aenter__()
            self._stt_socket.on("message", self._on_stt_message)
            self._stt_socket.on("error", lambda e: (logger.error("Sarvam STT error event: %s", e), setattr(self, "_stt_needs_reconnect", True), self._activate_stt_fallback(f"error:{e}")))
            self._stt_socket.on("close", lambda c: (logger.info("Sarvam STT connection closed: %s", c), setattr(self, "_stt_needs_reconnect", True), self._activate_stt_fallback(f"closed:{c}")))
            self._listen_task = asyncio.create_task(self._stt_socket.start_listening())
            self._stt_needs_reconnect = False
        except Exception as exc:
            self._stt_ctx = None
            self._stt_socket = None
            if self._settings.STT_FALLBACK_PROVIDER == "groq" and self._settings.GROQ_API_KEY:
                self._activate_stt_fallback(f"connect:{type(exc).__name__}")
            else:
                raise

    def _flush_stt_transcript(self) -> None:
        if self._end_speech_flush_task and not self._end_speech_flush_task.done():
            self._end_speech_flush_task.cancel()
        self._end_speech_flush_task = None
        user_text = self._transcript_buffer.strip()
        self._transcript_buffer = ""
        self._end_speech_seen = False
        if user_text:
            self._debug_event("stt_final", text=user_text)
            self._start_turn(user_text)

    async def _delayed_end_speech_flush(self, delay: float) -> None:
        await asyncio.sleep(delay)
        if self._end_speech_seen and self._transcript_buffer.strip():
            self._flush_stt_transcript()

    def _on_stt_message(self, message) -> None:
        # Runs inside the SDK's own callback context - keep this fast/non-blocking and hand off
        # real work (the turn pipeline) to a tracked asyncio task, same pattern as the Gemini
        # Live path's background persistence task in voice_ws.py.
        mtype = getattr(message, "type", None)
        if mtype == "events":
            signal = message.data.signal_type
            # Sarvam's START_SPEECH no longer interrupts (2026-12-05): while she is audible it gets no
            # audio, so a signal then is left over from earlier. Silero decides, in send_audio_chunk().
            if signal in ("START_SPEECH", "END_SPEECH") and self._debug_dir:
                self._debug_event("vad", signal=signal)
            if signal == "START_SPEECH":
                self._last_user_activity = time.monotonic()
                self._idle_nudges_sent = 0
                self._end_speech_seen = False
                if self._end_speech_flush_task and not self._end_speech_flush_task.done():
                    self._end_speech_flush_task.cancel()
            elif signal == "END_SPEECH":
                self._end_speech_seen = True
                if self._transcript_buffer.strip():
                    try:
                        loop = asyncio.get_running_loop()
                        if self._end_speech_flush_task and not self._end_speech_flush_task.done():
                            self._end_speech_flush_task.cancel()
                        self._end_speech_flush_task = loop.create_task(self._delayed_end_speech_flush(0.03))
                    except RuntimeError:
                        self._flush_stt_transcript()
        elif mtype == "data":
            transcript = message.data.transcript
            if transcript:
                self._last_user_activity = time.monotonic()
                self._idle_nudges_sent = 0
                self._transcript_buffer += (" " if self._transcript_buffer else "") + transcript.strip()
            detected = getattr(message.data, "language_code", None)
            if detected and detected in _SARVAM_TTS_LANGUAGE_CODES:
                self._detected_language_code = detected
            if self._end_speech_seen:
                self._flush_stt_transcript()

    async def _run_turn(self, user_text: str, is_opener: bool = False) -> None:
        """One full turn: Gemini text reply (streamed) -> sentence-chunked Sarvam TTS calls,
        pipelined so the first sentence starts playing before the rest is generated.

        `is_opener=True` (the synthetic call-just-connected greeting, see open_conversation())
        still sends `user_text` to the LLM as the triggering instruction, but records NEITHER a
        "user" history entry NOR a non-empty transcript.user_text for it — mirrors Gemini Live's
        own behavior, where the opener is sent as a text turn and input_audio_transcription only
        ever fires on real audio, so the instruction text never appears as if the user said it.
        """
        turn_started_at = time.monotonic()
        self._reply_text = ""
        first_audio_at: float | None = None
        avatar_text = ""
        sentence_buffer = ""
        tts_tasks: list[asyncio.Task] = []
        # Preserves audio ordering across multiple pipelined convert_stream() calls - each
        # sentence's audio must play in the order the sentences were generated, not in
        # whichever order their TTS calls happen to finish.
        audio_order: asyncio.Queue = asyncio.Queue()

        async def speak_reply(text: str, emotion: str | None, language_code: str | None = None) -> None:
            """One continuous TTS call for the whole (short) reply, streamed to the client as it
            arrives. One call keeps the rhythm of the sentences connected; the old one-call-per-
            sentence version restarted the intonation at every sentence. The leading emotion tag
            shapes pace, pitch and loudness (see VOICE_EMOTIONS)."""
            text = ensure_terminal_punctuation(text)
            self._reply_text += " " + text
            voice_params = self._delivery_params(emotion)
            logger.info("Voice delivery: emotion=%s model=%s %s", emotion, self._settings.SARVAM_TTS_MODEL, voice_params)
            self._avatar_speaking = True
            self._avatar_speaking_since = time.monotonic()
            dump_dir = self._settings.VOICE_DEBUG_DUMP_DIR
            captured = bytearray() if dump_dir else None
            aligner = PcmAligner()

            async def send_audio(data: bytes) -> None:
                nonlocal first_audio_at
                if not data:
                    return
                if first_audio_at is None:
                    first_audio_at = time.monotonic()
                    logger.info("Turn: first reply audio %.2fs after user stopped talking", first_audio_at - turn_started_at)
                if captured is not None:
                    captured.extend(data)
                await self._queue.put(("audio", data))

            try:
                got_audio = False
                async for chunk in self._client.text_to_speech.convert_stream(
                    text=text,
                    language_code=language_code or self._detected_language_code,
                    speaker=self._voice_name,
                    model=self._settings.SARVAM_TTS_MODEL,
                    speech_sample_rate=self._settings.SARVAM_TTS_SAMPLE_RATE,
                    output_audio_codec="linear16",
                    **voice_params,
                ):
                    if chunk:
                        got_audio = True
                    await send_audio(aligner.feed(chunk))
                if not got_audio:
                    raise RuntimeError("Sarvam TTS stream returned no audio")
            except Exception as tts_exc:
                if self._settings.TTS_FALLBACK_PROVIDER == "gemini" and self._settings.GEMINI_API_KEY:
                    logger.warning("Sarvam TTS failed (%s: %s), using Gemini TTS fallback", type(tts_exc).__name__, tts_exc)
                    gemini_voice = resolve_voice_name(
                        self._persona.get("id") or uuid.UUID(int=0),
                        self._persona.get("gender") or "female",
                        self._settings,
                        name=self._persona.get("name"),
                    ) or "Leda"
                    pcm = await gemini_tts_pcm(
                        text=text,
                        voice_name=gemini_voice,
                        api_key=self._settings.GEMINI_API_KEY,
                        model=self._settings.GEMINI_TTS_MODEL,
                    )
                    if pcm:
                        await send_audio(aligner.feed(pcm))
                    else:
                        raise
                else:
                    raise
            await send_audio(aligner.flush())
            if captured is not None:
                dump_spoken_reply(
                    dump_dir, bytes(captured), self._settings.SARVAM_TTS_SAMPLE_RATE,
                    {"text": text, "emotion": emotion, "model": self._settings.SARVAM_TTS_MODEL,
                     "speaker": self._voice_name, "language_code": language_code or self._detected_language_code,
                     "params": voice_params},
                )

        try:
            history_dicts_all = [{"role": r, "content": c} for r, c in self._history]
            # use_llm=False: a voice turn can't afford to await an LLM language judgment before the
            # reply even starts generating (flagged 2026-11-30) — word-list classify() is instant.
            lang, _lang_usage = await conversation_lang(user_text, history_dicts_all, use_llm=False)
            if self._detected_language_code == "mr-IN" and lang == HINGLISH:
                lang = MR_DEV   # STT heard Marathi even though the transcript carries few Marathi words
            if not is_opener:
                words_in_turn = [w for w in user_text.split() if any(c.isalnum() for c in w)]
                has_dev = any("ऀ" <= ch <= "ॿ" for ch in user_text)
                clear_switch = has_dev or (len(words_in_turn) >= 3 if lang == EN else len(words_in_turn) >= 5)
                if clear_switch or self._active_lang not in ("en", "hi", "mr"):
                    if lang == EN:
                        self._active_lang = "en"
                    elif is_marathi(lang):
                        self._active_lang = "mr"
                    elif lang in (HINGLISH, "hi_dev"):
                        self._active_lang = "hi"
            prompt_lang = self._language if is_opener else self._active_lang
            turn_tts_lang = {"en": "en-IN", "mr": "mr-IN", "hi": "hi-IN"}.get(prompt_lang, "hi-IN")
            sys_prompt = build_voice_prompt(
                self._persona, prompt_lang, user_gender=self._user_gender, now=now_ist(),
            )
            if not is_opener:
                if em_hint := speech_text.detect_emotion_hint(user_text):
                    sys_prompt += f"\n\n## Emotional awareness\n\n{em_hint}"
                if prompt_lang == "en":
                    sys_prompt += "\n\n## Critical language rule\n\nReply 100% in natural spoken English only. Never use Hindi, Hinglish, or Devanagari even if prior history was in Hindi."
                elif prompt_lang == "hi":
                    sys_prompt += "\n\n## Critical language rule\n\nReply in casual Devanagari Hinglish (English words in English letters). Never switch to Marathi or English-only."
            if self._rolling_summary:
                sys_prompt += f"\n\n## Earlier in this conversation (summary)\n\n{self._rolling_summary}\n"
            messages = [SystemMessage(content=sys_prompt)]
            marathi_voice = bridge.enabled() and is_marathi(lang) and not is_opener
            history_view = self._history[-56:]
            if marathi_voice:
                # The model writes simple Hindi and the bridge speaks it as Marathi; it also gets an
                # English gloss of what was said, and sees its own earlier Marathi turns as Hindi.
                note = bridge.MARATHI_PIVOT_NOTE_VOICE
                tail = self._history[-4:]
                gloss, *pivoted = await asyncio.gather(
                    bridge.understand(user_text, lang),
                    *[bridge.to_pivot(c) if r != "user" else _identity(c) for r, c in tail],
                )
                if gloss:
                    note += chr(10) * 2 + bridge.understanding_note(gloss, user_text)
                messages[0] = SystemMessage(content=messages[0].content + chr(10) * 2 + note)
                history_view = [(r, c) for (r, _), c in zip(tail, pivoted)]
            for role, content in history_view:
                messages.append(HumanMessage(content=content) if role == "user" else AIMessage(content=content))
            hangup_after = not is_opener and _is_hangup_request(user_text)
            llm_user_msg = user_text
            if hangup_after:
                llm_user_msg = f"{user_text}\n[Instruction: The caller is saying goodbye / ending the call. Reply with a warm, brief 1-sentence goodbye in character.]"
            elif not is_opener and prompt_lang == "en":
                llm_user_msg = f"{user_text}\n[Language directive: Every single sentence of your reply must be 100% English — do NOT switch into Hindi or Hinglish mid-reply.]"
            elif not is_opener and prompt_lang == "mr":
                llm_user_msg = f"{user_text}\n[Language directive: Reply in Devanagari Marathi only.]"
            messages.append(HumanMessage(content=llm_user_msg))

            seq = 0
            spoken: list[str] = []
            max_sentences = self._settings.VOICE_MAX_SPOKEN_SENTENCES
            avatar_gender, avatar_name = self._persona.get("gender"), self._persona.get("name")

            base_prompt = messages[0].content
            examples = reply_example_lines()
            history_dicts = [{"role": r, "content": c} for r, c in history_view]

            # Sentence-by-sentence speech (QA, 2026-10-31: answers take too long). The Pod writes about 13
            # tokens a second, so a two-sentence reply takes ~3 s to finish; speaking each sentence as soon
            # as it is accepted starts the voice ~1.5 s earlier. Marathi replies still wait for the whole
            # reply because the translation needs it. VOICE_STREAM_SENTENCES=false restores one call.
            stream_sentences = self._settings.VOICE_STREAM_SENTENCES and not marathi_voice
            speech_q: asyncio.Queue = asyncio.Queue()
            speaker_task: asyncio.Task | None = None
            # Fits the model's text to Sarvam: tags, short openers, pauses, tone (app/voice/speech_text.py).
            speech_layer = self._settings.VOICE_SPEECH_LAYER
            split_chunks = speech_text.speech_chunks if speech_layer else _sentence_chunks

            def _tone() -> str | None:
                if speech_layer and not is_opener:
                    return speech_text.tune_emotion(emotion_parser.emotion, user_text)
                return emotion_parser.emotion

            async def _speaker() -> None:
                first = True
                while True:
                    item = await speech_q.get()
                    if item is None:
                        return
                    if speech_layer and not first:
                        await self._queue.put(("audio", speech_text.pause_pcm(self._settings.SARVAM_TTS_SAMPLE_RATE, 110)))
                    first = False
                    await speak_reply(item, _tone(), turn_tts_lang)

            # Keeps the closing question when a reply runs past the sentence cap (speech_text.py).
            turn_max_sentences, sp_words = _turn_length_budget(user_text, max_sentences, is_opener)
            picker = speech_text.SpokenPicker(turn_max_sentences, max_words=sp_words) if speech_layer else None

            def _say(sentence: str) -> None:
                nonlocal speaker_task
                spoken.append(sentence)
                if stream_sentences:
                    speech_q.put_nowait(sentence)
                    if speaker_task is None:
                        speaker_task = asyncio.create_task(_speaker())
                        tts_tasks.append(speaker_task)

            def _speak(sentence: str, allow_retry: bool) -> bool:
                """Queue one sentence for TTS (gender-corrected). True once the spoken-length cap is hit.

                A sentence that copies a prompt example or repeats an earlier avatar line (see
                app/core/reply_guard.py) is never spoken: before anything was said it raises
                _CopiedReply so the whole reply is regenerated with a note; once speech has begun
                it simply ends the reply there."""
                if speech_layer:
                    sentence = speech_text.prepare_for_speech(sentence)
                sentence = clean_for_speech(sentence)
                if not _is_synthesizable(sentence):
                    return False
                reason = needs_rewrite(sentence, examples, history_dicts)
                if reason:
                    if not spoken and allow_retry:
                        raise _CopiedReply(reason, sentence)
                    if spoken:
                        logger.warning("Voice reply cut at a %s sentence: %r", reason, sentence[:60])
                        return True
                sentence = fix_gender_forms(sentence, avatar_gender, avatar_name)
                if picker is not None:
                    chosen, complete = picker.offer(sentence)
                    for chunk in chosen:
                        _say(chunk)
                    return complete
                _say(sentence)
                words = sum(len(x.split()) for x in spoken)
                return bool(turn_max_sentences) and (len(spoken) >= turn_max_sentences or words >= sp_words)

            turn_llm = self._llm
            if (
                not is_opener
                and self._settings.RUNPOD_LLM_POD_URL
                and is_explicit_conversation(user_text, self._history)
            ):
                turn_llm = PodStreamingLLM(self._llm, self._settings.VOICE_RUNPOD_FIRST_TOKEN_TIMEOUT_SECONDS)

            capped = False
            reason = ""
            for attempt in range(3):
                allow_retry = attempt < 2
                avatar_text, sentence_buffer, capped = "", "", False
                emotion_parser = _EmotionTagParser()
                if attempt:
                    messages[0] = SystemMessage(content=base_prompt + chr(10) * 2 + REWRITE_NOTES[reason])
                stream = turn_llm.astream_text(messages)
                try:
                    async for raw_delta in stream:
                        delta = emotion_parser.feed(raw_delta)
                        if not delta:
                            continue
                        avatar_text += delta
                        sentence_buffer += delta
                        complete, sentence_buffer = split_chunks(sentence_buffer, final=False)
                        for sentence in complete:
                            if _speak(sentence, allow_retry):
                                capped = True
                                break
                        if capped:
                            break
                    if not capped:
                        flushed = emotion_parser.flush()
                        sentence_buffer += flushed
                        avatar_text += flushed
                        complete, _ = split_chunks(sentence_buffer, final=True)
                        for sentence in complete:
                            if _speak(sentence, allow_retry):
                                break
                    break
                except _CopiedReply as copied:
                    reason = copied.reason
                    logger.warning("Voice reply regenerated (%s): %r", reason, copied.sentence[:60])
                finally:
                    aclose = getattr(stream, "aclose", None)
                    if aclose is not None:
                        try:
                            await aclose()
                        except Exception:
                            pass
            if picker is not None:
                for chunk in picker.finish():     # no question came, so the waiting sentence is spoken
                    _say(chunk)
            if spoken:
                if capped or len(spoken) < len([x for x in re.split(_SENTENCE_BOUNDARY, avatar_text) if x.strip()]):
                    logger.info("Voice reply capped to %d sentence(s) for speech", len(spoken))
                avatar_text = " ".join(spoken)
            else:
                avatar_text = fix_gender_forms(avatar_text, avatar_gender, avatar_name)

            if spoken and stream_sentences:
                speech_q.put_nowait(None)    # the last sentence is queued; let the speaker finish and stop
                await speaker_task
            elif spoken:
                spoken_text = " ".join(spoken)
                if marathi_voice:
                    spoken_text = await bridge.localize_reply(
                        spoken_text, MR_DEV, avatar_gender=avatar_gender, voice=True
                    )
                    # fix_gender_forms() above (line ~704) only ran on the pre-translation Hindi-
                    # Devanagari draft; this corrects the actual spoken Marathi (2026-12-01).
                    spoken_text = fix_marathi_gender_forms(spoken_text, avatar_gender)
                    avatar_text = spoken_text
                await speak_reply(spoken_text, _tone(), "mr-IN" if marathi_voice else turn_tts_lang)
            else:
                self._avatar_speaking = True
                self._avatar_speaking_since = time.monotonic()

        except asyncio.CancelledError:
            logger.info("Turn cancelled (interrupted mid-flight)")
            raise
        except Exception as exc:
            # (2026-10-01, found live on the actual deployment) Previously uncaught entirely -
            # an LLM/TTS failure (quota, network, a real outage) left the user in total silence:
            # no audio, no transcript frame, nothing, with the actual exception only surfacing
            # as an orphaned "Task exception was never retrieved" asyncio warning that nothing
            # was watching for. Logged properly here, and the avatar says something instead of
            # going silent - better than nothing even though it can't fix a real upstream outage.
            # type(exc).__name__ included explicitly (2026-10-02) - some exceptions (asyncio's
            # own TimeoutError among them, plausible here given max_retries/timeout above) have
            # an empty str(), which left a real log line reading "...going silent: " with nothing
            # after the colon in a live log - useless for telling a timeout apart from anything
            # else that might reach this branch.
            logger.error(
                "Turn failed (LLM/TTS error), telling the user instead of going silent: %s: %s",
                type(exc).__name__, exc,
            )
            avatar_text = _FALLBACK_ERROR_TEXT.get(self._language, _FALLBACK_ERROR_TEXT["en"])
            try:
                # Deliberately self._tts_language_code (the conversation's fixed configured
                # language), NOT self._detected_language_code like synthesize() above uses -
                # _FALLBACK_ERROR_TEXT only has en/hi copy, so if the user's most recently
                # detected language were something else (e.g. Tamil), pronouncing this fixed
                # en/hi text with that language's phonetics would be a real mismatch, not an
                # improvement.
                fallback_aligner = PcmAligner()
                async for chunk in self._client.text_to_speech.convert_stream(
                    text=avatar_text,
                    language_code=self._tts_language_code,
                    speaker=self._voice_name,
                    model=self._settings.SARVAM_TTS_MODEL,
                    speech_sample_rate=self._settings.SARVAM_TTS_SAMPLE_RATE,
                    output_audio_codec="linear16",
                    **tts_voice_params(
                        self._settings.SARVAM_TTS_MODEL, self._tts_pace, self._tts_pitch, self._tts_loudness,
                        self._settings.SARVAM_TTS_TEMPERATURE, None,
                    ),
                ):
                    if data := fallback_aligner.feed(chunk):
                        await self._queue.put(("audio", data))
                if data := fallback_aligner.flush():
                    await self._queue.put(("audio", data))
            except Exception:
                logger.error("Fallback TTS also failed - genuinely silent this turn", exc_info=True)
        finally:
            self._avatar_speaking = False
            self._avatar_speaking_since = None
            # See send_audio_chunk()'s comment - covers the gap between the server considering
            # this turn done and the client actually finishing physical speaker playback. A turn
            # dropped before it said anything must not close the mic on a caller still talking.
            if first_audio_at is not None:
                self._mute_mic_until = time.monotonic() + 0.25
            for t in tts_tasks:
                if not t.done():
                    t.cancel()
            # Cancel AND await, same reasoning as __aexit__'s _turn_task/_listen_task fix above -
            # cancelling without awaiting left these synthesize() tasks' own convert_stream()
            # generator teardown running as untracked orphans, which could race against each
            # other (multiple sentences cancelled in the same tick, e.g. on barge-in) and surface
            # as "aclose(): asynchronous generator is already running" (found live, 2026-10-12).
            if tts_tasks:
                await asyncio.gather(*tts_tasks, return_exceptions=True)

        if not is_opener:
            self._history.append(("user", user_text))
        # A provider's own refusal boilerplate must not become context for later turns, or the
        # model keeps refusing the whole call (same bug as text chat, found live 2026-10-14). The
        # caller already heard it - audio streams as it's generated, so it can't be intercepted
        # before TTS here - but it never gets re-sent to the LLM.
        if is_refusal(avatar_text):
            logger.warning("Voice reply was a provider refusal, kept out of history: %r", avatar_text[:80])
        else:
            self._history.append(("assistant", avatar_text))
        if len(self._history) - self._summarized_count >= 40 and (self._summary_task is None or self._summary_task.done()):
            self._summary_task = asyncio.create_task(self._compact_older_history())
        transcript = TurnTranscript(user_text="" if is_opener else user_text, avatar_text=avatar_text)
        transcript.has_content = True
        logger.info(
            "Turn complete | user=%r avatar=%r | total turn time %.2fs",
            transcript.user_text[:160], avatar_text[:160], time.monotonic() - turn_started_at,
        )
        self._debug_event("turn_done", user=transcript.user_text[:200], avatar=transcript.avatar_text[:200])
        await self._queue.put(("turn_complete", transcript))
        if hangup_after:
            remaining = max(0.0, self._playback_until - time.monotonic())
            if remaining > 0:
                await asyncio.sleep(min(remaining + 0.3, 6.0))
            await self._queue.put(("hangup", {"reason": "user_goodbye"}))

    async def _compact_older_history(self) -> None:
        cutoff = min(len(self._history) - 32, self._summarized_count + 30)
        if cutoff <= self._summarized_count:
            return
        slice_msgs = self._history[self._summarized_count : cutoff]
        lines = [f"{r}: {c}" for r, c in slice_msgs]
        prompt = f"Previous recap: {self._rolling_summary or 'None'}\n\nNewer turns:\n" + "\n".join(lines)
        try:
            text, _ = await asyncio.wait_for(
                self._llm.agenerate([
                    SystemMessage(
                        content="Summarize key topics, promises, events, and inside jokes from these conversation turns in 3-5 concise third-person bullet points for long-call continuity."
                    ),
                    HumanMessage(content=prompt),
                ]),
                timeout=12.0,
            )
            if text and text.strip():
                self._rolling_summary = text.strip()[:900]
                self._summarized_count = cutoff
        except Exception:
            logger.debug("Rolling voice summary skipped", exc_info=True)

    def _debug_event(self, kind: str, **fields) -> None:
        """Timestamped marker (seconds from call start, which is also the offset into the saved mic WAV)."""
        if self._debug_dir:
            self._debug_events.append({"t": round(time.monotonic() - self._debug_t0, 2), "event": kind, **fields})

    def save_call_debug(self) -> None:
        """Write the whole call's mic audio (16 kHz mono WAV) and the event list next to the per-reply
        recordings. Never raises."""
        if not self._debug_dir or not self._debug_mic:
            return
        import json
        import wave
        from datetime import datetime
        from pathlib import Path

        try:
            out = Path(self._debug_dir)
            out.mkdir(parents=True, exist_ok=True)
            stem = "call-" + datetime.now().strftime("%Y%m%d-%H%M%S")
            with wave.open(str(out / f"{stem}-mic.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(STT_INPUT_SAMPLE_RATE)
                w.writeframes(bytes(self._debug_mic[: len(self._debug_mic) - len(self._debug_mic) % 2]))
            (out / f"{stem}-events.json").write_text(
                json.dumps(self._debug_events, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            logger.warning("Voice call debug save failed", exc_info=True)

    async def send_audio_chunk(self, pcm16_bytes: bytes) -> None:
        # Dropped, not forwarded, while the avatar is speaking or shortly after (2026-10-02,
        # found live): the client (app/static/voice_test.html) captures mic audio with a bare
        # getUserMedia({audio: true}) and plays TTS replies back through raw Web Audio API
        # nodes - neither goes through a path the browser's own acoustic echo cancellation
        # reliably covers (AEC needs the output to be a recognized "reference" stream, which
        # raw AudioBufferSourceNode playback isn't; this is the same no-AEC-without-WebRTC
        # limitation already flagged elsewhere in this project, now concretely hitting Sarvam's
        # STT). Confirmed live: multiple real turns had `user_text` come back as a verbatim
        # chunk of the AVATAR'S OWN PREVIOUS reply - its own speaker output being picked up by
        # the mic and transcribed as if the user said it, triggering a feedback loop of
        # rapid-fire bogus turns. This can't fully replace real client-side AEC (true barge-in
        # mid-reply is also suppressed by this, a real tradeoff), but it directly stops this
        # specific failure mode. The 1.2s tail after _avatar_speaking flips back to False covers
        # the gap between the SERVER considering a turn done and the CLIENT actually finishing
        # physical playback, which the server can't observe directly.
        muted = self._audible()
        if self._debug_dir:
            self._debug_mic += pcm16_bytes
            if muted != self._debug_muted:
                self._debug_muted = muted
                self._debug_event("mic_muted" if muted else "mic_live")
        if muted != self._listening_muted:
            self._listening_muted = muted
            if self._detector is not None:
                self._detector.reset()
                base_floor = self._caller.floor() if self._caller else None
                self._detector.min_dbfs = (
                    None
                    if base_floor is None
                    else (-30.0 if self._caller.usual is None else max(base_floor + 2.0, -32.0))
                )
        if muted:
            # While she is audible nothing goes to speech-to-text; Silero listens for a real interruption.
            if self._detector is not None and self._detector.feed(pcm16_bytes):
                self._last_user_activity = time.monotonic()
                self._idle_nudges_sent = 0
                logger.info("Caller spoke over the avatar - interrupting")
                self._debug_event("barge_in")
                preroll = self._detector.preroll()
                await self.interrupt()
                self._after_barge_in = True
                self._listening_muted = False
                await self._transcribe(preroll)
            return
        if self._gate is not None and self._caller is not None:
            self._gate._caller = self._caller
            was_open = self._gate.is_open
            for chunk in self._gate.feed(pcm16_bytes):
                self._last_user_activity = time.monotonic()
                self._idle_nudges_sent = 0
                self._caller.observe(chunk)
                await self._transcribe(chunk)
            if was_open and not self._gate.is_open:
                flush_fn = getattr(self._stt_socket, "flush", None)
                if callable(flush_fn) and self._stt_fallback is None:
                    try:
                        await flush_fn()
                    except Exception:
                        pass
            return
        if self._caller:
            self._caller.observe(pcm16_bytes)
        await self._transcribe(pcm16_bytes)

    async def _reconnect_stt(self) -> None:
        async with self._reconnect_lock:
            if not self._stt_needs_reconnect and self._listen_task and not self._listen_task.done():
                return
            if self._stt_ctx is not None:
                try:
                    await self._stt_ctx.__aexit__(None, None, None)
                except Exception:
                    pass
                self._stt_ctx = None
                self._stt_socket = None
            await self._connect_stt()

    async def _transcribe(self, pcm16_bytes: bytes) -> None:
        if self._stt_fallback is not None:
            self._stt_fallback.feed(pcm16_bytes)
            return
        try:
            if self._stt_ctx is not None and (self._stt_needs_reconnect or (self._listen_task and self._listen_task.done())):
                await self._reconnect_stt()
            await self._stt_socket.transcribe(
                audio=base64.b64encode(pcm16_bytes).decode(), encoding="audio/wav", sample_rate=STT_INPUT_SAMPLE_RATE
            )
        except Exception as exc:
            self._activate_stt_fallback(f"transcribe:{type(exc).__name__}")
            if self._stt_fallback is not None:
                self._stt_fallback.feed(pcm16_bytes)
                return
            try:
                self._stt_needs_reconnect = True
                await self._reconnect_stt()
                await self._stt_socket.transcribe(
                    audio=base64.b64encode(pcm16_bytes).decode(), encoding="audio/wav", sample_rate=STT_INPUT_SAMPLE_RATE
                )
            except Exception:
                raise

    async def receive(self):
        while True:
            kind, payload = await self._queue.get()
            if kind == "audio":      # handed to the client now: it plays after whatever came before
                seconds = len(payload) / (self._settings.SARVAM_TTS_SAMPLE_RATE * 2)
                self._playback_until = max(time.monotonic(), self._playback_until) + seconds
            yield (kind, payload)

    def _delivery_params(self, emotion: str | None) -> dict:
        """The TTS keyword arguments for one reply in this avatar's voice and this emotion."""
        mult_pace, add_pitch, mult_loud = VOICE_EMOTIONS.get(emotion or "", (1.0, 0.0, 1.0))
        pace = min(1.16, max(0.82, self._tts_pace * mult_pace))
        pitch = min(0.20, max(-0.20, self._tts_pitch + add_pitch))
        loudness = min(1.15, max(0.78, self._tts_loudness * mult_loud))
        return tts_voice_params(
            self._settings.SARVAM_TTS_MODEL, pace, pitch, loudness, self._settings.SARVAM_TTS_TEMPERATURE, emotion
        )

    def _greeting_key(self, emotion: str, text: str, lang_code: str) -> str:
        return greetings.cache_key(
            self._settings.SARVAM_TTS_MODEL, self._voice_name, lang_code, self._delivery_params(emotion), clean_for_speech(text)
        )

    async def _greeting_audio(self, emotion: str, text: str, lang_code: str) -> bytes | None:
        """The opener's audio: from the cache, or rendered once now and cached. None if rendering failed."""
        key = self._greeting_key(emotion, text, lang_code)
        if pcm := greetings.load(key):
            return pcm
        try:
            buf = bytearray()
            async for chunk in self._client.text_to_speech.convert_stream(
                text=ensure_terminal_punctuation(clean_for_speech(text)),
                language_code=lang_code,
                speaker=self._voice_name,
                model=self._settings.SARVAM_TTS_MODEL,
                speech_sample_rate=self._settings.SARVAM_TTS_SAMPLE_RATE,
                output_audio_codec="linear16",
                **self._delivery_params(emotion),
            ):
                buf += chunk
        except Exception:
            logger.warning("Greeting render failed, the model will open the call instead", exc_info=True)
            return None
        pcm = bytes(buf[: len(buf) - len(buf) % 2])
        if pcm:
            greetings.save(key, pcm)
        return pcm or None

    def _pick_greeting(self) -> tuple[str, str, str]:
        lang = greetings.greeting_language(self._language)
        options = greetings.candidates(self._language, self._persona.get("gender"), self._user_gender)
        lang_code = greetings.tts_language_code(lang)
        emotion, text = greetings.pick(
            options, lambda o: greetings.load(self._greeting_key(o[0], o[1], lang_code)) is not None
        )
        return emotion, text, lang_code

    async def _play_instant_greeting(self) -> bool:
        """Speak a ready-made opener the moment the call connects. False means "could not", and the
        caller falls back to the model-written opener."""
        started = time.monotonic()
        emotion, text, lang_code = self._pick_greeting()
        pcm = await self._greeting_audio(emotion, text, lang_code)
        if not pcm:
            return False
        self._avatar_speaking = True
        self._avatar_speaking_since = time.monotonic()
        self._reply_text = text
        try:
            frame = 3840   # 80 ms at 24 kHz, whole samples
            for i in range(0, len(pcm), frame):
                await self._queue.put(("audio", pcm[i:i + frame]))
        finally:
            self._avatar_speaking = False
            self._avatar_speaking_since = None
            self._mute_mic_until = time.monotonic() + 1.2
        self._history.append(("assistant", text))
        transcript = TurnTranscript(user_text="", avatar_text=text)
        transcript.has_content = True
        logger.info("Instant greeting sent in %.2fs: %r", time.monotonic() - started, text)
        self._debug_event("turn_done", user="", avatar=text[:200])
        await self._queue.put(("turn_complete", transcript))
        if hangup_after:
            remaining = max(0.0, self._playback_until - time.monotonic())
            if remaining > 0:
                await asyncio.sleep(min(remaining + 0.3, 6.0))
            await self._queue.put(("hangup", {"reason": "user_goodbye"}))
        # Render the other openers in the background so later calls vary. Each costs about Rs 0.2, once.
        self._warm_task = asyncio.create_task(self._warm_other_greetings(lang_code))
        return True

    async def _warm_other_greetings(self, lang_code: str) -> None:
        try:
            for emotion, text in greetings.candidates(self._language, self._persona.get("gender"), self._user_gender):
                await self._greeting_audio(emotion, text, lang_code)
        except Exception:
            logger.debug("greeting warm-up stopped", exc_info=True)

    async def open_conversation(self) -> None:
        """Prompt the avatar to speak first, right after the call connects. With VOICE_INSTANT_GREETING
        (default) a ready-made opener is played at once (see app/voice/greetings.py); if that is off or
        fails, the model writes the opener as before, after a short wait.

        The wait before the model-written opener (2026-10-01): reported live as "connects, immediately
        shows an error" on some calls. NOT independently root-caused (the greeting's own model call
        failing from a quota ceiling already explains it); the delay is a cheap mitigation, scoped to this
        class so the Gemini Live path is unaffected.
        """
        if self._settings.VOICE_INSTANT_GREETING:
            try:
                if await self._play_instant_greeting():
                    return
            except Exception:
                logger.warning("Instant greeting failed, falling back to the model opener", exc_info=True)
        await asyncio.sleep(1.5)
        self._turn_task = asyncio.create_task(self._run_turn(OPENING_TURN_TEXT, is_opener=True))


async def prewarm_greetings() -> None:
    """Render and cache each active avatar's first Hindi opener at server start, so even the first call
    to an avatar is instant. Costs about Rs 0.2 per avatar the first time and nothing once cached. Never
    raises: a missing Sarvam balance must not stop the app from starting."""
    settings = get_settings()
    if settings.VOICE_PROVIDER != "sarvam" or not settings.VOICE_INSTANT_GREETING or not settings.VOICE_PREWARM_GREETINGS:
        return
    try:
        from sqlalchemy import select

        from app.db.session import AsyncSessionLocal
        from app.models.avatar import Avatar
        from app.voice.live_session import resolve_sarvam_voice_name

        async with AsyncSessionLocal() as db:
            avatars = (await db.execute(select(Avatar).where(Avatar.is_active.is_(True)))).scalars().all()
        rendered = 0
        for a in avatars:
            voice = resolve_sarvam_voice_name(a.id, a.gender, settings, name=a.name)
            session = SarvamVoiceSession({"name": a.name, "gender": a.gender, "persona": ""}, "hi", voice)
            emotion, text = greetings.candidates("hi", a.gender, None)[0]
            if await session._greeting_audio(emotion, text, "hi-IN"):
                rendered += 1
        logger.info("Greeting prewarm done: %d of %d avatars ready", rendered, len(avatars))
    except Exception:
        logger.warning("Greeting prewarm skipped", exc_info=True)
