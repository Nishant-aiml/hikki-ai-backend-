"""Wraps a Gemini Live (bidiGenerateContent) session for one voice call.

Decision (2026-09-22, see app/core/config.py): Gemini's own Live API does
STT + reasoning + TTS in one streaming session instead of stitching a
separate STT/TTS vendor in front of the same LLM. Same persona system
prompt as text chat (app/graph/persona_prompt.py) — one avatar, two output
modalities, never two separate "voices" for the same character.

Audio format (fixed by the API, not a choice made here): input 16kHz mono
PCM16 raw bytes, output 24kHz mono PCM16 raw bytes. The client (mobile app)
is responsible for capturing/playing at those rates — this module neither
resamples nor transcodes.
"""
import asyncio
import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.core.config import Settings, get_settings
from app.graph.persona_prompt import build_system_prompt
from app.core.clock import now_ist

logger = logging.getLogger("app.voice.live_session")

INPUT_MIME_TYPE = "audio/pcm;rate=16000"

# Sent as the opening turn the instant a call connects (2026-09-28, hotfix) — without this the
# avatar just sat in silence until the user spoke first, unlike text chat where the very first
# message in a conversation is already an in-character greeting. Phrased as an instruction, not
# a literal line to read aloud, so the avatar's actual opener still varies per persona/language
# instead of every avatar saying the same canned sentence.
OPENING_TURN_TEXT = (
    "(The call has just connected and the user hasn't said anything yet. Greet them warmly and "
    "start the conversation, in character.)"
)



# Explicit 1:1 override for the current real avatar roster (2026-09-28), keyed by name.
# The hash-based pool pick below does NOT guarantee distinct voices — confirmed live against
# the real DB's 10 avatars: with 7 female avatars against a 7-slot pool, sha256-mod collisions
# put only 3 distinct voices across all 7 (three avatars landed on "Despina" alone). This
# hardcodes a real 1:1 assignment for the 10 avatars that actually exist today (per CLAUDE.md's
# Milestone 1 roster: 7 female, 3 male) instead of leaving it to chance. Keyed by name, not id —
# this app and Hikki's Django backend share one real Postgres, so these names/ids are stable,
# not per-environment. Falls back to the hash-based pool pick for any avatar not listed here
# (e.g. a new one added later); that fallback can still collide once more unlisted avatars of
# one gender exist than that gender's pool has slots — add the new avatar here when that happens
# rather than relying on the fallback indefinitely.
_VOICE_OVERRIDES_BY_NAME: dict[str, str] = {
    "arjun": "Puck", "kabir": "Charon", "rohan": "Fenrir",
    "ananya": "Leda", "tina": "Kore", "riya": "Aoede", "shweta": "Callirrhoe",
    "priya": "Autonoe", "simran": "Despina", "neha": "Erinome",
    "meher": "Zephyr", "anika": "Sulafat", "kavya": "Laomedeia", "diya": "Gacrux",
}

# Same idea, for the Sarvam pipeline's own speaker roster (2026-09-29, app/voice/sarvam_session.py)
# — picked independently from the Gemini mapping above (an avatar's Gemini voice and Sarvam voice
# don't need to correspond to each other). Where an avatar's own name happens to literally be one
# of Sarvam's real speaker names (kabir, rohan, priya, simran, neha — all real Indian first names
# on both sides), used that one directly for readability; picked a distinct one for the rest.
# "shweta" (2026-10-08: renamed from "Ishita" in the live DB — the name key below was updated to
# match, but "shweta" isn't itself one of Sarvam's real speaker names the way "ishita" coincidentally
# was, so this one keeps the distinct pick "ritu" instead of a self-matching name) — see the
# "Keyed by name, not id" comment above this dict: that assumption about name stability turned out
# to be wrong in practice (this exact avatar was renamed), which is exactly why every entry here
# needs updating by hand when a name changes, not just this one.
# 2026-10-31 (QA): Kabir and Rohan swapped their voices, so Kabir now speaks with "rohan" and Rohan with "kabir".
_SARVAM_VOICE_OVERRIDES_BY_NAME: dict[str, str] = {
    "arjun": "aditya", "kabir": "rohan", "rohan": "kabir",
    "ananya": "shreya", "tina": "tanya", "riya": "kavya", "shweta": "ritu",
    "priya": "priya", "simran": "simran", "neha": "neha",
    "meher": "pooja", "anika": "ishita", "kavya": "shruti", "diya": "roopa",
}

# bulbul:v4-flash speakers: distinct natural human companion/conversational/romantic/late-night voices.
_SARVAM_V4_VOICES_BY_NAME: dict[str, str] = {
    "shweta": "suman_hi_companion",
    "meher": "ritu_hi_social_lively",
    "anika": "shalini_hi_companion",
    "kavya": "kavya_hi_conversational",
    "simran": "sanchita_hi_romantic",
    "priya": "simran_hi_latenight",
    "diya": "sarika_hi_conversation",
    "arjun": "aditya_hi_conversational",
    "kabir": "shubh_enhi_companion",
    "rohan": "kabir_hi_conversational",
    # Legacy DB/test aliases (kept distinct so zero collisions occur):
    "ananya": "ishita_enhi_companion",
    "neha": "shreya_hi_conversational",
    "riya": "roopa_hi_companion",
    "tina": "ritu_hi_conversation",
}
# For an avatar added later: natural conversational companion voices.
_SARVAM_V4_POOL_FEMALE = ["aparna_en_companion", "amelia_en_conversational", "simran_hi_conversation"]
_SARVAM_V4_POOL_MALE = ["mohit_hi_conversational", "rahul_hi_conversational", "aayan_hi_conversational"]


def _resolve_voice_name(
    avatar_id: uuid.UUID,
    gender: str,
    name: str | None,
    overrides: dict[str, str],
    pool_female: list[str],
    pool_male: list[str],
) -> str | None:
    if name:
        clean_name = name.strip().lower().removesuffix(" (draft name)").strip()
        if override := overrides.get(clean_name):
            return override
    pool = pool_male if gender == "male" else pool_female
    if not pool:
        return None
    index = int(hashlib.sha256(str(avatar_id).encode()).hexdigest(), 16) % len(pool)
    return pool[index]


def resolve_voice_name(avatar_id: uuid.UUID, gender: str, settings: Settings, name: str | None = None) -> str | None:
    """Pick a Gemini prebuilt voice for this avatar — an explicit override for the current real
    roster (see _VOICE_OVERRIDES_BY_NAME above) if `name` is given and matches one, otherwise a
    deterministic pick from a gender-appropriate pool (GEMINI_VOICE_POOL_FEMALE/MALE in
    app/core/config.py) so at least an unlisted/new avatar still gets a gender-appropriate voice
    instead of always the same global default. Hashed with sha256 rather than Python's built-in
    hash() (randomized per process via PYTHONHASHSEED for str) so the same avatar gets the same
    voice across restarts, not a new random one each time the app boots.
    """
    return _resolve_voice_name(
        avatar_id, gender, name, _VOICE_OVERRIDES_BY_NAME, settings.GEMINI_VOICE_POOL_FEMALE, settings.GEMINI_VOICE_POOL_MALE
    )


def resolve_sarvam_voice_name(avatar_id: uuid.UUID, gender: str, settings: Settings, name: str | None = None) -> str | None:
    """Same as resolve_voice_name, for Sarvam's own speaker roster (see
    _SARVAM_VOICE_OVERRIDES_BY_NAME above and SARVAM_VOICE_POOL_FEMALE/MALE in
    app/core/config.py) — kept as a separate function/override map rather than a `provider`
    branch on the same one, since the two rosters are unrelated and an avatar's Gemini voice and
    Sarvam voice are picked independently.

    The roster follows SARVAM_TTS_MODEL, because v3 and v4-flash accept different speaker names.
    SARVAM_VOICE_OVERRIDE (test only) forces one speaker for every avatar."""
    if settings.SARVAM_VOICE_OVERRIDE:
        return settings.SARVAM_VOICE_OVERRIDE
    if settings.SARVAM_TTS_MODEL.startswith("bulbul:v4"):
        return _resolve_voice_name(
            avatar_id, gender, name, _SARVAM_V4_VOICES_BY_NAME, _SARVAM_V4_POOL_FEMALE, _SARVAM_V4_POOL_MALE
        )
    return _resolve_voice_name(
        avatar_id, gender, name, _SARVAM_VOICE_OVERRIDES_BY_NAME, settings.SARVAM_VOICE_POOL_FEMALE, settings.SARVAM_VOICE_POOL_MALE
    )

# A hard cap so one call can't run forever on a stuck/looping session — matches the same
# safety net used in the reference project this pipeline was checked against.
MAX_TURNS = 1000
MAX_CONSECUTIVE_ERRORS = 5
# Substrings seen in real Gemini Live errors that mean "this connection is done, don't
# retry" — retrying these just burns the backoff budget on something that'll never recover.
FATAL_ERROR_SUBSTRINGS = (
    "service is currently unavailable",
    "deadline expired",
    "internal error",
    "connection closed",
    "1011",
)


def _preview(text: str, limit: int = 160) -> str:
    """One-line, length-capped preview of a transcript for logging — the raw text can be a
    full paragraph and multi-line; logs should stay scannable turn-to-turn, not dump essays."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


@dataclass
class TurnTranscript:
    """Accumulated text for one back-and-forth turn, filled in as
    transcription events arrive, consumed (and persisted) on turn_complete."""

    user_text: str = ""
    avatar_text: str = ""
    has_content: bool = field(default=False, init=False)


class VoiceSession:
    """One Gemini Live connection for one voice call. Use as an async
    context manager — opens on __aenter__, closes on __aexit__ (or on any
    exception unwinding through it, so a dropped WS doesn't leak the
    upstream Gemini connection)."""

    def __init__(self, persona: dict, language: str, voice_name: str | None, user_gender: str = "male") -> None:
        self._persona = persona
        self._language = language
        # Resolved by the caller (see resolve_voice_name above) from the avatar's own id/gender,
        # not read from a single global setting anymore — see GEMINI_VOICE_POOL_FEMALE/MALE.
        self._voice_name = voice_name
        # (2026-09-28, hotfix) Was never passed at all before this — build_system_prompt's own
        # default ("male") was silently used for every voice call regardless of who the real
        # user is, so a female user always got male-addressed Hindi verb forms ("kaisa hai" not
        # "kaisi hai"). Text chat already threads this through (see
        # chat_service.get_user_gender + app/graph/nodes/generate_response.py) — this makes
        # voice match it exactly, via the same best-effort accounts_user.gender lookup.
        self._user_gender = user_gender
        self._settings = get_settings()
        self._client = genai.Client(api_key=self._settings.GEMINI_API_KEY)
        self._connect_cm = None
        self.session = None

    async def __aenter__(self) -> "VoiceSession":
        speech_config = None
        if self._voice_name:
            # language_code (2026-09-27): there is no prebuilt voice literally labeled
            # "Indian" — the 30 prebuilt voices (Kore, Leda, Puck, ...) are named/described by
            # tone only (Firm, Youthful, Upbeat, ...), never by accent or ethnicity, confirmed
            # against Google's own voice-list docs, not assumed. Accent comes from this separate
            # language_code field instead. Live-tested directly against this exact model
            # (gemini-2.5-flash-native-audio-latest, real account, real calls) since the docs'
            # general 24-language claim doesn't hold for every model snapshot: en-GB, en-AU, and
            # every other Indian regional code tried (bn-IN, ta-IN, te-IN, mr-IN, gu-IN, kn-IN,
            # ml-IN, pa-IN, ur-IN) were all rejected outright by this model with "Unsupported
            # language code" — only en-US and hi-IN actually connect. That happens to line up
            # exactly with this project's own SUPPORTED_LANGUAGES (en/hi), so no English-language
            # reply can get an Indian-accented voice on this model no matter what's configured
            # here — hi-IN is the one real lever, and only for Hindi-language conversations.
            language_code = {"hi": "hi-IN"}.get(self._language, "en-US")
            speech_config = types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self._voice_name)
                ),
                language_code=language_code,
            )

        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=build_system_prompt(
                self._persona, self._language, modality="voice", user_gender=self._user_gender,
                now=now_ist(),
            ),
            # Both directions transcribed to text — this is how we get a persistable
            # chat history out of an audio-only call, into the same Message table text
            # chat already uses (see app/voice/persistence.py).
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            # "Emotionally expressive and realistic voice interaction" — contract Section 1.3.
            # Made toggleable (2026-09-27), not just hardcoded True: side-by-side code review
            # against Book_AI_Reader_backend (a reference project of the author's own, known to
            # feel fast) found it does NOT enable this at all in its own working config. That's
            # a real, plausible speed-vs-expressiveness tradeoff, not proven either way yet —
            # affective-dialog processing is reasonably likely to add generation latency, but
            # this hasn't been isolated from the VAD fixes below in an actual side-by-side test.
            # Flip GEMINI_AFFECTIVE_DIALOG_ENABLED=false in .env to test that specific variable
            # in isolation before deciding to trade away a contracted feature for raw speed.
            enable_affective_dialog=self._settings.GEMINI_AFFECTIVE_DIALOG_ENABLED,
            speech_config=speech_config,
            # thinking_config, new (2026-09-27): never set before — this was the missing piece,
            # found by actually enumerating every field LiveConnectConfig supports instead of
            # only re-checking the ones already in use. `thinking_budget` "0 is DISABLED, -1 is
            # AUTOMATIC, default values and allowed ranges are model dependent" per the SDK's own
            # field description — meaning this model has very likely been spending some amount
            # of unrequested reasoning time before generating each spoken reply, on every single
            # turn, the whole time. That's a much more direct explanation for a multi-second
            # first-audio delay than VAD timing or model-snapshot choice, both already tested
            # without closing the gap. Disabled outright: a casual companion persona reply
            # ("short, human-like, WhatsApp-style" per persona_prompt.py) doesn't need extended
            # reasoning, and thinking tokens aren't part of what gets spoken anyway. Confirmed
            # live against this exact model (gemini-2.5-flash-native-audio-latest) before
            # shipping — it accepted the field rather than erroring, so this model does support
            # it. Isolated on purpose: model pin and realtime_input_config are unchanged from the
            # last confirmed-stable test, only this one new variable was added.
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            # realtime_input_config, reverted back to None (2026-09-27, same day as the last
            # two edits to this line — see git history for the full back-and-forth). The
            # end_of_speech-only version tested here for less than one real call before a
            # DIFFERENT, more serious bug showed up on turn 2: the whole session died with
            # "1007 ... audio content type not supported for this model configuration." Two
            # things changed in the same test (this VAD tweak AND the GEMINI_LIVE_MODEL pin
            # below), so which one actually caused it isn't isolated yet — a synthetic script
            # trying to reproduce it with fake audio just hung instead of giving a clean
            # answer, real speech behaves differently from placeholder bytes in ways that
            # matter for VAD/turn-boundary behavior. Reverting BOTH unverified changes back to
            # the one combination that's actually been proven stable across a real multi-turn
            # call (no crash, 3 clean turns, ~3-3.7s first-audio latency) rather than stacking a
            # second untested tweak on top of a first. The latency question is still open, but
            # a working call that's slow beats a fast one that dies on turn 2 — re-test THIS
            # exact config first to reconfirm it's stable again before touching either variable,
            # then change one at a time with a real call in between, not two at once.
            realtime_input_config=None,
        )

        self._connect_cm = self._client.aio.live.connect(model=self._settings.GEMINI_LIVE_MODEL, config=config)
        self.session = await self._connect_cm.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._connect_cm is not None:
            await self._connect_cm.__aexit__(exc_type, exc, tb)

    async def send_audio_chunk(self, pcm16_bytes: bytes) -> None:
        await self.session.send_realtime_input(audio=types.Blob(data=pcm16_bytes, mime_type=INPUT_MIME_TYPE))

    async def open_conversation(self) -> None:
        """Prompt the avatar to speak first, right after the call connects, instead of sitting
        in silence until the user says something (2026-09-28, hotfix) — mirrors how text chat's
        very first message in a conversation is already an in-character greeting. Call this once,
        right after entering the session, before forwarding any client audio.

        Sent as a text client-content turn, not audio, so it can never pollute the input
        transcript: input_audio_transcription only fires on real audio input, not on client text
        turns, so only the avatar's own spoken reply (real audio + output_transcription) shows up
        in the resulting turn_complete, exactly like any normal turn — nothing about this needs
        special-casing downstream in receive() or in voice_ws.py.
        """
        await self.session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part(text=OPENING_TURN_TEXT)]),
            turn_complete=True,
        )

    async def receive(self):
        """Yields (event_kind, payload) pairs:
        - ("audio", bytes)              — raw 24kHz PCM16 to play back
        - ("turn_complete", TurnTranscript) — one turn's transcripts, ready to persist
        - ("interrupted", None)         — the avatar was barged-in on; the caller must tell
          the client to stop playing/flush whatever audio it already has queued for the turn
          that was just cut off, since more audio (from the new turn) is about to follow.
          Always immediately followed by a ("turn_complete", ...) with whatever partial
          transcript exists, still worth persisting even though playback of it was cut short.
        Anything else the API sends (tool calls, go_away, etc.) is logged and skipped —
        not used by this feature yet.

        Real bug fixed here (2026-09-22, found via a live test that only ever produced
        one turn then went silent until timeout): `session.receive()` returns an iterator
        scoped to ONE turn, not the whole call — the SDK expects you to call it again for
        every new turn. The original version here called it once and iterated it for the
        entire session, which is why only the first reply ever came through. Confirmed
        against a reference project (Book_AI_Reader_backend, checked for this exact
        pattern) that re-acquires `.receive()` inside its per-turn loop — same fix ported
        here, logic only, nothing copied verbatim.
        """
        turn_number = 0
        consecutive_errors = 0

        while turn_number < MAX_TURNS:
            turn_number += 1
            transcript = TurnTranscript()
            # Timing, added 2026-09-27 to actually answer "why does it take time to reply"
            # instead of guessing: last_user_speech_at is updated on every input-transcription
            # chunk, so once it stops moving it's a good proxy for "the user finished talking."
            # first_audio_at is set once, on the first reply audio byte. The gap between the
            # two is the number that matters for perceived responsiveness — the total turn
            # duration also includes however long the reply itself takes to speak, which for
            # a multi-sentence reply is legitimately several seconds on its own, not "lag".
            turn_started_at = time.monotonic()
            last_user_speech_at: float | None = None
            first_audio_at: float | None = None

            try:
                async for message in self.session.receive():
                    consecutive_errors = 0
                    content = message.server_content
                    if content is None:
                        continue

                    # Barge-in: the user started talking again before the avatar finished
                    # its reply. Gemini stops generating and tells us via `interrupted` —
                    # drop whatever's left of this turn rather than playing a reply the
                    # avatar didn't finish "saying".
                    #
                    # This only ever stopped US from generating/forwarding more audio for the
                    # old turn — it never told the CLIENT to stop playing whatever audio bytes
                    # it had already received and buffered for that turn. On a real interruption,
                    # the tail end of the old (cut-off) reply would keep playing on the client
                    # while the new turn's audio started arriving right behind it — two replies
                    # overlapping. Fixed (2026-09-27) by yielding a dedicated "interrupted" event
                    # so the caller (app/api/websockets/voice_ws.py) can tell the client to flush
                    # its playback buffer immediately, before any of the new turn's audio shows up.
                    if content.interrupted:
                        logger.info(
                            "Turn %d interrupted by user, discarding partial reply | user=%r avatar_so_far=%r",
                            turn_number, _preview(transcript.user_text), _preview(transcript.avatar_text),
                        )
                        yield ("interrupted", None)
                        break

                    if content.input_transcription and content.input_transcription.text:
                        transcript.user_text += content.input_transcription.text
                        transcript.has_content = True
                        last_user_speech_at = time.monotonic()

                    if content.output_transcription and content.output_transcription.text:
                        transcript.avatar_text += content.output_transcription.text
                        transcript.has_content = True

                    if content.model_turn:
                        for part in content.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                if first_audio_at is None:
                                    first_audio_at = time.monotonic()
                                    reply_latency = (
                                        f"{first_audio_at - last_user_speech_at:.2f}s after user stopped talking"
                                        if last_user_speech_at is not None
                                        else f"{first_audio_at - turn_started_at:.2f}s since turn start (no input transcript seen)"
                                    )
                                    logger.info("Turn %d: first reply audio %s", turn_number, reply_latency)
                                yield ("audio", part.inline_data.data)

                    if content.turn_complete:
                        break

                if transcript.has_content:
                    logger.info(
                        "Turn %d complete | user=%r avatar=%r | total turn time %.2fs",
                        turn_number, _preview(transcript.user_text), _preview(transcript.avatar_text),
                        time.monotonic() - turn_started_at,
                    )
                    yield ("turn_complete", transcript)

            except Exception as exc:
                # The SDK itself catches the raw websockets ConnectionClosed and re-raises
                # it as its own APIError(code=<ws close code>, ...) — confirmed by reading
                # google/genai/live.py directly AND constructing one to check its real
                # attributes at runtime, not guessed either time: `.status` is always None
                # here (that's for HTTP responses elsewhere in the SDK), the close code
                # actually lands in `.code`. Its __str__ renders as e.g. "1000 None", which
                # is exactly what showed up in testing before this fix. code 1000 is a
                # clean/normal close — either side ended the call as expected, not an
                # error, so end quietly instead of burning a retry cycle on a connection
                # that's already gone.
                if isinstance(exc, genai_errors.APIError) and exc.code == 1000:
                    logger.info("Gemini Live session closed normally after turn %d", turn_number)
                    return

                consecutive_errors += 1
                lowered = str(exc).lower()

                if any(fatal in lowered for fatal in FATAL_ERROR_SUBSTRINGS):
                    logger.error("Fatal Gemini Live error, ending call: %s", exc)
                    return
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    logger.error("Too many consecutive Gemini Live errors (%d), ending call", consecutive_errors)
                    return

                backoff = min(2**consecutive_errors, 10)
                logger.warning(
                    "Gemini Live turn %d error (%d/%d), retrying in %ds: %s",
                    turn_number, consecutive_errors, MAX_CONSECUTIVE_ERRORS, backoff, exc,
                )
                await asyncio.sleep(backoff)

        logger.warning("Voice call reached MAX_TURNS (%d), ending", MAX_TURNS)
