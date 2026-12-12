"""Central app configuration, read from environment variables.

Every value that could differ between dev/staging/prod or that is a secret
lives here and only here — nothing below should be hardcoded elsewhere.
See /.env.example at the repo root for the full list of variables.
"""
from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- App ---
    APP_ENV: Literal["dev", "staging", "prod"] = "dev"
    APP_NAME: str = "Cerevora Companion API"
    CORS_ORIGINS: list[str] = ["http://localhost:3000"]

    # --- Auth (this API's own tokens — used for admin/local-testing accounts) ---
    JWT_SECRET_KEY: str = "CHANGE_ME_IN_ENV"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    REFRESH_TOKEN_EXPIRE_DAYS: int = 14

    # --- External auth passthrough (Hikki's existing Django/DRF backend) ---
    # Users already authenticate against Hikki's own backend (phone+OTP / Google) — this API
    # must not require a second login. See app/services/external_auth.py: a bearer token is
    # accepted here if (a) its signature verifies against these settings — SimpleJWT signs with
    # Django's SECRET_KEY by default, HS256, unless Hikki configured SIMPLE_JWT['SIGNING_KEY']
    # separately, in which case EXTERNAL_JWT_SECRET_KEY must be that value instead — AND (b) its
    # jti is found in `token_blacklist_outstandingtoken` and absent from
    # `token_blacklist_blacklistedtoken` in the SAME Postgres database this API already connects
    # to (DATABASE_URL) — signature verification alone doesn't know about a logout-blacklisted
    # token that hasn't expired yet, so both checks matter. Unset EXTERNAL_JWT_SECRET_KEY disables
    # this path entirely (falls through to this API's own JWT_SECRET_KEY only).
    EXTERNAL_JWT_SECRET_KEY: str | None = None
    EXTERNAL_JWT_ALGORITHM: str = "HS256"
    # SimpleJWT's default claim name for the user's primary key — confirm against Hikki's actual
    # SIMPLE_JWT settings (USER_ID_CLAIM) if tokens fail to decode.
    EXTERNAL_JWT_USER_ID_CLAIM: str = "user_id"

    # --- TEMPORARY: open-access testing mode ---
    # When true, every protected endpoint skips token verification entirely and resolves to
    # TESTING_USER_ID — no Authorization header needed at all, so curl/Postman can call anything
    # directly while EXTERNAL_JWT_SECRET_KEY is still unresolved. See app/api/deps.py
    # get_current_user. Hard-blocked from ever running with APP_ENV=prod (see app/main.py's
    # startup check) — flipping this back to false restores normal auth.
    AUTH_DISABLED_FOR_TESTING: bool = False
    TESTING_USER_ID: str | None = None

    # --- Database ---
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/cerevora"
    # Was `echo=APP_ENV == "dev"` (always on in dev) — SQLAlchemy's echo attaches its own
    # handler directly to the sqlalchemy.engine.Engine logger, which dumps every raw SQL
    # statement and bypasses normal log-level filtering. That was flooding the console during
    # a live voice-call debugging session (2026-09-27) and burying the actually-useful logs.
    # Opt-in only now — flip to true in .env when actually debugging a query.
    SQL_ECHO: bool = False

    # --- Redis (sessions / short-term memory / LangGraph checkpointing) ---
    REDIS_URL: str = "redis://localhost:6379/0"
    # "memory" = LangGraph's in-process MemorySaver (fine for local dev, lost on restart).
    # "redis" = persist checkpoints in Redis so sessions survive restarts / multiple workers.
    CHECKPOINT_BACKEND: Literal["memory", "redis"] = "memory"

    # --- LLM provider (abstracted — see app/llm/client.py) ---
    # Swapping providers should never require touching graph logic.
    LLM_PROVIDER: Literal["sarvam", "gemini"] = "sarvam"
    LLM_TEMPERATURE: float = 0.7

    SARVAM_LLM_MODEL: str = "sarvam-105b-conversations"
    SARVAM_LLM_TIMEOUT_SECONDS: float = 25.0

    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-3.1-flash-lite"

    # Groq is NOT used for LLMs anywhere; kept strictly for Whisper STT fallback (Option A).
    GROQ_API_KEY: str | None = None
    GROQ_STT_MODEL: str = "whisper-large-v3-turbo"
    STT_FALLBACK_PROVIDER: Literal["groq", "none"] = "groq"

    # --- Private-mode LLM override (optional) ---
    PRIVATE_LLM_PROVIDER: Literal["sarvam", "gemini"] | None = None
    PRIVATE_LLM_MODEL: str | None = None

    # --- Side-call model (structured-output helper calls) ---
    # Primary = Sarvam 105B (json_schema); fallback = RunPod Pod (Gemma 3 27B json_schema).
    SIDE_LLM_PROVIDER: Literal["sarvam", "gemini", "runpod"] | None = "sarvam"
    SIDE_LLM_FALLBACK_PROVIDER: Literal["sarvam", "gemini", "runpod"] | None = "runpod"
    SIDE_LLM_RUNPOD_TIMEOUT_SECONDS: float = 6.0
    SIDE_LLM_MODEL: str | None = None
    SIDE_LLM_TEMPERATURE: float | None = None

    @field_validator(
        "SIDE_LLM_PROVIDER", "SIDE_LLM_FALLBACK_PROVIDER", "SIDE_LLM_MODEL", "SIDE_LLM_TEMPERATURE",
        "RUNPOD_LLM_POD_TOP_P", mode="before"
    )
    @classmethod
    def _blank_side_llm_to_none(cls, v):
        # A blank `SIDE_LLM_PROVIDER=` line (e.g. copied from .env.example) means "unset", not an
        # invalid empty enum/number that would stop the app booting.
        return None if isinstance(v, str) and not v.strip() else v

    # --- RunPod self-hosted LLM, private chat ONLY (2026-10-02, app/llm/runpod_client.py) ---
    # A custom vLLM worker (confirmed live, NOT a LangChain-compatible chat model — raw
    # text_completion shape, no tool-calling/structured-output support, so grade_engagement.py/
    # detect_image_intent.py never route here regardless of this flag; only
    # generate_response.py's private-mode reply does). Off by default — must be explicitly
    # enabled once an endpoint is actually deployed and confirmed live, same pattern as
    # IMAGE_GENERATION_ENABLED below.
    RUNPOD_PRIVATE_LLM_ENABLED: bool = True
    RUNPOD_LLM_ENDPOINT_ID: str | None = None
    # Blank falls back to RUNPOD_API_KEY (the image endpoint's key) — a different endpoint can
    # live under a different RunPod account, see docs/runpod-integration-notes.txt §1.
    RUNPOD_LLM_API_KEY: str | None = None
    # Per-turn race budget (app/graph/nodes/generate_response.py): RunPod is tried first every
    # private turn, and the caller falls back to client_for_turn's Sarvam model for THAT
    # turn if RunPod hasn't answered within this many seconds — a user should never wait longer
    # for a private reply than a normal chat turn already takes, cold worker or not. The timed-
    # out RunPod call is NOT cancelled — it keeps running as a tracked background task so the
    # worker is warm for the NEXT turn instead of the attempt being wasted.
    RUNPOD_LLM_TIMEOUT_SECONDS: float = 10.0
    # Ceiling for how long a background (already-fallen-back-to) RunPod call is allowed to keep
    # running before being given up on entirely — cold starts were measured taking 95-165s live
    # against this exact endpoint, so this needs real headroom, not just RUNPOD_LLM_TIMEOUT_SECONDS.
    RUNPOD_LLM_MAX_WAIT_SECONDS: float = 300.0
    RUNPOD_LLM_MAX_TOKENS: int = 200
    RUNPOD_NORMAL_LLM_ENABLED: bool = False
    RUNPOD_LLM_POD_URL: str | None = None
    RUNPOD_LLM_POD_API_KEY: str | None = None
    # Must match the model name the Pod's vLLM was started with (use an abliterated/uncensored
    # Gemma 3 27B checkpoint on RunPod for explicit private chat).
    RUNPOD_LLM_POD_MODEL: str = "google/gemma-3-27b-it"
    # Sampling temperature on the Pod path. 0.65 looked cleaner than 0.8 in live tests on this
    # 8B model (fewer stray tokens/drift); not a tuned value, just the better of two tried.
    RUNPOD_LLM_POD_TEMPERATURE: float = 0.7
    # Nucleus sampling on the Pod path. None = server default. 0.9 with temperature 0.6 gave
    # shorter, less interview-style replies than 0.7/default in a live A/B (2026-10-14).
    RUNPOD_LLM_POD_TOP_P: float | None = None
    # How the Pod is called for text replies. "chat" = /v1/chat/completions with a messages list
    # (the model's own chat template; correct for Llama-3). "completions" = the OLD flat ChatML
    # prompt through /v1/completions, kept because it reads more casual/texty on this model (also
    # slightly less stable: occasional loops/artifacts). Flip this to A/B in the real app.
    RUNPOD_LLM_POD_API: Literal["chat", "completions"] = "chat"

    # --- Voice (Sarvam pipeline) text LLM selector (2026-10-13, app/voice/sarvam_session.py) ---
    # Which model writes the spoken reply on the Sarvam STT -> LLM -> TTS path. "gemini" is the
    # long-standing default (unchanged unless this is set). "runpod" streams from the always-on
    # Pod (needs RUNPOD_LLM_POD_URL/RUNPOD_LLM_POD_API_KEY); if the Pod's first token doesn't
    # arrive within VOICE_RUNPOD_FIRST_TOKEN_TIMEOUT_SECONDS, THAT turn uses
    # VOICE_LLM_FALLBACK_PROVIDER instead. Not used by the Gemini Live pipeline (one provider
    # doing STT+reasoning+TTS natively).
    VOICE_LLM_PROVIDER: Literal["sarvam", "gemini", "runpod"] = "sarvam"
    VOICE_LLM_FALLBACK_PROVIDER: Literal["sarvam", "gemini", "runpod"] = "runpod"
    VOICE_RUNPOD_FIRST_TOKEN_TIMEOUT_SECONDS: float = 4.0
    # Hard cap on how many sentences of the LLM's reply are spoken on the Sarvam path (2026-10-22).
    # Prompting alone didn't keep Mistral's spoken replies to a few seconds (live test: 24-43 words,
    # 9-15 s of audio), so the pipeline stops after this many sentences, or once ~30 words have been
    # spoken, and the cut text is also what's stored as the avatar's transcript/history. 0 = no cap.
    VOICE_MAX_SPOKEN_SENTENCES: int = 10
    VOICE_PROACTIVE_INITIATE_SECONDS: float = 9.0
    # Debug only: a folder path makes every spoken reply also be saved there as a WAV plus a JSON with
    # the text, emotion, TTS settings and measured loudness, so a voice problem can be inspected
    # offline. Unset = off. The files contain conversation text, so never enable it for real users.
    VOICE_DEBUG_DUMP_DIR: str | None = None
    # Play a ready-made opener the moment a call connects instead of waiting for the model (QA, 2026-10-31:
    # 4-5 s of silence after ringing). Falls back to the model-written opener if it cannot. See
    # app/voice/greetings.py. VOICE_PREWARM_GREETINGS renders the first Hindi opener per avatar at startup.
    VOICE_INSTANT_GREETING: bool = True
    # Speak each sentence as soon as it is written instead of after the whole reply (QA, 2026-10-31).
    VOICE_STREAM_SENTENCES: bool = True
    # Rewrite the voice model's text so Sarvam reads it naturally: drop tags and stage directions, keep
    # short openers with their sentence, pause between sentences, calm a lively tone when the caller
    # sounds low (2026-11-30, app/voice/speech_text.py). false = the previous behaviour, for comparison.
    VOICE_SPEECH_LAYER: bool = True
    # Interrupting the avatar (Sarvam path, 2026-12-05, app/voice/barge_in.py). Silero VAD decides on the
    # server: only speech this long, above this probability, cuts her off; knocks, typing and a short
    # "hmm" do not. The client needs echo cancellation (or earphones). false = she cannot be interrupted.
    VOICE_BARGE_IN_ENABLED: bool = True
    VOICE_BARGE_IN_THRESHOLD: float = 0.72
    VOICE_BARGE_IN_MIN_MS: int = 600
    # How long after the caller should have heard the end of a reply the server starts listening again.
    VOICE_PLAYBACK_TAIL_SECONDS: float = 0.35
    # Do not answer (or be interrupted by) speech far quieter than the caller's own voice: a television
    # or people talking across the room. See CallerLevel in app/voice/barge_in.py.
    VOICE_BACKGROUND_FILTER_ENABLED: bool = True
    # How many of the conversation's latest messages (text and voice) a new call starts with, so the
    # avatar remembers earlier talk (QA, 2026-10-31). 0 = start every call with a blank memory.
    VOICE_CONTEXT_MESSAGES: int = 60
    VOICE_PREWARM_GREETINGS: bool = True
    # Test only: use this one Sarvam speaker for every avatar, male ones included. Leave unset: each
    # avatar then has its own voice, picked for SARVAM_TTS_MODEL (v3 or v4-flash) in live_session.py.
    SARVAM_VOICE_OVERRIDE: str | None = None

    # --- Voice calling (Milestone 2, app/voice/live_session.py) ---
    # These three were set in .env from day one (2026-09-22) but never declared here — since
    # SettingsConfigDict uses extra="ignore", pydantic-settings silently dropped them instead of
    # erroring at startup, so the app booted fine and only blew up (AttributeError) the first
    # time a real voice call hit VoiceSession.__aenter__. Declaring them is the actual fix;
    # extra="ignore" stays as-is (needed so unrelated stray env vars don't hard-fail startup),
    # so any future new setting used in code MUST be added here too, not just to .env.
    # Reverted back to "-latest" (2026-09-27, same day it was pinned to Book_AI_Reader_
    # backend's exact dated snapshot). That pin was tested for exactly one real call before
    # turn 2 died with "audio content type not supported for this model configuration" — a
    # hard functional break, not just a latency question. The VAD tuning in live_session.py
    # changed in the same test, so it isn't proven which change caused it, but "-latest" is
    # the one confirmed stable across multiple real turns earlier in this debugging session —
    # reverting to the known-working value instead of guessing further. If the dated-snapshot
    # pin is revisited later, change ONLY that (not also the VAD config) and test a real
    # multi-turn call before concluding anything about it.
    GEMINI_LIVE_MODEL: str = "gemini-2.5-flash-native-audio-latest"
    # Prebuilt voice pools, grouped by commonly-perceived vocal gender. Replaces the single
    # GEMINI_VOICE_NAME (2026-09-28, hotfix) — that one default ("Leda") was going to every
    # avatar regardless of gender, including male ones, and every female avatar sounded
    # identical to every other. Google's own docs label these 30 prebuilt voices by tone only
    # (Firm, Warm, Upbeat, ...), never by gender — this grouping is this project's own
    # best-effort classification of the public voice catalog, NOT verified by ear in this
    # environment (no audio playback available here, only text/API access) — spot-check a
    # couple of real calls per pool before treating this as final. See
    # app/voice/live_session.py resolve_voice_name() for how a specific avatar's voice is
    # picked from these (deterministic per avatar id, not random per call — same avatar always
    # gets the same voice). Leave a pool empty to fall back to Gemini's own default voice for
    # that gender.
    # Expanded 2026-09-28 to use more of Gemini's full 30-voice catalog (was 7/6) — more
    # headroom means fewer avatars sharing a voice as the roster grows. Confidence on the
    # newer, less-commonly-referenced names (Laomedeia, Pulcherrima, Vindemiatrix, Sulafat,
    # Umbriel, Rasalgethi, Schedar, Sadachbia, Sadaltager, Zubenelgenubi, Achird) is lower than
    # the original 13 — still not verified by ear here. A confident, complete-by-ear pass over
    # all 30 in Google AI Studio (aistudio.google.com/app/live, named directly in Gemini's own
    # Live API docs as the intended way to audition voices) would be worth doing before this
    # list grows much further.
    GEMINI_VOICE_POOL_FEMALE: list[str] = [
        "Leda", "Kore", "Aoede", "Callirrhoe", "Autonoe", "Despina", "Erinome",
        "Zephyr", "Laomedeia", "Achernar", "Gacrux", "Pulcherrima", "Vindemiatrix", "Sulafat",
    ]
    GEMINI_VOICE_POOL_MALE: list[str] = [
        "Puck", "Charon", "Fenrir", "Orus", "Enceladus", "Iapetus",
        "Umbriel", "Algenib", "Rasalgethi", "Alnilam", "Schedar", "Achird", "Zubenelgenubi", "Sadachbia", "Sadaltager",
    ]
    # Not currently applied — realtime_input_config is back to None in live_session.py (see
    # its comment). Left declared for whenever VAD tuning gets re-tested in isolation.
    GEMINI_VAD_SILENCE_DURATION_MS: int = 500
    # "Emotionally expressive voice output" per contract Section 1.3 — but Book_AI_Reader_
    # backend (the fast reference) doesn't enable this at all. Real, unproven-either-way
    # tradeoff — see the enable_affective_dialog comment in live_session.py. Flip to false only
    # to A/B test the speed difference, not as a permanent default; the contract wants this on.
    GEMINI_AFFECTIVE_DIALOG_ENABLED: bool = True
    # Hotfix (2026-09-28), requested by Cerevora — voice-call transcripts stop being written to
    # companion_chatmessage entirely until re-enabled. The call itself still works exactly the
    # same (audio in/out, live transcript JSON frames to the client) — this only stops the
    # after-the-fact DB write in chat_service.persist_voice_turn. Text chat is NOT affected by
    # this flag at all, only voice. Flip back to true to resume persisting voice history.
    VOICE_TRANSCRIPT_PERSISTENCE_ENABLED: bool = False

    # --- Voice provider switch (2026-09-29) ---
    # "gemini" = the integrated Gemini Live pipeline above (one session does STT+LLM+TTS).
    # "sarvam" = Sarvam AI for STT+TTS (built for Indian languages/dialects) with Gemini kept as
    # a plain TEXT LLM in between (app/voice/sarvam_session.py) — three independent connections
    # instead of Gemini Live's one integrated session, so turn-boundary detection and
    # interruption are handled by this app's own code instead of the provider's.
    VOICE_PROVIDER: Literal["gemini", "sarvam"] = "sarvam"

    SARVAM_API_KEY: str | None = None
    SARVAM_STT_MODEL: str = "saaras:v4"
    SARVAM_STT_MODE: str = "codemix"
    SARVAM_STT_LANGUAGE: str = "unknown"
    SARVAM_TTS_MODEL: str = "bulbul:v4-flash"
    GEMINI_TTS_MODEL: str = "gemini-2.5-flash-preview-tts"
    TTS_FALLBACK_PROVIDER: Literal["gemini", "none"] = "gemini"
    # input_audio_codec for the STT streaming connect() call — confirmed live 2026-09-29: raw
    # headerless PCM16LE (this project's own client wire format, same as sent to Gemini Live)
    # works directly with "pcm_s16le", no WAV-header wrapping needed. The per-chunk transcribe()
    # call's own `encoding` field is separately pydantic-validated to only accept the literal
    # "audio/wav" in this SDK version regardless of actual byte format — that's a fixed/vestigial
    # label, not a real behavior switch; the real interpretation is governed by this setting.
    SARVAM_STT_INPUT_CODEC: str = "pcm_s16le"
    # bulbul:v3 uses an entirely different 36-speaker roster than bulbul:v2 (old names like
    # "anushka"/"abhilash" are REJECTED outright on v3, confirmed live via a real 400 error that
    # listed the current valid roster) — these are real Indian first names, not abstract
    # mythological ones like Gemini's catalog, so gender classification here is higher-confidence
    # than the Gemini pools, but still this project's own reading of common Hindi/Indian naming
    # convention, not an official label from Sarvam (their API doesn't expose a gender field
    # either). "mani" in particular is a lower-confidence pick (commonly a nickname for
    # Manish/Manoj, male, but ambiguous) — swap it out first if a real call disagrees.
    SARVAM_VOICE_POOL_FEMALE: list[str] = [
        "ritu", "priya", "neha", "pooja", "simran", "kavya", "ishita",
        "shreya", "roopa", "tanya", "shruti", "suhani", "kavitha",
    ]
    SARVAM_VOICE_POOL_MALE: list[str] = [
        "aditya", "ashutosh", "rahul", "rohan", "amit", "dev", "ratan", "varun", "manan",
        "sumit", "kabir", "aayan", "shubh", "advait", "anand", "tarun", "sunny", "mani",
        "gokul", "vijay", "mohit", "rehan", "soham",
    ]
    # Matches Gemini Live's 24kHz output so the client-side playback path needs no changes when
    # switching VOICE_PROVIDER. The live probe (2026-09-29) only exercised speech_sample_rate=
    # 16000 (matching STT's own input rate, for a same-rate loopback test) — 24000 itself hasn't
    # been live-verified yet, confirm it's honored exactly (no resampling surprises) once
    # SarvamVoiceSession is wired up and testable end-to-end.
    SARVAM_TTS_SAMPLE_RATE: int = 24000
    # Expressiveness controls (2026-10-01, found live — replies were coming through flat/
    # "reading a script") — none of these were being passed at all before this, every call ran
    # on Sarvam's own bare defaults. Confirmed real parameters on bulbul:v3's convert_stream()
    # via the installed SDK's own signature (inspect.signature), not Sarvam's docs — those are
    # incomplete here (the overview page only documents `pace`, not `pitch`/`loudness`/
    # `temperature`, though all three are real accepted kwargs). Important limit this can't
    # fix: Sarvam TTS only ever sees the plain text handed to it — it has no awareness of the
    # conversation's emotional context the way Gemini Live does (the same model doing the
    # reasoning there also generates the audio) — these knobs can make delivery sound more
    # natural/varied, not give it that contextual awareness. Values below are a reasoned
    # starting point from each parameter's own documented range/semantics, NOT verified by ear
    # in this environment (no audio playback here) — a real listening test is the only way to
    # actually confirm these help; adjust from here based on that, not from this comment alone.
    SARVAM_TTS_PACE: float = 0.99  # 1.0 = natural human speed
    SARVAM_TTS_PITCH: float = 0.0  # 0.0 = neutral
    SARVAM_TTS_LOUDNESS: float = 0.98  # 1.0 = unchanged
    # Female-avatar-specific tuning (2026-10-12, requested: "sweeter, more pleasant, engaging,
    # feminine") — deliberately separate from the base values above, which stay neutral and
    # still apply to male avatars. A higher pitch and a touch slower pace are the standard TTS
    # levers for a warmer, sweeter-reading female voice; loudness nudged up slightly for more
    # presence/engagement. Same caveat as above: reasoned from each parameter's documented
    # range, not confirmed by ear in this environment — needs a real listening test, and these
    # are a starting point to adjust from, not a final tuning.
    SARVAM_TTS_PITCH_FEMALE: float = 0.0
    SARVAM_TTS_PACE_FEMALE: float = 0.99
    SARVAM_TTS_LOUDNESS_FEMALE: float = 0.95
    # Controls output randomness/variation per bulbul:v3's own param description — set above
    # the ~0.6 figure seen referenced for this param (not confirmed as a true default, SDK
    # signature shows no default at all) on the theory that MORE variation reads as more
    # expressive/human, less as the same flat cadence every line — the actual mechanism (and
    # whether it meaningfully affects perceived "emotion" at all) isn't independently verified.
    SARVAM_TTS_TEMPERATURE: float = 0.7  # documented range 0.01-1.0, default 0.6, 0.7-0.8 suits personas, higher risks artifacts

    # --- i18n (scaffolding only — see app/i18n) ---
    # Hinglish is the default (2026-10-22); English and Marathi are supported alongside it.
    DEFAULT_LANGUAGE: str = "hi"
    # Language bridge (2026-10-26, app/i18n/bridge.py): the reply model writes Hinglish and Sarvam turns it
    # into Marathi (translation) or Devanagari (transliteration) for users who write that way. Needs
    # SARVAM_API_KEY. Any failure or timeout falls back to the untranslated reply.
    LANGUAGE_BRIDGE_ENABLED: bool = True
    LANGUAGE_BRIDGE_TIMEOUT_SECONDS: float = 6.0
    SUPPORTED_LANGUAGES: list[str] = ["en", "hi", "mr"]
    # LLM-judged language detection (2026-11-30, app/i18n/detect.py): the hardcoded Marathi/Hindi
    # word lists in classify() are brittle — new vocabulary the lists don't know about silently
    # misses. detect_language_llm() asks the side-call model (client_for_side_call, same path as
    # grading/image-intent) to judge the language directly instead, with the word-list result kept
    # only as a fast local fallback when the LLM call is disabled/times out/errors, and logged
    # against it on every call via the "app.i18n.detect.review" logger so disagreements between the
    # two can be reviewed and fed back into the word lists by hand — a log+review loop, not
    # automated retraining (no training pipeline/vector store exists in this app to retrain against).
    # OFF by default (same convention as RUNPOD_PRIVATE_LLM_ENABLED/PROACTIVE_FOLLOWUP_ENABLED
    # above) — adds a real network round-trip to every turn's language decision and has not been
    # live-verified yet; flip on only after confirming latency/accuracy against a real account.
    LANGUAGE_DETECT_LLM_ENABLED: bool = False
    LANGUAGE_DETECT_LLM_TIMEOUT_SECONDS: float = 1.5

    # --- Engagement-based upgrade nudge + free-tier gating ("push to pay") ---
    # A dedicated grading call (app/graph/nodes/grade_engagement.py) classifies the emotional
    # tone of each user message (flirty/caring/deep_bond — NOT distress/crisis, "vulnerable" is
    # structurally excluded from this whole mechanic) BEFORE the persona reply is generated, and
    # a routing function (app/graph/graph.py route_after_grading) decides — in code, not via LLM
    # judgment — whether to gate the turn behind a paywall (app/graph/nodes/gate_response.py) or
    # let chat_service.py attach a softer, cooldown-limited nudge to a normal reply. This is a
    # monetization/UX decision with real dark-pattern risk (see India's CCPA 2023 Dark Patterns
    # Guidelines, which name "Nagging" as a prohibited pattern) — trigger criteria, nudge copy,
    # gate copy, and every number below are PLACEHOLDERS needing product/legal sign-off before
    # this ships to real users.
    PUSH_TO_PAY_ENABLED: bool = True

    # Soft nudge cadence, per engagement_signal — how often push_to_pay can actually reach the
    # client for a given signal, regardless of what the LLM suggests per turn. A signal not listed
    # here falls back to PUSH_TO_PAY_DEFAULT_COOLDOWN_MINUTES. "vulnerable" is never nudged — that's
    # a hard code-level override in generate_response.py, not a cooldown.
    PUSH_TO_PAY_COOLDOWN_BY_SIGNAL_MINUTES: dict[str, int] = {
        "flirty": 15,
        "deep_bond": 10,
        "caring": 30,
        "curious": 60,
    }
    PUSH_TO_PAY_DEFAULT_COOLDOWN_MINUTES: int = 45

    # Hard gate: how many flirty/caring/deep_bond replies a non-premium user gets, lifetime,
    # before those specific signal types stop being answered in-character and get a paywall
    # response instead (neutral/curious small talk stays unlimited either way). No payment
    # gateway is wired up yet — is_premium is flipped manually via PATCH /api/admin/users/{id}
    # for now; a real webhook-driven billing integration is separate future work.
    FREE_TIER_ENGAGEMENT_LIMIT: int = 15

    # --- Image generation (Milestone 2, 2026-10-01) — self-hosted model on RunPod Serverless.
    # See docs/runpod-integration-notes.txt §1 for the job API this is built against. Cerevora
    # signed off on GENERAL (non-suggestive) image generation on 2026-09-29 (same doc, §5) — the
    # suggestive/"bikini level" content named in the contract's Section 1.5 stays blocked
    # regardless of this flag; nothing in this code path can produce it. See CLAUDE.md
    # Compliance Flags. Off by default until a real endpoint is deployed and confirmed live.
    IMAGE_GENERATION_ENABLED: bool = False

    # --- Voice top-up enforcement (2026-10-27, app/services/media_quota.py) ---
    # When true, voice calls read/write the backend team's subscription_* billing tables
    # (`subscription_voicewallet`, `subscription_wallettransaction`, `subscription_usagelog`,
    # `subscription_voicesession`). Off by default so deployments against an existing prod DB
    # without those tables (or without billing-write permission) behave like HIKKI-MODEL-main
    # and never query or mutate them. Flip to true in .env only if the backend team wants AI-side
    # voice billing enabled. Images are not covered by this: the backend sends `image_allowed`.
    MEDIA_QUOTA_ENFORCED: bool = False
    # A voice call is refused below this many seconds of top-up balance (placeholder, not agreed
    # with the backend team): a call shorter than this is cut off before it is useful.
    VOICE_MIN_BALANCE_SECONDS: int = 10

    RUNPOD_API_KEY: str | None = None
    RUNPOD_IMAGE_ENDPOINT_ID: str | None = None
    # POST /run + poll /status, deliberately not /runsync — runsync's inline wait is bounded by
    # its own request timeout, and a cold-starting worker (scale-to-zero between requests) has
    # been directly observed taking well past typical runsync budgets (docs/runpod-integration-
    # notes.txt §1/§5). Polling tolerates a slow cold start instead of mistaking it for a dead
    # endpoint. Values are a reasoned starting point (not live-verified against this project's
    # actual worker yet, since no endpoint is deployed) — widen RUNPOD_IMAGE_MAX_WAIT_SECONDS
    # first if real cold starts exceed it, same lesson as the reference project's 180s->300s fix.
    RUNPOD_IMAGE_POLL_INTERVAL_SECONDS: float = 2.0
    RUNPOD_IMAGE_MAX_WAIT_SECONDS: int = 300

    # Generation quality knobs (2026-10-12) — tested live, 4 resolution/steps/guidance
    # combinations on the same avatar+prompt, visually compared: 1024x1536 was a clear,
    # consistent improvement in detail (sweater knit texture, hair strands, coffee foam, earring
    # detail) over the prior 832x1216 default, at THE SAME generation time (~22s either way — not
    # GPU-bound at this range). num_inference_steps=8 gave a marginal, inconsistent difference at
    # roughly double the time (51s vs 22s) — not worth it. guidance_scale=1.5 was also marginal.
    # Kept both tunable via env rather than hardcoded again, since the right values are a real
    # empirical question, not a one-time decision — if the worker or model changes, re-test rather
    # than assume these numbers still hold.
    IMAGE_NUM_INFERENCE_STEPS: int = 4
    IMAGE_GUIDANCE_SCALE: float = 1.0

    # How long a conversation can sit "image pending" (app/graph/nodes/detect_image_intent.py)
    # before it's treated as stale and cleared, letting a fresh request through instead of the
    # user getting "patience" replies forever for a background job that silently crashed or
    # never completed. Comfortably above RUNPOD_IMAGE_MAX_WAIT_SECONDS since the background job
    # itself already clears this flag on completion (success or failure) — this is only a
    # fallback for the case where even that cleanup somehow never ran (e.g. the whole process
    # restarted mid-job).
    IMAGE_PENDING_STALE_AFTER_SECONDS: int = 600

    # --- Image storage (Milestone 2) ---
    # "local" = save to disk under LOCAL_IMAGE_STORAGE_DIR, gitignored — no bucket/credentials
    # needed, good enough while the RunPod generation pipeline itself is still being proven out.
    # Chosen as the default FOR NOW (2026-10-01 decision) specifically so image generation can be
    # wired and tested end-to-end before S3 is set up. "s3" = the original plan (app/services/
    # storage.py) — presigned GET URLs only, nothing public by default. Local storage has no
    # equivalent protection (plain files on this server's disk, served to nobody by any route
    # today) — do not use "local" past dev/integration testing.
    IMAGE_STORAGE_BACKEND: Literal["local", "s3"] = "local"
    LOCAL_IMAGE_STORAGE_DIR: str = "var/media/images"

    # S3 backend for image storage (app/services/storage.py) — declared here now; these were
    # referenced in that file (settings.AWS_ACCESS_KEY_ID etc.) without ever being added to this
    # class, the exact same extra="ignore" trap documented above for the voice settings: it
    # wouldn't error at boot, only AttributeError the first time something actually called
    # _client() — which nothing did yet (storage.py was unwired scaffolding, see CLAUDE.md).
    # Fixed here while actually wiring image generation to a real storage call for the first time.
    AWS_ACCESS_KEY_ID: str | None = None
    AWS_SECRET_ACCESS_KEY: str | None = None
    AWS_REGION: str = "ap-south-1"
    S3_BUCKET_NAME: str | None = None

    # --- Hikki media (avatar reference photos for face-conditioned image generation) ---
    # Avatar.profile_pic (app/models/avatar.py) stores a path RELATIVE to Hikki's media root,
    # e.g. "companions/profile_pics/foo.jpg" — confirmed via a live read against the real DB
    # (2026-10-01), not assumed from the column type. Hikki's own API resolves this to
    # "/media/companions/profile_pics/foo.jpg" (root-relative — note the leading /media/ that the
    # raw DB value does NOT include) — confirmed via a real authenticated call to Hikki's live
    # GET /api/companions/ endpoint, not guessed from their Swagger docs' "uri" type alone (which
    # undersold it: the real response is root-relative, not a full absolute URL). Full URL =
    # f"{HIKKI_MEDIA_BASE_URL}/media/{profile_pic}" — see app/services/image_service.py. A
    # separate setting rather than hardcoded, since this domain already changed once before.
    HIKKI_MEDIA_BASE_URL: str = "https://hikkib.idevifysolutions.com"

    # --- Local avatar reference photos (2026-10-02) ---
    # A curated local folder of reference faces — one per avatar, filename contains the avatar's
    # id (e.g. "Ananya_82be3c1e-62bd-4ad7-b89f-6de1301f0a97.jpg") — takes priority over fetching
    # Hikki's profile_pic for face-conditioned image generation (see app/services/image_service.py
    # _fetch_avatar_reference_image_b64). Lets this app use a specifically-chosen, known-good
    # reference photo per avatar instead of whatever profile_pic happens to be (which may be a
    # stylized marketing image, not ideal for a face-conditioning model), without a network call
    # at generation time either. Falls back to the Hikki profile_pic fetch for any avatar with no
    # matching file here yet — not all 10 need to exist in this folder for the feature to work.
    AVATAR_FACES_DIR: str = "avatar_faces_cropped"

    # --- Skin-tone matching (2026-10-05) — shifts a generated face's skin color toward its
    # reference's, inside a feathered face mask. CPU only. Strength below 1.0 keeps some of the
    # generated tone in case the reference's lighting differs from the target scene.
    SKIN_TONE_MATCH_ENABLED: bool = True
    SKIN_TONE_MATCH_STRENGTH: float = 1.0

    # --- Proactive follow-up (Milestone 3, 2026-10-08, app/services/followup_scheduler.py) ---
    # Off by default for two independent reasons, either one of which blocks this on its own:
    # (1) no consent/opt-in UI exists yet for proactively messaging a user about something they
    # mentioned — DPDP Act 2023 territory, see CLAUDE.md §4 item 2 — and (2) delivery here is a
    # plain insert into companion_chatmessage, not a real push notification (no device-token/
    # FCM/APNs infra exists anywhere in this app or Hikki's shared DB) — a user only sees the
    # check-in next time they open the conversation, not while the app is closed. Flip to true
    # only once stakeholder sign-off lands on both, same gating precedent as
    # IMAGE_GENERATION_ENABLED before Cerevora's sign-off.
    PROACTIVE_FOLLOWUP_ENABLED: bool = False
    # Real numbers from Cerevora: poll interval/offset range/quiet hours/min gap received
    # 2026-10-09, daily cap confirmed as 2/day the same day (after an initial reply left it
    # blank). Retry count is the one value still genuinely unanswered — stays a PLACEHOLDER
    # DEFAULT below until a real number comes back; not a blocker on building this.
    # Not read by any code since the 2026-10-09 redesign (no internal timer exists anymore —
    # POST /api/internal/followup-poll only runs when a backend-owned cron calls it) — kept as
    # the recommended cadence to document for whoever sets that cron up.
    PROACTIVE_FOLLOWUP_POLL_INTERVAL_MINUTES: int = 15
    # Stakeholder gave a RANGE (30 min-6h after the event), not one fixed number — read as
    # intentional variability (a check-in that lands at exactly the same offset every time reads
    # mechanical), so a real offset is picked uniformly at random from this range per event, not
    # fixed at one value. See detect_notable_event.pick_random_offset_minutes.
    PROACTIVE_FOLLOWUP_OFFSET_MIN_MINUTES_AFTER_EVENT: int = 30
    PROACTIVE_FOLLOWUP_OFFSET_MAX_MINUTES_AFTER_EVENT: int = 360
    # Fallback for an event with no resolvable specific time ("I have a fever") — check in this
    # many hours after the message was sent instead of computing an offset from nothing. Not
    # part of what was asked/answered above (that was framed around "after the event", which
    # assumes a resolvable time) — left as the original placeholder.
    PROACTIVE_FOLLOWUP_FALLBACK_HOURS_NO_TIME: int = 20
    # Confirmed by Cerevora, 2026-10-09.
    PROACTIVE_FOLLOWUP_DAILY_CAP_PER_USER: int = 2
    # IST (app/core/clock.py) — this app assumes IST everywhere else, no per-user timezone exists.
    PROACTIVE_FOLLOWUP_QUIET_HOURS_START_HOUR: int = 0
    PROACTIVE_FOLLOWUP_QUIET_HOURS_END_HOUR: int = 8
    # Stakeholder gave a range here too (4-6h) — used the midpoint as a single enforced floor,
    # rather than randomizing like the offset above: a MINIMUM gap is a safety floor, not
    # something that benefits from feeling varied, so one fixed number is the right read of "a
    # range of acceptable minimums" here, unlike the check-in offset above.
    PROACTIVE_FOLLOWUP_MIN_GAP_MINUTES: int = 300
    # A PENDING row older than this (relative to its own followup_at, not its creation time) is
    # given up on entirely (status -> EXPIRED) rather than sent late and out of context. Not part
    # of what was asked/answered above — left as the original placeholder.
    PROACTIVE_FOLLOWUP_EXPIRE_AFTER_HOURS: int = 48
    # PLACEHOLDER — still unanswered (see note above), not final.
    PROACTIVE_FOLLOWUP_MAX_RETRIES: int = 3
    # --- Unanswered-check-in escalation (2026-10-09) --- a human checks in again if ignored, so
    # this does too, up to a cap, instead of a single message and silence either way. Explicitly
    # requested: "have 2 checks then go for another message if still unanswered" — if the FIRST
    # check-in gets no reply, a SECOND one is scheduled automatically (see
    # app/services/followup_scheduler.py's chaining in _send_followup); if the user replies
    # anytime before the second one is due, it's cancelled, never sent — the conversation moving
    # on is exactly the signal this is watching for. Capped at 2 total so it reads as a caring
    # follow-up, not a bot that won't stop pinging.
    PROACTIVE_FOLLOWUP_MAX_ATTEMPTS: int = 2
    # How long to wait after an unanswered attempt before trying again — PLACEHOLDER, no
    # stakeholder number given for this specifically; 24h (next day) read as a natural "haven't
    # heard from you in a day" cadence, not a blocker on building this.
    PROACTIVE_FOLLOWUP_UNANSWERED_RETRY_HOURS: int = 24
    # How many of the conversation's most recent real messages to use as a language-mirroring
    # anchor when generating the check-in (there's no new user message to mirror here, unlike a
    # normal turn — see app/services/followup_scheduler.py's _send_followup).
    PROACTIVE_FOLLOWUP_LANGUAGE_ANCHOR_LIMIT: int = 6
    # --- Cron trigger (2026-10-09, see app/api/routes/internal.py) — the ONLY thing that drives
    # a proactive follow-up check. No internal timer exists in this process; a backend-owned cron
    # job calls POST /api/internal/followup-poll on its own schedule, and that one call both runs
    # the check and returns whatever it generated (redesigned away from a separate background
    # loop + poll-for-results pair, for a simpler integration story). A shared secret, not normal
    # user auth — the caller is a script, not a logged-in user. Unset (None) means the endpoint
    # refuses every request (fails closed) rather than being callable with no check at all.
    PROACTIVE_FOLLOWUP_CRON_SECRET: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
