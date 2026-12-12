"""Real-time voice calling: WS /ws/voice/{avatar_id}?token=<access_token>&language=<en|hi>

This IS a WebSocket, deliberately — unlike text chat (moved to plain REST,
see app/api/routes/conversations.py), voice genuinely needs a persistent
bidirectional stream: raw audio bytes flowing both ways in near-real-time,
not a request/response per message. Same auth pattern as the old chat WS
(query-param token, same AUTH_DISABLED_FOR_TESTING passthrough) for
consistency with how this app already does WS auth.

`language` (2026-09-28, optional): only affects a BRAND NEW conversation —
an existing one keeps whatever language it already had (set via text chat's
own PATCH .../language, or a previous call's language param). Omit it and a
fresh conversation falls back to DEFAULT_LANGUAGE ("en"), same as before.

As soon as the call connects (2026-09-28), the avatar speaks first — a short
in-character greeting, not silence — matching how text chat's first message
in a new conversation already works. No client action needed for this: it
arrives as an ordinary "transcript" event + audio frames, same as any turn.

Wire protocol:
  Client -> server: raw binary frames, 16kHz mono PCM16 audio chunks, OR a
    JSON text frame {"type": "interrupt"} (2026-09-27, optional, additive —
    see below).
  Server -> client: raw binary frames, 24kHz mono PCM16 audio chunks (the
    avatar's spoken reply) interleaved with JSON text frames:
      {"type": "transcript", "user_text": ..., "avatar_text": ...} sent once
        per completed turn, for a mobile client to show captions/debug with —
        the audio itself is the primary output, transcripts are a bonus.
      {"type": "interrupted"} sent the instant the user barges in on the
        avatar mid-reply (2026-09-27) — the client MUST stop playing/flush
        whatever audio it already has buffered for the turn right away, since
        the very next binary frames it receives belong to the NEW turn, not
        the one that just got cut off. Without this, a client that queues
        audio ahead of playback (any buffer deeper than "play immediately")
        would keep speaking the old, cut-off reply while the new one starts
        arriving underneath it — two replies audibly overlapping.
      {"type": "ping"} sent every 20s for the whole call (2026-10-01),
        regardless of conversation activity — purely to keep some traffic
        flowing through any reverse proxy/intermediary with its own idle-
        connection timeout (a real call was killed by exactly this, code
        1005, around 54s into a silent gap). The client can safely ignore it.

Client-sent {"type": "interrupt"} (2026-09-27, optional): lets a client that
does its OWN local mic/VAD detection short-circuit the round trip to Gemini
entirely — the moment this arrives, this server stops forwarding any more
audio for whatever turn is in flight, without waiting for Gemini's own
(network-round-trip-bound) `interrupted` signal. Checked against a reference
project of the author's own (Book_AI_Reader_backend) for this exact pattern —
that project's client sends the same message shape, and its backend does the
same "stop forwarding on this flag" thing, logic only, nothing copied
verbatim. Purely additive: a client that never sends this behaves exactly as
before, unaffected. This alone does nothing for latency until a client
actually detects local speech and sends it — the win comes from HOW FAST a
client can detect its own mic input locally, which is entirely outside this
backend's control.

Not tested end-to-end with real microphone audio in this environment (no
audio I/O available here) — session open/close and the Gemini Live
connection itself were smoke-tested; a real client with a microphone is
needed to verify the full audio round-trip.
"""
import asyncio
import json
import logging
import time
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status

from app.core.chunking import as_readable_text
from app.core.config import get_settings
from app.core.exceptions import NotFoundError, UnauthorizedError, ValidationAppError
from app.db.session import AsyncSessionLocal
from app.models.avatar import Avatar
from app.models.user import User
from app.services import chat_service, media_quota
from app.services.auth_service import get_testing_user, resolve_user_from_bearer_token
from app.voice.history import load_recent_turns
from app.voice.live_session import VoiceSession, resolve_sarvam_voice_name, resolve_voice_name
from app.voice.sarvam_session import SarvamVoiceSession

logger = logging.getLogger("app.ws.voice")

router = APIRouter()


class _VoiceBalanceExhausted(Exception):
    """Raised by the in-call watchdog when the call has run for as long as the balance allowed."""


def _billable_seconds(elapsed: float, last_ok: float | None, failed: bool) -> float:
    """Seconds to charge for a finished call. The user pays only for what worked:
    - nothing was ever delivered (no avatar reply completed): 0, however long the socket stayed open;
    - the call ended on a server error: only up to the last reply that was delivered;
    - otherwise (hang-up, balance used up): the whole call."""
    if last_ok is None:
        return 0.0
    return min(elapsed, last_ok) if failed else elapsed


async def _authenticate(token: str | None) -> User | None:
    async with AsyncSessionLocal() as db:
        # TEMPORARY: see AUTH_DISABLED_FOR_TESTING in app/core/config.py — same passthrough the
        # (now-removed) chat WS used to have, kept consistent here.
        if get_settings().AUTH_DISABLED_FOR_TESTING:
            try:
                return await get_testing_user(db)
            except UnauthorizedError:
                return None
        if not token:
            return None
        return await resolve_user_from_bearer_token(db, token)


@router.websocket("/ws/voice/{avatar_id}")
async def voice_websocket(
    websocket: WebSocket, avatar_id: uuid.UUID, token: str | None = None, language: str | None = None
) -> None:
    # Accept BEFORE any rejection check, not after. `websocket.close()` before `websocket.accept()`
    # never completes the HTTP Upgrade handshake, so the real close code (1008, "Unauthorized"/
    # "Avatar not found"/"Unsupported language") never reaches the client — through a reverse
    # proxy in particular, the client just sees the TCP connection die mid-handshake, which
    # surfaces as an uninformative 1006 (abnormal closure). Diagnosed 2026-09-28 against exactly
    # that live symptom.
    await websocket.accept()

    user = await _authenticate(token)
    if user is None:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Unauthorized")
        return

    async with AsyncSessionLocal() as db:
        avatar = await db.get(Avatar, avatar_id)
        if avatar is None or not avatar.is_active:
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Avatar not found")
            return
        # gender (2026-09-28, hotfix): text chat's persona dict has always included this (see
        # app/graph/nodes/load_context.py) so persona_prompt.py's gender-based texting nuance
        # directive applies — this dict was silently missing it, meaning voice calls never got
        # that directive at all. Also now doubles as the input to resolve_voice_name() below.
        persona = {
            "name": avatar.name, "persona": avatar.persona, "talking_style": avatar.talking_style.value,
            "gender": avatar.gender,
        }
        # (2026-10-02, found live) A brand-new voice call's OPENING GREETING fires before the
        # user has said anything at all - there's nothing yet for STT auto-detect to work from
        # (that only kicks in turn 2 onward, see sarvam_session.py's _detected_language_code).
        # Its language comes entirely from whatever's already resolved at connect time, so
        # falling through to the app-wide DEFAULT_LANGUAGE ("en") here meant every fresh call
        # opened in English regardless of the client not passing one — wrong default for an
        # app whose whole persona/style guide is Hindi/Hinglish-first. Voice-specific: defaults
        # to "hi" instead of DEFAULT_LANGUAGE when no `language` query param is given, WITHOUT
        # touching DEFAULT_LANGUAGE itself (text chat's own default is untouched, scoped here
        # only). An explicit `?language=en` still works exactly as before - this only changes
        # what happens when nothing is specified at all.
        effective_language = language or "hi"
        try:
            # `language` (2026-09-28, hotfix): now accepted as an optional query param so a
            # client can force a specific language on a BRAND NEW conversation — previously this
            # always called get_or_create_conversation with no language, so a fresh conversation
            # (no prior text chat with this avatar to inherit a language from) silently defaulted
            # to DEFAULT_LANGUAGE ("en") every time, regardless of what the user actually speaks.
            # An existing conversation's already-stored language is untouched either way (see
            # _get_or_create_conversation_state — only used when creating a NEW state row).
            conversation = await chat_service.get_or_create_conversation(
                db, user.id, avatar_id, language=effective_language
            )
        except NotFoundError:
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Avatar not found")
            return
        except ValidationAppError:
            # An unsupported `language` value — get_or_create_conversation was always called
            # with no language before this hotfix, so validate_language(None) never had a
            # chance to raise here; now that a client can pass one, guard it explicitly rather
            # than letting it propagate unhandled (accept() already happened above by this
            # point, so an uncaught exception here would still force an ungraceful close).
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Unsupported language")
            return
        # (2026-10-04) Voice-only: with no explicit ?language= on the connect, use Hindi rather than
        # the conversation's stored language. Existing conversations were mostly stored as "en"
        # (112 en vs 7 hi at last check) by the old app-wide default, so the earlier new-conversation
        # default never reached them. Stored state is left untouched, so text chat keeps its own
        # language, and an explicit ?language= still overrides everything.
        resolved_language = language or "hi"
        settings = get_settings()
        # Voice-provider switch (2026-09-29, VOICE_PROVIDER) — each provider has its own speaker
        # roster, resolved independently (see resolve_voice_name/resolve_sarvam_voice_name in
        # app/voice/live_session.py). An avatar's Gemini voice and Sarvam voice don't correspond
        # to each other; each is just guaranteed distinct within its own provider's roster.
        if settings.VOICE_PROVIDER == "sarvam":
            voice_name = resolve_sarvam_voice_name(avatar.id, avatar.gender, settings, name=avatar.name)
        else:
            voice_name = resolve_voice_name(avatar.id, avatar.gender, settings, name=avatar.name)
        # (2026-09-28, hotfix) Was missing entirely — see the comment on VoiceSession.__init__'s
        # user_gender param. Same best-effort lookup text chat already uses.
        user_gender = await chat_service.get_user_gender(user.id)

    # Top-up check before any provider session is opened: a user with no voice balance never costs
    # a Gemini/Sarvam connection. The ticket's max_seconds (the balance right now) is also the cap
    # on how long this call may run, and the call is billed for the seconds it actually used.
    ticket = None
    if settings.MEDIA_QUOTA_ENFORCED:
        async with AsyncSessionLocal() as quota_db:
            ticket = await media_quota.start_voice_call(quota_db, user.id, settings.VOICE_MIN_BALANCE_SECONDS)
            await quota_db.commit()
        if ticket is None:
            logger.info("Voice call refused, no top-up balance: user=%s", user.id)
            await websocket.send_json(
                {"type": "error", "code": "voice_balance_exhausted", "detail": "No voice top-up balance left."}
            )
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Voice balance exhausted")
            return

    logger.info("Voice call connected: user=%s avatar=%s conversation=%s", user.id, avatar_id, conversation.id)
    call_started = time.monotonic()
    # Billing guard (2026-10-31): a call that never worked must not cost the user anything. Found live
    # when Sarvam credits ran out: every call died within 2 s and was still billed 2-3 s. `last_ok_seconds`
    # is how far into the call the last avatar reply that was really delivered ended; `call_failed` marks
    # a call that ended on a server error. See _billable_seconds().
    last_ok_seconds: float | None = None
    call_failed = False

    # Turn persistence runs in the background, off the audio-forwarding hot path — see the
    # comment on _persist_turn below for why this was blocking every single turn.
    background_tasks: set[asyncio.Task] = set()

    def _persist_turn(user_text: str, avatar_text: str) -> None:
        async def _run() -> None:
            async with AsyncSessionLocal() as turn_db:
                await chat_service.persist_voice_turn(turn_db, conversation.id, user_text, avatar_text)

        task = asyncio.create_task(_run())
        background_tasks.add(task)

        def _on_done(t: asyncio.Task) -> None:
            background_tasks.discard(t)
            if not t.cancelled() and (exc := t.exception()):
                logger.error("Failed to persist voice turn for conversation %s: %s", conversation.id, exc)

        task.add_done_callback(_on_done)

    # Set by an incoming {"type": "interrupt"} control frame (see wire-protocol docstring) —
    # a client that does its own local mic/VAD detection can flag "stop forwarding audio for
    # whatever's in flight" without waiting for Gemini's own round-trip-bound `interrupted`
    # signal. Cleared on the next turn boundary either way, so it can never get stuck and
    # permanently block audio if a client sends it speculatively or Gemini never independently
    # agrees an interruption happened.
    client_requested_interrupt = asyncio.Event()

    # (2026-09-29) Which concrete session class to use — everything above this point (persona,
    # resolved_language, voice_name, user_gender) is already fully provider-agnostic, and
    # everything below (the two forwarding loops, persistence, interruption handling) only
    # depends on the shared receive()/send_audio_chunk()/open_conversation() interface both
    # classes implement, so this is the ONLY branch point in this whole function.
    session_cls = SarvamVoiceSession if settings.VOICE_PROVIDER == "sarvam" else VoiceSession

    try:
        # Only the Sarvam session needs to know whether the client picked the language itself.
        session_kwargs = {}
        if session_cls is SarvamVoiceSession:
            session_kwargs = {
                "language_explicit": language is not None,
                "history": await load_recent_turns(conversation.id),
            }
        async with session_cls(persona, resolved_language, voice_name, user_gender, **session_kwargs) as voice:
            # (2026-09-28, hotfix) Have the avatar open the call instead of sitting in silence
            # until the user speaks first — see VoiceSession.open_conversation()'s docstring for
            # why this is safe to fire before either forwarding loop below has started.
            await voice.open_conversation()

            async def client_to_gemini() -> None:
                while True:
                    message = await websocket.receive()
                    if message["type"] == "websocket.disconnect":
                        raise WebSocketDisconnect(message.get("code", 1000))
                    if (chunk := message.get("bytes")) is not None:
                        await voice.send_audio_chunk(chunk)
                    elif (text := message.get("text")) is not None:
                        try:
                            control = json.loads(text)
                        except ValueError:
                            logger.warning("Voice WS received non-JSON text frame, ignoring")
                            continue
                        if control.get("type") == "interrupt":
                            client_requested_interrupt.set()
                            if hasattr(voice, "interrupt"):      # Sarvam path: stop the turn, reopen the mic
                                await voice.interrupt()
                        elif control.get("type") == "set_floor" and hasattr(voice, "set_calibrated_floor"):
                            if (usual_db := control.get("usual_db")) is not None:
                                voice.set_calibrated_floor(float(usual_db))
                        elif control.get("type") == "ptt_flush" and hasattr(voice, "flush_ptt"):
                            await voice.flush_ptt()

            async def gemini_to_client() -> None:
                async for kind, payload in voice.receive():
                    if kind == "audio":
                        if client_requested_interrupt.is_set():
                            # Client already told us (faster than Gemini could) that this
                            # turn is cut off — drop the stale chunk rather than send audio
                            # for a reply the user has already moved past.
                            continue
                        await websocket.send_bytes(payload)
                    elif kind == "interrupted":
                        # Sent the instant barge-in is detected, before the turn_complete
                        # (with whatever partial transcript exists) that always follows it —
                        # the client needs to flush its playback buffer before any more audio
                        # arrives, not after. See the wire-protocol docstring above.
                        client_requested_interrupt.clear()
                        await websocket.send_json({"type": "interrupted"})
                    elif kind == "turn_complete":
                        nonlocal last_ok_seconds
                        if payload.avatar_text and payload.avatar_text.strip():
                            last_ok_seconds = time.monotonic() - call_started
                        client_requested_interrupt.clear()
                        # Found live 2026-09-27: this used to `await` the DB write here,
                        # which stalls this loop (and therefore every subsequent audio chunk
                        # forwarded to the client) on a full round-trip to Hikki's Postgres,
                        # for every single turn — a real, measurable per-turn latency hit,
                        # not a transport-layer (WebSocket vs WebRTC) problem. The persist
                        # call itself needs nothing from the rest of this loop, so it doesn't
                        # need to block it — fired off as a background task instead. The
                        # transcript JSON send stays inline; it's a local websocket write,
                        # not a network round-trip, so it isn't the bottleneck.
                        # Sanitized before persist AND before send — voice replies are never
                        # instructed to use the '|||' chunk marker (modality="voice" excludes
                        # that instruction, see persona_prompt.py), but the model has been
                        # observed emitting it anyway on rare turns regardless (root cause not
                        # confirmed — no shared instruction or history feeds it in). The REST
                        # text path already guarantees a client never sees a raw '|||' via
                        # build_message_read(); this is the same guarantee for voice, applied
                        # as a floor regardless of why the model does it.
                        clean_user_text = as_readable_text(payload.user_text)
                        clean_avatar_text = as_readable_text(payload.avatar_text)
                        _persist_turn(clean_user_text, clean_avatar_text)
                        await websocket.send_json(
                            {"type": "transcript", "user_text": clean_user_text, "avatar_text": clean_avatar_text}
                        )
                    elif kind == "hangup":
                        await websocket.send_json({"type": "hangup", **(payload or {})})
                        await websocket.close(code=status.WS_1000_NORMAL_CLOSURE, reason="Call ended")
                        return

            async def keepalive() -> None:
                # Lightweight ping sent periodically for the whole call, independent of whether
                # the user/avatar are actively talking (2026-10-01, found live) — during any
                # silent stretch (user not speaking, avatar not replying), this connection
                # otherwise carries zero bytes in either direction, which is exactly the pattern
                # a reverse proxy's idle-connection timeout kills (nginx's own default
                # proxy_read_timeout is 60s). A real call ran fine through two full turns, then
                # died with code 1005 ("no close frame received") at ~54s into a silent gap —
                # squarely in that window. This is defense-in-depth alongside fixing the actual
                # proxy timeout config directly (not something verifiable/fixable from this repo)
                # — keeps some traffic flowing regardless of what any intermediary's timeout
                # actually is. The client can just ignore an unrecognized {"type": "ping"} frame;
                # nothing about the existing wire protocol needs to change to tolerate it.
                while True:
                    await asyncio.sleep(20)
                    await websocket.send_json({"type": "ping"})

            async def balance_watchdog() -> None:
                # Ends the call when the top-up balance it started with runs out.
                await asyncio.sleep(ticket.max_seconds)
                raise _VoiceBalanceExhausted

            loops = [client_to_gemini(), gemini_to_client(), keepalive()]
            if ticket is not None:
                loops.append(balance_watchdog())
            # gather() leaves the other loops running when one raises, so cancel them explicitly:
            # otherwise the mic reader and keepalive keep touching a socket that is already closed.
            loop_tasks = [asyncio.ensure_future(c) for c in loops]
            try:
                await asyncio.gather(*loop_tasks)
            finally:
                for t in loop_tasks:
                    t.cancel()
                await asyncio.gather(*loop_tasks, return_exceptions=True)
        if background_tasks:
            await asyncio.gather(*background_tasks, return_exceptions=True)

    except _VoiceBalanceExhausted:
        logger.info("Voice call ended, balance used up: user=%s avatar=%s", user.id, avatar_id)
        try:
            await websocket.send_json(
                {"type": "error", "code": "voice_balance_exhausted", "detail": "Voice top-up balance used up."}
            )
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Voice balance exhausted")
        except RuntimeError:
            pass  # connection already closed
    except WebSocketDisconnect:
        logger.info("Voice call disconnected: user=%s avatar=%s", user.id, avatar_id)
    except Exception:
        call_failed = True
        logger.exception("Voice session failed for conversation %s", conversation.id)
        try:
            await websocket.close(code=status.WS_1011_INTERNAL_ERROR)
        except RuntimeError:
            pass  # connection already closed
    finally:
        if ticket is not None:
            # However the call ended, bill only what the user actually got (see _billable_seconds).
            # A billing failure is logged, never raised: the call is over either way.
            try:
                async with AsyncSessionLocal() as bill_db:
                    billed = await media_quota.finish_voice_call(
                        bill_db, user.id, ticket.session_id,
                        _billable_seconds(time.monotonic() - call_started, last_ok_seconds, call_failed),
                    )
                    await bill_db.commit()
                logger.info("Voice call billed: user=%s session=%s seconds=%s", user.id, ticket.session_id, billed)
            except Exception:
                logger.exception("Failed to bill voice call %s for user %s", ticket.session_id, user.id)
