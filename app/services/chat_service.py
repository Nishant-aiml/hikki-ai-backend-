"""Conversation/message persistence + graph orchestration.

Used by app/api/routes/conversations.py (REST text chat — a plain
request/response call, not a WebSocket) and, for the voice-turn persistence
helper at the bottom of this file, by app/api/websockets/voice_ws.py (which
*is* a WebSocket — real-time audio streaming actually needs one, unlike
turn-based text). Kept in its own module either way so the route/WS handlers
stay thin.

Reads/writes `Conversation`/`Message` directly against Hikki's own
`companion_conversation`/`companion_chatmessage` tables (see
app/models/conversation.py, message.py) — a conversation may already exist
there from Hikki's own `/api/conversations/create/` flow, and this module's
queries work against it transparently either way, since it's the same table
regardless of which system created the row.
"""
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.chunking import as_readable_text, split_into_chunks
from app.core.config import get_settings
from app.core.exceptions import NotFoundError, ValidationAppError
from app.db.session import AsyncSessionLocal
from app.graph.graph import get_conversation_graph
from app.graph.state import GATED_SIGNALS
from app.graph.upsell_copy import (
    private_gate_message,
    private_upgrade_message,
    upgrade_message as upgrade_message_copy,
)
from app.i18n.config import is_supported, resolve_language
from app.llm import runpod_client
from app.models.ai_state import CHANNEL_TEXT, CHANNEL_VOICE, ConversationAIState, MessageChannel, MessageChunks, UserAIState
from app.models.avatar import Avatar
from app.models.conversation import Conversation
from app.models.message import Message, SenderType
from app.models.user import User
from app.schemas.conversation import ConversationRead
from app.schemas.message import MessageRead
from app.services import private_chat, private_memory

logger = logging.getLogger("app.services.chat")

# Default when a user's gender is unknown — used only for correctly gendered Hindi verb
# conjugation/pronouns toward the user (see app/graph/persona_prompt.py), never to steer
# romantic/flirty framing, which stays entirely persona-driven as before.
DEFAULT_USER_GENDER = "male"


async def get_user_gender(user_id: uuid.UUID) -> str:
    """Best-effort read of `accounts_user.gender` — via a raw query in its own throwaway
    session, not the ORM-mapped `User` model, because that column does not exist in the live
    DB yet (confirmed 2026-09-25 via a live schema query; Hikki's team is adding it later —
    see app/models/user.py, this app never migrates that table itself). Mapping it on the
    SQLAlchemy `User` class now would break EVERY existing User query — auth included — the
    moment SQLAlchemy tries to SELECT a column Postgres doesn't have. This isolated query
    fails closed instead: any error (missing column right now, a transient connection issue,
    anything) is swallowed and falls back to DEFAULT_USER_GENDER, without ever touching or
    risking the caller's own transaction. Once the column exists, this starts returning real
    values immediately — no code change or redeploy needed.
    """
    try:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                text("SELECT gender FROM accounts_user WHERE id = :user_id"), {"user_id": str(user_id)}
            )
            gender = result.scalar_one_or_none()
            return gender or DEFAULT_USER_GENDER
    except Exception:
        logger.warning("Could not read accounts_user.gender for user %s — defaulting to %r.", user_id, DEFAULT_USER_GENDER)
        return DEFAULT_USER_GENDER


def build_message_read(
    message: "Message | EphemeralMessage", chunks: list[str] | None = None, channel: str | None = None
) -> MessageRead:
    """The one place a `Message` ORM row becomes a `MessageRead` response —
    never `MessageRead.model_validate(message)` directly.

    `content` in the DB may hold '|||'-joined chunk markers for an avatar
    reply written as multiple WhatsApp-style bubbles (see app/core/chunking.py
    and the prompt instruction in app/graph/persona_prompt.py). `content`
    here comes back sanitized to plain readable text — so an existing client
    that just displays `content` verbatim (e.g. Hikki's Django backend,
    already integrated against this shape) never sees a raw '|||' — and
    `chunks` carries the structured per-bubble breakdown for a client that
    wants to render them as separate messages.

    `chunks` param: pass the saved value from `ai_message_chunks` (see
    get_chunks_for_message/get_chunks_for_messages below) when the caller has
    it — the explicitly-saved breakdown, not a fresh recomputation, so a
    client always gets back exactly what was shown at the time, even if
    chunking logic changes later. `None` (no row — an older message from
    before this table existed, a user message, or a write that failed) falls
    back to deriving it from `content` on the spot, same as before this table
    existed — this function still works standalone, the table is a
    durability layer on top, never a hard dependency.

    `channel` param: the saved value from `ai_message_channel` (see
    get_channel_for_message/get_channels_for_messages below) — "text" |
    "voice" | None. Unlike `chunks`, there's no safe way to re-derive this
    after the fact, so `None` here genuinely means "unknown" (a message from
    before this table existed), not "assume text."
    """
    return MessageRead(
        id=message.id,
        conversation_id=message.conversation_id,
        sender=message.sender,
        content=as_readable_text(message.content),
        chunks=chunks if chunks is not None else split_into_chunks(message.content),
        channel=channel,
        media=message.media,
        tokens_used=message.tokens_used,
        created_at=message.created_at,
    )


async def persist_avatar_message(
    db: AsyncSession,
    conversation: Conversation,
    content: str,
    tokens_used: int | None = None,
    channel: str = CHANNEL_TEXT,
    now: datetime | None = None,
) -> tuple[Message, list[str]]:
    """Inserts one avatar-authored message plus its chunks/channel rows, and bumps
    conversation.last_message_at — the exact sequence handle_incoming_message's non-private
    branch used to run inline, factored out (2026-10-08) because
    app/services/followup_scheduler.py (a proactive check-in has no user turn to answer, just
    an avatar message) is now a second caller.

    Does NOT commit — the caller controls the transaction boundary (handle_incoming_message
    still needs to set conv_state.last_upsell_at before its own commit).
    """
    now = now or datetime.now(timezone.utc)
    # id set explicitly, not left to the column's default=uuid.uuid4 — see the identical
    # comment on handle_incoming_message's user_message write, same reason (flush-time default).
    avatar_message = Message(
        id=uuid.uuid4(), conversation_id=conversation.id, sender=SenderType.AVATAR, content=content, tokens_used=tokens_used
    )
    db.add(avatar_message)
    await db.flush()
    message_chunks = await _save_message_chunks(db, avatar_message.id, content)
    db.add(MessageChannel(message_id=avatar_message.id, channel=channel))
    conversation.last_message_at = now
    return avatar_message, message_chunks


async def _save_message_chunks(db: AsyncSession, message_id: uuid.UUID, content: str) -> list[str]:
    """Computes chunks from `content` and saves them against `message_id` — called once,
    right when an avatar message is persisted (see handle_incoming_message and
    persist_voice_turn), not on every read. Returns the chunks it saved so the caller can
    build the response for this same request without a second DB round trip."""
    chunks = split_into_chunks(content)
    db.add(MessageChunks(message_id=message_id, chunks=chunks))
    return chunks


async def get_chunks_for_message(db: AsyncSession, message_id: uuid.UUID) -> list[str] | None:
    """Single-message lookup — see build_message_read's `chunks` param. `None` when no row
    exists (build_message_read falls back to deriving it from `content` in that case)."""
    row = await db.get(MessageChunks, message_id)
    return row.chunks if row else None


async def get_chunks_for_messages(db: AsyncSession, message_ids: list[uuid.UUID]) -> dict[uuid.UUID, list[str]]:
    """Batched lookup for list endpoints (see list_messages) — one query for a whole page
    instead of one per message. Message ids with no row simply aren't keys in the returned
    dict; build_message_read's fallback handles that the same way get_chunks_for_message's
    None does."""
    if not message_ids:
        return {}
    rows = (
        await db.execute(select(MessageChunks.message_id, MessageChunks.chunks).where(MessageChunks.message_id.in_(message_ids)))
    ).all()
    return {message_id: chunks for message_id, chunks in rows}


async def get_channel_for_message(db: AsyncSession, message_id: uuid.UUID) -> str | None:
    """Single-message lookup — see build_message_read's `channel` param. `None` when no row
    exists (an older message from before this table, or a write that failed)."""
    row = await db.get(MessageChannel, message_id)
    return row.channel if row else None


async def get_channels_for_messages(db: AsyncSession, message_ids: list[uuid.UUID]) -> dict[uuid.UUID, str]:
    """Batched lookup for list endpoints — same shape/reasoning as get_chunks_for_messages."""
    if not message_ids:
        return {}
    rows = (
        await db.execute(
            select(MessageChannel.message_id, MessageChannel.channel).where(MessageChannel.message_id.in_(message_ids))
        )
    ).all()
    return {message_id: channel for message_id, channel in rows}


@dataclass
class EphemeralMessage:
    """Stand-in for a `Message` ORM row, used for a private-mode reply that was never written
    to Postgres. `build_message_read()` only touches these specific attributes, so this
    duck-types cleanly in its place — the route/response code doesn't need to know or care
    whether a given turn was private."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    sender: SenderType
    content: str
    media: str | None
    tokens_used: int | None
    created_at: datetime


@dataclass
class ChatTurnResult:
    message: Message | EphemeralMessage
    push_to_pay: bool
    upgrade_message: str | None
    token_usage: dict[str, int]
    # True only when a background image generation was actually started for this turn (not when a
    # photo was merely requested but blocked, gated, or already pending). Lets a client know when to
    # start polling image-status, instead of polling after every message.
    image_requested: bool = False
    # True when this message asked for a photo but the user has no image quota left. The reply is
    # already the in-character "can't share a pic, upgrade or recharge" line; a client can use this
    # to show its own top-up button.
    image_quota_exceeded: bool = False
    # Pre-computed for this response so the route doesn't need a second DB round trip to
    # look up what was just saved (see build_message_read's chunks param) — None for the
    # private-gate result and the private-mode branch, where build_message_read's own
    # content-based fallback already does the right thing without a DB row to fetch.
    chunks: list[str] | None = None
    # Same idea as `chunks` above, for build_message_read's `channel` param — always "text"
    # for a real (non-gated, non-private) turn from this function, since only text chat calls
    # handle_incoming_message at all; None for the gate result and private mode, matching
    # `chunks` (no DB row exists for either case).
    channel: str | None = None


def should_allow_push_to_pay(last_upsell_at: datetime | None, cooldown_minutes: int, now: datetime) -> bool:
    """Pure cooldown check, kept separate from I/O so it's directly unit-testable.

    Only ever consulted for the SOFT nudge (see handle_incoming_message) — the
    hard gate (app/graph/nodes/gate_response.py) fires on every gated turn
    once the free-tier quota is exhausted, cooldown or not, because that's
    the actual "can't continue until paid" rule, not a suggestion. This is
    the hard, code-level cap on the softer nudge's frequency instead — the
    grading classification is never trusted alone to avoid "nagging" the
    user (a named dark pattern under India's CCPA 2023 Dark Patterns
    Guidelines).
    """
    if last_upsell_at is None:
        return True
    return now - last_upsell_at >= timedelta(minutes=cooldown_minutes)


def build_private_gate_result(conversation_id: uuid.UUID, language: str, now: datetime) -> ChatTurnResult:
    """The canned in-band paywall response for a non-subscribed user's private-mode request —
    no real reply, no LLM call, nothing persisted anywhere (not even the private cache, since
    this turn never really happened). Deterministic given its inputs (no I/O, `now` passed in
    rather than read internally), kept separate from handle_incoming_message so it's directly
    unit-testable, same idea as should_allow_push_to_pay above.

    Today's gate is a simple is_subscribed check upstream of this (see
    handle_incoming_message) — a later stage will gate on an actual per-subscriber token/
    credit balance instead (2026-09-25 decision). This function and its copy don't need to
    change when that lands, only what decides to call it.
    """
    return ChatTurnResult(
        message=EphemeralMessage(
            id=uuid.uuid4(),
            conversation_id=conversation_id,
            sender=SenderType.AVATAR,
            content=private_gate_message(language),
            media=None,
            tokens_used=None,
            created_at=now,
        ),
        push_to_pay=True,
        upgrade_message=private_upgrade_message(language),
        token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    )


def validate_language(language: str | None) -> None:
    """Pure — no DB/network — so it's directly unit-testable like
    should_allow_push_to_pay below. `None` is fine (caller wants the app
    default); an explicit but unsupported code is rejected outright rather
    than silently downgraded to English, since a mobile client that typo'd
    or sent an unreleased code should find out immediately, not get a
    working-but-wrong-language conversation with no signal anything was off.
    """
    if language is not None and not is_supported(language):
        supported = ", ".join(get_settings().SUPPORTED_LANGUAGES)
        raise ValidationAppError(f"Unsupported language '{language}'. Supported languages: {supported}.")


async def _get_or_create_conversation_state(
    db: AsyncSession, conversation_id: uuid.UUID, language: str | None = None
) -> ConversationAIState:
    state = await db.get(ConversationAIState, conversation_id)
    if state is None:
        state = ConversationAIState(conversation_id=conversation_id, language=resolve_language(language))
        db.add(state)
        await db.commit()
        await db.refresh(state)
    return state


async def get_conversation_language(db: AsyncSession, conversation_id: uuid.UUID) -> str:
    state = await _get_or_create_conversation_state(db, conversation_id)
    return state.language


async def build_conversation_read(db: AsyncSession, conversation: Conversation) -> ConversationRead:
    """`language` lives on ai_conversation_state, not on `Conversation` itself
    (see app/models/ai_state.py) — this is the one place that joins them for
    API responses, so every route returns the same shape."""
    state = await _get_or_create_conversation_state(db, conversation.id)
    return ConversationRead(
        id=conversation.id,
        avatar_id=conversation.avatar_id,
        is_active=conversation.is_active,
        last_message_at=conversation.last_message_at,
        created_at=conversation.created_at,
        language=state.language,
    )


async def get_conversation_languages(
    db: AsyncSession, conversation_ids: list[uuid.UUID]
) -> dict[uuid.UUID, str]:
    """Batched lookup for list endpoints — avoids one query per conversation.
    A conversation with no state row yet (e.g. created through Hikki's own
    flow, never touched by this app) falls back to the app default rather
    than being fetched/created one at a time here."""
    if not conversation_ids:
        return {}
    rows = (
        await db.execute(
            select(ConversationAIState.conversation_id, ConversationAIState.language).where(
                ConversationAIState.conversation_id.in_(conversation_ids)
            )
        )
    ).all()
    default = get_settings().DEFAULT_LANGUAGE
    languages = {conversation_id: language for conversation_id, language in rows}
    return {cid: languages.get(cid, default) for cid in conversation_ids}


async def set_conversation_language(
    db: AsyncSession, conversation_id: uuid.UUID, user_id: uuid.UUID, language: str
) -> ConversationRead:
    conversation = await db.get(Conversation, conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise NotFoundError("Conversation not found.")

    validate_language(language)
    state = await _get_or_create_conversation_state(db, conversation.id)
    state.language = language
    await db.commit()
    return await build_conversation_read(db, conversation)


async def _get_or_create_user_state(db: AsyncSession, user_id: uuid.UUID) -> UserAIState:
    state = await db.get(UserAIState, user_id)
    if state is None:
        state = UserAIState(user_id=user_id)
        db.add(state)
        await db.commit()
        await db.refresh(state)
    return state


async def get_or_create_conversation(
    db: AsyncSession, user_id: uuid.UUID, avatar_id: uuid.UUID, language: str | None = None
) -> Conversation:
    validate_language(language)

    avatar = await db.get(Avatar, avatar_id)
    if avatar is None or not avatar.is_active:
        raise NotFoundError("Avatar not found.")

    existing = await db.scalar(
        select(Conversation)
        .where(Conversation.user_id == user_id, Conversation.avatar_id == avatar_id, Conversation.is_active.is_(True))
        .order_by(Conversation.created_at.desc())
    )
    if existing is not None:
        await _get_or_create_conversation_state(db, existing.id, language)
        return existing

    conversation = Conversation(user_id=user_id, avatar_id=avatar_id)
    db.add(conversation)
    await db.flush()  # assigns conversation.id without committing, so the state row below can FK to it
    db.add(ConversationAIState(conversation_id=conversation.id, language=resolve_language(language)))
    await db.commit()
    await db.refresh(conversation)
    return conversation


async def list_conversations(
    db: AsyncSession, user_id: uuid.UUID, limit: int, offset: int
) -> tuple[list[Conversation], int]:
    total = await db.scalar(select(func.count()).select_from(Conversation).where(Conversation.user_id == user_id))
    rows = (
        await db.scalars(
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .order_by(Conversation.last_message_at.desc().nulls_last(), Conversation.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    return list(rows), total or 0


async def list_messages(
    db: AsyncSession, conversation_id: uuid.UUID, user_id: uuid.UUID, limit: int, offset: int
) -> tuple[list[Message], int]:
    conversation = await db.get(Conversation, conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise NotFoundError("Conversation not found.")

    total = await db.scalar(
        select(func.count())
        .select_from(Message)
        .where(Message.conversation_id == conversation_id, Message.is_deleted.is_(False))
    )
    rows = (
        await db.scalars(
            select(Message)
            .where(Message.conversation_id == conversation_id, Message.is_deleted.is_(False))
            .order_by(Message.created_at.asc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    return list(rows), total or 0




async def handle_incoming_message(
    db: AsyncSession, user_id: uuid.UUID, conversation_id: uuid.UUID, content: str, private: bool = False,
    image_allowed: bool = True,
) -> ChatTurnResult:
    """Persist the user's message, run the conversation graph, apply the
    soft-nudge cooldown on top of whatever the graph decided, persist the
    reply, and return it. Raises whatever the LLM client raises on failure —
    the caller (POST /api/conversations/{id}/messages) is responsible for
    turning that into a client-facing error response.

    The HARD gate (quota-exhausted paywall) is decided entirely inside the
    graph (app/graph/graph.py's routing + gate_response.py) before this
    function ever sees the result — by the time `result["gated"]` is true
    here, the LLM was never even called for a persona reply this turn. This
    function's own job is just the SOFT nudge (still-within-quota case) and
    persistence.

    Takes ids rather than `User`/`Conversation` objects and loads both fresh
    (including the `conversation.user_id == user_id` ownership check) rather
    than trusting whatever the caller already had in hand — the conversation
    id here comes straight from the URL path, so re-verifying ownership on
    every call is what stops one user from posting into another user's
    conversation by guessing/reusing an id.

    `private=True` is subscriber-only, gated the same *shape* the existing
    free-tier paywall already uses — a canned in-band response
    (`push_to_pay: true`, no real LLM call, nothing persisted anywhere, not
    even the private cache) — rather than an HTTP error, so a non-subscribed
    user gets a normal-looking chat turn back, not a broken request. Today
    the check is simply `not user.is_subscribed`; a later stage will gate on
    an actual per-subscriber token/credit balance instead (2026-09-25
    decision) — only this one check changes when that lands, nothing else
    in this function.

    Once past that check, `private=True` changes exactly one further thing:
    neither side of the turn is written to Postgres — both live only in
    app/services/private_chat.py's in-process session instead, until the
    client ends it or its own TTL expires it. Everything else (grading,
    gating, notable-event detection, the free-tier quota) runs exactly as
    it would for a normal message — this is a storage decision, not a
    different conversation pipeline.
    """
    settings = get_settings()
    now = datetime.now(timezone.utc)

    user = await db.get(User, user_id)
    if user is None:
        raise NotFoundError("User not found.")

    conversation = await db.get(Conversation, conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise NotFoundError("Conversation not found.")

    conv_state = await _get_or_create_conversation_state(db, conversation.id)

    if private and not user.is_subscribed:
        return build_private_gate_result(conversation.id, conv_state.language, now)

    if private:
        # Nothing written yet — a private turn's content only ever reaches the in-process
        # private cache, and only after the graph has produced its reply (see the private
        # branch below and load_context.py, which relies on this ordering to avoid
        # double-counting the turn currently in flight).
        pass
    else:
        # A normal message means any private session on this conversation is over, even if the
        # client never called DELETE .../private-session — doesn't change what a normal turn
        # can see (load_context.py already never reads the private cache for a non-private
        # turn), but stops a stale session lingering in memory past the point the user visibly
        # moved on, and keeps "private session over" unambiguous rather than only inferred.
        await private_chat.clear_session(conversation.id)
        # id set explicitly, not left to the column's default=uuid.uuid4 — that default is
        # evaluated at FLUSH time, not object construction, so `.id` would still be None here
        # (a real bug caught live: an unflushed default-generated id read early inserts NULL
        # into the child table's FK column, not the value it'll eventually get).
        user_message = Message(id=uuid.uuid4(), conversation_id=conversation.id, sender=SenderType.USER, content=content)
        db.add(user_message)
        # Explicit flush before the child-table insert — a real, live-caught bug: even with a
        # real id set above, SQLAlchemy doesn't automatically order INSERTs across two
        # unrelated mapped classes just because one has an FK to the other's table (no
        # relationship() links them) — without this, the child row's INSERT could go out
        # before the parent's, tripping companion_chatmessage's own FK constraint.
        await db.flush()
        db.add(MessageChannel(message_id=user_message.id, channel=CHANNEL_TEXT))
        conversation.last_message_at = now
        await db.commit()

    graph = get_conversation_graph()
    premium = user.is_subscribed
    user_state = await _get_or_create_user_state(db, user.id)
    user_gender = await get_user_gender(user.id)

    result = await graph.ainvoke(
        {
            "user_id": str(user.id),
            "avatar_id": str(conversation.avatar_id),
            "conversation_id": str(conversation.id),
            "language": conv_state.language,
            "user_message": content,
            "is_premium": premium,
            "free_engagement_count": user_state.free_engagement_count,
            "user_gender": user_gender,
            "private": private,
            "image_allowed": image_allowed,
        },
        config={"configurable": {"thread_id": str(conversation.id)}},
    )

    reply_time = datetime.now(timezone.utc)
    engagement_signal = result.get("engagement_signal", "neutral")
    gated = bool(result.get("gated"))
    response_text = result["response"]
    token_usage = result.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    image_started = bool(result.get("image_intent") and result.get("image_prompt") and not result.get("gated"))

    if gated:
        push_to_pay = True
        upgrade_message = result.get("upgrade_message")
    else:
        push_to_pay = False
        upgrade_message = None
        avatar_talking_style = result.get("avatar_persona", {}).get("talking_style")

        if (
            settings.PUSH_TO_PAY_ENABLED
            and not premium
            and avatar_talking_style != "professional"
            and engagement_signal in GATED_SIGNALS
        ):
            # Counts toward the quota regardless of whether the soft nudge actually fires this
            # turn — the quota tracks how many gated-signal replies were *delivered*, not how
            # many times we happened to nudge.
            user_state.free_engagement_count += 1

            cooldown_minutes = settings.PUSH_TO_PAY_COOLDOWN_BY_SIGNAL_MINUTES.get(
                engagement_signal, settings.PUSH_TO_PAY_DEFAULT_COOLDOWN_MINUTES
            )
            if should_allow_push_to_pay(conv_state.last_upsell_at, cooldown_minutes, reply_time):
                push_to_pay = True
                upgrade_message = upgrade_message_copy(conv_state.language)

    if private:
        # Both sides of the turn go to the private cache, never Postgres — appended only now, after the
        # graph has already run, so this turn is never visible to load_context.py's private-
        # history read for itself (see the docstring above and private_chat.append_turn).
        await private_chat.append_turn(conversation.id, "user", content)
        await private_chat.append_turn(conversation.id, "assistant", response_text)
        private_memory.remember_from_turn(conversation.id, content)
        avatar_message = EphemeralMessage(
            id=uuid.uuid4(),
            conversation_id=conversation.id,
            sender=SenderType.AVATAR,
            content=response_text,
            media=None,
            tokens_used=token_usage.get("total_tokens"),
            created_at=reply_time,
        )
        conversation.last_message_at = reply_time
        if push_to_pay:
            conv_state.last_upsell_at = reply_time
        await db.commit()
    else:
        avatar_message, message_chunks = await persist_avatar_message(
            db, conversation, response_text, tokens_used=token_usage.get("total_tokens"), now=reply_time
        )
        if push_to_pay:
            conv_state.last_upsell_at = reply_time
        await db.commit()
        await db.refresh(avatar_message)

    return ChatTurnResult(
        message=avatar_message,
        push_to_pay=push_to_pay,
        upgrade_message=upgrade_message,
        token_usage=token_usage,
        chunks=None if private else message_chunks,
        channel=None if private else CHANNEL_TEXT,
        image_requested=image_started,
        image_quota_exceeded=bool(result.get("image_quota_exceeded")) and not gated,
    )


async def end_private_session(db: AsyncSession, user_id: uuid.UUID, conversation_id: uuid.UUID) -> None:
    """Called when the user exits private mode in the app — deletes this conversation's
    private-session cache outright (see app/services/private_chat.py). Ownership-checked the
    same way every other conversation-scoped call in this module is, so one user can't purge
    another user's private session by guessing/reusing a conversation id. Safe to call even
    when no private session is currently active — a no-op, not an error — so the client
    doesn't need to track whether one actually exists before calling this.
    """
    conversation = await db.get(Conversation, conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise NotFoundError("Conversation not found.")
    await private_chat.clear_session(conversation.id)


async def warm_private_session(db: AsyncSession, user_id: uuid.UUID, conversation_id: uuid.UUID) -> None:
    """Called when the user taps INTO private mode, before they've typed anything — fires a
    best-effort warm-up ping at the self-hosted RunPod model used for private replies (see
    app/llm/runpod_client.py, app/graph/nodes/generate_response.py), so the cold-start delay
    has a head start before their first real message arrives.

    Purely a latency optimization, never load-bearing: private mode (private=true on
    POST .../messages) works identically whether or not this is ever called, or if
    RUNPOD_PRIVATE_LLM_ENABLED is off/unconfigured — generate_response.py's own timeout/
    fallback already handles a cold/missing RunPod endpoint on every turn regardless. Ownership-
    checked the same way end_private_session above is; doesn't touch Postgres beyond that one
    read, the actual warm-up is a fire-and-forget HTTP call that outlives this request.
    """
    conversation = await db.get(Conversation, conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise NotFoundError("Conversation not found.")
    runpod_client.fire_warm_up()


async def persist_voice_turn(
    db: AsyncSession, conversation_id: uuid.UUID, user_text: str, avatar_text: str
) -> None:
    """Saves one voice-call turn's transcripts as ordinary Message rows —
    into the exact same companion_chatmessage table text chat uses, so a
    conversation's history is one continuous timeline regardless of which
    modality each turn happened in (text chat's load_context node already
    reads recent messages without caring how they got there).

    Deliberately does NOT run the push_to_pay grading pipeline — that's a
    text-turn mechanic built around a specific request (detect flirty/caring
    engagement while user is still typing to them); nothing in the Milestone
    2 voice-calling scope asked for the same gating on spoken conversation,
    so this stays a plain persistence call rather than assuming the same
    monetization logic should silently extend to a different modality.

    Called once per turn_complete event from app/voice/live_session.py —
    skips silently if a transcript side is empty (e.g. the avatar spoke
    before the user said anything that turn).

    Hotfix (2026-09-28): a no-op entirely while VOICE_TRANSCRIPT_PERSISTENCE_ENABLED is false —
    the call itself is unaffected (this function only ever ran after the client already had its
    audio and its own transcript JSON frame), this just stops the DB write. See that setting's
    comment in app/core/config.py for why/how to re-enable.
    """
    if not get_settings().VOICE_TRANSCRIPT_PERSISTENCE_ENABLED:
        return

    conversation = await db.get(Conversation, conversation_id)
    if conversation is None:
        raise NotFoundError("Conversation not found.")

    now = datetime.now(timezone.utc)
    # id set explicitly on both — see the comment on the equivalent text-chat write in
    # handle_incoming_message (default=uuid.uuid4 is evaluated at flush time, not here).
    if user_text.strip():
        user_message = Message(
            id=uuid.uuid4(), conversation_id=conversation.id, sender=SenderType.USER, content=user_text.strip()
        )
        db.add(user_message)
        # Explicit flush before the child-table insert — see the identical comment on the
        # equivalent text-chat write in handle_incoming_message, same reason.
        await db.flush()
        db.add(MessageChannel(message_id=user_message.id, channel=CHANNEL_VOICE))
    if avatar_text.strip():
        avatar_message = Message(
            id=uuid.uuid4(), conversation_id=conversation.id, sender=SenderType.AVATAR, content=avatar_text.strip()
        )
        db.add(avatar_message)
        await db.flush()
        # Always resolves to a single-item list in practice — voice replies are sanitized
        # (chunk delimiter stripped) before this function is ever called, see voice_ws.py — but
        # every avatar message gets a chunks row for consistency, same as text chat, rather
        # than voice being a silent, undocumented exception to "avatar messages have chunks".
        await _save_message_chunks(db, avatar_message.id, avatar_text.strip())
        db.add(MessageChannel(message_id=avatar_message.id, channel=CHANNEL_VOICE))
    conversation.last_message_at = now
    await db.commit()
