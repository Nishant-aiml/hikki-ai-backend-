"""AI-specific runtime state with no home in Hikki's own schema.

Django owns identity/companions/conversations/messages (see
app/models/user.py, avatar.py, conversation.py, message.py) — this app
never adds columns to those tables. These two tables are new, owned
entirely by this app, and hold only what the push_to_pay mechanic needs
that Hikki's schema has no concept of. FK'd onto Hikki's tables for
referential integrity (`ondelete=CASCADE` so a deleted user/conversation
doesn't leave orphaned rows here), 1:1 via a get-or-create pattern in
app/services/chat_service.py — a row may not exist yet the first time it's
needed.
"""
import uuid
from datetime import datetime

from sqlalchemy import ARRAY, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class ConversationAIState(Base):
    """One row per `companion_conversation` — response language + push_to_pay
    cooldown timestamp, neither of which exist on Hikki's own table."""

    __tablename__ = "ai_conversation_state"

    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("companion_conversation.id", ondelete="CASCADE"), primary_key=True
    )
    language: Mapped[str] = mapped_column(String(8), default="en", nullable=False)
    last_upsell_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Chat-triggered image generation (app/graph/nodes/detect_image_intent.py +
    # trigger_image_generation.py) — set when a background generation job is kicked off for this
    # conversation, cleared when that job finishes (success or failure) or goes stale (see
    # IMAGE_PENDING_STALE_AFTER_SECONDS). Both null = no generation in flight. Added as plain
    # nullable columns (no migration framework was already tracking this table — see
    # scripts/init_db.py) via a direct, additive ALTER TABLE against the live DB, 2026-10-02.
    pending_image_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    pending_image_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class UserAIState(Base):
    """One row per `accounts_user` — the push_to_pay free-tier lifetime
    counter, which doesn't exist on Hikki's own user table. Premium status
    itself is NOT stored here — it's computed from accounts_usersubscription
    + accounts_package (see app/services/subscriptions.py), since that's
    Hikki's real, already-designed source of truth."""

    __tablename__ = "ai_user_state"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("accounts_user.id", ondelete="CASCADE"), primary_key=True
    )
    free_engagement_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)


class MessageChunks(Base):
    """One row per avatar `companion_chatmessage` — the exact WhatsApp-style bubble
    breakdown that was shown for that reply, saved explicitly rather than only ever
    recomputed from `content` on read (2026-09-29, explicit request: chunks weren't
    being persisted at all before this, only derived on the fly — see
    app/core/chunking.py). Only avatar messages get a row; user messages are never
    chunked, and private-mode turns never touch Postgres at all so they never get one
    either. `build_message_read()` falls back to re-deriving chunks from `content` when
    no row exists (older messages from before this table, or a write that failed) — this
    stays a durability/consistency layer on top of that, never a hard dependency the
    read path can't function without.
    """

    __tablename__ = "ai_message_chunks"

    message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("companion_chatmessage.id", ondelete="CASCADE"), primary_key=True
    )
    chunks: Mapped[list[str]] = mapped_column(ARRAY(String), nullable=False)


class MessageChannel(Base):
    """One row per `companion_chatmessage`, either side (user or avatar) — which modality
    that message actually came from ("text" | "voice"). `companion_chatmessage` itself has
    no column for this (Hikki's table, not ours to alter) — a voice-call transcript row and
    a typed text-chat row are otherwise structurally identical, so a client reading history
    has no way to tell them apart without this. 2026-09-29 (re-requested — this exact
    approach was built once already on 2026-09-28, then reverted the same day at Cerevora's
    request to pick back up later; see CLAUDE.md's dated note). Same pattern as
    `MessageChunks` above: written once at persist time (handle_incoming_message tags
    "text", persist_voice_turn tags "voice"), read via `build_message_read`'s `channel`
    param — `None` when no row exists (a message from before this table existed) rather than
    guessing, since there's no safe way to infer channel after the fact the way chunks can
    be re-derived from `content`. Private-mode turns never touch Postgres at all, so they
    never get a row here either, consistent with everywhere else private mode is invisible
    to this app's own tables.
    """

    __tablename__ = "ai_message_channel"

    message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("companion_chatmessage.id", ondelete="CASCADE"), primary_key=True
    )
    channel: Mapped[str] = mapped_column(String(16), nullable=False)


# Plain string constants, not a Python enum — this column is written from three different call
# sites (chat_service.handle_incoming_message, chat_service.persist_voice_turn,
# image_service.generate_image_message) and read back as a plain string for the API response
# (MessageRead.channel); an enum would add a conversion step on both ends for no real benefit at
# only a few possible values. `channel` is a free String(16) column, not a DB-level enum, so
# adding CHANNEL_IMAGE here needed no migration.
CHANNEL_TEXT = "text"
CHANNEL_VOICE = "voice"
CHANNEL_IMAGE = "image"
