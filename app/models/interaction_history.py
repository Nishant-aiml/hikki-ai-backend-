"""Per-avatar, per-user interaction history.

Broader/lighter-weight than Message: one row per notable interaction event
(session start, notable-event detection hit, etc.), feeding a future
personalization/notification engine. The graph's `detect_notable_event` node
(currently a minimal stub) writes here — it does not write to a scheduler
table; that's future scope, not built yet.

This table is new, owned entirely by this app (not part of Hikki's own
schema) — FK'd onto Hikki's `accounts_user`/`companion_companion`/
`companion_conversation` tables for referential integrity, same pattern as
app/models/ai_state.py.
"""
import enum
import uuid

from sqlalchemy import JSON, Enum, ForeignKey, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.mixins import TimestampMixin, UUIDPkMixin


class InteractionEventType(str, enum.Enum):
    SESSION_START = "session_start"
    MESSAGE_EXCHANGE = "message_exchange"
    NOTABLE_EVENT_DETECTED = "notable_event_detected"


class InteractionHistory(UUIDPkMixin, TimestampMixin, Base):
    __tablename__ = "interaction_history"

    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("accounts_user.id"), nullable=False)
    avatar_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("companion_companion.id"), nullable=False
    )
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("companion_conversation.id"), nullable=True
    )

    event_type: Mapped[InteractionEventType] = mapped_column(Enum(InteractionEventType), nullable=False)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)

    # e.g. {"event_kind": "interview", "raw_snippet": "...", "confidence": 0.4}
    # for NOTABLE_EVENT_DETECTED rows — consumed by a future scheduler, not built here.
    event_metadata: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    user: Mapped["User"] = relationship(back_populates="interaction_history")
