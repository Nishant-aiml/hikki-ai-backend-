"""Scheduler-facing state for proactive follow-up messages (Milestone 3, 2026-10-08).

`interaction_history` (app/models/interaction_history.py) already records a notable-event
detection hit, but it's an audit log — no resolved datetime, no status, nothing a poller can
claim/mutate/retry. This table is the thing app/services/followup_scheduler.py actually polls:
one row per detected event, carrying exactly when to check in and whether that's happened yet.

New, owned entirely by this app (not part of Hikki's own schema) — FK'd onto Hikki's
`accounts_user`/`companion_companion`/`companion_conversation` tables for referential integrity,
same pattern as app/models/ai_state.py and interaction_history.py. Unlike those two,
`ondelete="CASCADE"` throughout: this is pure scheduling state, not a durable record, so an
orphaned pending row after its user/avatar/conversation is gone has no value.

`PROACTIVE_FOLLOWUP_ENABLED` (app/core/config.py) gates whether this table is ever written to or
polled — see that setting's comment for why it defaults off.
"""
import enum
import uuid
from datetime import datetime

from sqlalchemy import DateTime, Enum, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.mixins import TimestampMixin, UUIDPkMixin


class FollowupStatus(str, enum.Enum):
    PENDING = "pending"
    SENT = "sent"
    SKIPPED = "skipped"
    EXPIRED = "expired"
    FAILED = "failed"


class ScheduledEvent(UUIDPkMixin, TimestampMixin, Base):
    __tablename__ = "scheduled_event"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("accounts_user.id", ondelete="CASCADE"), nullable=False, index=True
    )
    avatar_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("companion_companion.id", ondelete="CASCADE"), nullable=False
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("companion_conversation.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # Traceability only, not read by the scheduler itself.
    interaction_history_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("interaction_history.id", ondelete="SET NULL"), nullable=True
    )

    # Plain string, not a DB enum — an LLM extraction keeps naming new kinds (same rationale as
    # ai_state.MessageChannel.channel), a plain column needs no migration when it does.
    event_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    event_text: Mapped[str] = mapped_column(Text, nullable=False)
    # Resolved absolute time of the event itself (e.g. the interview's actual time), or NULL
    # when the user's message named no specific time ("I have a fever").
    event_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Precomputed at detection time (see detect_notable_event.compute_followup_at) — the hot
    # poll query is a plain `followup_at <= now()` scan, no per-row computation at poll time.
    followup_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)

    status: Mapped[FollowupStatus] = mapped_column(
        # values_callable: match by the enum's *value* ("pending"/"sent"/...), not its Python
        # name ("PENDING"/"SENT"/...) — same fix as Avatar.talking_style and Message.sender,
        # see either model's comment. Without this, SQLAlchemy's default Enum type binds by
        # name, which is surprising for any raw SQL or other consumer expecting FollowupStatus's
        # own lowercase values (found live, 2026-10-09, while writing a debugging query).
        Enum(FollowupStatus, values_callable=lambda enum_cls: [e.value for e in enum_cls], native_enum=False, length=16),
        default=FollowupStatus.PENDING,
        nullable=False,
        index=True,
    )
    retry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # Which check-in this is for the SAME underlying event — 1 for the first message, 2 for the
    # "still haven't heard back" follow-up if attempt 1 went unanswered (2026-10-09, see
    # app/services/followup_scheduler.py's chaining logic). Capped by
    # PROACTIVE_FOLLOWUP_MAX_ATTEMPTS — a human checks in again if ignored, but doesn't keep
    # pinging forever, so neither does this.
    attempt_number: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    last_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Which companion_chatmessage row this follow-up became, once sent.
    sent_message_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("companion_chatmessage.id", ondelete="SET NULL"), nullable=True
    )
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    # e.g. {"confidence": 0.8, "raw_snippet": "..."}
    event_metadata: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
