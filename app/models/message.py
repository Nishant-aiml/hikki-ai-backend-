"""Message model — maps directly onto Hikki's existing `companion_chatmessage`
table, not a table this app owns or migrates.

`sender_type` values are a best guess ("user" / "companion") — the table had
zero rows at the time of writing, so there was nothing to sample against;
confirm against Django's actual model choices once real data exists.

Per-turn AI signals (engagement_signal, push_to_pay, upgrade_message, gated)
are intentionally NOT persisted anywhere — they're already fully present in
the live chat WS response for the client, and the durable state the
push_to_pay mechanic actually needs across turns (the cooldown timestamp,
the free-tier counter) lives in app/models/ai_state.py instead. Only
`tokens_used` has a real home here, matching Hikki's own column.
"""
import enum
import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Enum, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.mixins import TimestampMixin, UUIDPkMixin


class SenderType(str, enum.Enum):
    USER = "user"
    AVATAR = "companion"  # Python-side name kept as AVATAR for continuity with the rest of this app


class Message(UUIDPkMixin, TimestampMixin, Base):
    __tablename__ = "companion_chatmessage"

    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("companion_conversation.id"), nullable=False, index=True
    )
    sender: Mapped[SenderType] = mapped_column(
        "sender_type",
        # values_callable: match by the enum's *value* ("user"/"companion"), not its Python
        # name ("USER"/"AVATAR") — same fix as Avatar.talking_style, see that model's comment.
        Enum(SenderType, values_callable=lambda enum_cls: [e.value for e in enum_cls], native_enum=False, length=32),
        nullable=False,
    )
    content: Mapped[str] = mapped_column("message", Text, nullable=False)

    media: Mapped[str | None] = mapped_column(String(512), nullable=True)
    tokens_used: Mapped[int | None] = mapped_column(Integer, nullable=True)

    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    conversation: Mapped["Conversation"] = relationship(back_populates="messages")
