"""Conversation model — maps directly onto Hikki's existing
`companion_conversation` table, not a table this app owns or migrates.

`id` doubles as the LangGraph checkpoint `thread_id`, so graph state
(short-term memory) and this row stay keyed the same way. Fields this app
needs that Hikki's table has no concept of (response language, push_to_pay
cooldown timestamp) live in `ai_state.ConversationAIState` instead of being
bolted onto this table — see app/models/ai_state.py.
"""
import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.mixins import TimestampMixin, UUIDPkMixin


class Conversation(UUIDPkMixin, TimestampMixin, Base):
    __tablename__ = "companion_conversation"

    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("accounts_user.id"), nullable=False)
    avatar_id: Mapped[uuid.UUID] = mapped_column(
        "companion_id", UUID(as_uuid=True), ForeignKey("companion_companion.id"), nullable=False
    )

    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_message_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    user: Mapped["User"] = relationship(back_populates="conversations")
    avatar: Mapped["Avatar"] = relationship(back_populates="conversations")
    messages: Mapped[list["Message"]] = relationship(back_populates="conversation")
