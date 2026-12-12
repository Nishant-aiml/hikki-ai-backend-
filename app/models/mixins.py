"""Shared model building blocks: UUID primary key + created/updated timestamps."""
import uuid
from datetime import datetime

from sqlalchemy import DateTime, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column


class UUIDPkMixin:
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True
    )


class TimestampMixin:
    # `default=` (not `server_default=`) — evaluated by SQLAlchemy and included explicitly in
    # every INSERT/UPDATE it issues, rather than relying on a Postgres-level DEFAULT clause on
    # the column. Several models using this mixin map onto Django-owned tables (Conversation,
    # Message, User, Avatar, Package) where Django fills these in via auto_now_add/auto_now at
    # its own application layer, not a DB-level default — server_default would silently omit
    # the column from the INSERT and hit a NOT NULL violation on any table that doesn't happen
    # to also have Django's own DB-level default (none of them do).
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=func.now(), onupdate=func.now())
