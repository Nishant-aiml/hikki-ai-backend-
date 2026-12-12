"""Maps onto Hikki's existing `accounts_package` / `accounts_usersubscription`
tables — this app's real source of truth for premium status (see
app/services/subscriptions.py), not a stored flag. Read-mostly: this app
doesn't sell or provision subscriptions, just checks them.
"""
import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, Numeric, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.mixins import TimestampMixin, UUIDPkMixin


class Package(UUIDPkMixin, TimestampMixin, Base):
    __tablename__ = "accounts_package"

    name: Mapped[str] = mapped_column(String(100), nullable=False)
    slug: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    price: Mapped[Decimal] = mapped_column(Numeric, nullable=False)
    duration_days: Mapped[int] = mapped_column(Integer, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class UserSubscription(Base):
    __tablename__ = "accounts_usersubscription"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    start_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    end_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # Exact choice values unconfirmed (table is empty as of writing — no sample rows to check
    # against). is_user_premium() in app/services/subscriptions.py checks status == "active"
    # AND end_date in the future rather than relying on either alone — verify "active" is the
    # real value once this table has rows.
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    package_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("accounts_package.id"), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("accounts_user.id"), nullable=False)
