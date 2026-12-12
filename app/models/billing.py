"""Maps onto the backend team's voice-billing `subscription_*` tables (added 2026-10-21 to 2026-10-25):
the top-up wallet, its ledger, the usage log and the per-call voice session.

Django owns these tables. This app reads the wallet to decide whether a voice call may start, and
writes to them only to record the call it served (see app/services/media_quota.py). It never
creates plans, packs, payments or subscriptions, those come from the payment webhooks on their side.

Every id is a bigint identity column, so inserts omit it. `created_at`-style columns have no
database default (Django fills them in Python), so every insert here sets them explicitly.
"""
import uuid
from datetime import datetime

from sqlalchemy import BigInteger, Boolean, DateTime, ForeignKey, Integer, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class VoiceWallet(Base):
    """One row per user (unique on user_id): the top-up balances for voice (seconds) and images."""

    __tablename__ = "subscription_voicewallet"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    balance_seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    image_credits: Mapped[int] = mapped_column(Integer, nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("accounts_user.id"), nullable=False, unique=True
    )


class WalletTransaction(Base):
    """Ledger of wallet changes. `ref` is unique, which is what makes a retried charge a no-op."""

    __tablename__ = "subscription_wallettransaction"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    delta_seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    delta_images: Mapped[int] = mapped_column(Integer, nullable=False)
    reason: Mapped[str] = mapped_column(String(32), nullable=False)
    ref: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    wallet_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("subscription_voicewallet.id"), nullable=False)


class UsageLog(Base):
    """One row per metered use. `source` says what paid for it ('plan' allowance or 'wallet')."""

    __tablename__ = "subscription_usagelog"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    feature: Mapped[str] = mapped_column(String(32), nullable=False)
    units: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    ref: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("accounts_user.id"), nullable=False)


class VoiceCallBilling(Base):
    """One row per voice call: how many seconds it was allowed (`max_seconds`, the wallet balance
    when it started) and how many were actually billed when it ended."""

    __tablename__ = "subscription_voicesession"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    max_seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    seconds_billed: Mapped[int] = mapped_column(Integer, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("accounts_user.id"), nullable=False)
