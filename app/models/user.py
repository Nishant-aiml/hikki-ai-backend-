"""User model — maps directly onto Hikki's existing `accounts_user` table
(Django/DRF, `AUTH_USER_MODEL`), not a table this app owns or migrates.

This app never creates this table and must never alter its columns via
Alembic — only Django's own migrations do that. `scripts/promote_admin.py`
writes rows here (new accounts for local/admin testing only), but every
regular user account is created by Hikki's own `/auth/register/` + OTP flow;
this app almost always just *reads* existing rows, resolved from a verified
Hikki-issued token (see app/services/external_auth.py) or from this app's
own JWT `sub` claim.

`is_superuser` (a real Django field) is reused as-is to gate this app's own
`/api/admin/*` endpoints — no separate admin flag needed. Premium status
isn't a column here at all: it's computed from `accounts_usersubscription` +
`accounts_package` (see app/services/subscriptions.py) rather than stored,
since Hikki already owns that schema and it's the actual source of truth.
AI-specific runtime state that has no home in Hikki's schema (push-to-pay
free-tier counter, per-conversation language/cooldown) lives in this app's
own new tables instead — see app/models/ai_state.py — never bolted onto
this table.
"""
from datetime import datetime

from sqlalchemy import Boolean, DateTime, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.mixins import TimestampMixin, UUIDPkMixin


class User(UUIDPkMixin, TimestampMixin, Base):
    __tablename__ = "accounts_user"

    # Django's password field format (pbkdf2_sha256$...) — see app/core/security.py
    # verify_password, which supports both this and bcrypt (accounts created directly by
    # this app, e.g. scripts/promote_admin.py, also hash in Django's format for consistency).
    password: Mapped[str] = mapped_column(String(255), nullable=False)
    last_login: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    email: Mapped[str | None] = mapped_column(String(254), unique=True, index=True, nullable=True)
    mobile: Mapped[str | None] = mapped_column(String(20), unique=True, index=True, nullable=True)
    nickname: Mapped[str] = mapped_column(String(150), default="", nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="user", nullable=False)
    google_id: Mapped[str | None] = mapped_column(String(255), nullable=True)

    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_staff: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_superuser: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Confirmed a real, already-populated column on the live table (2026-09-25) — safe to map
    # directly, unlike `gender` elsewhere in this app, which doesn't exist yet. Gates private
    # chat mode (see app/services/chat_service.py) — distinct from the existing computed
    # `is_user_premium()` (app/services/subscriptions.py, used for push_to_pay gating), which
    # reads accounts_usersubscription/accounts_package instead. Used this specific column
    # because that's what was named for this feature — worth confirming with the team whether
    # the two are meant to represent the same "paying user" concept or genuinely different
    # tiers, since right now they're two independent signals.
    is_subscribed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    date_joined: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    app_version: Mapped[str | None] = mapped_column(String(20), nullable=True)
    platform: Mapped[str | None] = mapped_column(String(20), nullable=True)

    conversations: Mapped[list["Conversation"]] = relationship(back_populates="user")
    interaction_history: Mapped[list["InteractionHistory"]] = relationship(back_populates="user")
