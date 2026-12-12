import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr

from app.models.user import User


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: EmailStr | None
    mobile: str | None
    nickname: str
    role: str
    is_active: bool
    is_staff: bool
    is_superuser: bool
    # Neither of these is a column on `accounts_user` — is_premium is computed from
    # accounts_usersubscription (see app/services/subscriptions.py) and free_engagement_count
    # lives in ai_state.UserAIState. Never populated via model_validate(user) alone; always
    # via build_user_read() below, which supplies both explicitly.
    is_premium: bool
    free_engagement_count: int
    created_at: datetime


def build_user_read(user: User, *, is_premium: bool, free_engagement_count: int) -> UserRead:
    return UserRead(
        id=user.id,
        email=user.email,
        mobile=user.mobile,
        nickname=user.nickname,
        role=user.role,
        is_active=user.is_active,
        is_staff=user.is_staff,
        is_superuser=user.is_superuser,
        is_premium=is_premium,
        free_engagement_count=free_engagement_count,
        created_at=user.created_at,
    )


class UserUpdate(BaseModel):
    nickname: str | None = None


class AdminUserUpdate(BaseModel):
    """Fields only an admin can change on another user's account.

    No `is_premium` here — that's not a stored flag anymore (see UserRead
    above). Grant/revoke premium via POST/DELETE /api/admin/users/{id}/premium
    instead, which manages a real accounts_usersubscription row.
    """

    is_active: bool | None = None
    is_superuser: bool | None = None


class GrantPremiumRequest(BaseModel):
    days: int = 30


class UserDataExport(BaseModel):
    """Response shape for GET /api/users/me/export."""

    user: UserRead
    conversations: list[dict]
    messages: list[dict]
    interaction_history: list[dict]
