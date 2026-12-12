"""User-profile read logic shared between /api/users/me and /api/admin/users/*."""
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ai_state import UserAIState
from app.models.user import User
from app.schemas.user import UserRead, build_user_read


async def get_full_user_read(db: AsyncSession, user: User) -> UserRead:
    """UserRead with is_premium/free_engagement_count filled in — both computed, neither a
    column on User (see app/schemas/user.py). Read-only: never creates a ai_user_state row
    just because someone viewed the profile (unlike chat_service's get-or-create, which is
    fine since it's about to increment the counter anyway)."""
    premium = user.is_subscribed
    state = await db.get(UserAIState, user.id)
    return build_user_read(user, is_premium=premium, free_engagement_count=state.free_engagement_count if state else 0)
