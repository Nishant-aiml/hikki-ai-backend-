"""Premium-status check against Hikki's existing subscription schema.

Deliberately not a stored flag on User — accounts_usersubscription +
accounts_package (see app/models/subscription.py) already exist for exactly
this purpose, so this app queries them directly rather than duplicating the
state. Both tables were empty at the time this was written (no real
subscriptions provisioned yet), so this is unverified against real data —
in particular, `status == "active"` is a guess at the real choice value.
"""
from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.subscription import UserSubscription


async def is_user_premium(db: AsyncSession, user_id: UUID) -> bool:
    now = datetime.now(timezone.utc)
    result = await db.scalar(
        select(UserSubscription.id).where(
            UserSubscription.user_id == user_id,
            UserSubscription.status == "active",
            UserSubscription.end_date > now,
        )
    )
    return result is not None
