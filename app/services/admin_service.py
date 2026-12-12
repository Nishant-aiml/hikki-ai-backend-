"""Admin-only business logic: user management and avatar-persona management.

Kept separate from auth_service/chat_service so the "requires admin"
operations are easy to audit as a group — every function here assumes the
caller has already checked `current_user.is_superuser` (see CurrentAdmin
in app/api/deps.py).
"""
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.models.avatar import Avatar
from app.models.subscription import Package, UserSubscription
from app.models.user import User
from app.schemas.avatar import AvatarAdminUpdate, AvatarCreate
from app.schemas.user import AdminUserUpdate
from app.services.user_service import get_full_user_read as build_full_user_read  # re-exported for routes/admin.py

# Package used for admin-granted complimentary premium — get-or-created on first grant, not
# something users can buy. Real, priced packages come from Hikki's own billing/product flow.
_ADMIN_GRANT_PACKAGE_SLUG = "admin-granted"


async def list_users(db: AsyncSession, limit: int, offset: int) -> tuple[list[User], int]:
    total = await db.scalar(select(func.count()).select_from(User))
    rows = (
        await db.scalars(select(User).order_by(User.created_at.asc()).limit(limit).offset(offset))
    ).all()
    return list(rows), total or 0


async def get_user(db: AsyncSession, user_id: uuid.UUID) -> User:
    user = await db.get(User, user_id)
    if user is None:
        raise NotFoundError("User not found.")
    return user


async def update_user(db: AsyncSession, user_id: uuid.UUID, payload: AdminUserUpdate) -> User:
    user = await get_user(db, user_id)
    if payload.is_active is not None:
        user.is_active = payload.is_active
    if payload.is_superuser is not None:
        user.is_superuser = payload.is_superuser
    await db.commit()
    await db.refresh(user)
    return user


async def delete_user(db: AsyncSession, user_id: uuid.UUID) -> None:
    """Soft-deletes (is_deleted=true, deactivated) rather than hard-deleting a row Hikki's
    own app also reads — matches Hikki's own soft-delete convention on this table."""
    user = await get_user(db, user_id)
    now = datetime.now(timezone.utc)
    user.is_deleted = True
    user.deleted_at = now
    user.is_active = False
    await db.commit()


async def _get_or_create_admin_grant_package(db: AsyncSession) -> Package:
    package = await db.scalar(select(Package).where(Package.slug == _ADMIN_GRANT_PACKAGE_SLUG))
    if package is not None:
        return package

    package = Package(
        name="Admin Granted",
        slug=_ADMIN_GRANT_PACKAGE_SLUG,
        price=0,
        duration_days=0,  # actual duration is set per-grant on the UserSubscription itself
        description="Complimentary premium access granted directly by an admin — not purchasable.",
        is_active=True,
    )
    db.add(package)
    await db.commit()
    await db.refresh(package)
    return package


async def grant_premium(db: AsyncSession, user_id: uuid.UUID, days: int) -> UserSubscription:
    await get_user(db, user_id)  # 404s if the user doesn't exist
    package = await _get_or_create_admin_grant_package(db)
    now = datetime.now(timezone.utc)

    subscription = UserSubscription(
        id=uuid.uuid4(),
        created_at=now,
        updated_at=now,
        start_date=now,
        end_date=now + timedelta(days=days),
        status="active",  # unconfirmed real choice value — see app/models/subscription.py
        package_id=package.id,
        user_id=user_id,
    )
    db.add(subscription)
    await db.commit()
    await db.refresh(subscription)
    return subscription


async def revoke_premium(db: AsyncSession, user_id: uuid.UUID) -> int:
    """Ends every currently-active subscription for this user immediately. Returns how many
    rows were affected — 0 means the user had no active subscription to revoke."""
    now = datetime.now(timezone.utc)
    rows = (
        await db.scalars(
            select(UserSubscription).where(
                UserSubscription.user_id == user_id,
                UserSubscription.status == "active",
                UserSubscription.end_date > now,
            )
        )
    ).all()
    for sub in rows:
        sub.end_date = now
        sub.updated_at = now
    await db.commit()
    return len(rows)


async def list_avatars_all(db: AsyncSession, limit: int, offset: int) -> tuple[list[Avatar], int]:
    """Unlike GET /api/avatars, includes inactive personas."""
    total = await db.scalar(select(func.count()).select_from(Avatar))
    rows = (
        await db.scalars(select(Avatar).order_by(Avatar.name).limit(limit).offset(offset))
    ).all()
    return list(rows), total or 0


async def create_avatar(db: AsyncSession, payload: AvatarCreate) -> Avatar:
    avatar = Avatar(**payload.model_dump())
    db.add(avatar)
    await db.commit()
    await db.refresh(avatar)
    return avatar


async def update_avatar(db: AsyncSession, avatar_id: uuid.UUID, payload: AvatarAdminUpdate) -> Avatar:
    avatar = await db.get(Avatar, avatar_id)
    if avatar is None:
        raise NotFoundError("Avatar not found.")

    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(avatar, field, value)

    await db.commit()
    await db.refresh(avatar)
    return avatar
