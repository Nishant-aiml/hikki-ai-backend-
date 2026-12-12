"""Admin-only endpoints: user management and avatar-persona management.

Requires a superuser account — there's no self-serve way to become one over
HTTP; see scripts/promote_admin.py. Every route here depends on
`CurrentAdmin`, which 403s any non-admin caller.
"""
import uuid

from fastapi import APIRouter, Query, status

from app.api.deps import CurrentAdmin, DbSession
from app.schemas.avatar import AvatarAdminUpdate, AvatarCreate, AvatarRead
from app.schemas.message import PaginatedResponse
from app.schemas.user import AdminUserUpdate, GrantPremiumRequest, UserRead
from app.services import admin_service

router = APIRouter(prefix="/api/admin", tags=["admin"])


# --- Users ---


@router.get(
    "/users",
    response_model=PaginatedResponse[UserRead],
    summary="List all users",
    description="Paginated list of every account on the system, oldest first.",
)
async def list_users(
    admin: CurrentAdmin,
    db: DbSession,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> PaginatedResponse[UserRead]:
    items, total = await admin_service.list_users(db, limit, offset)
    reads = [await admin_service.build_full_user_read(db, u) for u in items]
    return PaginatedResponse(items=reads, total=total, limit=limit, offset=offset)


@router.get(
    "/users/{user_id}",
    response_model=UserRead,
    summary="Get a user",
)
async def get_user(user_id: uuid.UUID, admin: CurrentAdmin, db: DbSession) -> UserRead:
    user = await admin_service.get_user(db, user_id)
    return await admin_service.build_full_user_read(db, user)


@router.patch(
    "/users/{user_id}",
    response_model=UserRead,
    summary="Update a user's account flags",
    description="Deactivate/reactivate an account (`is_active`) or grant/revoke admin rights (`is_superuser`). Omit a field to leave it unchanged. For premium status, see POST/DELETE .../premium instead — it's not a flag on this object.",
)
async def update_user(user_id: uuid.UUID, payload: AdminUserUpdate, admin: CurrentAdmin, db: DbSession) -> UserRead:
    user = await admin_service.update_user(db, user_id, payload)
    return await admin_service.build_full_user_read(db, user)


@router.delete(
    "/users/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a user",
    description="Permanently deletes the account and cascades to its conversations, messages, and interaction history. This cannot be undone.",
)
async def delete_user(user_id: uuid.UUID, admin: CurrentAdmin, db: DbSession) -> None:
    await admin_service.delete_user(db, user_id)


@router.post(
    "/users/{user_id}/premium",
    response_model=UserRead,
    summary="Grant complimentary premium",
    description="Creates a real accounts_usersubscription row (get-or-creates an 'Admin Granted' "
    "package priced at 0) rather than flipping a stored flag — premium status is always computed "
    "from Hikki's own subscription schema, never stored directly on the user. No payment gateway "
    "is wired up yet; this is the manual path until one exists.",
)
async def grant_premium(
    user_id: uuid.UUID, payload: GrantPremiumRequest, admin: CurrentAdmin, db: DbSession
) -> UserRead:
    await admin_service.grant_premium(db, user_id, payload.days)
    user = await admin_service.get_user(db, user_id)
    return await admin_service.build_full_user_read(db, user)


@router.delete(
    "/users/{user_id}/premium",
    response_model=UserRead,
    summary="Revoke premium",
    description="Ends every currently-active subscription for this user immediately.",
)
async def revoke_premium(user_id: uuid.UUID, admin: CurrentAdmin, db: DbSession) -> UserRead:
    await admin_service.revoke_premium(db, user_id)
    user = await admin_service.get_user(db, user_id)
    return await admin_service.build_full_user_read(db, user)


# --- Avatar personas ---


@router.get(
    "/avatars",
    response_model=PaginatedResponse[AvatarRead],
    summary="List all avatar personas",
    description="Like GET /api/avatars, but includes inactive personas too.",
)
async def list_avatars(
    admin: CurrentAdmin,
    db: DbSession,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> PaginatedResponse[AvatarRead]:
    items, total = await admin_service.list_avatars_all(db, limit, offset)
    return PaginatedResponse(items=[AvatarRead.model_validate(a) for a in items], total=total, limit=limit, offset=offset)


@router.post(
    "/avatars",
    response_model=AvatarRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create an avatar persona",
    description="`talking_style` shapes both the system prompt and, for every value except "
    "`professional` (reserved for Expert-type personas), whether this avatar's flirty/caring/"
    "deep_bond replies participate in the free-tier upgrade-nudge mechanic at all.",
)
async def create_avatar(payload: AvatarCreate, admin: CurrentAdmin, db: DbSession) -> AvatarRead:
    avatar = await admin_service.create_avatar(db, payload)
    return AvatarRead.model_validate(avatar)


@router.patch(
    "/avatars/{avatar_id}",
    response_model=AvatarRead,
    summary="Update an avatar persona",
    description="Partial update — omit a field to leave it unchanged. Set `is_active: false` to hide a persona from GET /api/avatars without deleting it.",
)
async def update_avatar(avatar_id: uuid.UUID, payload: AvatarAdminUpdate, admin: CurrentAdmin, db: DbSession) -> AvatarRead:
    avatar = await admin_service.update_avatar(db, avatar_id, payload)
    return AvatarRead.model_validate(avatar)
