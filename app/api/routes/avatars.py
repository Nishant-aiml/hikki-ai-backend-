import uuid

from fastapi import APIRouter
from sqlalchemy import select

from app.api.deps import CurrentUser, DbSession
from app.core.exceptions import NotFoundError
from app.models.avatar import Avatar
from app.schemas.avatar import AvatarRead, AvatarSummary

router = APIRouter(prefix="/api/avatars", tags=["avatars"])


@router.get(
    "",
    response_model=list[AvatarSummary],
    summary="List avatar personas",
    description="Lists the active avatar personas. Use the `id` from a result here to start a conversation via `POST /api/conversations`.",
)
async def list_avatars(current_user: CurrentUser, db: DbSession) -> list[AvatarSummary]:
    avatars = (await db.scalars(select(Avatar).where(Avatar.is_active.is_(True)).order_by(Avatar.name))).all()
    return [AvatarSummary.model_validate(a) for a in avatars]


@router.get(
    "/{avatar_id}",
    response_model=AvatarRead,
    summary="Get avatar detail",
    description="Full persona detail for one avatar.",
)
async def get_avatar(avatar_id: uuid.UUID, current_user: CurrentUser, db: DbSession) -> AvatarRead:
    avatar = await db.get(Avatar, avatar_id)
    if avatar is None or not avatar.is_active:
        raise NotFoundError("Avatar not found.")
    return AvatarRead.model_validate(avatar)
