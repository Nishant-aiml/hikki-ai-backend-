"""Current-user account endpoints: profile, data export, and account deletion."""
from datetime import datetime, timezone

from fastapi import APIRouter, status
from sqlalchemy import select

from app.api.deps import CurrentUser, DbSession
from app.models.conversation import Conversation
from app.models.interaction_history import InteractionHistory
from app.models.message import Message
from app.schemas.user import UserDataExport, UserRead, UserUpdate
from app.services.user_service import get_full_user_read

router = APIRouter(prefix="/api/users", tags=["users"])


@router.get("/me", response_model=UserRead, summary="Get my profile")
async def get_me(current_user: CurrentUser, db: DbSession) -> UserRead:
    return await get_full_user_read(db, current_user)


@router.patch(
    "/me",
    response_model=UserRead,
    summary="Update my profile",
    description="Partial update — omit a field to leave it unchanged. Currently supports `nickname`.",
)
async def update_me(payload: UserUpdate, current_user: CurrentUser, db: DbSession) -> UserRead:
    if payload.nickname is not None:
        current_user.nickname = payload.nickname
    await db.commit()
    await db.refresh(current_user)
    return await get_full_user_read(db, current_user)


@router.get(
    "/me/export",
    response_model=UserDataExport,
    summary="Export my data",
    description="Returns every conversation, message, and interaction-history row tied to this user as JSON.",
)
async def export_my_data(current_user: CurrentUser, db: DbSession) -> UserDataExport:
    conversations = (
        await db.scalars(select(Conversation).where(Conversation.user_id == current_user.id))
    ).all()
    conversation_ids = [c.id for c in conversations]

    messages = []
    if conversation_ids:
        messages = (
            await db.scalars(select(Message).where(Message.conversation_id.in_(conversation_ids)))
        ).all()

    history = (
        await db.scalars(select(InteractionHistory).where(InteractionHistory.user_id == current_user.id))
    ).all()

    return UserDataExport(
        user=await get_full_user_read(db, current_user),
        conversations=[
            {"id": str(c.id), "avatar_id": str(c.avatar_id), "created_at": c.created_at.isoformat()}
            for c in conversations
        ],
        messages=[
            {"id": str(m.id), "conversation_id": str(m.conversation_id), "sender": m.sender.value, "content": m.content, "created_at": m.created_at.isoformat()}
            for m in messages
        ],
        interaction_history=[
            {"id": str(h.id), "event_type": h.event_type.value, "summary": h.summary, "created_at": h.created_at.isoformat()}
            for h in history
        ],
    )


@router.delete(
    "/me",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete my account",
    description="Soft-deletes the account (is_deleted=true, deactivated) — matches Hikki's own "
    "soft-delete convention on this table rather than hard-deleting a row Hikki's own app also "
    "reads. Conversations/messages are left in place, same as Hikki's own account deletion would.",
)
async def delete_me(current_user: CurrentUser, db: DbSession) -> None:
    now = datetime.now(timezone.utc)
    current_user.is_deleted = True
    current_user.deleted_at = now
    current_user.is_active = False
    await db.commit()
