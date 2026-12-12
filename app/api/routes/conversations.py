import uuid
from datetime import datetime

from fastapi import APIRouter, Query

from app.api.deps import CurrentUser, DbSession
from app.models.ai_state import CHANNEL_IMAGE
from app.schemas.conversation import ConversationCreate, ConversationLanguageUpdate, ConversationRead
from app.schemas.message import (
    GenerateImageRequest,
    GenerateImageResponse,
    ImageStatusResponse,
    MessageRead,
    PaginatedResponse,
    SendMessageRequest,
    SendMessageResponse,
)
from app.services import chat_service, image_service

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


@router.get(
    "",
    response_model=PaginatedResponse[ConversationRead],
    summary="List my conversations",
    description="Paginated list of the current user's conversations, most recently active first.",
)
async def list_conversations(
    current_user: CurrentUser,
    db: DbSession,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> PaginatedResponse[ConversationRead]:
    items, total = await chat_service.list_conversations(db, current_user.id, limit, offset)
    languages = await chat_service.get_conversation_languages(db, [c.id for c in items])
    return PaginatedResponse(
        items=[
            ConversationRead(
                id=c.id,
                avatar_id=c.avatar_id,
                is_active=c.is_active,
                last_message_at=c.last_message_at,
                created_at=c.created_at,
                language=languages[c.id],
            )
            for c in items
        ],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "",
    response_model=ConversationRead,
    status_code=201,
    summary="Start or resume a conversation",
    description="Returns the user's existing active conversation with this avatar if one exists, otherwise creates one. Idempotent-ish: safe to call before sending the first message to get a `conversation_id` up front. `language` seeds the conversation's response language on first creation only — use PATCH .../language to change it later.",
)
async def start_conversation(
    payload: ConversationCreate, current_user: CurrentUser, db: DbSession
) -> ConversationRead:
    conversation = await chat_service.get_or_create_conversation(
        db, current_user.id, payload.avatar_id, payload.language
    )
    return await chat_service.build_conversation_read(db, conversation)


@router.patch(
    "/{conversation_id}/language",
    response_model=ConversationRead,
    summary="Change this conversation's response language",
    description="Switches the language the avatar replies in for this conversation, effective from the next message. Rejects unsupported codes with 422 — see GET /api/avatars for supported codes.",
)
async def update_conversation_language(
    conversation_id: uuid.UUID,
    payload: ConversationLanguageUpdate,
    current_user: CurrentUser,
    db: DbSession,
) -> ConversationRead:
    return await chat_service.set_conversation_language(db, conversation_id, current_user.id, payload.language)


@router.post(
    "/{conversation_id}/messages",
    response_model=SendMessageResponse,
    summary="Send a chat message",
    description=(
        "Sends one message to the avatar and returns its reply — one HTTP request per turn, "
        "no streaming. Runs the full conversation pipeline (persona reply generation, "
        "engagement grading, paywall gating) synchronously, so a reply typically takes "
        "1-3 seconds. `push_to_pay: true` means `message.content` is a paywall notice, not an "
        "in-character reply — `upgrade_message` carries the nudge copy either way it's set. "
        "`message.content` is always one plain string; `message.chunks` breaks the same reply "
        "into the short WhatsApp-style messages it's meant to be sent as (a single-item list "
        "when there's nothing to split) — render `chunks` as separate bubbles if the UI can, "
        "`content` is still there as a safe single-string fallback either way."
    ),
)
async def send_message(
    conversation_id: uuid.UUID,
    payload: SendMessageRequest,
    current_user: CurrentUser,
    db: DbSession,
) -> SendMessageResponse:
    turn = await chat_service.handle_incoming_message(
        db, current_user.id, conversation_id, payload.content, private=payload.private,
        image_allowed=payload.image_allowed,
    )
    return SendMessageResponse(
        message=chat_service.build_message_read(turn.message, chunks=turn.chunks, channel=turn.channel),
        push_to_pay=turn.push_to_pay,
        upgrade_message=turn.upgrade_message,
        token_usage=turn.token_usage,
        image_requested=turn.image_requested,
        image_quota_exceeded=turn.image_quota_exceeded,
    )


@router.post(
    "/{conversation_id}/images",
    response_model=GenerateImageResponse,
    status_code=201,
    summary="Generate and send an avatar image",
    description=(
        "Generates an image from `prompt` via the self-hosted RunPod model (see "
        "docs/runpod-integration-notes.txt), stores it via whichever IMAGE_STORAGE_BACKEND is "
        "configured (`local` by default for now), and persists it as an avatar message. "
        "Returns `image_base64` inline rather than a URL, for now, since the local storage "
        "backend has no public URL to hand out. 503 feature_disabled if IMAGE_GENERATION_ENABLED "
        "is off. 402 image_quota_exceeded when `image_allowed` is false. Scope: "
        "general (non-suggestive) image generation only — suggestive content "
        "stays blocked regardless of this endpoint, see CLAUDE.md Compliance Flags."
    ),
)
async def generate_image(
    conversation_id: uuid.UUID,
    payload: GenerateImageRequest,
    current_user: CurrentUser,
    db: DbSession,
) -> GenerateImageResponse:
    result = await image_service.generate_image_message(
        db, current_user.id, conversation_id, payload.prompt,
        reference_images=payload.reference_images, image_allowed=payload.image_allowed,
    )
    return GenerateImageResponse(
        message=chat_service.build_message_read(result.message, channel=CHANNEL_IMAGE),
        image_base64=result.image_base64,
        image_content_type=result.image_content_type,
    )


@router.get(
    "/{conversation_id}/image-status",
    response_model=ImageStatusResponse,
    summary="Check on a chat-triggered image generation",
    description=(
        "Polling target for the chat-triggered image flow (saying something like 'send me a "
        "pic' mid-conversation, not the explicit POST .../images call above). `pending: true` "
        "means a background generation is in flight for this conversation — keep polling (a "
        "loader/spinner in the UI). `pending: false` with `message_id` set means the most recent "
        "generated image is ready and returned inline as `image_base64`; `message_id: null` "
        "means no image has ever been generated in this conversation."
    ),
)
async def get_image_status(
    conversation_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
    since: datetime | None = Query(
        None,
        description="ISO timestamp of the message that requested the image (the client's send time). A completed image is only returned if it was created after this; omit it and only pending state is returned.",
    ),
) -> ImageStatusResponse:
    result = await image_service.get_image_status(db, current_user.id, conversation_id, since=since)
    return ImageStatusResponse(
        pending=result.pending,
        prompt=result.prompt,
        requested_at=result.requested_at,
        message_id=result.message_id,
        image_base64=result.image_base64,
        image_content_type=result.image_content_type,
    )


@router.get(
    "/{conversation_id}/messages",
    response_model=PaginatedResponse[MessageRead],
    summary="Get message history",
    description="Paginated messages for one conversation, oldest first. New messages are sent via POST to this same path — use GET to load history when opening a chat screen. Private-mode turns never appear here — they were never written to this store in the first place, see POST .../messages `private` and DELETE .../private-session.",
)
async def get_messages(
    conversation_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> PaginatedResponse[MessageRead]:
    items, total = await chat_service.list_messages(db, conversation_id, current_user.id, limit, offset)
    ids = [m.id for m in items]
    chunks_by_message = await chat_service.get_chunks_for_messages(db, ids)
    channels_by_message = await chat_service.get_channels_for_messages(db, ids)
    return PaginatedResponse(
        items=[
            chat_service.build_message_read(m, chunks=chunks_by_message.get(m.id), channel=channels_by_message.get(m.id))
            for m in items
        ],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/{conversation_id}/private-session",
    status_code=204,
    summary="Enter private chat mode (optional — warms up the private-reply model)",
    description=(
        "Call this the moment the user TAPS INTO private mode, before they've typed anything — "
        "purely a latency optimization, not required for private mode to work at all. "
        "`private: true` on POST .../messages works identically whether or not this was ever "
        "called. Fires a best-effort warm-up ping at the self-hosted model used for private "
        "replies, so its cold-start delay has a head start before the user's first real message "
        "arrives. Never fails on its own — a disabled/unconfigured private-reply model just "
        "makes this a no-op, same as not calling it."
    ),
)
async def warm_private_session(conversation_id: uuid.UUID, current_user: CurrentUser, db: DbSession) -> None:
    await chat_service.warm_private_session(db, current_user.id, conversation_id)


@router.delete(
    "/{conversation_id}/private-session",
    status_code=204,
    summary="End private chat mode",
    description=(
        "Call this the moment the user exits private mode in the app — deletes this "
        "conversation's private-session history outright (it was never written to Postgres in "
        "the first place). Safe to call even if no private session is currently active, or "
        "already expired on its own (private sessions also carry a 1-hour inactivity TTL as a "
        "safety net) — always a no-op in that case, never an error."
    ),
)
async def end_private_session(conversation_id: uuid.UUID, current_user: CurrentUser, db: DbSession) -> None:
    await chat_service.end_private_session(db, current_user.id, conversation_id)
