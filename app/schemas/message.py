import uuid
from datetime import datetime
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from app.models.message import SenderType

T = TypeVar("T")


class MessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_id: uuid.UUID
    sender: SenderType
    content: str
    # `content` with any '|||' chunk markers split out into WhatsApp-style bubbles, in send
    # order — see app/core/chunking.py. A message with no markers (user messages, history
    # from before this feature, voice-call transcripts, gate/upgrade canned copy) comes back
    # as a single-item list holding the whole content, so the UI can always render `chunks`
    # rather than branching on whether a message happens to be chunked.
    chunks: list[str]
    # "text" | "voice" | null — which modality this specific message actually came from, so a
    # client can tell a voice-call transcript apart from a typed message in history (see
    # app/models/ai_state.py MessageChannel). null for a message from before this field
    # existed, or if the write somehow failed — not something to guess/infer after the fact.
    channel: str | None
    media: str | None
    tokens_used: int | None
    created_at: datetime


class PaginatedResponse(BaseModel, Generic[T]):
    items: list[T]
    total: int
    limit: int
    offset: int


class SendMessageRequest(BaseModel):
    content: str = Field(min_length=1)
    # Subscriber-only. A non-subscribed user sending private=true doesn't get an error —
    # `handle_incoming_message` returns the same kind of in-band paywall response the
    # existing free-tier gate already uses (push_to_pay: true, no real reply), so the request
    # still succeeds at the HTTP level. For a subscribed user, neither this message nor the
    # avatar's reply is written to companion_chatmessage; both live only in an in-process
    # private session instead (app/services/private_chat.py) until the client calls
    # DELETE .../private-session, or the session's own TTL expires it. Everything else about
    # the turn (grading, gating, notable-event detection) behaves exactly like a normal
    # message — only the chat content storage differs.
    private: bool = False
    image_allowed: bool = Field(
        default=True,
        description=(
            "Sent by the backend on every message. true: the AI service may start one image job for "
            "this message. false: the AI service replies with text only and starts no image job "
            "(the avatar declines in character and the response has image_quota_exceeded: true). "
            "Defaults to true when omitted."
        ),
    )


class ImageStatusResponse(BaseModel):
    """Polling target for a chat-triggered image generation (see app/graph/nodes/
    detect_image_intent.py + trigger_image_generation.py) — a client that just saw the avatar
    acknowledge an image request (e.g. "ek sec~") polls GET .../image-status to know when to stop
    showing a loader and show the actual picture, without needing to diff GET .../messages itself.

    `pending=True` means a background job is in flight — `prompt`/`requested_at` describe it.
    `pending=False` with `message_id` set means the most recent image message in this
    conversation is available — `image_base64`/`image_content_type` are populated directly (for
    IMAGE_STORAGE_BACKEND=local; for "s3" these are left null since reading the file back through
    this app isn't implemented for that backend — see app/services/storage.py — a client should
    fall back to GET .../messages + whatever URL-resolution strategy that backend eventually
    gets). `pending=False` with `message_id=None` means no image has ever been generated in this
    conversation at all.
    """

    pending: bool
    prompt: str | None = None
    requested_at: datetime | None = None
    message_id: uuid.UUID | None = None
    image_base64: str | None = None
    image_content_type: str | None = None


class GenerateImageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    # Optional extra reference photos beyond the avatar's own face (which is always attached
    # automatically server-side, see app/services/image_service.py) — e.g. the user's own photo,
    # for a "me + my companion" style request. Base64, no `data:` URI prefix. Capped at 9 here
    # (+ the avatar's own face = 10, the deployed worker's documented max) and size-validated in
    # app/services/image_service.py's _validate_client_reference_images, not at the schema level,
    # since a clear app-level error beats a generic 422 for something this size-sensitive.
    reference_images: list[str] | None = Field(default=None, max_length=9)
    image_allowed: bool = Field(
        default=True,
        description="Same flag as on SendMessageRequest. false: the call is refused with 402 image_quota_exceeded.",
    )


class GenerateImageResponse(BaseModel):
    """Image generation turn — same wrapping idea as SendMessageResponse (a MessageRead plus
    extra fields this specific turn needs). `image_base64` is the generated image's raw bytes,
    base64-encoded, no `data:` URI prefix — sent inline FOR NOW rather than a URL, since the
    default IMAGE_STORAGE_BACKEND=local (app/core/config.py) has no public URL to hand out at
    all (see app/services/storage.py get_presigned_url). Revisit once S3 presigned URLs are the
    real deployed path — note this field is only ever populated on the response to the
    generation call itself; GET .../messages history does NOT re-derive or return it for past
    images (re-encoding on every history page would be wasteful) — `message.media` there is the
    storage key, not directly usable by a client yet, a known gap same as the rest of this
    milestone's image-sharing scaffolding.
    """

    message: MessageRead
    image_base64: str
    image_content_type: str


class SendMessageResponse(BaseModel):
    """Plain request/response, one HTTP call per chat turn — see
    POST /api/conversations/{id}/messages. Deliberately not a WebSocket: this
    is a turn-based reply (the full response arrives in this one call, not
    streamed), so a normal HTTP request is simpler for a mobile client to
    integrate, test, and reason about than managing a persistent connection.
    A real-time WebSocket is still the right tool for actually-streaming
    features (voice/video) — those get their own dedicated endpoint when
    built, not this one repurposed."""

    message: MessageRead
    push_to_pay: bool
    upgrade_message: str | None
    # {"input_tokens": int, "output_tokens": int, "total_tokens": int} for this turn's LLM call.
    token_usage: dict[str, int]
    # True only when an image generation was started by this message. Clients poll image-status
    # only after this is true (see the image integration doc for the since parameter).
    image_requested: bool = False
    # True when the user asked for a photo but has no image quota left: no image is generated and
    # message.content is the avatar's in-character "can't share a pic right now, upgrade or
    # recharge" reply. Lets the client show its own upgrade / top-up button alongside it.
    image_quota_exceeded: bool = False


class FollowupCheckResponse(BaseModel):
    """Response for POST /api/internal/followup-poll (2026-10-09 redesign) — one call that
    triggers the check AND returns whatever it generated, rather than a separate trigger-then-
    poll pair. `messages` is the actual deliverable: real check-in messages the LLM just wrote
    and already saved to the conversation they belong to, same MessageRead shape as everywhere
    else in this API. The rest are counts for the one cycle this call just ran, useful for
    monitoring a cron job's own logs — not something an integration needs to branch on."""

    messages: list[MessageRead]
    checked: int
    sent: int
    skipped: int
    expired: int
    cancelled: int
    failed: int
