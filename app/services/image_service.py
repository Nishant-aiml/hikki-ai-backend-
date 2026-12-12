"""Image generation turn orchestration (Milestone 2).

Wires together RunPod image generation (app/services/image_generation.py) and
storage (app/services/storage.py) into one request/response cycle — parallel
to chat_service.handle_incoming_message, but for "generate an image in this
conversation" rather than a text reply. Kept in its own module rather than
folded into chat_service.py so this milestone's image deliverable stays
independently demoable/testable (per CLAUDE.md's modular-structure guidance),
not entangled with the text-chat graph/push-to-pay pipeline.

Gated by IMAGE_GENERATION_ENABLED (app/core/config.py) — Cerevora signed off
on GENERAL (non-suggestive) image generation on 2026-09-29 (docs/runpod-
integration-notes.txt §5). The suggestive/"bikini level" content named in the
contract's Section 1.5 stays blocked regardless of this flag — there is no
code path here that takes a content-rating parameter or could produce it; see
CLAUDE.md Compliance Flags.
"""
import base64
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.exceptions import FeatureDisabledError, ImageQuotaExceededError, NotFoundError, ValidationAppError
from app.models.ai_state import CHANNEL_IMAGE, ConversationAIState, MessageChannel
from app.models.avatar import Avatar
from app.models.conversation import Conversation
from app.models.message import Message, SenderType
from app.services import image_generation, private_chat, skin_tone, storage

logger = logging.getLogger("app.services.image_service")

# A client-supplied reference image, decoded, over this size is rejected outright rather than
# forwarded to RunPod — same spirit as storage.py's upload size discipline, just enforced here
# since these never go through storage.py at all (sent straight through to the model).
MAX_REFERENCE_IMAGE_BYTES = 8 * 1024 * 1024
MAX_CLIENT_REFERENCE_IMAGES = 9  # + the avatar's own face = 10, the worker's documented max


@dataclass
class ImageTurnResult:
    message: Message
    image_base64: str
    image_content_type: str


_AVATAR_FACE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def _find_local_avatar_face(avatar_id: uuid.UUID) -> Path | None:
    """Looks for a curated reference photo in AVATAR_FACES_DIR (app/core/config.py) whose
    filename contains this avatar's id — e.g. "Ananya_82be3c1e-62bd-4ad7-b89f-6de1301f0a97.jpg".
    Matches on the id substring alone (not an exact "{name}_{id}.ext" pattern) so this doesn't
    care about exact naming/casing/separator conventions, only that the id is somewhere in the
    filename, which is the one part guaranteed unique and present.

    Returns None if the directory doesn't exist yet or no file matches — this is an optional,
    priority-order source, not a hard requirement (see _fetch_avatar_reference_image_b64).
    """
    directory = Path(get_settings().AVATAR_FACES_DIR)
    if not directory.is_dir():
        return None
    id_str = str(avatar_id)
    for path in directory.iterdir():
        if path.suffix.lower() in _AVATAR_FACE_EXTENSIONS and id_str in path.stem:
            return path
    return None


async def _fetch_avatar_reference_image_b64(avatar: Avatar) -> str | None:
    """Returns the avatar's reference face, base64-encoded (no `data:` URI prefix), for use as
    the face-conditioning reference image the deployed worker expects.

    Priority order:
      1. A curated local file in AVATAR_FACES_DIR (see _find_local_avatar_face) — preferred when
         present: no network call, and lets this app use a specifically-chosen, known-good photo
         instead of whatever profile_pic happens to be.
      2. Fall back to downloading Hikki's own profile_pic. `avatar.profile_pic` is a path
         RELATIVE to Hikki's media root (e.g. "companions/profile_pics/foo.jpg"), not a full URL —
         confirmed via a live read against the real DB (2026-10-01). The full URL is built from
         HIKKI_MEDIA_BASE_URL + a literal "/media/" segment the raw DB value does NOT include —
         confirmed via a real authenticated call to Hikki's own live GET /api/companions/
         endpoint, which resolves this same field to exactly that root-relative shape. See
         HIKKI_MEDIA_BASE_URL's comment in app/core/config.py.

    Returns None if neither source has anything, or the download fails — the caller
    (generate_image_message) decides what to do with None; this function itself never raises for
    a missing/unreachable photo, only logs a warning.
    """
    local_path = _find_local_avatar_face(avatar.id)
    if local_path is not None:
        return base64.b64encode(local_path.read_bytes()).decode("ascii")

    if not avatar.profile_pic:
        return None
    url = f"{get_settings().HIKKI_MEDIA_BASE_URL}/media/{avatar.profile_pic}"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(url)
            response.raise_for_status()
        return base64.b64encode(response.content).decode("ascii")
    except Exception:
        logger.warning("Could not fetch avatar %s's reference photo from %s", avatar.id, url, exc_info=True)
        return None


def _validate_client_reference_images(reference_images: list[str] | None) -> list[str]:
    """Decodes and size-checks each client-supplied reference image (never persisted via
    storage.py — these go straight through to the model), raising ValidationAppError on anything
    malformed or oversized rather than forwarding garbage to a RunPod job. Returns the same
    base64 strings unchanged (RunPod wants base64, not raw bytes) once validated.
    """
    if not reference_images:
        return []
    if len(reference_images) > MAX_CLIENT_REFERENCE_IMAGES:
        raise ValidationAppError(f"At most {MAX_CLIENT_REFERENCE_IMAGES} reference_images are allowed per request.")
    for image_b64 in reference_images:
        try:
            decoded = base64.b64decode(image_b64, validate=True)
        except Exception as exc:
            raise ValidationAppError(f"reference_images contains invalid base64: {exc}") from exc
        if len(decoded) > MAX_REFERENCE_IMAGE_BYTES:
            raise ValidationAppError(
                f"Each reference image must be under {MAX_REFERENCE_IMAGE_BYTES // (1024 * 1024)}MB."
            )
    return reference_images


_GENDER_NOUN = {"female": "woman", "male": "man"}


def with_gender(prompt: str, avatar_gender: str | None) -> str:
    """Prefixes the scene prompt with the avatar's gender from the DB (Avatar.gender).

    The reference is a face-only crop, so nothing else in the request tells the model what body
    to draw — without this, a female face could be rendered on a body the model invents. Only
    the gender noun is added; outfit, setting and mood still come from the user's request.
    """
    noun = _GENDER_NOUN.get((avatar_gender or "").lower())
    if not noun:
        return prompt
    return f"A {noun}. {prompt}"


async def _resolve_and_generate(
    db: AsyncSession, conversation: Conversation, prompt: str, reference_images: list[str] | None
) -> tuple[bytes, str]:
    """Shared by generate_image_message (persists) and generate_private_image_bytes (never
    persists) below — everything about actually PRODUCING the image bytes (reference resolution
    + the real RunPod call) is identical between the two; only what happens to the result after
    differs, which is why that part stays in each caller rather than here.
    """
    client_reference_images = _validate_client_reference_images(reference_images)

    avatar = await db.get(Avatar, conversation.avatar_id)
    avatar_face_b64 = await _fetch_avatar_reference_image_b64(avatar) if avatar else None
    if avatar is not None:
        logger.info(
            "Image generation for conversation %s (avatar=%s): prompt=%r, avatar_face=%s, client_reference_images=%d",
            conversation.id,
            avatar.name,
            prompt,
            "found" if avatar_face_b64 else "none (no local file or Hikki fetch failed)",
            len(client_reference_images),
        )

    all_reference_images = ([avatar_face_b64] if avatar_face_b64 else []) + client_reference_images
    if avatar is not None:
        prompt = with_gender(prompt, avatar.gender)
    image_bytes, content_type = await image_generation.generate_image(prompt, reference_images=all_reference_images)
    if avatar_face_b64:
        image_bytes = skin_tone.match_skin_tone(image_bytes, base64.b64decode(avatar_face_b64))
    return image_bytes, content_type


async def generate_image_message(
    db: AsyncSession,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    prompt: str,
    reference_images: list[str] | None = None,
    image_allowed: bool = True,
) -> ImageTurnResult:
    """Generates one image for `prompt`, stores it via the configured backend, persists it as
    an avatar message (content = the prompt, media = the storage key), and returns both the
    saved message and the raw base64 so the route can build GenerateImageResponse without a
    second storage read.

    `reference_images`: optional client-supplied base64 images (e.g. the user's own photo, for a
    "me + my companion" style request) — validated via _validate_client_reference_images, then
    combined with the avatar's own face (always fetched automatically, first in the list) so
    every generated image stays identity-consistent by default with zero client effort, while
    still allowing extra references on top.

    Ownership-checked the same way every other conversation-scoped call in chat_service.py is —
    the conversation id comes straight from the URL path, so this re-verifies
    `conversation.user_id == user_id` rather than trusting the caller already checked.

    NOT used for a private turn — see generate_private_image_bytes below, which shares the
    generation step via _resolve_and_generate but never reaches the persistence lines below.
    """
    if not get_settings().IMAGE_GENERATION_ENABLED:
        raise FeatureDisabledError("Image generation is not enabled yet.")

    conversation = await db.get(Conversation, conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise NotFoundError("Conversation not found.")

    if not image_allowed:
        raise ImageQuotaExceededError("Image generation is not allowed for this user right now.")

    image_bytes, content_type = await _resolve_and_generate(db, conversation, prompt, reference_images)
    key = storage.upload_image(image_bytes, content_type, conversation.id)
    logger.info("Image for conversation %s stored at key=%s (%d bytes)", conversation_id, key, len(image_bytes))

    now = datetime.now(timezone.utc)
    # id set explicitly, not left to the column's default=uuid.uuid4 — same real, live-caught
    # bug chat_service.py's own writes guard against: that default is only evaluated at flush
    # time, so an unflushed default-generated id read early (the MessageChannel insert right
    # below needs message.id) would still be None here.
    message = Message(
        id=uuid.uuid4(),
        conversation_id=conversation.id,
        sender=SenderType.AVATAR,
        content=prompt,
        media=key,
    )
    db.add(message)
    # Explicit flush before the child-table insert — see the identical comment on chat_service.py's
    # own message writes, same FK-ordering reason (no relationship() links Message to MessageChannel).
    await db.flush()
    db.add(MessageChannel(message_id=message.id, channel=CHANNEL_IMAGE))
    conversation.last_message_at = now
    # No deduction here: the backend team's system records image usage. This service only checks.
    await db.commit()
    await db.refresh(message)

    return ImageTurnResult(
        message=message,
        image_base64=base64.b64encode(image_bytes).decode("ascii"),
        image_content_type=content_type,
    )


async def generate_private_image_bytes(
    db: AsyncSession, conversation_id: uuid.UUID, prompt: str, reference_images: list[str] | None = None
) -> tuple[bytes, str]:
    """Private-mode equivalent of generate_image_message (2026-10-03) — generates the image via
    the exact same _resolve_and_generate call, but NEVER persists anything: no storage.
    upload_image call, no Message row, no MessageChannel row. The caller
    (app/graph/nodes/trigger_image_generation.py's private branch) stores the resulting bytes in
    app/services/private_chat.py's in-process cache instead — the private-mode equivalent of
    what this function's non-private sibling does by writing a Message row, just living
    somewhere that gets discarded with the rest of the private session instead of in Hikki's
    shared Postgres.

    Only a conversation lookup, no user_id/ownership check — this is only ever invoked from a
    background task kicked off by chat_service.handle_incoming_message, which already verified
    `conversation.user_id == user_id` on the real, already-authenticated request before the
    graph (and therefore this call) ever ran; re-deriving that same check here would just repeat
    work already done, not add real protection.
    """
    if not get_settings().IMAGE_GENERATION_ENABLED:
        raise FeatureDisabledError("Image generation is not enabled yet.")

    conversation = await db.get(Conversation, conversation_id)
    if conversation is None:
        raise NotFoundError("Conversation not found.")

    return await _resolve_and_generate(db, conversation, prompt, reference_images)


def _is_new(created_at: datetime, since: datetime | None) -> bool:
    """Only a completed image created AFTER the client's send time answers that request. Without
    this, every poll returned the conversation's most recent picture, so a text reply re-showed an
    old photo. since=None means the client sent no reference point, so nothing completed is shown."""
    if since is None:
        return False
    if since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return created_at > since


@dataclass
class ImageStatusResult:
    pending: bool
    prompt: str | None = None
    requested_at: datetime | None = None
    message_id: uuid.UUID | None = None
    image_base64: str | None = None
    image_content_type: str | None = None


# Inferred from storage.ALLOWED_IMAGE_CONTENT_TYPES' key->extension mapping, reversed — media
# keys this app writes always end in one of these extensions (see storage._make_key), so the
# content type can be recovered from the key alone without a separate DB column for it.
_EXTENSION_TO_CONTENT_TYPE = {ext: content_type for content_type, ext in storage.ALLOWED_IMAGE_CONTENT_TYPES.items()}


async def get_image_status(
    db: AsyncSession, user_id: uuid.UUID, conversation_id: uuid.UUID, since: datetime | None = None
) -> ImageStatusResult:
    """Polling target for a chat-triggered generation — see ImageStatusResponse's docstring
    (app/schemas/message.py) for the exact contract. Ownership-checked the same way every other
    conversation-scoped call in this module/chat_service.py is.

    Checks app/services/private_chat.py's in-process state FIRST (2026-10-03) — if a private
    generation is pending OR was just completed, that's what's returned, and this never falls
    through to the Postgres-based checks below. This is deliberate, not just "check both and
    merge": while a private session has image state of its own, Postgres's CHANNEL_IMAGE state
    reflects only what happened BEFORE private mode started (or during separate non-private
    turns in the same conversation) — surfacing that instead/as well while a private poll is in
    flight would be confusing at best. If neither private-mode check finds anything (no private
    session, or one exists but no image was ever requested in it), falling through to the normal
    Postgres path is safe — private mode never writes there, so there's nothing new to leak,
    only whatever was already true before private mode began.
    """
    conversation = await db.get(Conversation, conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise NotFoundError("Conversation not found.")

    private_pending = await private_chat.get_pending_image(conversation_id)
    if private_pending is not None:
        return ImageStatusResult(pending=True, prompt=private_pending.prompt, requested_at=private_pending.requested_at)

    private_latest = await private_chat.get_latest_image(conversation_id)
    if private_latest is not None and _is_new(private_latest.created_at, since):
        return ImageStatusResult(
            pending=False,
            message_id=private_latest.message_id,
            image_base64=private_latest.image_base64,
            image_content_type=private_latest.content_type,
        )

    conv_state = await db.get(ConversationAIState, conversation_id)
    if conv_state is not None and conv_state.pending_image_prompt:
        return ImageStatusResult(
            pending=True,
            prompt=conv_state.pending_image_prompt,
            requested_at=conv_state.pending_image_requested_at,
        )

    latest = (
        await db.execute(
            select(Message)
            .join(MessageChannel, MessageChannel.message_id == Message.id)
            .where(Message.conversation_id == conversation_id, MessageChannel.channel == CHANNEL_IMAGE)
            .order_by(Message.created_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()

    if latest is None or not latest.media or not _is_new(latest.created_at, since):
        return ImageStatusResult(pending=False)

    settings = get_settings()
    image_base64 = None
    content_type = None
    if settings.IMAGE_STORAGE_BACKEND == "local":
        try:
            image_bytes = storage.read_image_bytes(latest.media)
            image_base64 = base64.b64encode(image_bytes).decode("ascii")
            extension = latest.media.rsplit(".", 1)[-1].lower()
            content_type = _EXTENSION_TO_CONTENT_TYPE.get(extension)
        except Exception:
            logger.warning("Could not read back stored image %s for status check", latest.media, exc_info=True)

    return ImageStatusResult(
        pending=False,
        message_id=latest.id,
        image_base64=image_base64,
        image_content_type=content_type,
    )
