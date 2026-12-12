"""Image storage for shared/generated images (Milestone 2).

Two backends behind `IMAGE_STORAGE_BACKEND` (app/core/config.py):
  - "s3" — the original plan. Stores only the object *key* in `Message.media`
    (app/models/message.py), never a permanently public URL — a presigned GET
    URL is generated on read, short-lived, so a leaked/cached API response
    doesn't leak a permanent image link.
  - "local" — plain files under `LOCAL_IMAGE_STORAGE_DIR`, gitignored. Chosen
    as the current default (2026-10-01) so image generation can be wired and
    tested end-to-end before S3 is actually set up. There is no equivalent of
    a presigned URL here — see `get_presigned_url`'s None return and
    `read_image_bytes` below — so this backend is dev/testing only, not for
    real user traffic.

Both backends are reached through the same small set of functions so callers
(app/services/image_service.py) never branch on backend themselves.
"""
import logging
import uuid
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from fastapi import status

from app.core.config import get_settings
from app.core.exceptions import AppError

logger = logging.getLogger("app.services.storage")

PRESIGNED_URL_EXPIRY_SECONDS = 3600

# Deliberately small and explicit — reject anything else rather than trusting
# a client-supplied Content-Type blindly.
ALLOWED_IMAGE_CONTENT_TYPES = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/webp": "webp",
}


class StorageNotConfiguredError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "storage_not_configured"


def _s3_client():
    settings = get_settings()
    if not (settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY and settings.S3_BUCKET_NAME):
        raise StorageNotConfiguredError(
            "Image storage isn't configured yet (AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY/S3_BUCKET_NAME)."
        )
    return boto3.client(
        "s3",
        region_name=settings.AWS_REGION,
        aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
        aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
    )


def _local_root() -> Path:
    root = Path(get_settings().LOCAL_IMAGE_STORAGE_DIR)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _make_key(content_type: str, conversation_id: uuid.UUID) -> str:
    extension = ALLOWED_IMAGE_CONTENT_TYPES[content_type]
    return f"conversations/{conversation_id}/{uuid.uuid4()}.{extension}"


def upload_image(data: bytes, content_type: str, conversation_id: uuid.UUID) -> str:
    """Stores one image via whichever backend IMAGE_STORAGE_BACKEND selects, returns an opaque
    key (never a URL — see get_presigned_url). Assumes content_type has already been validated
    as one of ALLOWED_IMAGE_CONTENT_TYPES, same as before.
    """
    settings = get_settings()
    key = _make_key(content_type, conversation_id)

    if settings.IMAGE_STORAGE_BACKEND == "local":
        path = _local_root() / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    client = _s3_client()
    try:
        client.put_object(Bucket=settings.S3_BUCKET_NAME, Key=key, Body=data, ContentType=content_type)
    except ClientError:
        logger.exception("S3 upload failed for conversation %s", conversation_id)
        raise

    return key


def get_presigned_url(key: str, expires_in: int = PRESIGNED_URL_EXPIRY_SECONDS) -> str | None:
    """S3 backend only — a short-lived GET URL. Returns None for the local backend, which has
    no public URL to hand out at all (nothing serves LOCAL_IMAGE_STORAGE_DIR over HTTP today —
    see read_image_bytes for how a caller gets the bytes back instead).
    """
    settings = get_settings()
    if settings.IMAGE_STORAGE_BACKEND == "local":
        return None
    client = _s3_client()
    return client.generate_presigned_url(
        "get_object",
        Params={"Bucket": settings.S3_BUCKET_NAME, "Key": key},
        ExpiresIn=expires_in,
    )


def read_image_bytes(key: str) -> bytes:
    """Local backend only — re-reads a stored image's raw bytes so a caller can base64-encode
    it for an API response (see app/services/image_service.py, which actually keeps the bytes
    from generation time around instead of calling this for its own response — this is for any
    future caller that only has the key, e.g. re-serving a past image). Raises NotImplementedError
    on the S3 backend; a client there is expected to fetch get_presigned_url's URL directly
    instead of round-tripping image bytes through this API.
    """
    settings = get_settings()
    if settings.IMAGE_STORAGE_BACKEND != "local":
        raise NotImplementedError("read_image_bytes is only implemented for IMAGE_STORAGE_BACKEND=local.")
    return (_local_root() / key).read_bytes()
