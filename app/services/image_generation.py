"""RunPod-hosted image generation (Milestone 2).

See docs/runpod-integration-notes.txt for how the underlying job API behaves
and the real gotchas (cold starts, non-standard output shapes, endpoints that
silently die, per-endpoint API keys) this module is built defensively around.

Payload/output shape confirmed (2026-10-01) against a real worker
(`runpod_worker/` in this repo is a generic scaffold; the worker actually
deployed is a separate FLUX.2-klein-4B custom build) — it requires
`reference_images` (a list of base64 strings, no `data:` prefix, at least
one) alongside `prompt`, and returns `{"image": "<base64>"}` on success or
`{"error": "..."}` on a bad request. If RUNPOD_IMAGE_ENDPOINT_ID ever points
at a different worker with a different contract, this is the one place that
would need to change — callers (app/services/image_service.py) don't know or
care about the payload/output shape either way.
"""
import base64
import logging
from typing import Any

from app.core.config import get_settings
from app.core.exceptions import AppError
from app.services import runpod_client

logger = logging.getLogger("app.services.image_generation")

# Assumed until a real worker is deployed and its actual output format is confirmed — see the
# module docstring. Revisit if the real worker returns jpeg/webp.
DEFAULT_CONTENT_TYPE = "image/png"
# 1024x1536 (2026-10-12) — bumped from 832x1216 after a live side-by-side test showed a clear,
# consistent detail improvement (sweater knit texture, hair strands, coffee foam, earring detail)
# at the SAME generation time (~22s either way, not GPU-bound in this range). See
# IMAGE_NUM_INFERENCE_STEPS/IMAGE_GUIDANCE_SCALE in app/core/config.py for the same test's other
# two knobs, which did NOT show a worthwhile improvement.
PORTRAIT_WIDTH = 1024
PORTRAIT_HEIGHT = 1536

# Applied to EVERY generation — chat-triggered or the direct endpoint, any avatar — so
# photographic quality/consistency doesn't depend on whatever scene description happened to be
# written for that one request. The caller (app/graph/nodes/detect_image_intent.py,
# or a client's own prompt on the direct endpoint) only ever needs to describe WHAT the photo
# should show; this is the one place controlling HOW polished it looks.
#
# 2026-10-02 (real product feedback): deliberately targets lighting/resolution/sharpness/color
# grading ONLY — never clothing, pose, or body framing. "Match this avatar's existing reference
# photo's quality" and "replicate that reference photo's specific styling" are different asks;
# the latter risks drifting toward the suggestive-content category this app keeps gated pending
# Cerevora's written sign-off on age-verification/moderation (see image_service.py's module
# docstring) — regardless of what any existing reference photo happens to look like.
# Identity-only conditioning (2026-10-04): when a reference photo is attached, it is used ONLY for
# the person's facial identity. Its clothing, background, lighting and pose must NOT carry over —
# those come entirely from the per-request scene description, so every photo's outfit and setting
# can differ and follow what the user asked for.
_IDENTITY_CLAUSE = (
    "Use the reference image only to keep this person's facial identity and features the same. "
    "Ignore the reference image's clothing, background, lighting and pose completely. "
)

_QUALITY_SUFFIX = (
    " Photographed on a professional camera with a fast lens, natural color grading, "
    "soft realistic lighting suited to the scene, sharp focus on the face, high resolution. "
    "Photorealistic, not an illustration or digital painting. Natural skin texture, no "
    "over-smoothing or plastic or airbrushed look."
)


def _apply_quality_wrapper(prompt: str, has_reference: bool) -> str:
    # Normalize trailing punctuation before joining — without this, a prompt with no trailing
    # period runs straight into _QUALITY_SUFFIX's leading text with no sentence break at all.
    trimmed = prompt.strip().rstrip(".")
    identity = _IDENTITY_CLAUSE if has_reference else ""
    return f"{identity}{trimmed}.{_QUALITY_SUFFIX}"


class ImageGenerationNotConfiguredError(AppError):
    status_code = 503
    code = "image_generation_not_configured"


class ImageGenerationOutputError(AppError):
    status_code = 502
    code = "image_generation_bad_output"


def _value_from_item(item: Any) -> str | None:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ("base64", "b64_json", "data", "image"):
            value = item.get(key)
            if isinstance(value, str):
                return value
    return None


def _extract_base64_image(output: Any) -> str:
    """Defensive parse — different RunPod worker templates return base64 image data under
    different keys (docs/runpod-integration-notes.txt §1): output.images[] (a list of either
    plain base64 strings or dicts with a url/image/data/b64_json/base64 key), output.image, or
    sometimes a flat list instead of a dict at all. Tries each known shape in order; raises with
    the actual response body (truncated) if none match, rather than silently guessing one.

    A worker returning a real URL instead of base64 (also named as a real possibility in that
    doc) is NOT handled here — this app's whole image pipeline is built around inline base64
    (see app/schemas/message.py GenerateImageResponse), so that would need its own explicit
    branch (download the URL, then proceed) if the deployed worker ever does this instead.
    """
    if isinstance(output, dict):
        if output.get("error"):
            # The currently deployed worker returns a 200 with {"error": "..."} for a bad
            # request (e.g. missing required reference_images) rather than an HTTP error status —
            # surface that message directly instead of the generic "no image found" one below.
            raise ImageGenerationOutputError(f"RunPod worker returned an error: {output['error']}")

        images = output.get("images")
        if isinstance(images, list) and images:
            value = _value_from_item(images[0])
            if value:
                return value

        value = _value_from_item(output.get("image"))
        if value:
            return value

    if isinstance(output, list) and output:
        value = _value_from_item(output[0])
        if value:
            return value

    raise ImageGenerationOutputError(
        f"RunPod image job completed but no base64 image was found in its output: {str(output)[:500]!r}"
    )


async def generate_image(prompt: str, reference_images: list[str] | None = None) -> tuple[bytes, str]:
    """Returns (raw_image_bytes, content_type).

    `reference_images`: base64 strings (no `data:` prefix), face/identity-conditioning input —
    kept optional at this generic level, but the worker actually deployed as of 2026-10-01
    (a FLUX.2-klein-4B custom worker, confirmed live) hard-requires at least one and returns a
    `{"error": ...}` body without it. app/services/image_service.py is responsible for always
    supplying at least the avatar's own reference photo before calling this — this function
    itself stays worker-agnostic and doesn't enforce that.

    Raises ImageGenerationNotConfiguredError if RUNPOD_API_KEY/RUNPOD_IMAGE_ENDPOINT_ID aren't
    set, ImageGenerationOutputError if the job completes but its output doesn't match any known
    shape (this also catches the deployed worker's own `{"error": ...}` response, since that
    matches no known success shape either — the error message surfaces in the exception either
    way), or whatever app.services.runpod_client.run_job raises for a failed/timed-out/HTTP-
    error job.
    """
    settings = get_settings()
    if not (settings.RUNPOD_API_KEY and settings.RUNPOD_IMAGE_ENDPOINT_ID):
        raise ImageGenerationNotConfiguredError(
            "Image generation isn't configured yet (RUNPOD_API_KEY/RUNPOD_IMAGE_ENDPOINT_ID)."
        )

    # The worker's default is 768x768 square, which crops and softens portrait photos. It honours
    # width/height in the request (verified live 2026-10-04, re-confirmed at the current
    # resolution 2026-10-12). num_inference_steps/guidance_scale sent explicitly now too (both
    # tunable via settings — see their comment in app/core/config.py) rather than relying on the
    # worker's own bare defaults.
    payload: dict[str, Any] = {
        "prompt": _apply_quality_wrapper(prompt, has_reference=bool(reference_images)),
        "width": PORTRAIT_WIDTH,
        "height": PORTRAIT_HEIGHT,
        "num_inference_steps": settings.IMAGE_NUM_INFERENCE_STEPS,
        "guidance_scale": settings.IMAGE_GUIDANCE_SCALE,
    }
    if reference_images:
        payload["reference_images"] = reference_images

    output = await runpod_client.run_job(
        endpoint_id=settings.RUNPOD_IMAGE_ENDPOINT_ID,
        api_key=settings.RUNPOD_API_KEY,
        payload=payload,
        poll_interval_seconds=settings.RUNPOD_IMAGE_POLL_INTERVAL_SECONDS,
        max_wait_seconds=settings.RUNPOD_IMAGE_MAX_WAIT_SECONDS,
    )
    image_b64 = _extract_base64_image(output)
    return base64.b64decode(image_b64), DEFAULT_CONTENT_TYPE
