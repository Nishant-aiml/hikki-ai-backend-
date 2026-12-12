"""Generic RunPod Serverless job client — submit + poll.

Shared by anything this app calls on RunPod. Today that's just image
generation (app/services/image_generation.py); a future RunPod-hosted LLM
provider (the plan sketched in docs/runpod-integration-notes.txt §4) would
reuse this same client rather than needing its own HTTP plumbing.

Deliberately uses POST /run + GET /status/{job_id} polling, not /runsync —
see RUNPOD_IMAGE_MAX_WAIT_SECONDS in app/core/config.py for why: a cold-
starting worker (scale-to-zero between requests) can take well past a
runsync-style inline timeout, and polling is the only way to tolerate that
without mistaking a slow cold start for a dead endpoint.
"""
import asyncio
import logging
import time
from typing import Any

import httpx

from app.core.exceptions import AppError

logger = logging.getLogger("app.services.runpod")

RUNPOD_BASE_URL = "https://api.runpod.ai/v2"

# Real gotcha from docs/runpod-integration-notes.txt §1: a job can come back IN_PROGRESS, not
# just IN_QUEUE, while still legitimately running. Poll on "anything that isn't terminal yet"
# rather than enumerating the non-terminal statuses, so an unseen intermediate status RunPod
# introduces later doesn't silently fall through to output-parsing with no output yet.
_TERMINAL_STATUSES = {"COMPLETED", "FAILED", "CANCELLED"}


class RunPodJobError(AppError):
    status_code = 502
    code = "runpod_job_failed"


class RunPodTimeoutError(AppError):
    status_code = 504
    code = "runpod_job_timeout"


async def run_job(
    *,
    endpoint_id: str,
    api_key: str,
    payload: dict[str, Any],
    poll_interval_seconds: float,
    max_wait_seconds: int,
) -> dict[str, Any]:
    """Submits one job and polls until it completes, fails, is cancelled, or
    max_wait_seconds elapses. Returns the job's raw `output` value as-is —
    RunPod's output shape isn't standardized across worker templates (docs/
    runpod-integration-notes.txt §1), so callers parse it themselves rather
    than this function assuming a shape it can't actually know.

    Raises RunPodJobError on FAILED/CANCELLED, RunPodTimeoutError if the job
    is still running when max_wait_seconds elapses, or an httpx.HTTPStatusError
    if RunPod itself returns a non-2xx (e.g. a 403 — per that same doc, almost
    always "wrong key for this endpoint's account", not a real auth failure;
    or a 404 if the endpoint was deleted on RunPod's side).
    """
    # Logged at the key-names level only, never the values — payload commonly carries base64
    # image bytes (reference_images/prompt-adjacent fields), which would otherwise flood logs
    # with megabytes of unreadable text for a single submit.
    logger.info("Submitting RunPod job to endpoint %s, payload keys=%s", endpoint_id, list(payload.keys()))

    headers = {"Authorization": f"Bearer {api_key}"}
    started = time.monotonic()
    async with httpx.AsyncClient(timeout=30.0) as client:
        submit_response = await client.post(
            f"{RUNPOD_BASE_URL}/{endpoint_id}/run", headers=headers, json={"input": payload}
        )
        submit_response.raise_for_status()
        job_id = submit_response.json()["id"]
        logger.info("RunPod job %s submitted to endpoint %s, polling for completion...", job_id, endpoint_id)

        deadline = time.monotonic() + max_wait_seconds
        last_logged_status = None
        while True:
            status_response = await client.get(f"{RUNPOD_BASE_URL}/{endpoint_id}/status/{job_id}", headers=headers)
            status_response.raise_for_status()
            body = status_response.json()
            job_status = body.get("status")
            if job_status != last_logged_status:
                # Only log on a status CHANGE (not every poll tick) — still gives full visibility
                # into the job's lifecycle (IN_QUEUE -> IN_PROGRESS -> COMPLETED) without a log
                # line every poll_interval_seconds for a job that might legitimately run minutes.
                logger.info("RunPod job %s status: %s", job_id, job_status)
                last_logged_status = job_status

            if job_status == "COMPLETED":
                logger.info("RunPod job %s completed in %.1fs", job_id, time.monotonic() - started)
                return body.get("output")
            if job_status in ("FAILED", "CANCELLED"):
                raise RunPodJobError(f"RunPod job {job_id} ended with status={job_status}: {body.get('error')}")

            if time.monotonic() >= deadline:
                # Don't assume a slow response means a dead endpoint (docs/runpod-integration-
                # notes.txt §1) — this is a real possible cold start, not necessarily a bug.
                raise RunPodTimeoutError(
                    f"RunPod job {job_id} did not complete within {max_wait_seconds}s "
                    f"(last status={job_status}). This may just be a slow cold start — "
                    "consider raising RUNPOD_IMAGE_MAX_WAIT_SECONDS if this happens often."
                )
            await asyncio.sleep(poll_interval_seconds)
