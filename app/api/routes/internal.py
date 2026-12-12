"""Internal, machine-to-machine endpoints — not part of the mobile client's API surface.

POST /api/internal/followup-poll (2026-10-09 redesign): the ONE endpoint a backend-owned cron
job calls on a schedule to run proactive follow-up. There is no internal timer in this process
anymore (the earlier design's automatic background loop was removed in the same redesign) — a
check only happens when this is called, and this is the only thing that calls
app/services/followup_scheduler.run_poll_cycle(). One request, one response: it runs the check
AND hands back whatever it just generated, rather than a separate trigger-then-poll pair —
simpler for whoever integrates this to reason about ("call it, get the messages, done").

Protected by a shared secret (PROACTIVE_FOLLOWUP_CRON_SECRET), not normal user auth — the
caller is a cron script, not a logged-in user. Unset secret means every request is refused.
"""
import secrets

from fastapi import APIRouter, Header

from app.core.config import get_settings
from app.core.exceptions import FeatureDisabledError, UnauthorizedError
from app.db.session import AsyncSessionLocal
from app.schemas.message import FollowupCheckResponse, MessageRead
from app.services import chat_service, followup_scheduler

router = APIRouter(prefix="/api/internal", tags=["internal"])


def _check_cron_secret(provided: str | None) -> None:
    configured = get_settings().PROACTIVE_FOLLOWUP_CRON_SECRET
    # Fails closed: no configured secret means this endpoint is never callable, not "callable
    # with no check" — same posture as AUTH_DISABLED_FOR_TESTING's own safety-first default.
    if not configured or not provided or not secrets.compare_digest(provided, configured):
        raise UnauthorizedError("Missing or incorrect X-Cron-Secret header.")


@router.post(
    "/followup-poll",
    response_model=FollowupCheckResponse,
    summary="Run a proactive follow-up check and get back whatever it generated",
    description=(
        "Call this on a schedule your own cron job owns (e.g. every 15 minutes). Each call runs "
        "one check and returns `messages` — the actual check-in(s) the LLM just wrote and "
        "already saved to their conversations, if anything was due. An empty `messages` list is "
        "normal and expected most of the time (nothing was due this cycle), not an error. "
        "Requires the `X-Cron-Secret` header to match PROACTIVE_FOLLOWUP_CRON_SECRET; 401 if "
        "missing/wrong. 503 feature_disabled if PROACTIVE_FOLLOWUP_ENABLED is off."
    ),
)
async def trigger_followup_poll(x_cron_secret: str | None = Header(default=None)) -> FollowupCheckResponse:
    _check_cron_secret(x_cron_secret)

    settings = get_settings()
    if not settings.PROACTIVE_FOLLOWUP_ENABLED:
        raise FeatureDisabledError("Proactive follow-up is disabled (PROACTIVE_FOLLOWUP_ENABLED=false).")

    async with AsyncSessionLocal() as db:
        result = await followup_scheduler.run_poll_cycle(db)
        sent_messages = result.pop("messages")
        ids = [m.id for m in sent_messages]
        chunks_by_message = await chat_service.get_chunks_for_messages(db, ids)
        channels_by_message = await chat_service.get_channels_for_messages(db, ids)
        messages = [
            chat_service.build_message_read(m, chunks=chunks_by_message.get(m.id), channel=channels_by_message.get(m.id))
            for m in sent_messages
        ]

    return FollowupCheckResponse(messages=messages, **result)
