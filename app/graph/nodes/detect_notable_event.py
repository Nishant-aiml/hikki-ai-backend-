"""Node: notable-event detection + proactive follow-up scheduling.

Upgraded (2026-10-08, Milestone 3) from a plain keyword-substring stub to a real
structured-output LLM extraction, feeding app/services/followup_scheduler.py — the poller that
actually sends a later check-in. The keyword stub only matched rigid substrings
(interview/exam/appointment/birthday/surgery/deadline) and couldn't catch something like "I
have high fever" at all; this uses the same structured-output pattern already proven in
app/services/private_memory.py instead.

Runs as a fire-and-forget BACKGROUND TASK, not inline in the graph turn — same idiom as
private_memory.remember_from_turn. Nothing downstream reads state["notable_event"] today, so
blocking every single chat turn on a second LLM call here would add pure latency with no
payoff; this node always returns immediately.

Skips entirely for a private-mode turn (state["private"]) — exactly as before, and for the same
reason: writing anything about a private turn's content outside app/services/private_chat.py
would leak private content into Postgres via a side door, even though the Message row itself
was correctly never created. "Private means private" (2026-09-25 correction) stays the very
first line here, before any session, LLM call, or background task is even created.
"""
import asyncio
import logging
import random
import uuid
from datetime import datetime, timedelta
from typing import Callable

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.core.clock import APP_TIMEZONE, now_ist
from app.core.config import Settings, get_settings
from app.db.session import AsyncSessionLocal
from app.graph.state import ConversationState
from app.llm.client import client_for_side_call
from app.models.interaction_history import InteractionEventType, InteractionHistory
from app.models.scheduled_event import FollowupStatus, ScheduledEvent

logger = logging.getLogger("app.graph.detect_notable_event")

_background_tasks: set[asyncio.Task] = set()

EXTRACTION_PROMPT = """
You read ONE message a user sent to their AI companion and decide whether it mentions a
specific personal event worth checking in about later — things like an interview, exam,
appointment, medical issue, or deadline. Casual mentions with nothing to follow up on ("I'm
bored", "just got home", "miss you") are NOT notable.

If notable: name the event briefly in your own words (event_text), classify it with a short
lowercase kind (event_kind — e.g. "interview", "exam", "appointment", "medical", "deadline",
"other"), and if the message gives ANY time signal ("tomorrow", "next Monday", "at 10am",
"tonight"), resolve it to an absolute date/time and return it as an ISO 8601 string
(resolved_datetime_iso) — otherwise leave it null. Today's date/time, for resolving relative
phrases, is: {now}

If not notable, set is_notable to false and leave the other fields at their defaults.
"""


class ExtractedEvent(BaseModel):
    is_notable: bool = Field(default=False)
    event_kind: str = Field(default="other")
    event_text: str = Field(default="")
    resolved_datetime_iso: str | None = Field(default=None)
    confidence: float = Field(default=0.5)


def compute_followup_at(
    detected_at: datetime, event_time: datetime | None, offset_minutes: int, fallback_hours: int
) -> datetime:
    """Pure, directly unit-testable — no LLM, no DB. `event_time` is already resolved to an
    absolute, tz-aware datetime (or None when the user's message gave no specific time), and
    `detected_at` is tz-aware too, same convention as everywhere else in this module."""
    if event_time is not None:
        return event_time + timedelta(minutes=offset_minutes)
    return detected_at + timedelta(hours=fallback_hours)


def pick_random_offset_minutes(min_minutes: int, max_minutes: int) -> int:
    """The only non-deterministic piece of this module — stakeholder spec (2026-10-09) gave a
    RANGE for the check-in offset (30 min-6h after the event), read as intentional variability
    rather than one fixed point: a check-in landing at exactly the same offset every time reads
    mechanical. Kept as its own trivial function (not inlined into build_scheduled_event_fields)
    so tests can inject a fixed value via the `offset_minutes_fn` param below instead of fighting
    randomness."""
    return random.randint(min_minutes, max_minutes)


def build_scheduled_event_fields(
    extraction: ExtractedEvent,
    detected_at: datetime,
    settings: Settings,
    offset_minutes_fn: Callable[[int, int], int] = pick_random_offset_minutes,
) -> dict | None:
    """Pure, directly unit-testable — no LLM, no DB (injecting `offset_minutes_fn` makes the one
    non-deterministic piece testable too). Returns None when there's nothing to schedule: not
    notable, or the computed follow-up time is already in the past (e.g. "I had an interview
    yesterday" — nothing to proactively check in on)."""
    if not extraction.is_notable:
        return None

    event_time: datetime | None = None
    if extraction.resolved_datetime_iso:
        try:
            parsed = datetime.fromisoformat(extraction.resolved_datetime_iso)
        except ValueError:
            parsed = None
        if parsed is not None:
            # The model resolves relative phrases ("tomorrow") against the IST "now" it was
            # given, but may return a naive datetime with no offset of its own — treat that as
            # IST too rather than leaving it ambiguous.
            event_time = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=APP_TIMEZONE)

    offset_minutes = offset_minutes_fn(
        settings.PROACTIVE_FOLLOWUP_OFFSET_MIN_MINUTES_AFTER_EVENT,
        settings.PROACTIVE_FOLLOWUP_OFFSET_MAX_MINUTES_AFTER_EVENT,
    )
    followup_at = compute_followup_at(detected_at, event_time, offset_minutes, settings.PROACTIVE_FOLLOWUP_FALLBACK_HOURS_NO_TIME)
    if followup_at <= detected_at:
        return None

    return {
        "event_kind": (extraction.event_kind or "other")[:32],
        "event_text": extraction.event_text or "",
        "event_time": event_time,
        "followup_at": followup_at,
    }


async def _extract(user_message: str) -> ExtractedEvent:
    client = client_for_side_call(private=False)
    prompt = EXTRACTION_PROMPT.format(now=now_ist().strftime("%A, %d %B %Y, %I:%M %p"))
    messages = [SystemMessage(content=prompt), HumanMessage(content=f"User message: {user_message}")]
    extraction, _usage = await client.agenerate_structured(messages, ExtractedEvent)
    return extraction


async def _extract_and_schedule(user_id: str, avatar_id: str, conversation_id: str, user_message: str) -> None:
    settings = get_settings()
    extraction = await _extract(user_message)
    if not extraction.is_notable:
        return

    detected_at = now_ist()
    logger.info("Notable event detected for conversation %s: %s", conversation_id, extraction.event_kind)

    async with AsyncSessionLocal() as db:
        history_row = InteractionHistory(
            id=uuid.uuid4(),
            user_id=user_id,
            avatar_id=avatar_id,
            conversation_id=conversation_id,
            event_type=InteractionEventType.NOTABLE_EVENT_DETECTED,
            summary=f"Possible {extraction.event_kind} mentioned",
            event_metadata={
                "event_kind": extraction.event_kind,
                "raw_snippet": user_message[:280],
                "confidence": extraction.confidence,
            },
        )
        db.add(history_row)
        # Flush before reading history_row.id below — the id mixin's default=uuid.uuid4 is set
        # explicitly here anyway, but flush is still needed so the ScheduledEvent FK insert
        # below is correctly ordered after this row's INSERT (same gotcha documented on
        # chat_service.py's writes: no relationship() links these two mapped classes, so
        # SQLAlchemy won't order their INSERTs for us).
        await db.flush()

        if settings.PROACTIVE_FOLLOWUP_ENABLED:
            fields = build_scheduled_event_fields(extraction, detected_at, settings)
            if fields is not None:
                scheduled_id = uuid.uuid4()
                db.add(
                    ScheduledEvent(
                        id=scheduled_id,
                        user_id=user_id,
                        avatar_id=avatar_id,
                        conversation_id=conversation_id,
                        interaction_history_id=history_row.id,
                        status=FollowupStatus.PENDING,
                        event_metadata={"confidence": extraction.confidence, "raw_snippet": user_message[:280]},
                        **fields,
                    )
                )
                logger.info(
                    "Proactive follow-up SCHEDULED: scheduled_event=%s conversation=%s event_kind=%r followup_at=%s",
                    scheduled_id, conversation_id, extraction.event_kind, fields["followup_at"],
                )
            else:
                logger.info(
                    "Notable event for conversation %s not scheduled (followup_at already in the past)",
                    conversation_id,
                )
        else:
            logger.debug(
                "Notable event for conversation %s not scheduled (PROACTIVE_FOLLOWUP_ENABLED=false)", conversation_id
            )
        await db.commit()


async def detect_notable_event(state: ConversationState) -> dict:
    if state.get("private"):
        return {"notable_event": None}

    user_id, avatar_id, conversation_id, user_message = (
        state["user_id"],
        state["avatar_id"],
        state["conversation_id"],
        state["user_message"],
    )

    async def _run() -> None:
        try:
            await _extract_and_schedule(user_id, avatar_id, conversation_id, user_message)
        except Exception:
            logger.warning("Notable-event extraction failed for conversation %s", conversation_id, exc_info=True)

    task = asyncio.create_task(_run())
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)

    return {"notable_event": None}
