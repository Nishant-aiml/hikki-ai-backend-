"""Proactive follow-up check (Milestone 3, 2026-10-08, redesigned 2026-10-09).

Checks `scheduled_event` rows that app/graph/nodes/detect_notable_event.py writes (gated by
PROACTIVE_FOLLOWUP_ENABLED — see app/core/config.py) and sends the ones that are due. No
internal timer of any kind — this only runs when something calls `run_poll_cycle`, which today
is exactly one caller: app/api/routes/internal.py's `POST /api/internal/followup-poll`, meant to
be called by a cron job the backend team owns and schedules. Collapsing "trigger the check" and
"get back what was generated" into that one request/response, rather than writing-then-polling
a separate endpoint, was an explicit redesign (2026-10-09) — simpler mental model for whoever
integrates this: call it, get the messages it just generated, done.

Delivery itself is still a plain insert into companion_chatmessage (via
chat_service.persist_avatar_message) — a real push notification while the app is closed needs
device-token infra (FCM/APNs) that doesn't exist anywhere in this app or Hikki's shared DB yet;
that's separate, later, out of scope for this slice.
"""
import logging
import uuid
from datetime import datetime, timedelta

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.chunking import as_readable_text
from app.core.clock import now_ist
from app.core.config import Settings, get_settings
from app.graph.persona_prompt import build_system_prompt
from app.core.refusal import is_refusal
from app.llm.client import client_for_turn
from app.llm.runpod_client import generate_from_messages
from app.models.ai_state import CHANNEL_TEXT
from app.models.avatar import Avatar
from app.models.conversation import Conversation
from app.models.message import Message, SenderType
from app.models.scheduled_event import FollowupStatus, ScheduledEvent
from app.services.chat_service import get_conversation_language, get_user_gender, persist_avatar_message

logger = logging.getLogger("app.services.followup_scheduler")


def is_within_quiet_hours(now: datetime, start_hour: int, end_hour: int) -> bool:
    """Pure, directly unit-testable. Handles the overnight wrap (e.g. start=22, end=8 means
    quiet from 10pm through 8am the next day) as well as a same-day window (start < end)."""
    if start_hour == end_hour:
        return False
    hour = now.hour
    if start_hour < end_hour:
        return start_hour <= hour < end_hour
    return hour >= start_hour or hour < end_hour


def is_expired(followup_at: datetime, now: datetime, expire_after_hours: int) -> bool:
    """Pure, directly unit-testable. A PENDING row this far past its own followup_at is given
    up on entirely — sent late and out of context helps no one."""
    return now - followup_at > timedelta(hours=expire_after_hours)


def should_attempt_send(now: datetime, last_sent_at: datetime | None, sent_count_today: int, settings: Settings) -> bool:
    """Pure, directly unit-testable. All three caps are independent — any one blocking means
    the row just stays PENDING and is reconsidered next poll cycle, never marked failed for
    this reason alone."""
    if is_within_quiet_hours(
        now, settings.PROACTIVE_FOLLOWUP_QUIET_HOURS_START_HOUR, settings.PROACTIVE_FOLLOWUP_QUIET_HOURS_END_HOUR
    ):
        return False
    if sent_count_today >= settings.PROACTIVE_FOLLOWUP_DAILY_CAP_PER_USER:
        return False
    if last_sent_at is not None and now - last_sent_at < timedelta(minutes=settings.PROACTIVE_FOLLOWUP_MIN_GAP_MINUTES):
        return False
    return True


async def _sent_count_today(db: AsyncSession, user_id, now: datetime) -> int:
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    count = await db.scalar(
        select(func.count())
        .select_from(ScheduledEvent)
        .where(
            ScheduledEvent.user_id == user_id,
            ScheduledEvent.status == FollowupStatus.SENT,
            ScheduledEvent.last_attempt_at >= day_start,
        )
    )
    return count or 0


async def _last_sent_at(db: AsyncSession, user_id, now: datetime) -> datetime | None:
    return await db.scalar(
        select(func.max(ScheduledEvent.last_attempt_at)).where(
            ScheduledEvent.user_id == user_id, ScheduledEvent.status == FollowupStatus.SENT
        )
    )


async def _user_has_replied_since(db: AsyncSession, conversation_id, since: datetime) -> bool:
    """Only consulted for attempt_number > 1 (see run_poll_cycle) — a real user message in this
    conversation after the previous check-in was sent is exactly the "they got back to us"
    signal that should cancel any further unanswered-escalation for this event."""
    count = await db.scalar(
        select(func.count())
        .select_from(Message)
        .where(Message.conversation_id == conversation_id, Message.sender == SenderType.USER, Message.created_at > since)
    )
    return bool(count)


def _build_next_attempt(row: ScheduledEvent, now: datetime, settings: Settings) -> ScheduledEvent | None:
    """Pure, directly unit-testable. Returns the next ScheduledEvent row to chain after row was
    just sent, or None if row.attempt_number has already reached PROACTIVE_FOLLOWUP_MAX_ATTEMPTS
    — the explicit ask this exists for: "have 2 checks then go for another message if still
    unanswered" (2026-10-09). The new row's own `created_at` (set by the DB default on insert)
    doubles as the "asked again at" reference run_poll_cycle later uses to check whether the
    user replied before this one came due — no extra column needed for that."""
    if row.attempt_number >= settings.PROACTIVE_FOLLOWUP_MAX_ATTEMPTS:
        return None
    return ScheduledEvent(
        id=uuid.uuid4(),
        user_id=row.user_id,
        avatar_id=row.avatar_id,
        conversation_id=row.conversation_id,
        interaction_history_id=row.interaction_history_id,
        event_kind=row.event_kind,
        event_text=row.event_text,
        event_time=row.event_time,
        followup_at=now + timedelta(hours=settings.PROACTIVE_FOLLOWUP_UNANSWERED_RETRY_HOURS),
        status=FollowupStatus.PENDING,
        attempt_number=row.attempt_number + 1,
        event_metadata=row.event_metadata,
    )


async def _send_followup(db: AsyncSession, row: ScheduledEvent, now: datetime, settings: Settings) -> Message:
    """Generates and persists the actual check-in message for one due row, and chains the next
    unanswered-escalation attempt if row hasn't hit PROACTIVE_FOLLOWUP_MAX_ATTEMPTS yet. Returns
    the persisted Message so run_poll_cycle can hand it straight back to the caller (the cron
    endpoint returns these directly — see module docstring). Raises on failure — run_poll_cycle
    is the one that decides retry/expire bookkeeping, this function's only job is "try to send
    (and schedule the next check if there should be one)"."""
    conversation = await db.get(Conversation, row.conversation_id)
    avatar = await db.get(Avatar, row.avatar_id)
    if conversation is None or avatar is None:
        raise ValueError(f"Conversation {row.conversation_id} or avatar {row.avatar_id} no longer exists")

    language = await get_conversation_language(db, conversation.id)
    user_gender = await get_user_gender(row.user_id)

    recent_rows = list(
        reversed(
            (
                await db.scalars(
                    select(Message)
                    .where(Message.conversation_id == conversation.id, Message.is_deleted.is_(False))
                    .order_by(Message.created_at.desc())
                    .limit(settings.PROACTIVE_FOLLOWUP_LANGUAGE_ANCHOR_LIMIT)
                )
            ).all()
        )
    )

    system_prompt = build_system_prompt(
        {
            "name": avatar.name,
            "persona": avatar.persona,
            "talking_style": avatar.talking_style.value,
            "gender": avatar.gender,
        },
        language,
        user_gender=user_gender,
        now=now_ist(),
        proactive_followup={"event_kind": row.event_kind, "event_text": row.event_text, "attempt_number": row.attempt_number},
    )

    messages = [SystemMessage(content=system_prompt)]
    for m in recent_rows:
        content = as_readable_text(m.content)
        messages.append(HumanMessage(content=content) if m.sender.value == "user" else AIMessage(content=content))
    # Gemini's chat API expects the turn sequence to end on a user message — without this, a
    # history that happens to end on the avatar's own last reply (the common case: this is the
    # companion speaking unprompted, there's no new user message to answer) left the model with
    # nothing to respond TO, and it came back with an empty reply (confirmed live, 2026-10-08,
    # exactly the risk flagged when this feature was planned). This internal trigger line is
    # never shown to the user or persisted anywhere — it only exists to give the model a turn to
    # respond to; _proactive_followup_section's system-prompt instruction is what actually tells
    # it what to say and that it must never reveal this was automated.
    messages.append(HumanMessage(content="(No new message from them — reach out to them first, right now.)"))

    # Same routing as a normal-chat reply (RUNPOD_NORMAL_LLM_ENABLED): the Pod first, then the
    # normal client if it misses. A provider refusal or an empty reply must never be sent to the
    # user as a check-in, so it raises here and goes through run_poll_cycle's existing
    # retry-next-cycle / FAILED handling instead.
    response_text: str | None = None
    if getattr(settings, "RUNPOD_NORMAL_LLM_ENABLED", False):
        response_text, _usage = await generate_from_messages(messages, settings.RUNPOD_LLM_TIMEOUT_SECONDS)
        if response_text and is_refusal(response_text):
            logger.warning("Follow-up reply from the Pod was a refusal, using the normal client instead")
            response_text = None
    if not response_text:
        client = client_for_turn(private=False)
        response_text, _usage = await client.agenerate(messages)
    if not response_text or not response_text.strip() or is_refusal(response_text):
        raise ValueError(f"Follow-up writer produced no usable message: {response_text!r}")

    avatar_message, _chunks = await persist_avatar_message(db, conversation, response_text, channel=CHANNEL_TEXT, now=now)
    row.status = FollowupStatus.SENT
    row.sent_message_id = avatar_message.id
    row.last_attempt_at = now
    logger.info(
        "Proactive follow-up SENT: scheduled_event=%s conversation=%s avatar=%s attempt=%s/%s "
        "event_kind=%r message_id=%s content=%r",
        row.id, row.conversation_id, row.avatar_id, row.attempt_number,
        settings.PROACTIVE_FOLLOWUP_MAX_ATTEMPTS, row.event_kind, avatar_message.id, response_text[:200],
    )

    next_attempt = _build_next_attempt(row, now, settings)
    if next_attempt is not None:
        db.add(next_attempt)
        logger.info(
            "Proactive follow-up SCHEDULED (unanswered escalation): conversation=%s attempt=%s due %s",
            row.conversation_id, next_attempt.attempt_number, next_attempt.followup_at,
        )

    return avatar_message


async def run_poll_cycle(db: AsyncSession, now: datetime | None = None, settings: Settings | None = None) -> dict:
    """One check: finds due PENDING rows, expires/skips/sends each, commits once at the end, and
    returns both the summary counts and the actual Message rows that got sent this call — the
    cron endpoint hands `messages` straight back in its response (see module docstring for why:
    one call that triggers AND returns what was generated, not a separate fetch). `now`/
    `settings` are injectable so a caller (tests, the live e2e script) can exercise quiet-hours/
    cap/expiry logic deterministically without waiting on a real clock."""
    settings = settings or get_settings()
    now = now or now_ist()

    due_rows = (
        await db.scalars(
            select(ScheduledEvent).where(ScheduledEvent.status == FollowupStatus.PENDING, ScheduledEvent.followup_at <= now)
        )
    ).all()

    stats = {"checked": len(due_rows), "sent": 0, "skipped": 0, "expired": 0, "failed": 0, "cancelled": 0}
    sent_messages: list[Message] = []

    for row in due_rows:
        if is_expired(row.followup_at, now, settings.PROACTIVE_FOLLOWUP_EXPIRE_AFTER_HOURS):
            row.status = FollowupStatus.EXPIRED
            row.last_attempt_at = now
            stats["expired"] += 1
            logger.info(
                "Proactive follow-up EXPIRED: scheduled_event=%s conversation=%s (followup_at=%s, now=%s, more than %sh late)",
                row.id, row.conversation_id, row.followup_at, now, settings.PROACTIVE_FOLLOWUP_EXPIRE_AFTER_HOURS,
            )
            continue

        # Only attempt_number > 1 rows need this check — attempt 1 always fires on whatever
        # notable event triggered it. A real reply since this row was scheduled (i.e. since
        # attempt 1 was sent — see _build_next_attempt's comment on why this row's own
        # created_at doubles as that reference) means the conversation already moved on;
        # sending a "did you see my last message?" on top of that would read as oblivious, not
        # caring, so this is cancelled outright, not just skipped-and-retried.
        if row.attempt_number > 1 and await _user_has_replied_since(db, row.conversation_id, row.created_at):
            row.status = FollowupStatus.SKIPPED
            row.failure_reason = "user replied before this follow-up came due"
            row.last_attempt_at = now
            stats["cancelled"] += 1
            logger.info(
                "Proactive follow-up CANCELLED: scheduled_event=%s conversation=%s attempt=%s — user replied before it came due",
                row.id, row.conversation_id, row.attempt_number,
            )
            continue

        sent_count_today = await _sent_count_today(db, row.user_id, now)
        last_sent_at = await _last_sent_at(db, row.user_id, now)
        if not should_attempt_send(now, last_sent_at, sent_count_today, settings):
            # Left PENDING on purpose — reconsidered next cycle, not a failure.
            stats["skipped"] += 1
            continue

        try:
            sent_message = await _send_followup(db, row, now, settings)
            sent_messages.append(sent_message)
            stats["sent"] += 1
        except Exception:
            row.retry_count += 1
            row.last_attempt_at = now
            terminal = row.retry_count >= settings.PROACTIVE_FOLLOWUP_MAX_RETRIES
            if terminal:
                row.status = FollowupStatus.FAILED
                row.failure_reason = "max retries exceeded"
            logger.warning(
                "Proactive follow-up send FAILED: scheduled_event=%s conversation=%s retry=%s/%s%s",
                row.id, row.conversation_id, row.retry_count, settings.PROACTIVE_FOLLOWUP_MAX_RETRIES,
                " (giving up, marked FAILED)" if terminal else " (will retry next cycle)",
                exc_info=True,
            )
            stats["failed"] += 1

    if stats["checked"]:
        logger.info("Proactive follow-up check: %s", stats)
    else:
        logger.debug("Proactive follow-up check: nothing due")

    await db.commit()
    stats["messages"] = sent_messages
    return stats
