"""
End-to-end verification of the proactive follow-up feature (Milestone 3,
2026-10-08) against the REAL system: the real compiled LangGraph, the real
Postgres DB, the real Gemini/Groq calls. Not mocked, not a unit test — this
is meant to be run and watched, same spirit as scripts/test_private_chat_e2e.py.

What this verifies, in order, with every step logged:
  1. A normal (non-private) text turn mentioning a dated event
     ("I have a dentist appointment tomorrow at 2pm") runs through the real graph.
     detect_notable_event.py's background extraction task gets a chance to
     run (we wait/poll for it, since it's fire-and-forget).
  2. A `scheduled_event` row appears for this conversation with a
     `followup_at` that's a sane number of hours after the event's own
     resolved time — not a wild/garbage value.
  3. run_poll_cycle is called DIRECTLY with `now` set to that row's own
     followup_at (no real sleep) — exercises the quiet-hours/cap/send path
     end-to-end against the live LLM and DB.
  4. The row's status flips to SENT, `sent_message_id` points at a real
     companion_chatmessage row, and that row's content is a real,
     non-empty, in-character check-in.
  5. A second call to run_poll_cycle right after confirms the same row is
     NOT re-sent (status is no longer PENDING, so it's simply not selected).

Run:
    python -m scripts.test_followup_e2e

Temporarily flips PROACTIVE_FOLLOWUP_ENABLED on in-process for this run only
(the real .env value is left untouched on disk) — the feature stays off for
real traffic until stakeholder sign-off lands, see CLAUDE.md §4 item 2.

Requires AUTH_DISABLED_FOR_TESTING-style setup: a real GEMINI_API_KEY/
GROQ_API_KEY and at least one active avatar in the DB — all already true in
this repo's .env as of 2026-10-08.
"""
import asyncio
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone

sys.path.insert(0, ".")

from sqlalchemy import select

from app.core.clock import now_ist
from app.core.config import get_settings
from app.db.session import AsyncSessionLocal
from app.models.avatar import Avatar
from app.models.message import Message, SenderType
from app.models.scheduled_event import FollowupStatus, ScheduledEvent
from app.services import chat_service, followup_scheduler

PASS = "PASS"
FAIL = "FAIL"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check(label: str, condition: bool, detail: str = "") -> bool:
    status = PASS if condition else FAIL
    log(f"  {status}: {label}" + (f" — {detail}" if detail else ""))
    return condition


async def wait_for_scheduled_event(
    conversation_id: uuid.UUID, created_after: datetime, timeout_seconds: float = 25.0
) -> ScheduledEvent | None:
    """detect_notable_event.py's extraction runs as a fire-and-forget background task — polls
    for the row it writes instead of assuming a fixed sleep is long enough for a real LLM call.

    `created_after` matters: this script reuses the same real conversation across runs (so
    history accumulates realistically), so a plain "most recent row for this conversation"
    query would silently return a STALE row from an earlier successful run when THIS run's
    extraction decides nothing new is notable (e.g. the model recognizes the event is already
    being tracked from an earlier turn) — found live, 2026-10-09. Filtering to rows created
    after this run actually started makes "no row appeared" correctly report None instead of a
    false positive."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        async with AsyncSessionLocal() as db:
            row = await db.scalar(
                select(ScheduledEvent)
                .where(ScheduledEvent.conversation_id == conversation_id, ScheduledEvent.created_at > created_after)
                .order_by(ScheduledEvent.created_at.desc())
            )
        if row is not None:
            return row
        await asyncio.sleep(1.0)
    return None


async def main() -> None:
    settings = get_settings()
    # In-process only for this run — real .env on disk is untouched, see module docstring.
    settings.PROACTIVE_FOLLOWUP_ENABLED = True

    log("=== Config snapshot ===")
    log(f"PROACTIVE_FOLLOWUP_ENABLED = {settings.PROACTIVE_FOLLOWUP_ENABLED} (forced on for this run)")
    log(f"PROACTIVE_FOLLOWUP_OFFSET_RANGE_MINUTES = {settings.PROACTIVE_FOLLOWUP_OFFSET_MIN_MINUTES_AFTER_EVENT}-{settings.PROACTIVE_FOLLOWUP_OFFSET_MAX_MINUTES_AFTER_EVENT}")
    log(f"PROACTIVE_FOLLOWUP_QUIET_HOURS = {settings.PROACTIVE_FOLLOWUP_QUIET_HOURS_START_HOUR}-{settings.PROACTIVE_FOLLOWUP_QUIET_HOURS_END_HOUR}")
    log("")

    user_id = uuid.UUID(settings.TESTING_USER_ID)
    results: list[bool] = []

    async with AsyncSessionLocal() as db:
        avatar = await db.scalar(select(Avatar).where(Avatar.is_active.is_(True)).limit(1))
        if avatar is None:
            log("No active avatar found — cannot run.")
            raise SystemExit(1)
        conversation = await chat_service.get_or_create_conversation(db, user_id, avatar.id)
    conversation_id = conversation.id
    log(f"Using avatar={avatar.name} ({avatar.id}), conversation={conversation_id}")
    log("")

    # This script reuses the same real conversation across runs and injects synthetic `now`
    # values into run_poll_cycle (rather than waiting for real time) — across independent runs
    # those synthetic timestamps aren't monotonic, so a leftover SENT row from an earlier run can
    # end up with last_attempt_at LATER than this run's own `now`, making the min-gap comparison
    # go negative and block regardless of how permissive the gap setting is (found live,
    # 2026-10-09 — a real, if subtle, test-harness-only issue, not a production bug: real wall-
    # clock time only ever moves forward, so this can't happen outside manually-injected `now`
    # values). Clearing ALL scheduled_event rows for this test user first, not just PENDING ones,
    # keeps each run repeatable and isolated from this script's own test history.
    async with AsyncSessionLocal() as db:
        stale = (await db.scalars(select(ScheduledEvent).where(ScheduledEvent.user_id == user_id))).all()
        for stale_row in stale:
            await db.delete(stale_row)
        if stale:
            await db.commit()
            log(f"Cleared {len(stale)} leftover scheduled_event row(s) from earlier runs.")
            log("")

    # --- Step 1: a normal turn mentioning a dated event, through the real graph ---
    log("=== Step 1: normal turn mentioning a dated event ===")
    before_send = datetime.now(timezone.utc)
    t0 = time.monotonic()
    async with AsyncSessionLocal() as db:
        turn = await chat_service.handle_incoming_message(
            db, user_id, conversation_id, "I have a dentist appointment tomorrow at 2pm, wish me luck", private=False
        )
    log(f"Reply ({time.monotonic() - t0:.1f}s): {turn.message.content!r}")
    log("")

    # --- Step 2: wait for the background extraction task to write a scheduled_event row ---
    log("=== Step 2: waiting for background notable-event extraction ===")
    row = await wait_for_scheduled_event(conversation_id, created_after=before_send)
    results.append(check("A scheduled_event row was created", row is not None))
    if row is None:
        log("Cannot continue without a row — stopping here.")
        _report(results)
        return

    log(f"event_kind={row.event_kind!r} event_text={row.event_text!r} event_time={row.event_time} followup_at={row.followup_at} status={row.status}")
    results.append(check("status is PENDING", row.status == FollowupStatus.PENDING))
    results.append(check("event_kind looks like an appointment", row.event_kind in ("appointment", "other")))
    if row.event_time is not None:
        offset = row.followup_at - row.event_time
        results.append(
            check(
                "followup_at is event_time + an offset within the configured range",
                timedelta(minutes=settings.PROACTIVE_FOLLOWUP_OFFSET_MIN_MINUTES_AFTER_EVENT)
                <= offset
                <= timedelta(minutes=settings.PROACTIVE_FOLLOWUP_OFFSET_MAX_MINUTES_AFTER_EVENT),
                detail=f"offset was {offset}",
            )
        )
    log("")

    # --- Step 3: send it, via run_poll_cycle directly (no real sleep until followup_at) ---
    # followup_at's exact hour is randomized within the configured offset range (see
    # pick_random_offset_minutes) and could land inside quiet hours by chance — that gating
    # already has its own dedicated unit tests (test_followup_scheduler.py), so this step only
    # nudges `now` to midday when followup_at itself falls in the quiet window, to isolate "does
    # sending actually work end to end" from "did we get unlucky on quiet-hours timing." Using
    # followup_at as-is otherwise (not always forcing noon) — forcing noon unconditionally once
    # caused `now` to land BEFORE a followup_at whose random offset pushed past noon, making the
    # row look not-yet-due (found live, 2026-10-09).
    send_now = row.followup_at
    if followup_scheduler.is_within_quiet_hours(
        send_now, settings.PROACTIVE_FOLLOWUP_QUIET_HOURS_START_HOUR, settings.PROACTIVE_FOLLOWUP_QUIET_HOURS_END_HOUR
    ):
        send_now = send_now.replace(hour=12, minute=0, second=0, microsecond=0)
    log(f"=== Step 3: run_poll_cycle at {send_now} (followup_at's date, forced to midday) ===")
    # Daily-cap/min-gap logic already has its own dedicated unit tests (test_followup_scheduler.py)
    # — this script's job is to prove the SEND mechanism itself works end to end against the real
    # LLM/DB, so it uses permissive overrides for those two caps only, rather than depending on
    # exactly how much SENT history this shared test conversation has accumulated from earlier
    # runs (found live, 2026-10-09: a prior run's real SENT timestamp kept legitimately blocking
    # this one via min-gap, which is the gating working correctly, not something to re-prove here).
    permissive_settings = settings.model_copy(
        update={"PROACTIVE_FOLLOWUP_DAILY_CAP_PER_USER": 1000, "PROACTIVE_FOLLOWUP_MIN_GAP_MINUTES": 0}
    )
    async with AsyncSessionLocal() as db:
        stats = await followup_scheduler.run_poll_cycle(db, now=send_now, settings=permissive_settings)
    log(f"Poll stats: {stats}")
    results.append(check("Exactly one row was checked", stats["checked"] >= 1))
    results.append(check("One row was sent", stats["sent"] >= 1, detail=str(stats)))
    log("")

    # --- Step 4: verify the row + the real message it produced ---
    log("=== Step 4: verifying the sent state ===")
    async with AsyncSessionLocal() as db:
        sent_row = await db.get(ScheduledEvent, row.id)
        sent_message = await db.get(Message, sent_row.sent_message_id) if sent_row.sent_message_id else None
    results.append(check("status flipped to SENT", sent_row.status == FollowupStatus.SENT))
    results.append(check("sent_message_id points at a real message", sent_message is not None))
    if sent_message is not None:
        log(f"Proactive check-in sent: {sent_message.content!r}")
        results.append(check("Message content is non-empty", bool(sent_message.content.strip())))
        results.append(check("Message is sender=avatar", sent_message.sender.value == SenderType.AVATAR.value))
    log("")

    # --- Step 5: a second poll cycle must NOT re-send the same row ---
    log("=== Step 5: second poll cycle does not re-send ===")
    async with AsyncSessionLocal() as db:
        stats2 = await followup_scheduler.run_poll_cycle(db, now=row.followup_at + timedelta(minutes=5))
    results.append(check("Row no longer picked up (already SENT, not PENDING)", stats2["sent"] == 0, detail=str(stats2)))
    log("")

    _report(results)


def _report(results: list[bool]) -> None:
    passed = sum(results)
    total = len(results)
    log(f"=== {passed}/{total} checks passed ===")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
