from datetime import datetime, timedelta, timezone

from app.core.config import Settings
from app.graph.nodes.detect_notable_event import (
    ExtractedEvent,
    build_scheduled_event_fields,
    compute_followup_at,
    detect_notable_event,
)

_SETTINGS = Settings(
    PROACTIVE_FOLLOWUP_OFFSET_MIN_MINUTES_AFTER_EVENT=30,
    PROACTIVE_FOLLOWUP_OFFSET_MAX_MINUTES_AFTER_EVENT=360,
    PROACTIVE_FOLLOWUP_FALLBACK_HOURS_NO_TIME=20,
)


def _fixed_offset(lo: int, hi: int) -> int:
    """Deterministic stand-in for pick_random_offset_minutes, injected via offset_minutes_fn."""
    return 180


def test_compute_followup_at_uses_event_time_plus_offset() -> None:
    detected_at = datetime(2026, 10, 8, 9, 0, tzinfo=timezone.utc)
    event_time = datetime(2026, 10, 9, 10, 0, tzinfo=timezone.utc)
    result = compute_followup_at(detected_at, event_time, offset_minutes=180, fallback_hours=20)
    assert result == event_time + timedelta(minutes=180)


def test_compute_followup_at_falls_back_when_no_event_time() -> None:
    detected_at = datetime(2026, 10, 8, 9, 0, tzinfo=timezone.utc)
    result = compute_followup_at(detected_at, None, offset_minutes=180, fallback_hours=20)
    assert result == detected_at + timedelta(hours=20)


def test_build_scheduled_event_fields_none_when_not_notable() -> None:
    extraction = ExtractedEvent(is_notable=False)
    detected_at = datetime.now(timezone.utc)
    assert build_scheduled_event_fields(extraction, detected_at, _SETTINGS) is None


def test_build_scheduled_event_fields_none_when_followup_already_past() -> None:
    detected_at = datetime(2026, 10, 8, 9, 0, tzinfo=timezone.utc)
    # An interview "yesterday" with no real offset left to check in on.
    extraction = ExtractedEvent(
        is_notable=True, event_kind="interview", event_text="had an interview",
        resolved_datetime_iso="2026-10-06T10:00:00+00:00",
    )
    assert build_scheduled_event_fields(extraction, detected_at, _SETTINGS, offset_minutes_fn=_fixed_offset) is None


def test_build_scheduled_event_fields_valid_case_with_time() -> None:
    detected_at = datetime(2026, 10, 8, 9, 0, tzinfo=timezone.utc)
    extraction = ExtractedEvent(
        is_notable=True, event_kind="interview", event_text="has an interview tomorrow at 10am",
        resolved_datetime_iso="2026-10-09T10:00:00+00:00", confidence=0.9,
    )
    fields = build_scheduled_event_fields(extraction, detected_at, _SETTINGS, offset_minutes_fn=_fixed_offset)
    assert fields is not None
    assert fields["event_kind"] == "interview"
    assert fields["event_time"] == datetime(2026, 10, 9, 10, 0, tzinfo=timezone.utc)
    assert fields["followup_at"] == datetime(2026, 10, 9, 13, 0, tzinfo=timezone.utc)


def test_build_scheduled_event_fields_offset_falls_within_configured_range() -> None:
    """The real (non-injected) offset_minutes_fn — confirms pick_random_offset_minutes' output
    always lands inside the configured range, without pinning an exact value."""
    detected_at = datetime(2026, 10, 8, 9, 0, tzinfo=timezone.utc)
    extraction = ExtractedEvent(
        is_notable=True, event_kind="interview", event_text="has an interview tomorrow at 10am",
        resolved_datetime_iso="2026-10-09T10:00:00+00:00",
    )
    for _ in range(20):
        fields = build_scheduled_event_fields(extraction, detected_at, _SETTINGS)
        assert fields is not None
        offset = fields["followup_at"] - fields["event_time"]
        assert timedelta(minutes=30) <= offset <= timedelta(minutes=360)


def test_build_scheduled_event_fields_valid_case_no_time() -> None:
    detected_at = datetime(2026, 10, 8, 9, 0, tzinfo=timezone.utc)
    extraction = ExtractedEvent(is_notable=True, event_kind="medical", event_text="has a high fever")
    fields = build_scheduled_event_fields(extraction, detected_at, _SETTINGS)
    assert fields is not None
    assert fields["event_time"] is None
    assert fields["followup_at"] == detected_at + timedelta(hours=20)


async def test_private_turn_skips_detection_entirely_no_db_touch() -> None:
    # A clearly notable message — if this reached extraction/DB at all, it would fire. It must
    # not: private mode means nothing about the turn (not even a snippet) is written anywhere
    # outside app/services/private_chat.py. No DB/LLM fixture needed here precisely because the
    # private check must return before any session or background task is even created.
    state = {
        "user_id": "u1",
        "avatar_id": "a1",
        "conversation_id": "c1",
        "user_message": "I have an interview tomorrow",
        "private": True,
    }
    result = await detect_notable_event(state)
    assert result == {"notable_event": None}
