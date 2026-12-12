import uuid
from datetime import datetime, timedelta, timezone

from app.core.config import Settings
from app.models.scheduled_event import FollowupStatus, ScheduledEvent
from app.services.followup_scheduler import (
    _build_next_attempt,
    is_expired,
    is_within_quiet_hours,
    should_attempt_send,
)

_SETTINGS = Settings(
    PROACTIVE_FOLLOWUP_QUIET_HOURS_START_HOUR=22,
    PROACTIVE_FOLLOWUP_QUIET_HOURS_END_HOUR=8,
    PROACTIVE_FOLLOWUP_DAILY_CAP_PER_USER=2,
    PROACTIVE_FOLLOWUP_MIN_GAP_MINUTES=240,
    PROACTIVE_FOLLOWUP_MAX_ATTEMPTS=2,
    PROACTIVE_FOLLOWUP_UNANSWERED_RETRY_HOURS=24,
)


def _make_row(attempt_number: int) -> ScheduledEvent:
    return ScheduledEvent(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        avatar_id=uuid.uuid4(),
        conversation_id=uuid.uuid4(),
        event_kind="interview",
        event_text="has an interview",
        followup_at=datetime(2026, 10, 8, 13, 0, tzinfo=timezone.utc),
        attempt_number=attempt_number,
        status=FollowupStatus.PENDING,
        event_metadata={},
    )


def _at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 10, 8, hour, minute, tzinfo=timezone.utc)


def test_quiet_hours_wraps_past_midnight() -> None:
    assert is_within_quiet_hours(_at(23), start_hour=22, end_hour=8) is True
    assert is_within_quiet_hours(_at(3), start_hour=22, end_hour=8) is True
    assert is_within_quiet_hours(_at(12), start_hour=22, end_hour=8) is False


def test_quiet_hours_same_day_window() -> None:
    assert is_within_quiet_hours(_at(13), start_hour=12, end_hour=14) is True
    assert is_within_quiet_hours(_at(15), start_hour=12, end_hour=14) is False


def test_quiet_hours_boundary_start_inclusive_end_exclusive() -> None:
    assert is_within_quiet_hours(_at(22), start_hour=22, end_hour=8) is True
    assert is_within_quiet_hours(_at(8), start_hour=22, end_hour=8) is False


def test_quiet_hours_disabled_when_start_equals_end() -> None:
    assert is_within_quiet_hours(_at(5), start_hour=0, end_hour=0) is False


def test_is_expired_boundary() -> None:
    followup_at = _at(9)
    assert is_expired(followup_at, followup_at + timedelta(hours=48), expire_after_hours=48) is False
    assert is_expired(followup_at, followup_at + timedelta(hours=49), expire_after_hours=48) is True


def test_should_attempt_send_blocked_by_quiet_hours() -> None:
    now = _at(23)
    assert should_attempt_send(now, last_sent_at=None, sent_count_today=0, settings=_SETTINGS) is False


def test_should_attempt_send_blocked_by_daily_cap() -> None:
    now = _at(13)
    assert should_attempt_send(now, last_sent_at=None, sent_count_today=2, settings=_SETTINGS) is False


def test_should_attempt_send_blocked_by_min_gap() -> None:
    now = _at(13)
    last_sent_at = now - timedelta(minutes=60)
    assert should_attempt_send(now, last_sent_at=last_sent_at, sent_count_today=0, settings=_SETTINGS) is False


def test_should_attempt_send_allows_when_all_clear() -> None:
    now = _at(13)
    last_sent_at = now - timedelta(minutes=300)
    assert should_attempt_send(now, last_sent_at=last_sent_at, sent_count_today=1, settings=_SETTINGS) is True


def test_should_attempt_send_allows_with_no_prior_send() -> None:
    now = _at(13)
    assert should_attempt_send(now, last_sent_at=None, sent_count_today=0, settings=_SETTINGS) is True


def test_build_next_attempt_chains_a_second_check_in() -> None:
    row = _make_row(attempt_number=1)
    now = _at(13)
    next_attempt = _build_next_attempt(row, now, _SETTINGS)
    assert next_attempt is not None
    assert next_attempt.attempt_number == 2
    assert next_attempt.followup_at == now + timedelta(hours=24)
    assert next_attempt.conversation_id == row.conversation_id
    assert next_attempt.user_id == row.user_id
    assert next_attempt.event_text == row.event_text
    assert next_attempt.status == FollowupStatus.PENDING


def test_build_next_attempt_stops_at_max_attempts() -> None:
    row = _make_row(attempt_number=2)
    assert _build_next_attempt(row, _at(13), _SETTINGS) is None
