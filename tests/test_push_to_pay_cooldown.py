from datetime import datetime, timedelta, timezone

from app.services.chat_service import should_allow_push_to_pay


def test_allows_when_never_nudged() -> None:
    now = datetime.now(timezone.utc)
    assert should_allow_push_to_pay(None, cooldown_minutes=45, now=now) is True


def test_blocks_within_cooldown() -> None:
    now = datetime.now(timezone.utc)
    last = now - timedelta(minutes=10)
    assert should_allow_push_to_pay(last, cooldown_minutes=45, now=now) is False


def test_allows_after_cooldown_elapsed() -> None:
    now = datetime.now(timezone.utc)
    last = now - timedelta(minutes=46)
    assert should_allow_push_to_pay(last, cooldown_minutes=45, now=now) is True


def test_boundary_exactly_at_cooldown_allows() -> None:
    now = datetime.now(timezone.utc)
    last = now - timedelta(minutes=45)
    assert should_allow_push_to_pay(last, cooldown_minutes=45, now=now) is True
