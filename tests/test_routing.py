from app.core.config import Settings
from app.graph.graph import route_after_grading


def _settings(**overrides) -> Settings:
    defaults = dict(
        PUSH_TO_PAY_ENABLED=True,
        FREE_TIER_ENGAGEMENT_LIMIT=15,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def _state(**overrides) -> dict:
    defaults = dict(
        avatar_persona={"talking_style": "flirty"},
        is_premium=False,
        engagement_signal="flirty",
        free_engagement_count=0,
    )
    defaults.update(overrides)
    return defaults


def test_feature_disabled_always_generates() -> None:
    assert route_after_grading(_state(free_engagement_count=999), _settings(PUSH_TO_PAY_ENABLED=False)) == "generate"


def test_professional_avatar_never_gates() -> None:
    state = _state(avatar_persona={"talking_style": "professional"}, free_engagement_count=999)
    assert route_after_grading(state, _settings()) == "generate"


def test_premium_user_never_gates() -> None:
    state = _state(is_premium=True, free_engagement_count=999)
    assert route_after_grading(state, _settings()) == "generate"


def test_non_gated_signal_never_gates() -> None:
    state = _state(engagement_signal="curious", free_engagement_count=999)
    assert route_after_grading(state, _settings()) == "generate"


def test_vulnerable_signal_never_gates_even_at_max_count() -> None:
    state = _state(engagement_signal="vulnerable", free_engagement_count=999)
    assert route_after_grading(state, _settings()) == "generate"


def test_under_quota_generates() -> None:
    state = _state(free_engagement_count=14)
    assert route_after_grading(state, _settings(FREE_TIER_ENGAGEMENT_LIMIT=15)) == "generate"


def test_at_quota_gates() -> None:
    state = _state(free_engagement_count=15)
    assert route_after_grading(state, _settings(FREE_TIER_ENGAGEMENT_LIMIT=15)) == "gate"


def test_over_quota_gates() -> None:
    state = _state(free_engagement_count=50)
    assert route_after_grading(state, _settings(FREE_TIER_ENGAGEMENT_LIMIT=15)) == "gate"


def test_all_gated_signals_route_to_gate_at_quota() -> None:
    for signal in ("flirty", "caring", "deep_bond"):
        state = _state(engagement_signal=signal, free_engagement_count=15)
        assert route_after_grading(state, _settings(FREE_TIER_ENGAGEMENT_LIMIT=15)) == "gate", signal
