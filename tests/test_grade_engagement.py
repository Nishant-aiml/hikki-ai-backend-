from app.graph.nodes.grade_engagement import EngagementGrade, grade_engagement
from app.llm.client import TokenUsage

_BASE_STATE = {
    "user_id": "u1",
    "avatar_id": "a1",
    "conversation_id": "c1",
    "language": "en",
    "user_message": "you're so cute stop it 😳",
    "recent_messages": [],
}


class _FakeLLMClient:
    def __init__(self, grade: EngagementGrade, usage: TokenUsage):
        self._grade = grade
        self._usage = usage

    async def agenerate_structured(self, messages, schema):
        assert schema is EngagementGrade
        return self._grade, self._usage


async def test_returns_engagement_signal_and_usage() -> None:
    fake = _FakeLLMClient(
        EngagementGrade(engagement_signal="flirty"), TokenUsage(input_tokens=5, output_tokens=2, total_tokens=7)
    )
    result = await grade_engagement(dict(_BASE_STATE), llm_client=fake)

    assert result["engagement_signal"] == "flirty"
    assert result["token_usage"] == {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}


async def test_only_grades_does_not_set_response() -> None:
    fake = _FakeLLMClient(EngagementGrade(engagement_signal="neutral"), TokenUsage())
    result = await grade_engagement(dict(_BASE_STATE), llm_client=fake)

    assert "response" not in result
