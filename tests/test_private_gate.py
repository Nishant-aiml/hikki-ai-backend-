import uuid
from datetime import datetime, timezone

from app.graph.upsell_copy import private_gate_message, private_upgrade_message
from app.models.message import SenderType
from app.services.chat_service import build_private_gate_result


def test_gate_result_has_push_to_pay_true_and_no_real_reply() -> None:
    conversation_id = uuid.uuid4()
    now = datetime.now(timezone.utc)

    result = build_private_gate_result(conversation_id, "en", now)

    assert result.push_to_pay is True
    assert result.upgrade_message == private_upgrade_message("en")
    assert result.token_usage == {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def test_gate_message_content_matches_canned_copy() -> None:
    conversation_id = uuid.uuid4()
    now = datetime.now(timezone.utc)

    result = build_private_gate_result(conversation_id, "hi", now)

    assert result.message.content == private_gate_message("hi")
    assert result.message.sender == SenderType.AVATAR
    assert result.message.conversation_id == conversation_id
    assert result.message.created_at == now
    assert result.message.tokens_used is None
    assert result.message.media is None


def test_gate_falls_back_to_english_for_unsupported_language() -> None:
    result = build_private_gate_result(uuid.uuid4(), "fr", datetime.now(timezone.utc))
    assert result.message.content == private_gate_message("en")
