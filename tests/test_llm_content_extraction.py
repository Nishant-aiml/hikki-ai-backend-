from app.llm.client import _extract_text


def test_plain_string_passthrough() -> None:
    assert _extract_text("hey there") == "hey there"


def test_extracts_text_from_content_block_list() -> None:
    content = [{"type": "text", "text": "hey there", "extras": {"signature": "abc123..."}}]
    assert _extract_text(content) == "hey there"


def test_joins_multiple_text_blocks() -> None:
    content = [{"type": "text", "text": "part one"}, {"type": "text", "text": " part two"}]
    assert _extract_text(content) == "part one part two"


def test_drops_non_text_blocks() -> None:
    content = [{"type": "text", "text": "hey"}, {"type": "tool_use", "id": "x", "input": {}}]
    assert _extract_text(content) == "hey"


def test_list_of_plain_strings() -> None:
    assert _extract_text(["hey", " there"]) == "hey there"
