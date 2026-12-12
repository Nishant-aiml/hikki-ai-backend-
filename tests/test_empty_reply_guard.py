import pytest

from app.graph.nodes.generate_response import _has_real_text


@pytest.mark.parametrize("text", [None, "", "   ", "|||", " ||| ", "|||" + chr(10) + "|||"])
def test_no_real_text_is_a_miss(text) -> None:
    assert _has_real_text(text) is False


@pytest.mark.parametrize("text", ["hi", "hi|||there", "|||hello"])
def test_real_text_passes(text) -> None:
    assert _has_real_text(text) is True
