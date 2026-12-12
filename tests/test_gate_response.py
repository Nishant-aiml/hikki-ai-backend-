from app.graph.nodes.gate_response import gate_response


async def test_gate_response_shape() -> None:
    result = await gate_response({"language": "en"})

    assert result["gated"] is True
    assert result["push_to_pay"] is True
    assert isinstance(result["response"], str) and result["response"]
    assert isinstance(result["upgrade_message"], str) and result["upgrade_message"]


async def test_does_not_touch_token_usage() -> None:
    # No LLM call happens here — the whole point is skipping the cost of generate_response.
    # token_usage must be omitted so the grading call's total (already in state) survives
    # unmodified through the graph's state merge.
    result = await gate_response({"language": "en"})
    assert "token_usage" not in result


async def test_hindi_language_gets_hindi_copy() -> None:
    en = await gate_response({"language": "en"})
    hi = await gate_response({"language": "hi"})
    assert en["response"] != hi["response"]


async def test_unknown_language_falls_back_to_english() -> None:
    result = await gate_response({"language": "fr"})
    en = await gate_response({"language": "en"})
    assert result["response"] == en["response"]


async def test_missing_language_defaults_to_english() -> None:
    result = await gate_response({})
    en = await gate_response({"language": "en"})
    assert result["response"] == en["response"]
