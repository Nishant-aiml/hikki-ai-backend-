import pytest

from app.core.config import Settings, get_settings
from app.llm import runpod_client
from app.llm.client import TokenUsage
from app.llm.runpod_client import _strip_runaway_continuation


def test_strips_stray_chat_tags() -> None:
    assert _strip_runaway_continuation("ahh sorry tu. kya hua? </assistant>") == "ahh sorry tu. kya hua?"
    assert _strip_runaway_continuation("hello<|eot_id|>") == "hello"


def test_blank_top_p_is_unset(monkeypatch) -> None:
    monkeypatch.setenv("RUNPOD_LLM_POD_TOP_P", "")
    assert Settings().RUNPOD_LLM_POD_TOP_P is None


@pytest.mark.parametrize("api,expected_path", [("chat", "/v1/chat/completions"), ("completions", "/v1/completions")])
async def test_api_switch_selects_endpoint_and_top_p(monkeypatch, api, expected_path) -> None:
    s = get_settings()
    monkeypatch.setattr(s, "RUNPOD_PRIVATE_LLM_ENABLED", True)
    monkeypatch.setattr(s, "RUNPOD_LLM_POD_URL", "https://pod.example")
    monkeypatch.setattr(s, "RUNPOD_LLM_POD_API", api)
    monkeypatch.setattr(s, "RUNPOD_LLM_POD_TOP_P", 0.9)
    seen = {}

    async def fake(path, payload):
        seen.update(path=path, payload=payload)
        return "ok", TokenUsage()

    monkeypatch.setattr(runpod_client, "_pod_request", fake)
    text, _u, used = await runpod_client.generate_with_fallback(
        "FLAT CHATML", 5.0, messages=[{"role": "user", "content": "hi"}]
    )
    assert (text, used) == ("ok", True)
    assert seen["path"] == expected_path
    assert seen["payload"]["top_p"] == 0.9
    assert ("prompt" in seen["payload"]) == (api == "completions")


def test_stage_note_is_stripped_from_pod_reply():
    from app.llm.runpod_client import _strip_runaway_continuation

    nl = chr(10)
    text = "tension mat le 😌" + nl * 2 + "(Note: You are now texting in Marathi.)"
    assert _strip_runaway_continuation(text) == "tension mat le 😌"
