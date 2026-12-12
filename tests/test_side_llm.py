"""Side-call model selector: env-switchable (Sarvam primary, RunPod fallback, unset = turn client)."""
import pytest

from app.core.config import Settings, get_settings
from app.llm import client as llm_client


@pytest.fixture(autouse=True)
def _clear_caches():
    llm_client.get_side_chat_model.cache_clear()
    yield
    llm_client.get_side_chat_model.cache_clear()


def test_blank_side_env_values_count_as_unset(monkeypatch) -> None:
    monkeypatch.setenv("SIDE_LLM_PROVIDER", "")
    monkeypatch.setenv("SIDE_LLM_TEMPERATURE", " ")
    s = Settings()
    assert s.SIDE_LLM_PROVIDER is None and s.SIDE_LLM_TEMPERATURE is None


def test_unset_follows_the_turn_client(monkeypatch) -> None:
    s = get_settings()
    for k in ("SIDE_LLM_PROVIDER", "SIDE_LLM_MODEL", "SIDE_LLM_TEMPERATURE"):
        monkeypatch.setattr(s, k, None)
    sentinel = object()
    monkeypatch.setattr(llm_client, "client_for_turn", lambda private: ("turn", private, sentinel))
    assert llm_client.client_for_side_call(True) == ("turn", True, sentinel)


def test_set_uses_dedicated_model_and_passes_overrides(monkeypatch) -> None:
    s = get_settings()
    monkeypatch.setattr(s, "SIDE_LLM_PROVIDER", "sarvam")
    monkeypatch.setattr(s, "SIDE_LLM_FALLBACK_PROVIDER", None)
    monkeypatch.setattr(s, "SIDE_LLM_MODEL", "sarvam-105b")
    monkeypatch.setattr(s, "SIDE_LLM_TEMPERATURE", 0.1)
    seen = {}

    def fake_build(settings, provider=None, model=None, temperature=None):
        seen.update(provider=provider, model=model, temperature=temperature)
        return object()

    monkeypatch.setattr(llm_client, "_build_chat_model", fake_build)
    c = llm_client.client_for_side_call(False)
    assert isinstance(c, llm_client.LLMClient)
    assert seen == {"provider": "sarvam", "model": "sarvam-105b", "temperature": 0.1}


def test_model_only_keeps_the_default_provider(monkeypatch) -> None:
    s = get_settings()
    monkeypatch.setattr(s, "SIDE_LLM_PROVIDER", None)
    monkeypatch.setattr(s, "SIDE_LLM_FALLBACK_PROVIDER", None)
    monkeypatch.setattr(s, "SIDE_LLM_MODEL", "m")
    monkeypatch.setattr(s, "SIDE_LLM_TEMPERATURE", None)
    seen = {}
    monkeypatch.setattr(
        llm_client, "_build_chat_model",
        lambda settings, provider=None, model=None, temperature=None: seen.update(provider=provider, model=model) or object(),
    )
    llm_client.client_for_side_call(False)
    assert seen == {"provider": s.LLM_PROVIDER, "model": "m"}
