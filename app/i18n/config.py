"""Multilingual support scaffolding (English, Hindi; extensible).

Milestone 1 scope is limited to: (a) letting a user/conversation pick a
supported language, and (b) instructing the model to respond in it. Real
translation of UI strings / non-English notable-event parsing is out of
scope for now — `translate_text` is the extension point for that later.
"""
from app.core.config import get_settings

_LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
}

_LANGUAGE_INSTRUCTION = {
    "en": "Respond in English.",
    # "hi" is Hinglish (2026-10-22, the app-wide default): casual Hindi with English words mixed in,
    # written in Roman/Latin script the way people text it, not Devanagari and not formal Hindi.
    "hi": "Respond in Hinglish: casual Hindi mixed naturally with English words, written in Roman/Latin "
    "script the way people actually text it (e.g. \"kya kar rahe ho, bore ho raha hai\"), not Devanagari "
    "and not formal or textbook Hindi.",
    # Marathi is supported best-effort: the model is weaker in it, so a natural Marathi/Hindi/English
    # mix is fine and it should fall back to Hinglish rather than produce broken Marathi.
    "mr": "Respond in Marathi, written in Roman/Latin script (the way people actually text it), not "
    "Devanagari. A natural mix of Marathi with some Hindi and English words is fine. If you are not "
    "sure of a Marathi word or phrase, use the Hindi or English one instead of inventing broken Marathi.",
}


def is_supported(language_code: str) -> bool:
    return language_code in get_settings().SUPPORTED_LANGUAGES


def resolve_language(language_code: str | None) -> str:
    """Falls back to the app default for an unset/unsupported code."""
    settings = get_settings()
    if language_code and is_supported(language_code):
        return language_code
    return settings.DEFAULT_LANGUAGE


def get_language_instruction(language_code: str) -> str:
    return _LANGUAGE_INSTRUCTION.get(language_code, _LANGUAGE_INSTRUCTION[get_settings().DEFAULT_LANGUAGE])


def translate_text(text: str, target_language: str) -> str:
    """TODO(post-M1): wire a real translation provider.

    Not needed yet — persona responses are generated directly in the target
    language via the system prompt (see get_language_instruction). This stub
    exists so UI-string / retroactive-translation needs have a documented
    single entry point instead of being bolted on ad hoc later.
    """
    raise NotImplementedError("translate_text is a scaffold — not implemented in Milestone 1.")
