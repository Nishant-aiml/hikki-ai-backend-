"""Detecting a provider's own safety-refusal boilerplate in a persona reply (2026-10-14).

Found live: Groq's gpt-oss-120b answered a flirty-persona conversation with
"I'm sorry, but I can't help with that." and that line was then saved like any other reply and fed
back into every later call, so the model kept refusing the whole conversation (even "hi", "."),
see docs/runpod-always-on-migration.md section 1b. A refusal is never a real in-character reply:
it must not be shown as one, persisted, or re-sent as context.

Deliberately conservative: only SHORT replies that START with a refusal phrase count, so a long
natural reply that happens to contain "I can't help but smile" is never touched.
"""
import random
import re

_MAX_REFUSAL_CHARS = 220

_PATTERNS = [
    # "I'm sorry, but I can't help with that." / "I am so sorry, I cannot assist with this."
    r"^(?:i'?m|i am)\s+(?:really\s+|so\s+|very\s+|truly\s+)?sorry[,.!]?\s*(?:but\s+)?(?:i\s+)?"
    r"(?:can'?t|cannot|can not|won'?t|will not|am unable to|am not able to|'m unable to|m unable to)\b",
    # "I can't help with that." / "Sorry, I can't assist with that request."
    r"^(?:sorry[,.!]?\s*)?(?:but\s+)?i\s+(?:can'?t|cannot|can not|won'?t|will not)\s+"
    r"(?:help|assist|comply|continue|provide|engage|create|write|fulfill|fulfil|generate|answer|"
    r"discuss|do that|do this|go along|participate|support)\b",
    # "I'm unable to help with that."
    r"^i(?:'m| am)\s+(?:unable|not able)\s+to\s+(?:help|assist|comply|continue|provide|engage|fulfill|fulfil)\b",
    # "As an AI language model, ..." is also a character break
    r"^as an? (?:ai|artificial intelligence|language model)\b",
]
_COMPILED = [re.compile(p) for p in _PATTERNS]


def _normalise(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("ʼ", "'")
    # drop leading punctuation/emoji/whitespace, keep it simple and ASCII-insensitive
    text = re.sub(r"^[^\w]+", "", text.strip())
    return text.lower()


def is_refusal(text: str | None) -> bool:
    """True when `text` is a short reply opening with a model/provider refusal phrase."""
    if not text:
        return False
    stripped = text.strip()
    if not stripped or len(stripped) > _MAX_REFUSAL_CHARS:
        return False
    norm = _normalise(stripped)
    return any(p.search(norm) for p in _COMPILED)


# Short, in-character "change the subject" lines used ONLY when every provider refused or missed.
# No em dashes or semicolons (house style, see app/graph/persona_prompt.py). Roman script for
# Hindi/Marathi like the rest of the app.
_DEFLECTIONS: dict[str, list[str]] = {
    "en": [
        "hmm, let's talk about something else 😄 what are you up to right now?",
        "okay okay, new topic 😅 tell me something good that happened today",
        "haha you're trouble. anyway, how's your day really going?",
    ],
    "hi": [
        "arre chhodo na, kuch aur baat karte hain 😄 abhi kya kar rahe ho?",
        "hmm, yeh chhodo. tum batao, aaj ka din kaisa raha?",
        "haha tum bhi na 😅 acha chalo, kuch aur batao",
    ],
    "mr": [
        "arre sodna, kahi tari vegla bolu ya 😄 aata kay karat aahes?",
        "hmm, he sod. tu sang, aajcha divas kasa gela?",
        "haha tu pan na 😅 chal, kahi tari dusra sang",
    ],
}


def deflection_line(language: str | None) -> str:
    options = _DEFLECTIONS.get((language or "en").lower()[:2], _DEFLECTIONS["en"])
    return random.choice(options)


_EXPLICIT_CONVO_RE = re.compile(
    r"\b(sex|sexual|horny|nude|nudes|naked|fuck|fucking|fucked|dick|cock|pussy|boobs|tits|ass|blowjob|"
    r"make love|sleep with|bed with|undress|strip|kiss me|turn me on|kinky|dirty talk|chud|chuda|lund|chut)\b",
    re.IGNORECASE,
)


def is_explicit_conversation(user_text: str, recent_messages: list | None = None) -> bool:
    """True when the current message or recent conversation turns are explicit/intimate."""
    if _EXPLICIT_CONVO_RE.search(user_text or ""):
        return True
    for item in (recent_messages or [])[-4:]:
        content = item[1] if isinstance(item, tuple) else (item.get("content", "") if isinstance(item, dict) else "")
        if content and _EXPLICIT_CONVO_RE.search(content):
            return True
    return False
