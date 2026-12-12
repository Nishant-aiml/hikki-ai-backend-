"""Instant greeting for a voice call (2026-10-31, QA: "after ringing, the companion should speak immediately").

Before this, the greeting was a full model turn: a fixed 1.5 s wait, then the model wrote the opener (2 to
4 s on the Pod), then the voice rendered it, so the caller heard silence for 4 to 5 s. A greeting does not
need a model. These are short, warm openers per language and avatar gender; their audio is rendered once
by Sarvam and cached (in memory and on disk), so from the second call on the avatar speaks within a
fraction of a second. The model takes over from the user's first sentence.

Grammar matters in Hindi and Marathi: the avatar's own gender picks the verb forms ("कर रही थी" or "कर रहा
था"), and in Marathi the caller's gender picks "आलास" or "आलीस". Every opener is written to be correct
for both of the caller's genders in Hindi.
"""
import hashlib
import logging
import random
from pathlib import Path

logger = logging.getLogger("app.voice.greetings")

CACHE_DIR = Path("var/greeting_cache")

# (emotion tag, text). {came} / {how} only exist in the Marathi lines.
_HI = {
    "female": [
        ("warm", "हेलो! बोल ना, क्या कर रहा है?"),
        ("playful", "हे... हाँ बोल, बड़ी देर बाद याद आई मेरी?"),
        ("soft", "हम्म, हेलो... अभी बस तुझी को याद कर रही थी। बोल ना?"),
    ],
    "male": [
        ("warm", "हेलो! बोल ना भाई, क्या चल रहा है?"),
        ("playful", "हे... हाँ बोल, आखिर कॉल आ ही गया।"),
        ("soft", "हाँ हेलो... अभी तेरे ही बारे में सोच रहा था। बोल?"),
    ],
}
_MR = {
    "female": [
        ("warm", "हॅलो! बोल ना, काय चाललंय?"),
        ("playful", "हे... हॅलो! छान झालं {came}."),
        ("soft", "हम्म, हॅलो... सांग, {how}?"),
    ],
    "male": [
        ("warm", "हॅलो! बोल ना, काय चाललंय?"),
        ("playful", "हे... हॅलो! छान झालं {came}."),
        ("soft", "हम्म, हॅलो... सांग, {how}?"),
    ],
}
_EN = {
    g: [
        ("warm", "Hello! Hey, what's going on?"),
        ("playful", "Hey! Look who finally called. What's up?"),
        ("soft", "Hello... how are you doing?"),
    ]
    for g in ("female", "male")
}
_TEXTS = {"hi": _HI, "mr": _MR, "en": _EN}
_TTS_CODE = {"hi": "hi-IN", "mr": "mr-IN", "en": "en-IN"}

_memory: dict[str, bytes] = {}


def greeting_language(call_language: str) -> str:
    return call_language if call_language in _TEXTS else "hi"


def tts_language_code(lang: str) -> str:
    return _TTS_CODE[lang]


def candidates(call_language: str, avatar_gender: str | None, user_gender: str | None) -> list[tuple[str, str]]:
    """Every (emotion, text) opener for this call, with the caller's grammar filled in."""
    lang = greeting_language(call_language)
    gender = "female" if (avatar_gender or "").lower() == "female" else "male"
    fills = {"came": "आलीस" if user_gender == "female" else "आलास", "how": "कशी आहेस" if user_gender == "female" else "कसा आहेस"}
    return [(emotion, text.format(**fills)) for emotion, text in _TEXTS[lang][gender]]


def pick(options: list[tuple[str, str]], is_cached) -> tuple[str, str]:
    """A cached opener at random if there is one (instant), else any (it will be rendered and cached)."""
    ready = [o for o in options if is_cached(o)]
    return random.choice(ready or options)


def cache_key(model: str, speaker: str | None, lang_code: str, params: dict, text: str) -> str:
    raw = f"{model}|{speaker}|{lang_code}|{sorted(params.items())}|{text}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def load(key: str) -> bytes | None:
    if key in _memory:
        return _memory[key]
    path = CACHE_DIR / f"{key}.pcm"
    try:
        if path.exists():
            _memory[key] = path.read_bytes()
            return _memory[key]
    except OSError:
        logger.debug("greeting cache read failed", exc_info=True)
    return None


def save(key: str, pcm: bytes) -> None:
    _memory[key] = pcm
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / f"{key}.pcm").write_bytes(pcm)
    except OSError:
        logger.debug("greeting cache write failed", exc_info=True)
