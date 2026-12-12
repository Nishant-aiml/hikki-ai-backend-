"""
Checks on a finished model reply that protect the user experience (2026-10-22).

Self-hosted models tend to (a) copy a worked example from the system prompt almost word for word,
and (b) repeat their own earlier message. Both read as a bot immediately. needs_rewrite() flags
either one so the caller can ask the model again with a short note, instead of sending it.

Matching is on normalised bubbles (lowercase, emoji and punctuation dropped, the "|||" bubble marker
and newlines treated as separators), by near-equality, not substring, and ignores short bubbles
("haan", "arre kya hua") that legitimately repeat.
"""
import difflib
import re

_NON_WORD = re.compile(r"[^\wऀ-ॿ ]+")
_BUBBLE_SPLIT = re.compile(r"\|{2,}|\n+")
_MIN_LEN = 14                 # characters after normalising; shorter bubbles are never flagged
_EXAMPLE_RATIO = 0.82
_HISTORY_RATIO = 0.90
_HISTORY_TURNS = 8


def _norm(text: str) -> str:
    return " ".join(_NON_WORD.sub(" ", text.lower()).split())


def _bubbles(text: str) -> list[str]:
    return [n for part in _BUBBLE_SPLIT.split(text) if len(n := _norm(part)) >= _MIN_LEN]


def _similar(a: str, b: str, ratio: float) -> bool:
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= ratio


def copied_example(reply: str, example_lines: list[str]) -> bool:
    examples = [n for line in example_lines if len(n := _norm(line)) >= _MIN_LEN]
    return any(_similar(b, e, _EXAMPLE_RATIO) for b in _bubbles(reply) for e in examples)


def repeated_reply(reply: str, recent_messages: list[dict]) -> bool:
    past: list[str] = []
    for turn in recent_messages[-_HISTORY_TURNS:]:
        if turn.get("role") != "user":
            past += _bubbles(turn.get("content", ""))
    return any(_similar(b, p, _HISTORY_RATIO) for b in _bubbles(reply) for p in past)


def _opener(text: str) -> str:
    first = _BUBBLE_SPLIT.split(text.strip())[0] if text.strip() else ""
    words = _norm(first).split()
    return words[0] if words else ""


def same_opener(reply: str, recent_messages: list[dict]) -> bool:
    """True when the reply starts with the same word as at least two of the last three avatar replies
    ("hmm, ..." every time reads as a script)."""
    mine = _opener(reply)
    if not mine:
        return False
    past = [_opener(t.get("content", "")) for t in recent_messages if t.get("role") != "user"][-3:]
    return past.count(mine) >= 2


def needs_rewrite(reply: str, example_lines: list[str], recent_messages: list[dict]) -> str | None:
    """Return a short reason ('copied_example' | 'repeated_reply' | 'same_opener') or None when fine."""
    if copied_example(reply, example_lines):
        return "copied_example"
    if repeated_reply(reply, recent_messages):
        return "repeated_reply"
    if same_opener(reply, recent_messages):
        return "same_opener"
    return None


REWRITE_NOTES = {
    "copied_example": "Your last draft was almost identical to one of the sample lines above. Write a "
    "completely new reply to what the user just said, in fresh words.",
    "same_opener": "Your last draft started with the same word as your last few replies. Start differently: "
    "react to the specific thing they said, and do not begin with the same word again.",
    "repeated_reply": "Your last draft repeated something you already said earlier in this chat. Write a "
    "completely new reply to what the user just said, in fresh words.",
}


# An interjection followed by "bhaiya"/"bhai" ("arre bhaiya") calls a romantic partner "brother", which
# breaks the character at once. Only this exact shape is rewritten, so a real mention of a brother
# ("mera bhai") is untouched.
_BHAIYA = re.compile(r"\b(arre|aree|are|oye|hey|haye)(\s+)(?:bhaiya|bhaiyaa|bhai)\b", re.I)


def fix_address(text: str) -> str:
    return _BHAIYA.sub(lambda m: m.group(1) + m.group(2) + "yaar", text)
