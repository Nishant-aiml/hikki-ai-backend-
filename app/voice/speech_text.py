"""Text layer between the voice LLM and Sarvam TTS (2026-11-30).

Sarvam reads plain text only. It has no emotion tags, and anything in brackets is spoken aloud
(checked live: "[excited]" came out as the word "Excited", "<laugh>" as "less than laugh greater
than"). So the feeling can only come from the words, the punctuation, and the pace/pitch/loudness
picked from the leading [emotion] tag. This module prepares what the local model writes, with plain
rules and no second model call (the Pod has no time to spare).

It never rewrites a word. Rules that did (verb gender, Roman Hindi to Devanagari, dropping repeated
openers) were removed on 2026-12-01: they changed correct Hinglish ("गलती हो गई" became "गलते हो
गई"). What it does: strip tags and stage directions, tidy punctuation, group sentences, pause
between them, choose which ones are spoken, and calm the tone when the caller sounds low.

Measured on bulbul:v4-flash, 3 renders each: "?" raises pitch about 20%, "..." and "," add pauses,
an opener like "अरे वाह!" adds the most pitch movement, and "!" on its own changes little.
Switch off with VOICE_SPEECH_LAYER=false.
"""
import re

_BRACKETED = re.compile(r"\[[^\]\n]*\]|<[^>\n]*>")
_ASTERISKED = re.compile(r"\*+([^*\n]+)\*+")
_PARENTHESISED = re.compile(r"\(([^)\n]*)\)")
# Inside asterisks or parentheses: a stage direction is dropped, anything else is real text and stays.
_STAGE_WORDS = re.compile(
    r"\b(laugh|laughs|laughing|giggles?|chuckles?|sighs?|smiles?|smiling|winks?|pauses?|whispers?|hugs?|kiss(es)?|blushes)\b"
    r"|हँस|हंस|मुस्कुरा|आह भर",
    re.IGNORECASE,
)
_MARKUP = re.compile(r"[*_#`~]+")
# A dash or semicolon between words becomes a comma. Between numbers ("5-6 बजे") it is left alone.
_DASH_OR_SEMICOLON = re.compile(r"(?<![\d\s])\s*[—–;]\s*(?!\d)|(?<=[^\d\s])\s+-\s+(?=[^\d\s])")
_ELLIPSIS = re.compile(r"…|\.{2,}")
_DEVANAGARI = re.compile("[ऀ-ॿ]")


def prepare_for_speech(text: str) -> str:
    """One chunk of the model's reply with nothing in it the voice would read out wrongly."""
    text = _BRACKETED.sub(" ", text)
    text = _ASTERISKED.sub(lambda m: " " if _STAGE_WORDS.search(m.group(1)) else m.group(1), text)
    text = _PARENTHESISED.sub(lambda m: " " if _STAGE_WORDS.search(m.group(1)) else m.group(0), text)
    text = _MARKUP.sub("", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # A line break carries no pause once the text is joined, so give an unfinished line an ending.
    for i, line in enumerate(lines[:-1]):
        if line[-1] not in ".!?।…,":
            lines[i] = line + ("।" if _DEVANAGARI.match(line[-1]) else ".")
    text = " ".join(lines)
    text = _DASH_OR_SEMICOLON.sub(", ", text)
    text = _ELLIPSIS.sub("...", text)
    text = re.sub(r"\.\.\.(?=[^\s.!?,।])", "... ", text)      # "अरे...क्या" is read as one odd word
    text = re.sub(r"[!?]*\?[!?]*", "?", text)                 # "?!" -> "?": the rising pitch matters most
    text = re.sub(r"!{2,}", "!", text)
    return " ".join(text.split()).lstrip(",.!?। ")


# ---------------- chunking ----------------
# A sentence ends at . ! ? or the danda, but NOT at "...": that is a pause inside a thought.
_BOUNDARY = re.compile(r"(?<=[.!?।])(?<!\.\.)\s+")
_WORD_SPLIT = re.compile(r"\s+|\.{2,}|…")
MIN_CHUNK_WORDS = 5


def _words(text: str) -> int:
    return sum(1 for w in _WORD_SPLIT.split(text) if any(c.isalnum() for c in w))


def speech_chunks(buffer: str, final: bool) -> tuple[list[str], str]:
    """Like a sentence split, but a short opener ("अरे वाह!", "क्या!") stays with the sentence after
    it. Spoken on its own it sounds flat, and it used up one of the reply's sentence slots, so the
    real answer was cut off. Same contract as sarvam_session._sentence_chunks."""
    parts = _BOUNDARY.split(buffer)
    complete, tail = (parts, "") if final else (parts[:-1], parts[-1])
    chunks: list[str] = []
    pending: list[str] = []
    for part in complete:
        if not part.strip():
            continue
        pending.append(part.strip())
        if _words(" ".join(pending)) >= MIN_CHUNK_WORDS:
            chunks.append(" ".join(pending))
            pending = []
    if final:
        return chunks + ([" ".join(pending)] if pending else []), ""
    return chunks, " ".join(pending + [tail])


class SpokenPicker:
    """Which chunks of a reply are spoken: sentences up to the cap while the reply stays short, plus the
    question that hands the turn back. A plain cap spoke a filler sentence and dropped the question."""

    PATIENCE_WORDS = 20      # stop waiting for a question after this much text that will not be spoken

    def __init__(self, max_chunks: int, max_words: int = 28) -> None:
        self.max_chunks, self.max_words = max_chunks, max_words
        self.count = self.words = self.waited = 0
        self.held: str | None = None

    def offer(self, chunk: str) -> tuple[list[str], bool]:
        """(chunks to speak now, whether the reply is complete)."""
        if not self.max_chunks:
            return [chunk], False
        if self.count == 0:
            self._take(chunk)
            return [chunk], self.max_chunks == 1 or self.words >= self.max_words
        question = "?" in chunk
        allow_stop_on_q = question and (self.max_chunks <= 4 or self.count >= 4 or self.words >= 45)
        # Up to the cap, a sentence that keeps the reply short is spoken: it is usually the answer.
        if self.count < self.max_chunks and self.words + _words(chunk) <= self.max_words:
            self.held = None
            self._take(chunk)
            return [chunk], allow_stop_on_q
        if question and self.max_chunks > 1:       # the question gets in even past the cap
            self.held = None
            self._take(chunk)
            return [chunk], True
        if self.held is None and self.count < self.max_chunks:
            self.held = chunk
        else:
            self.waited += _words(chunk)
        if self.waited >= self.PATIENCE_WORDS:
            return self.finish(), True
        return [], False

    def finish(self) -> list[str]:
        """No question came: the sentence that was waiting is spoken after all."""
        if self.held is None or self.count >= self.max_chunks:
            return []
        chunk, self.held = self.held, None
        self._take(chunk)
        return [chunk]

    def _take(self, chunk: str) -> None:
        self.count += 1
        self.words += _words(chunk)


# ---------------- tone ----------------
_LIVELY = {"playful", "teasing", "excited"}
# Words that mean the caller is having a bad time (Hindi/Marathi stems, then English and Roman Hindi).
_LOW_STEMS = (
    "उदास", "दुख", "दुःख", "रोना", "रोने", "रोया", "रोई", "खराब", "डाँट", "डांट", "डर", "थक", "परेशान", "अकेल",
    "टेंशन", "तनाव", "बीमार", "दर्द", "बुखार", "फेल", "ब्रेकअप", "वाईट", "भीती", "त्रास", "आजार", "एकट", "रड",
)
_LOW_WORDS = {
    "sad", "upset", "tired", "scared", "afraid", "hurt", "sick", "failed", "breakup", "stressed", "stress",
    "anxious", "worried", "lonely", "alone", "scolded", "crying", "depressed", "overwhelmed", "exhausted",
    "hopeless", "miserable", "heartbroken", "frustrated", "angry", "irritated", "annoyed", "unfair", "lost",
    "udaas", "dukhi", "darr", "thak", "thaka", "thaki", "pareshan", "tension", "bimar", "dard", "kharab",
    "daant", "daanta", "akela", "akeli", "gussa", "ro", "rona", "rone", "roya", "royi",
}


def caller_sounds_low(user_text: str) -> bool:
    text = user_text.lower().replace("़", "")      # nukta: ख़राब and खराब are the same word
    tokens = re.findall(r"[a-z]+|[ऀ-ॿ]+", text)
    return any(t in _LOW_WORDS or t.startswith(_LOW_STEMS) for t in tokens)


def detect_emotion_hint(user_text: str) -> str | None:
    """Readable emotional-context cue so the model responds with human empathy instead of hype."""
    low = user_text.lower().replace("़", "")
    tokens = set(re.findall(r"[a-z]+|[ऀ-ॿ]+", low))
    if any(w in tokens for w in ("angry", "frustrated", "irritated", "annoyed", "unfair", "gussa")) or "चिल्ला" in low or "डाँट" in low or "डांट" in low:
        return "The caller sounds frustrated or hurt — stay calm, take their side gently, listen first, no forced jokes."
    if any(w in tokens for w in ("sad", "lonely", "alone", "breakup", "crying", "depressed", "heartbroken", "udaas", "dukhi", "akela", "akeli", "rona")) or caller_sounds_low(user_text):
        return "The caller sounds low, overwhelmed, or hurting — soften completely, validate their feelings gently like a close human, and skip high-energy banter."
    if any(w in tokens for w in ("miss", "love", "pyar", "yaad")) and len(tokens) <= 12:
        return "The caller is sharing warmth or closeness — speak softly and intimately, unhurried."
    return None


def tune_emotion(emotion: str | None, user_text: str) -> str | None:
    """Match voice prosody to the user's emotional state."""
    if caller_sounds_low(user_text):
        if emotion in _LIVELY or emotion is None:
            return "warm"
        return emotion
    if emotion == "excited" and len(user_text.split()) <= 6 and not any(
        w in user_text.lower() for w in ("won", "job", "promoted", "passed", "good news", "mil gaya", "jeeta", "congrats", "celebrate", "birthday")
    ):
        return "warm"
    return emotion


def pause_pcm(sample_rate: int, milliseconds: int = 250) -> bytes:
    """Silence between two separately rendered sentences. Each render starts and ends tight, so
    played back to back they run into each other; one-piece speech pauses 0.3 to 0.5 s here."""
    return b"\x00\x00" * (sample_rate * milliseconds // 1000)
