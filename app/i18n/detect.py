"""
Language and script detection for the user's messages (2026-10-26).

classify() puts one message into one of:
    en        plain English
    hinglish  Hindi/Hinglish in Roman letters (the default; also anything ambiguous)
    hi_dev    Hindi in Devanagari
    mr_roman  Marathi in Roman letters
    mr_dev    Marathi in Devanagari
    unknown   nothing to go on (emoji only, one word)

conversation_lang() adds memory: an ambiguous message ("hmm", a single emoji) inherits the language of
the user's recent messages instead of snapping back to the default, so a Marathi chat stays Marathi.

Heuristic word lists, deliberately conservative: a miss means "hinglish" (what the app already did),
never a confident wrong answer. language_cue() is the older one-line prompt cue for English/Devanagari/
Marathi; the full pipeline in app/i18n/bridge.py supersedes it for Marathi and Devanagari.

LLM-judged detection (2026-11-30): the word lists above are brittle — new vocabulary they don't know
about silently falls through as a miss, and conversation_lang() is what decides whether a turn even
reaches the Marathi bridge, so a miss there means the whole dataset-grounding work in bridge.py never
engages for that turn. detect_language_llm() asks the side-call model (client_for_side_call — the same
small/fast-model path grade_engagement.py and detect_image_intent.py already use) to judge THIS turn's
language directly instead of pattern-matching it. The word lists are not deleted: they still classify
`recent_messages` for the Marathi-stickiness check below (cheap, called on history, not worth an LLM
call per message), and they're the fallback conversation_lang() uses when the LLM call is disabled,
times out, or errors. Every turn where the LLM's answer disagrees with the word-list guess is logged
via the "app.i18n.detect.review" logger — a human-reviewable log, not automated retraining (this app
has no training pipeline or vector store to retrain against); reviewing that log is how the word lists
above should keep improving over time.
"""
import asyncio
import logging
import re
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

logger = logging.getLogger("app.i18n.detect")
review_logger = logging.getLogger("app.i18n.detect.review")

EN, HINGLISH, HI_DEV, MR_ROMAN, MR_DEV, UNKNOWN = "en", "hinglish", "hi_dev", "mr_roman", "mr_dev", "unknown"

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_WORD = re.compile(r"[a-z']+")
_DEV_WORD = re.compile(r"[ऀ-ॿ]+")

_ENGLISH = frozenset(
    "i you the is are was were what how why when where who my me your we it this that can't cant don't dont "
    "do does did have has had will would could should and or but not no yes please just so with for to of "
    "in on at about miss love want need think know tell feel like really very good morning night sleep "
    "tired work day today tomorrow doing going come here there honestly someone talk tonight closer "
    "hear voice boring hey hello hi yeah sure okay fine thanks thank busy free home later soon always "
    "never maybe waiting listening talking dinner coffee movie music happy alone bored sorry name friend".split()
)
_HINGLISH_ROMAN = frozenset(
    "hai hain ho kya kyun kaise nahi nhi mujhe tumhe tum tu yaar mera meri tera teri main mai bahut "
    "bohot accha acha achha haan kal aaj raha rahi rha rhi kar karo karna chal bata batao ab abhi kuch "
    "toh na bhi aur lekin par kyunki hoon hun tumhare tumhari hum humne bol bolo kaisi kaisa".split()
)
# Roman Marathi. Words shared with Hindi (nahi, kya, kal) are deliberately left out: they prove nothing.
_MARATHI_ROMAN = frozenset(
    "aahe aahes aahet aahot ahe ahes kay kasa kashi kase mala mla tula tuza tujha tujhi tuzi tumhi "
    "khup khoop majha majhi maza mazi mazya kuthe karto karte kartos karshil karaycha jaycha zala zhala "
    "aani ani nako hoy ata atta udya kalla kantala kantalaa aalay aalo aale aathvan yetey yet suchat "
    "ghari bhau sang sangu sobat sobhat ayushya mhanun mhane hotay hota hotis navhta dista disat "
    "avadto avadte avadta pahije pahijet bolaycha bolayla tyala tila tyanchi lagna "
    # Added 2026-11-30 from the golden Marathi dataset (marathi_companion_sample.jsonl): mined for
    # words that are Marathi-distinctive, not shared with the Hindi list above. "bore" (a plain
    # English/Hinglish loanword, "so bore today") and "trase"/"trasdayak" (त्रास is shared
    # Hindi/Marathi Sanskrit-origin vocabulary, not Marathi-exclusive) were cut 2026-12-01 after
    # testing showed them misclassifying plain Hinglish as Marathi — same mistake this list's own
    # comment above already warns against.
    "mhanje vatatay vatla vatte chhan navhte zoplo zoplis aikato aikte radaycha "
    "radavasa aaicha ekatach".split()
)
_MARATHI_DEV = re.compile(
    "(आहे|आहेस|आहात|काय|मला|तुला|खूप|माझा|माझी|माझे|तुझा|तुझी|तुझे|कसा|कशी|आणि|नाही|आठवण|येतेय|येते|"
    "करतेयस|करतोय|करतेय|थकलोय|जेवलीस|आलो|आलोय|होतं|होतो|होती|सांग|बोल|मी |"
    # Added 2026-11-30 from the golden dataset — Marathi-distinctive vs Hindi (हुआ/हुई, लगता/लगती,
    # अच्छा): झालं/झाली/झाला ("हुआ" equiv), वाटतंय/वाटलं/वाटते ("लगता" equiv), छान ("अच्छा" equiv),
    # म्हणजे ("मतलब" equiv), and three Devanagari-only words whose Roman form was already listed above.
    "झालं|झाली|झाला|वाटतंय|वाटलं|वाटते|छान|म्हणजे|पाहिजे|कंटाळा|सोबत|असं)"
)
_HINDI_DEV = re.compile("(है|हैं|क्या|मुझे|तुम|बहुत|नहीं|मेरा|मेरी|आज|कल|हाँ|और|कहाँ|रहा|रही|तुम्हारी|महसूस)")


def _marathi_dev_score(text: str) -> tuple[int, int]:
    return len(_MARATHI_DEV.findall(text)), len(_HINDI_DEV.findall(text))


def classify(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return UNKNOWN
    letters = len(re.findall(r"[A-Za-zऀ-ॿ]", text))
    if not letters:
        return UNKNOWN
    if len(_DEVANAGARI.findall(text)) / letters > 0.4:
        mr, hi = _marathi_dev_score(text)
        return MR_DEV if mr > hi else HI_DEV
    words = _WORD.findall(text.lower())
    if not words:
        return UNKNOWN
    mr = sum(w in _MARATHI_ROMAN for w in words)
    hi = sum(w in _HINGLISH_ROMAN for w in words)
    en = sum(w in _ENGLISH for w in words)
    # Marathi words mixed with English ("today was so boring yaar, mala kahi suchat nahi") still count.
    if mr >= 2 or (mr >= 1 and mr >= hi and hi == 0 and len(words) <= 6):
        return MR_ROMAN if mr >= hi else HINGLISH
    if en >= 2 and hi == 0 and mr == 0 and en >= len(words) * 0.5:
        return EN
    if len(words) <= 1 and hi == 0 and mr == 0 and en == 0:
        return UNKNOWN
    return HINGLISH


# A Marathi speaker who says one Hindi word is still speaking Marathi, and a short message that happens
# to read as Hindi must not flip the whole call (QA, 2026-10-31). Marathi therefore sticks through the
# next two non-Marathi messages unless one of them is a clear, full switch to another language.
_MARATHI_GRACE_TURNS = 2


def _clear_switch(message: str, own: str) -> bool:
    """True when `message` is a full sentence in another language, not a short phrase with a stray word."""
    if own == EN:
        words = _WORD.findall(message.lower())
        return len(words) >= 5
    if own == HI_DEV:
        return len(_DEV_WORD.findall(message)) >= 5 and _marathi_dev_score(message)[0] == 0
    if own == HINGLISH:
        words = _WORD.findall(message.lower())
        hi = sum(w in _HINGLISH_ROMAN for w in words)
        mr = sum(w in _MARATHI_ROMAN for w in words)
        return len(words) >= 5 and hi >= 3 and mr == 0
    return False


_LLM_LANGUAGE_PROMPT = """
You are judging ONLY the language and script of one short chat message. You are not replying to it
and not judging anything else about it.

Pick exactly one `language`:
- "en": plain English.
- "hinglish": Hindi, or a Hindi/English mix, written in Roman (Latin) letters.
- "hi_dev": Hindi written in Devanagari script.
- "mr_roman": Marathi written in Roman (Latin) letters. Marathi is its own language, not a Hindi
  dialect — words like "kantala", "zala", "mala", "tula", "aahe" are Marathi, not Hindi, even though
  both are written in Roman letters. Judge the actual words, don't default to Hinglish because it's
  the more common case.
- "mr_dev": Marathi written in Devanagari script.
- "unknown": too short or ambiguous to tell (a single emoji, "hmm", one bare word).

Judge the message's own words only — not what language the conversation has used before it.
"""


class LanguageJudgment(BaseModel):
    language: Literal[EN, HINGLISH, HI_DEV, MR_ROMAN, MR_DEV, UNKNOWN] = Field(  # type: ignore[valid-type]
        description="The one language/script label that best fits the message."
    )


def _zero_usage():
    from app.llm.client import TokenUsage

    return TokenUsage()


async def detect_language_llm(text: str, *, private: bool = False):
    """LLM judgment of `text`'s language, as (label, TokenUsage) — label is None when the feature is
    off, the text is empty, or the call fails/times out, in which case classify()'s word-list guess
    is what conversation_lang() falls back to. See LANGUAGE_DETECT_LLM_ENABLED in app/core/config.py."""
    from app.core.config import get_settings
    from app.llm.client import TokenUsage, client_for_side_call

    settings = get_settings()
    zero = TokenUsage()
    if not settings.LANGUAGE_DETECT_LLM_ENABLED or not text.strip():
        return None, zero
    try:
        client = client_for_side_call(private)
        messages = [SystemMessage(content=_LLM_LANGUAGE_PROMPT), HumanMessage(content=f"Message: {text}")]
        judgment, usage = await asyncio.wait_for(
            client.agenerate_structured(messages, LanguageJudgment),
            settings.LANGUAGE_DETECT_LLM_TIMEOUT_SECONDS,
        )
        return judgment.language, usage
    except Exception as exc:
        logger.warning(
            "Language-detect LLM call failed (%s: %s); falling back to the word-list guess",
            type(exc).__name__, str(exc)[:100],
        )
        return None, zero


_SHORT_FILLERS = frozenset(
    "ok okay hmm hmmm hm haan ha accha achha अच्छा ji जी yeah yes no nah nice sure right really".split()
)


async def conversation_lang(
    user_message: str, recent_messages: list[dict] | None = None, *, private: bool = False, use_llm: bool = True
):
    """Language for THIS turn, as (lang, TokenUsage). The turn's own language is LLM-judged (see
    detect_language_llm above); when that's unavailable, falls back to the word-list classify(). When
    neither carries a signal, inherits the recent user messages' most common language, else hinglish.
    Marathi is sticky: see _MARATHI_GRACE_TURNS. `recent_messages` itself is still classified with the
    cheap word lists (only used for stickiness, not worth an LLM call per history message).

    `use_llm=False` (app/voice/sarvam_session.py passes this) skips detect_language_llm entirely,
    word-list-only, no await, no timeout. Found by a peer session's review, 2026-11-30: this call
    is awaited serially before the voice turn's reply LLM even starts, so with
    LANGUAGE_DETECT_LLM_ENABLED on it could add up to LANGUAGE_DETECT_LLM_TIMEOUT_SECONDS to
    first-audio latency — this app has repeatedly treated shaving voice latency as a priority
    (see thinking_budget=0 and VOICE_STREAM_SENTENCES in app/voice/sarvam_session.py's own
    history), so voice keeps the instant word-list guess rather than trading latency for the
    LLM's better accuracy; text chat (app/graph/nodes/generate_response.py) is not latency-bound
    the same way and still gets the LLM judgment when the setting is on."""
    own_regex = classify(user_message)
    words_low = (user_message or "").strip().lower().split()
    llm_lang, usage = await detect_language_llm(user_message, private=private) if use_llm else (None, _zero_usage())
    own = llm_lang if llm_lang and llm_lang != UNKNOWN else own_regex
    if llm_lang and llm_lang != own_regex:
        review_logger.warning(
            "Language-detect disagreement: regex=%s llm=%s text=%r", own_regex, llm_lang, user_message[:200]
        )

    prior = [classify(m.get("content", "")) for m in (recent_messages or []) if m.get("role") == "user"]
    prior = [r for r in prior if r != UNKNOWN]
    # Short ambiguous acknowledgements ("ok", "haan", "yeah") must not flip an established language.
    if words_low and len(words_low) <= 2 and all(w.strip(".,!?") in _SHORT_FILLERS for w in words_low) and prior:
        return prior[-1], usage
    if own == UNKNOWN:
        recent = prior[-4:]
        if not recent:
            return HINGLISH, usage
        return max(set(recent), key=recent.count), usage
    if is_marathi(own):
        return own, usage
    recent_marathi = [r for r in prior[-_MARATHI_GRACE_TURNS:] if is_marathi(r)]
    if recent_marathi and not _clear_switch(user_message, own):
        return recent_marathi[-1], usage
    return own, usage


def is_marathi(lang: str) -> bool:
    return lang in (MR_ROMAN, MR_DEV)


def language_cue(text: str, resolved_lang: str | None = None) -> str | None:
    """One-line instruction about the reply language for this turn.

    When called with `resolved_lang=None` (legacy one-message helper), returns the English cue only;
    when called with `resolved_lang` from conversation_lang(), locks English OR Hinglish cleanly.
    """
    if resolved_lang is None:
        return (
            "The user's latest message is plain English. Reply STRICTLY in natural English only "
            "(do NOT switch to Hindi or Hinglish), still short and warm."
            if classify(text) == EN
            else None
        )
    if resolved_lang == EN:
        return (
            "The user is speaking in plain English. Reply STRICTLY in natural English only "
            "(do NOT switch to Hindi or Hinglish), still short and warm."
        )
    if resolved_lang == HINGLISH:
        return (
            "The user is speaking in Hinglish (Roman script). Reply in casual Roman Hinglish "
            "(do NOT switch to pure English or Devanagari)."
        )
    return None
