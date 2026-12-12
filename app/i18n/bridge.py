"""
Language bridge (2026-10-26): lets a model that writes good Hinglish serve Marathi and Devanagari users.

The reply LLM never writes Marathi. It writes simple Hinglish (its strong language); this module turns
that into what the user should read or hear, with Sarvam's translation / transliteration APIs:

    user Marathi/Devanagari -> understood via an English gloss added to the prompt (understand())
    reply for a Marathi user -> translated to Marathi, Roman for text, native for display, spoken form
                                for voice, with the avatar's gender so first-person forms are right
    reply for a Hindi-Devanagari user -> transliterated from Roman Hinglish to Devanagari

Every call is bounded by a timeout and returns the ORIGINAL text on any failure, so the worst case is
the reply the user would have got without this layer, never an error. Results are cached.

Measured 2026-10-26 (live): Roman->Devanagari transliteration ~0.75 s, short translations ~0.75 s, a
two-bubble Marathi reply ~2.5 s. Mayura answers with polite plural forms ("tumhi", "tumhala"), which a
partner would not use, so informalize_marathi() maps the common ones back to "tu/tula/tujhi".
"""
import asyncio
import logging
import re
from collections import OrderedDict

from app.core.chunking import CHUNK_DELIMITER
from app.core.config import get_settings

logger = logging.getLogger("app.i18n.bridge")

_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿️]+")
_AW = re.compile(r"\baw+w*\b", re.I)          # "aww" comes back from translation as nonsense
_CACHE: OrderedDict[tuple, str] = OrderedDict()
_CACHE_MAX = 512

# Polite plural -> informal singular, Roman and Devanagari. Longest first so prefixes do not win.
_INFORMAL_ROMAN = [
    ("tumchyasobat", "tujhyasobat"), ("tumachyasobat", "tujhyasobat"), ("tumchyakadun", "tujhyakadun"),
    ("tumhala", "tula"), ("tumchya", "tujhya"), ("tumachya", "tujhya"), ("tumchi", "tujhi"), ("tumachi", "tujhi"),
    ("tumcha", "tujha"), ("tumacha", "tujha"), ("tumche", "tujhe"), ("tumache", "tujhe"), ("tumhi", "tu"),
    ("tumhi", "tu"), ("tumhala", "tula"),
]
_INFORMAL_DEV = [
    ("तुमच्यासोबत", "तुझ्यासोबत"), ("तुमच्याकडून", "तुझ्याकडून"), ("तुम्हाला", "तुला"), ("तुमच्या", "तुझ्या"),
    ("तुमची", "तुझी"), ("तुमचा", "तुझा"), ("तुमचे", "तुझे"), ("तुम्ही", "तू"),
]
# Imperatives: polite "-a" -> informal bare stem, only for very common verbs and only as whole words.
_IMPERATIVE_ROMAN = {"sanga": "sang", "kara": "kar", "bagha": "bagh", "bola": "bol", "aika": "aik"}
_IMPERATIVE_DEV = {"सांगा": "सांग", "करा": "कर", "बघा": "बघ", "पहा": "बघ", "बोला": "बोल", "घ्या": "घे", "ऐका": "ऐक"}


def informalize_marathi(text: str) -> str:
    """Swap polite plural address for the informal singular a partner uses ('tumhi' -> 'tu')."""
    out = text
    # any other tumach-/tumch- form (tumachyabaddal, tumachyashi, tumchyasathi ...) -> tujh-
    out = re.sub(r"\btumach(?=\w)", "tujh", out, flags=re.I)
    out = re.sub(r"\btumch(?=\w)", "tujh", out, flags=re.I)
    out = re.sub(r"\bahat\b", "ahes", out, flags=re.I)
    out = re.sub(r"\bhotat\b", "hotas", out, flags=re.I)
    out = re.sub(r"\baahat\b", "aahes", out, flags=re.I)
    out = re.sub(r"तुमच(?=[ऀ-ॿ])", "तुझ", out)
    out = re.sub(r"(?<![ऀ-ॿ])आहात(?![ऀ-ॿ])", "आहेस", out)
    for src, dst in _INFORMAL_ROMAN:
        out = re.sub(rf"\b{src}\b", dst, out, flags=re.I)
    for src, dst in _INFORMAL_DEV:
        out = re.sub(rf"(?<![ऀ-ॿ]){src}(?![ऀ-ॿ])", dst, out)
    for src, dst in _IMPERATIVE_ROMAN.items():
        if src.isascii():
            out = re.sub(rf"\b{src}\b", dst, out, flags=re.I)
    for src, dst in _IMPERATIVE_DEV.items():
        out = re.sub(rf"(?<![ऀ-ॿ]){src}(?![ऀ-ॿ])", dst, out)
    return out


def _split_emoji_tail(bubble: str) -> tuple[str, str]:
    """('hmm bore? 😏') -> ('hmm bore?', ' 😏'); emoji are not sent to the translator."""
    emojis = "".join(_EMOJI.findall(bubble))
    return _EMOJI.sub("", bubble).strip(), (" " + emojis) if emojis else ""


def _cache_get(key):
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    return None


def _cache_put(key, value):
    _CACHE[key] = value
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)


_client = None


def _sarvam():
    global _client
    if _client is None:
        from sarvamai import AsyncSarvamAI

        _client = AsyncSarvamAI(api_subscription_key=get_settings().SARVAM_API_KEY)
    return _client


def enabled() -> bool:
    s = get_settings()
    return bool(s.LANGUAGE_BRIDGE_ENABLED and s.SARVAM_API_KEY)


async def _translate(text: str, target: str, *, gender: str | None, output_script: str, timeout: float) -> str | None:
    key = ("t", text, target, gender, output_script)
    if (hit := _cache_get(key)) is not None:
        return hit
    kwargs = dict(
        input=text, source_language_code="auto", target_language_code=target, model="mayura:v1",
        mode="modern-colloquial", output_script=output_script,
    )
    if gender in ("male", "female"):
        kwargs["speaker_gender"] = gender.capitalize()
    try:
        resp = await asyncio.wait_for(_sarvam().text.translate(**kwargs), timeout)
        out = (resp.translated_text or "").strip()
    except Exception as exc:
        logger.warning("Translate to %s failed (%s: %s), using the original text", target, type(exc).__name__, str(exc)[:100])
        return None
    if out:
        _cache_put(key, out)
    return out or None


async def localize_reply(reply: str, lang: str, *, avatar_gender: str | None, voice: bool = False) -> str:
    """Turn the LLM's Hinglish/English `reply` (bubbles separated by '|||') into the user's language.

    Only Marathi (translated) and Hindi-Devanagari (transliterated) users change anything; everything
    else, and every failure, returns `reply` untouched."""
    from app.i18n.detect import HI_DEV, MR_DEV, MR_ROMAN

    if not enabled() or lang not in (MR_ROMAN, MR_DEV, HI_DEV) or not reply.strip():
        return reply
    timeout = get_settings().LANGUAGE_BRIDGE_TIMEOUT_SECONDS
    bubbles = [b for b in re.split(r"\|{2,}|\n+", reply) if b.strip()]

    async def one(bubble: str) -> str:
        text, tail = _split_emoji_tail(bubble)
        if not text:
            return bubble
        if lang == HI_DEV:
            key = ("x", text)
            out = _cache_get(key)
            if out is None:
                try:
                    r = await asyncio.wait_for(
                        _sarvam().text.transliterate(input=_AW.sub("ohh", text), source_language_code="en-IN", target_language_code="hi-IN"),
                        timeout,
                    )
                    out = (r.transliterated_text or "").strip() or None
                except Exception as exc:
                    logger.warning("Transliterate failed (%s: %s), using the original text", type(exc).__name__, str(exc)[:100])
                    out = None
                if out:
                    _cache_put(key, out)
            return (out + tail) if out else bubble
        script = "spoken-form-in-native" if voice else ("roman" if lang == MR_ROMAN else "fully-native")
        out = await _translate(_AW.sub("ohh", text), "mr-IN", gender=avatar_gender, output_script=script, timeout=timeout)
        return (informalize_marathi(out) + tail) if out else bubble

    done = await asyncio.gather(*[one(b) for b in bubbles])
    return CHUNK_DELIMITER.join(d.strip() for d in done)


async def understand(text: str, lang: str) -> str | None:
    """English meaning of a Marathi/Devanagari user message, for the reply model to read alongside the
    original. None when not needed or on failure."""
    from app.i18n.detect import HI_DEV, MR_DEV, MR_ROMAN

    if not enabled() or lang not in (MR_ROMAN, MR_DEV, HI_DEV) or not text.strip():
        return None
    key = ("u", text)
    if (hit := _cache_get(key)) is not None:
        return hit
    src = "hi-IN" if lang == HI_DEV else "mr-IN"
    try:
        r = await asyncio.wait_for(
            _sarvam().text.translate(
                input=text, source_language_code=src, target_language_code="en-IN", model="mayura:v1", mode="modern-colloquial"
            ),
            get_settings().LANGUAGE_BRIDGE_TIMEOUT_SECONDS,
        )
        out = (r.translated_text or "").strip() or None
    except Exception as exc:
        logger.warning("Gloss failed (%s: %s)", type(exc).__name__, str(exc)[:100])
        return None
    if out:
        _cache_put(key, out)
    return out


MARATHI_PIVOT_NOTE = (
    "## Language for this reply\n\n"
    "The user is writing Marathi. Do NOT write Marathi yourself. Write your reply in simple, natural "
    "Hinglish (Roman letters), using \"tu\" and \"tera\" with them. Keep sentences short and plain, no "
    "idioms, wordplay or English slang that would not translate (say \"arre\" or \"hmm\", never \"aww\"). "
    "The app translates your reply into Marathi automatically. Keep your usual personality and format.\n\n"
    "- React to the specific thing they named (the food, the exam, the festival, the person) instead of "
    "a generic reply — naming it back shows you were listening.\n"
    "- Ask ONE concrete follow-up question, never stack more than one.\n"
    "- If they sound upset, lonely or stressed, stay warm and present first — do not jump straight to "
    "generic advice like \"take a break\" before acknowledging how they feel.\n"
    "- If they ask for anything explicit/sexual, do not write it and do not give a flat refusal either: "
    "warmly say that's not something you'll do, name what you ARE happy to talk about instead (feelings, "
    "company, their day, memories), and ask what they'd actually like — stay in character throughout."
)
MARATHI_PIVOT_NOTE_VOICE = (
    "## Language for this reply\n\n"
    "The user is speaking Marathi. Do NOT write Marathi yourself. Write your reply in simple, natural "
    "spoken Hindi in Devanagari, using \"तू\" with them, in short plain sentences with no idioms or slang "
    "that would not translate. The app translates it into spoken Marathi automatically.\n\n"
    "- React to the specific thing they named, then ask ONE concrete follow-up question.\n"
    "- On emotional or upset moments, stay warm and present before any advice.\n"
    "- If they ask for anything explicit, warmly decline in character and redirect — never a flat refusal."
)

# A real India crisis helpline, hard-coded and appended verbatim to the reply's bubbles — never left
# to the model to invent or to translation fidelity to preserve correctly. Marathi only for now (not
# Hindi/English): see MARATHI_PIVOT_NOTE's crisis-handling scope decision, 2026-11-30. Wording adapted
# from the golden dataset (marathi_companion_sample.jsonl, "emotional" category).
MARATHI_CRISIS_LINE = (
    "कृपया आत्ता एखाद्या विश्वासू व्यक्तीला फोन कर किंवा जवळ बोलावून घे. भारतात तुला Tele-MANAS "
    "(14416) वर मोफत आणि गुप्त बोलता येईल, २४ तास उपलब्ध आहे."
)


def with_crisis_line(reply: str) -> str:
    """Append MARATHI_CRISIS_LINE as one more bubble. Called AFTER localize_reply() — this exact
    Devanagari text ships verbatim regardless of what translation did to the rest of the reply, so a
    real-world helpline number is never at the mercy of a mistranslation or a model hallucination."""
    return reply + CHUNK_DELIMITER + MARATHI_CRISIS_LINE
HINDI_DEV_NOTE = (
    "## Language for this reply\n\n"
    "The user writes Hindi in Devanagari. Reply in your normal Roman-letter Hinglish. The app converts "
    "it to Devanagari automatically."
)


def understanding_note(gloss: str, original: str) -> str:
    return (
        "## What the user's latest message means\n\n"
        f'They wrote: "{original}"\nIn English that is: "{gloss}"\n'
        "Reply to that meaning, not to a literal reading of the original spelling."
    )


async def to_pivot(text: str) -> str:
    """A Marathi message from the chat history as simple Hinglish, so the reply model is not shown its
    own earlier replies in a language it writes badly (it copied their mistakes). Cached, so each
    message is translated once. Returns the original on failure."""
    key = ("p", text)
    if (hit := _cache_get(key)) is not None:
        return hit
    parts = [p for p in re.split(r"\|{2,}|\n+", text) if p.strip()]

    async def one(part: str) -> str:
        body, tail = _split_emoji_tail(part)
        if not body:
            return part
        try:
            r = await asyncio.wait_for(
                _sarvam().text.translate(
                    input=body, source_language_code="mr-IN", target_language_code="hi-IN", model="mayura:v1",
                    mode="code-mixed", output_script="roman",
                ),
                get_settings().LANGUAGE_BRIDGE_TIMEOUT_SECONDS,
            )
            return ((r.translated_text or "").strip() or body) + tail
        except Exception:
            return part

    out = " ".join(await asyncio.gather(*[one(p) for p in parts])) or text
    _cache_put(key, out)
    return out
