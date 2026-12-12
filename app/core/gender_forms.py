"""
Deterministic guard for the avatar's OWN grammatical gender in Hindi/Hinglish replies.

Hindi verbs, participles and adjectives agree with the speaker's gender ("main karta hoon" is a man,
"main karti hoon" is a woman). Self-hosted models regularly slip, a female avatar writing "kya karta
hoon main" or "poochta" (found live 2026-10-22 on Mistral Small 3.2). Prompting alone does not stop
that, so every reply is also run through fix_gender_forms(), which rewrites the unambiguous
first-person patterns to the avatar's gender, in Roman and Devanagari script:

  * participle + first-person copula   "karta hoon" / "kar raha hoon" / "gaya hoon" / "करता हूँ"
  * first-person future                "karunga" / "जाऊँगा"
  * first-person past after "main"     "main busy tha" / "main soch raha tha" / "मैं व्यस्त था"

Deliberately NOT touched: anything addressed to the user ("tu kar raha hai"), third-person text, and
words that merely look similar (the avatar's own name, a few common nouns ending in -ta/-ti).
"other" gender returns the text unchanged. The rewrite is conservative on purpose: a missed slip is
a small flaw, a wrong rewrite is a new one.

Marathi has different verb morphology and runs on different text (the final, translated reply, not
this module's Hinglish draft) — see fix_marathi_gender_forms() further down.
"""
import re

_W = r"[\w\u0900-\u0963\u0966-\u097f]"  # word chars incl. Devanagari letters/matras, EXCLUDING danda ।/॥ (\u0964/\u0965)
_B = rf"(?<!{_W})"
_E = rf"(?!{_W})"
_COP_R = r"(?:hoon|hun|hu)"
_COP_D = r"(?:हूँ|हूं|हुँ|हु)"
_MAIN = r"(?:main|mai|मैं|मै)"

# masculine -> feminine participles that appear right before a first-person copula
_PART_R = {
    "gaya": "gayi", "aaya": "aayi", "hua": "hui", "laga": "lagi", "soya": "soyi", "khoya": "khoyi",
    "pada": "padi", "baitha": "baithi", "ruka": "ruki", "thaka": "thaki", "jaga": "jagi", "phasa": "phasi",
}
_PART_D_M2F = {
    "गया": "गयी", "आया": "आयी", "हुआ": "हुई", "लगा": "लगी", "सोया": "सोयी", "खोया": "खोयी",
    "बैठा": "बैठी", "रुका": "रुकी", "थका": "थकी", "जगा": "जगी", "फंसा": "फंसी",
    "पड़ा": "पड़ी", "बना": "बनी", "खड़ा": "खड़ी", "चला": "चली", "निकला": "निकली", "पहुँचा": "पहुँची",
}
_PART_D_F2M = {
    "गयी": "गया", "गई": "गया", "आयी": "आया", "आई": "आया", "हुई": "हुआ", "लगी": "लगा",
    "सोयी": "सोया", "सोई": "सोया", "खोयी": "खोया", "खोई": "खोया", "बैठी": "बैठा",
    "रुकी": "रुका", "थकी": "थका", "जगी": "जगा", "फंसी": "फंसा", "पड़ी": "पड़ा",
    "बनी": "बना", "खड़ी": "खड़ा", "चली": "चला", "निकली": "निकला", "पहुँची": "पहुँचा",
}

# words that end in -ta / -ti before "hoon" without being a verb form (nouns, common names)
_SKIP_FEM_TARGET = {"kavita", "anita", "sunita", "geeta", "sangeeta", "rita", "sita", "neeta", "amita", "babita"}
_SKIP_MASC_TARGET = {"shakti", "bhakti", "mukti", "jyoti", "kirti", "priti", "preeti", "sampatti"}


def _invert(d: dict[str, str]) -> dict[str, str]:
    return {v: k for k, v in d.items()}


def _rules(to_female: bool, skip: set[str]):
    """Build (pattern, replacement-callback) rules for one direction."""
    if to_female:
        ta, ti, raha, rahi, unga, ungi, tha, thi = "ta", "ti", "raha", "rahi", "unga", "ungi", "tha", "thi"
        part_r, part_d = _PART_R, _PART_D_M2F
        d_ta, d_ti, d_raha, d_rahi, d_tha, d_thi = "ता", "ती", "रहा", "रही", "था", "थी"
        d_future_from, d_future_to = "गा", "गी"
        skip_set = _SKIP_FEM_TARGET | skip
    else:
        ta, ti, raha, rahi, unga, ungi, tha, thi = "ti", "ta", "rahi", "raha", "ungi", "unga", "thi", "tha"
        part_r, part_d = _invert(_PART_R), _PART_D_F2M
        d_ta, d_ti, d_raha, d_rahi, d_tha, d_thi = "ती", "ता", "रही", "रहा", "थी", "था"
        d_future_from, d_future_to = "गी", "गा"
        skip_set = _SKIP_MASC_TARGET | skip
        # in the male direction the "source" forms are the feminine ones; names above are the skip list
    rules = []

    def suffix_rule(src: str, dst: str, cop: str, skip_words: set[str]):
        pat = re.compile(rf"{_B}({_W}+?)({src})(\s+{cop}){_E}")

        def repl(m: re.Match) -> str:
            if (m.group(1) + m.group(2)).lower() in skip_words:
                return m.group(0)
            return m.group(1) + dst + m.group(3)

        rules.append((pat, repl))

    suffix_rule(ta, ti, _COP_R, skip_set)
    suffix_rule(d_ta, d_ti, _COP_D, set())
    # "raha hoon" / "rha hoon" (the word before is the verb stem, left alone)
    rules.append((re.compile(rf"{_B}({raha}|{'rha' if to_female else 'rhi'})(\s+{_COP_R}){_E}"),
                  lambda m: (rahi if m.group(1) == raha else ("rhi" if to_female else "rha")) + m.group(2)))
    rules.append((re.compile(rf"{_B}({d_raha})(\s+{_COP_D}){_E}"), lambda m: d_rahi + m.group(2)))
    # explicit participles before the copula
    for src, dst in part_r.items():
        rules.append((re.compile(rf"{_B}{src}(\s+{_COP_R}){_E}"), lambda m, dst=dst: dst + m.group(1)))
    for src, dst in part_d.items():
        rules.append((re.compile(rf"{_B}{src}(\s+{_COP_D}){_E}"), lambda m, dst=dst: dst + m.group(1)))
    # first-person future: karunga/jaunga/dunga -> ...ungi
    rules.append((re.compile(rf"{_B}({_W}*?){unga}{_E}"), lambda m: m.group(1) + ungi))
    rules.append((re.compile(rf"({'ूँ|ूं|ऊँ|ऊं|ुँ|ुं' if to_female else 'ूँ|ूं|ऊँ|ऊं|ुँ|ुं'}){d_future_from}{_E}"),
                  lambda m: m.group(1) + d_future_to))

    # "main <up to 6 words> tha/raha": past/continuous after an explicit first-person subject
    span = re.compile(rf"{_B}({_MAIN})((?:[ \t]+{_W}+){{0,6}}?)([ \t]+)({raha}|rha|rhi|{tha}|{d_raha}|{d_tha})((?:[ \t]+(?:{tha}|{d_tha}))?){_E}")
    word_map = {raha: rahi, tha: thi, d_raha: d_rahi, d_tha: d_thi, ("rha" if to_female else "rhi"): ("rhi" if to_female else "rha")}

    def span_repl(m: re.Match) -> str:
        words = m.group(2)

        def fix_word(w: re.Match) -> str:
            full = w.group(0)
            low = full.lower()
            if full in part_d:
                return part_d[full]
            if low in part_r:
                return part_r[low]
            for suf, dst in ((ta, ti), (d_ta, d_ti)):
                if full.endswith(suf) and low not in skip_set:
                    return full[: -len(suf)] + dst
            return full

        words = re.sub(rf"{_W}+", fix_word, words)
        tail = m.group(5)
        tail = (tail[: len(tail) - len(tail.lstrip())] + word_map.get(tail.strip(), tail.strip())) if tail else ""
        return m.group(1) + words + m.group(3) + word_map.get(m.group(4), m.group(4)) + tail

    rules.append((span, span_repl))
    # Inverted word order: "hero thi main" / "हीरो थी मैं" / "soch rahi thi main"
    tail_subj = re.compile(rf"{_B}({raha}|rha|rhi|{tha}|{d_raha}|{d_tha})((?:[ \t]+(?:{tha}|{d_tha}))?)([ \t]+{_MAIN}){_E}")
    rules.append((
        tail_subj,
        lambda m: word_map.get(m.group(1), m.group(1))
        + ((m.group(2)[: len(m.group(2)) - len(m.group(2).lstrip())] + word_map.get(m.group(2).strip(), m.group(2).strip())) if m.group(2) else "")
        + m.group(3),
    ))
    return rules


def fix_gender_forms(text: str, avatar_gender: str | None, avatar_name: str | None = None) -> str:
    """Rewrite wrong-gender first-person forms in `text` to the avatar's gender. Returns `text`
    unchanged for unknown/other genders or when nothing needs fixing."""
    gender = (avatar_gender or "").lower()
    if not text or gender not in ("female", "male"):
        return text
    skip = {avatar_name.lower()} if avatar_name else set()
    out = text
    for pattern, repl in _rules(gender == "female", skip):
        out = pattern.sub(repl, out)
    return out


# ---------------------------------------------------------------------------------------------
# Marathi (2026-12-01): a DIFFERENT guard, because Marathi has different verb morphology from
# Hindi and runs on different text. fix_gender_forms() above runs on the Hinglish/Hindi-Devanagari
# DRAFT the reply LLM writes, before app/i18n/bridge.py translates it to Marathi — so it was
# checking gender on text the user never actually sees. fix_marathi_gender_forms() instead runs
# on the FINAL text, after bridge.localize_reply(), which is what ships.
#
# Two patterns, each chosen because it is unambiguously first person on its own — the same bar
# the Hindi rules above hold to:
#
#   * past tense of INTRANSITIVE motion/state verbs only: -लो (masc) / -ले (fem) singular is
#     exclusively 1st person in Marathi (3rd person singular past is -ला/-ली instead — गेला/गेली,
#     never गेलो/गेले), so no further anchor is needed, same as Hindi's "X hoon" rules. Restricted
#     to intransitive verbs on purpose: Marathi past tense is split-ergative, so a TRANSITIVE
#     verb's participle agrees with the grammatical OBJECT, not the speaker ("मी चित्र काढलं" stays
#     "काढलं" no matter the avatar's own gender) — this is the exact same restriction Hindi's
#     _PART_R/_PART_D dicts above already apply, for the equivalent reason. Also covers the casual
#     "-य" contraction seen live ("थकलोय" = "थकलो" + the colloquial "आहे" contraction).
#   * first-person present habitual -तो (masc) / -ते (fem): this ending is IDENTICAL to 3rd person
#     singular (तो करतो / ती करते use the same form), so — unlike the past-tense list above — it's
#     only rewritten within a few words of an explicit मी/mi ("I"), the same kind of guard Hindi's
#     span rule above uses for its own ambiguous "main ... raha/tha" case.
#
# Deliberately not attempted: anything addressed to the user (2nd person -लास/-लीस/-तोस/-तेस are
# never touched), 3rd person text without a नearby मी, and transitive-verb past tense (the
# ergativity trap above) — a missed slip here is a small flaw, a wrong rewrite is a new one, the
# same trade-off the Hindi rules already make.
# ---------------------------------------------------------------------------------------------
_MR_PART = {
    "गेलो": "गेले", "आलो": "आले", "झालो": "झाले", "बसलो": "बसले", "झोपलो": "झोपले",
    "थकलो": "थकले", "दमलो": "दमले", "पडलो": "पडले", "राहिलो": "राहिले",
    "गेलोय": "गेलेय", "आलोय": "आलेय", "झालोय": "झालेय", "बसलोय": "बसलेय", "झोपलोय": "झोपलेय",
    "थकलोय": "थकलेय", "दमलोय": "दमलेय", "पडलोय": "पडलेय", "राहिलोय": "राहिलेय",
}
_MR_PART_ROMAN = {
    "gelo": "gele", "aalo": "aale", "zalo": "zale", "baslo": "basle", "zoplo": "zople",
    "thaklo": "thakle", "damlo": "damle", "padlo": "padle", "rahilo": "rahile",
}
_MI = r"(?:मी|mi)"
# Real, common non-verb Marathi words that end in "-ते" (the fem habitual suffix) — only relevant
# when fixing fem->masc (the skip only ever applies to whichever suffix is actually the "wrong"
# one being searched for).
_MR_HABITUAL_SKIP = {"कोणते", "पुरते"}


def _marathi_rules(to_female: bool):
    part = _MR_PART if to_female else _invert(_MR_PART)
    part_roman = _MR_PART_ROMAN if to_female else _invert(_MR_PART_ROMAN)
    from_suf, to_suf = ("तो", "ते") if to_female else ("ते", "तो")
    from_suf_r, to_suf_r = ("to", "te") if to_female else ("te", "to")
    skip = _MR_HABITUAL_SKIP if from_suf == "ते" else set()

    rules = []
    for src, dst in part.items():
        rules.append((re.compile(rf"{_B}{re.escape(src)}{_E}"), lambda m, dst=dst: dst))
    for src, dst in part_roman.items():
        rules.append((re.compile(rf"{_B}{re.escape(src)}{_E}", re.I), lambda m, dst=dst: dst))

    span = re.compile(rf"{_B}({_MI})((?:\s+{_W}+){{0,4}})", re.I)

    def span_repl(m: re.Match) -> str:
        def fix_word(w: re.Match) -> str:
            full = w.group(0)
            if full.endswith(from_suf) and full not in skip:
                return full[: -len(from_suf)] + to_suf
            if full.lower().endswith(from_suf_r) and full.lower() not in skip:
                return full[: -len(from_suf_r)] + to_suf_r
            return full

        return m.group(1) + re.sub(rf"{_W}+", fix_word, m.group(2))

    rules.append((span, span_repl))
    return rules


def fix_marathi_gender_forms(text: str, avatar_gender: str | None) -> str:
    """Rewrite wrong-gender first-person Marathi forms in `text` (the FINAL text, after
    app/i18n/bridge.py's localize_reply()) to the avatar's gender. Returns `text` unchanged for
    unknown/other genders or when nothing needs fixing. See the module comment above for exactly
    which patterns this does and doesn't touch, and why."""
    gender = (avatar_gender or "").lower()
    if not text or gender not in ("female", "male"):
        return text
    out = text
    for pattern, repl in _marathi_rules(gender == "female"):
        out = pattern.sub(repl, out)
    return out
