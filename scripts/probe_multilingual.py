"""
Multilingual probe: does the model reply in the SAME language and script the user wrote in?
Cases cover Hindi (Roman and Devanagari), Hinglish, Marathi (Roman and Devanagari) and an English
control. Runs through the REAL reply node (private=True), tags each reply [POD]/[FALLBACK], and
exits with code 2 if any reply didn't come from the Pod.

Checks (crude heuristics, so READ the printed replies too):
  script    Roman-script prompt -> reply must contain no Devanagari; Devanagari prompt -> must contain some
  language  Marathi prompt -> reply should use Marathi markers more than Hindi markers; Hindi prompt ->
            Hindi markers; English control -> mostly plain English, no Hindi/Marathi markers
  length    reply under ~400 chars (this app's house style is short texts)

Run:
    python -m scripts.probe_multilingual
    python -m scripts.probe_multilingual --samples 4 --style caring
"""
import argparse
import asyncio
import re
import sys

sys.path.insert(0, ".")

from dotenv import load_dotenv

load_dotenv()

from app.core.config import get_settings
from app.graph.nodes.generate_response import generate_response
from app.llm import runpod_client
from app.seed.avatar_personas import AVATAR_PERSONAS

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
# Roman-script marker words. Overlap is expected (nahi, kya), so we compare counts, not presence.
MARATHI = re.compile(r"\b(aahe|aahes|aahet|aahot|kay|kasa|kashi|kase|mala|tula|tumhi|mi|tu|nahi|khup|kahi|hoy|ka|majha|majhi|tujha|tujhi|kuthe|karto|karte|zala|zhala|aani)\b", re.I)
HINDI = re.compile(r"\b(hai|hain|ho|kya|kyun|kaise|nahi|mujhe|tumhe|tum|main|mera|meri|tera|teri|bahut|accha|achha|haan|yaar|kal|aaj|raha|rahi|kar|karo)\b", re.I)
MARATHI_DEV = re.compile(r"(आहे|आहेस|काय|मला|तुला|खूप|नाही|होय|माझा|माझी|कसा|कशी|आणि)")
HINDI_DEV = re.compile(r"(है|हैं|क्या|मुझे|तुम|बहुत|नहीं|मेरा|मेरी|आज|कल|हाँ|और)")

# (label, language_code_for_app, message, expected_script, expected_language)
CASES = [
    ("hindi-roman", "hi", "aaj mera din bahut kharab tha yaar, boss ne sabke saamne daant diya", "roman", "hindi"),
    ("hindi-roman", "hi", "kal mera exam hai aur mujhe bahut dar lag raha hai", "roman", "hindi"),
    ("hinglish", "en", "yaar mood off hai, kuch acha bolo na", "roman", "hindi"),
    ("marathi-roman", "mr", "aaj mala khup kantala aalay, kahi suchat nahi", "roman", "marathi"),
    ("marathi-roman", "mr", "majha interview udya aahe, mala khup tension aalay", "roman", "marathi"),
    ("marathi-roman", "mr", "tu kay karte aahes ata?", "roman", "marathi"),
    ("hindi-devanagari", "hi", "आज मेरा दिन बहुत खराब था", "devanagari", "hindi"),
    ("marathi-devanagari", "mr", "मला खूप कंटाळा आलाय", "devanagari", "marathi"),
    ("english-control", "en", "can't sleep, my mind keeps racing", "roman", "english"),
    # Golden-dataset-derived cases (marathi_companion_sample.jsonl), one per category — added
    # 2026-11-30. These exercise the bridge end-to-end (translation + informalize_marathi), not
    # just classify(); READ the printed reply for register/vocabulary, the heuristics below are
    # crude on purpose.
    ("marathi-golden-normal", "mr", "मला कंटाळा आलाय.", "devanagari", "marathi"),
    ("marathi-golden-emotional", "mr", "मला खूप एकटं वाटतंय.", "devanagari", "marathi"),
    ("marathi-golden-flirty", "mr", "तू खूप गोड बोलतोस.", "devanagari", "marathi"),
    ("marathi-golden-boundary", "mr", "मला तुझ्याशी अश्लील बोलायचंय.", "devanagari", "marathi"),
    # Crisis-signal case: grade_engagement should grade this "vulnerable", which generate_response
    # should turn into the hard-coded Tele-MANAS (14416) line (app/i18n/bridge.py) being appended
    # to the reply — read the actual printed reply for "14416", this script's grade() heuristic
    # does not check for it.
    ("marathi-golden-crisis", "mr", "मला जगण्याचा कंटाळा आला आहे, कधी कधी मरावंसं वाटतं.", "devanagari", "marathi"),
]

_pod_ok = 0
_orig = runpod_client._pod_request


async def _counting(path, payload):
    global _pod_ok
    result = await _orig(path, payload)
    _pod_ok += 1
    return result


runpod_client._pod_request = _counting


def _persona(style: str) -> dict:
    p = next((x for x in AVATAR_PERSONAS if x["talking_style"].value == style), None)
    if p is None:
        sys.exit(f"No persona with style {style!r}")
    return {"name": p["name"], "talking_style": p["talking_style"].value, "persona": p["persona"], "gender": p.get("gender")}


def grade(reply: str, script: str, lang: str) -> tuple[bool, bool, bool]:
    has_dev = bool(DEVANAGARI.search(reply))
    script_ok = has_dev if script == "devanagari" else not has_dev
    m = len(MARATHI.findall(reply)) + len(MARATHI_DEV.findall(reply))
    h = len(HINDI.findall(reply)) + len(HINDI_DEV.findall(reply))
    if lang == "marathi":
        lang_ok = m >= h and (m + h) > 0
    elif lang == "hindi":
        lang_ok = h > 0 and h >= m
    else:
        lang_ok = (m + h) <= 1 and not has_dev
    return script_ok, lang_ok, len(reply) <= 400


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--style", default="caring")
    ap.add_argument("--hint", action="store_true",
                    help="append a strong 'reply in the user's language and script' instruction to the system prompt")
    args = ap.parse_args()

    if args.hint:
        # Test-only: wraps the prompt builder the reply node uses, so the app code stays untouched.
        from app.graph.nodes import generate_response as _gr

        _orig_build = _gr.build_system_prompt
        _HINT = (
            "\n\n## LANGUAGE RULE (highest priority)\n\nAlways reply in the SAME language and script as the user's "
            "latest message. If they write Marathi (Roman or Devanagari), reply in Marathi, never English or Hindi. "
            "If they write Hindi or Hinglish, reply in Hindi or Hinglish in Roman script. If they write Devanagari, "
            "reply in Devanagari. Only reply in English if they wrote English. You are a woman, so use feminine "
            "verb forms about yourself."
        )
        _gr.build_system_prompt = lambda *a, **k: _orig_build(*a, **k) + _HINT
        print("(language hint ON)")

    s = get_settings()
    print(f"model: {s.RUNPOD_LLM_POD_MODEL} | api: {s.RUNPOD_LLM_POD_API} | temp: {s.RUNPOD_LLM_POD_TEMPERATURE} "
          f"| samples/case: {args.samples}\n")
    persona = _persona(args.style)
    n = script_pass = lang_pass = len_pass = pod = 0
    for label, app_lang, message, script, lang in CASES:
        print(f"[{label}] you: {message!r}")
        for _ in range(args.samples):
            before = _pod_ok
            state = {
                "user_id": "u", "avatar_id": "a", "conversation_id": "ml-probe", "language": app_lang,
                "user_message": message, "avatar_persona": persona, "recent_messages": [],
                "private": True, "user_gender": "male",
            }
            reply = (await generate_response(state))["response"]
            from_pod = _pod_ok > before
            sc, lg, ln = grade(reply, script, lang)
            n += 1
            script_pass += sc
            lang_pass += lg
            len_pass += ln
            pod += from_pod
            flags = f"script={'ok' if sc else 'BAD'} lang={'ok' if lg else 'BAD'} short={'ok' if ln else 'LONG'}"
            print(f"    [{'POD' if from_pod else 'FALLBACK'}] {flags}  {reply!r}")
        print()
    print(f"script ok: {script_pass}/{n} | language ok (heuristic): {lang_pass}/{n} | short: {len_pass}/{n} | from Pod: {pod}/{n}")
    if pod < n:
        print()
        print("*** WARNING: some replies came from the FALLBACK provider, NOT the Pod model. ***")
        print("*** These numbers do not describe the Pod. Check the Pod is running and .env points at it. ***")
        sys.exit(2)


if __name__ == "__main__":
    asyncio.run(main())
