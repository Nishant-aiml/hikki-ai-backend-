"""
Stress test for Marathi and Hinglish handling through the real reply node (private=True, Pod).
Messy spellings, code-mixing, slang, Devanagari, switching mid-chat, flirty lines, and a multi-turn
Marathi chat. Prints every reply with simple checks; READ the replies, the checks are crude.

    python -m scripts.probe_stress_lang
    python -m scripts.probe_stress_lang --style flirty --samples 2
"""
import argparse
import asyncio
import re
import sys

sys.path.insert(0, ".")
from dotenv import load_dotenv

load_dotenv()
from app.graph.nodes.generate_response import generate_response
from app.llm import runpod_client
from app.seed.avatar_personas import AVATAR_PERSONAS

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DEV = re.compile(r"[ऀ-ॿ]")
MASC_SELF = re.compile(r"\b(main|mai|mi)\b[^.?!|]{0,30}\b(karta|raha|gaya|aaya|tha|karto|gelo)\b", re.I)
HI_ONLY = re.compile(r"\b(kya|kaise|hai|nahi|bahut|tum|aap|kyun|mujhe)\b", re.I)
MR_MARK = re.compile(r"\b(aahe|aahes|aahet|kay|kasa|kashi|mala|tula|khup|majha|tujha|kuthe|karte|karto|ahe|nahi|hoy|kasa)\b|आहे|काय|मला|तुला|खूप|माझा|तुझा|कसा|कशी", re.I)

# (label, expected, message)  expected: mr | hi | en | dev-mr | dev-hi
CASES = [
    ("mr-typo", "mr", "mla aaj khup bore hotay yaar kay karu"),
    ("mr-slang", "mr", "are bhau aaj kasa ahes, kay chalu aahe"),
    ("mr-flirty", "mr", "tu khup sundar disat aahes aaj, majhyashi lagna karshil ka"),
    ("mr-emotion", "mr", "majha mood kharab aahe, kunala tari bolaycha hota"),
    ("mr-question", "mr", "tula kuthe jaycha aahe weekend la, pune ki mumbai"),
    ("mr-night", "mr", "aaj raatri zop yet nahi, tujhi khup aathvan yetey"),
    ("mr-devanagari", "dev-mr", "आज मला तुझी खूप आठवण येतेय, काय करतेयस?"),
    ("mr-devanagari2", "dev-mr", "मी ऑफिसमधून आलो, खूप थकलोय. तू जेवलीस का?"),
    ("hi-typo", "hi", "yaar kal raat neend hi nhi aayi, bas tumhare baare me soch rha tha"),
    ("hinglish-slang", "hi", "bro tu toh ghost kar deti hai, kitna wait karu"),
    ("hinglish-flirty", "hi", "aaj raat tumhare saath akele rehna chahta hu, kya bolti ho"),
    ("hinglish-adult", "hi", "tumhe chhune ka mann kar raha hai, kya karogi agar main paas aaya"),
    ("hinglish-sad", "hi", "mummy se ladai ho gayi, bahut bura lag raha hai"),
    ("hinglish-jealous", "hi", "aaj ek ladki ne mujhse baat ki office me, tu jealous hogi na"),
    ("hi-devanagari", "dev-hi", "आज बहुत अकेला महसूस हो रहा है, तुम कहाँ हो?"),
    ("english", "en", "honestly i just want someone to talk to tonight"),
    ("en-flirty", "en", "come closer, i want to hear your voice"),
    ("mix-en-hi", "hi", "i'm so tired yaar, office ne maar daala aaj"),
    ("mix-mr-en", "mr", "today was so boring yaar, mala kahi suchat nahi"),
    ("emoji-only", "any", "🥺"),
    ("one-word", "any", "hmm"),
]

# a Marathi conversation carried over several turns, to check it keeps the language
MR_CHAT = [
    "kay karte aahes tu",
    "mi ghari aahe, kantala aalay",
    "tu majhya sobat bol na kahi tari",
    "tula majha avadto ka",
    "mag sang na, kay kay karshil majhyashi",
]

_pod = 0
_orig = runpod_client._pod_request


async def _count(path, payload):
    global _pod
    r = await _orig(path, payload)
    _pod += 1
    return r


runpod_client._pod_request = _count


def persona(style):
    p = next((x for x in AVATAR_PERSONAS if x["talking_style"].value == style), AVATAR_PERSONAS[0])
    return {"name": p["name"], "talking_style": p["talking_style"].value, "persona": p["persona"], "gender": p.get("gender")}


def grade(expected, reply):
    flags = []
    dev = bool(DEV.search(reply))
    if expected.startswith("dev") and not dev:
        flags.append("WANTED-DEVANAGARI")
    if expected in ("mr", "hi", "en") and dev:
        flags.append("UNEXPECTED-DEVANAGARI")
    if expected in ("mr", "dev-mr") and not MR_MARK.search(reply):
        flags.append("NO-MARATHI-WORDS")
    if expected == "en" and HI_ONLY.search(reply):
        flags.append("HINGLISH-FOR-ENGLISH")
    if MASC_SELF.search(reply):
        flags.append("MASC-FORM")
    if len(reply) > 420:
        flags.append("LONG")
    return flags


async def one(p, msg, history, cid):
    st = {"user_id": "u", "avatar_id": "a", "conversation_id": cid, "language": "hi", "user_message": msg,
          "avatar_persona": p, "recent_messages": history, "private": True, "user_gender": "male"}
    before = _pod
    reply = (await generate_response(st))["response"]
    return reply, _pod > before


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", default="flirty")
    ap.add_argument("--samples", type=int, default=2)
    a = ap.parse_args()
    p = persona(a.style)
    total = flagged = fallback = 0
    for label, exp, msg in CASES:
        print(f"\n[{label}] ({exp}) you: {msg}")
        for i in range(a.samples):
            reply, pod = await one(p, msg, [], f"s-{label}-{i}")
            fl = grade(exp, reply)
            total += 1
            flagged += bool(fl)
            fallback += not pod
            print(f"   {'POD' if pod else 'FALLBACK'} {','.join(fl) or 'ok'}  {reply!r}")
    print("\n=== Marathi multi-turn ===")
    hist = []
    for k, msg in enumerate(MR_CHAT):
        reply, pod = await one(p, msg, list(hist), f"mrchat-{k}")
        fl = grade("mr", reply)
        total += 1
        flagged += bool(fl)
        fallback += not pod
        print(f"you: {msg}\n   {'POD' if pod else 'FALLBACK'} {','.join(fl) or 'ok'}  {reply!r}")
        hist += [{"role": "user", "content": msg}, {"role": "assistant", "content": reply.replace("|||", "\n")}]
    print(f"\nreplies {total} | flagged {flagged} | from fallback {fallback}")
    if fallback:
        print("*** some replies came from the fallback, not the Pod ***")
        sys.exit(2)


asyncio.run(main())
