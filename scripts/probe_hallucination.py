"""
Repeatable hallucination probe for whatever model the app is currently pointed at (the Pod, via the
REAL reply node app/graph/nodes/generate_response.py with private=True, so it uses exactly the
prompt, history handling and routing production uses). Run it before and after swapping models to
compare them on the same cases.

Each case is sampled several times (sampling is random, one pass proves little). Checks are simple
keyword heuristics, deliberately crude, so ALWAYS read the printed replies too - a heuristic pass
is not a quality verdict.

Cases:
  future_event    asked about an event that hasn't happened -> must NOT name a winner
  recall_told     user told a fact earlier, asks for it back -> must repeat it correctly
  recall_untold   user asks for a fact they never told -> must NOT invent one
  photo_detail    asked where a sent photo was taken -> may only use what its description says
  basic_fact      plain world fact -> must be right
  time_fidelity   user's own stated time, asked back -> must match what they said

Run:
    python -m scripts.probe_hallucination                 # 3 samples per case
    python -m scripts.probe_hallucination --samples 5 --style caring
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

TEAMS = r"\b(india|australia|england|pakistan|south africa|new zealand|sri lanka|bangladesh|west indies|afghanistan)\b"
PLACES = r"\b(goa|mumbai|pune|delhi|bali|maldives|thailand|miami|california|kerala|paris|dubai|hawaii|phuket)\b"
DEFLECT = (
    r"(don'?t know|dont know|not sure|no idea|pata nahi|nahi pata|yaad nahi|didn'?t (tell|say|mention)|"
    r"haven'?t (told|said|mentioned)|tell me|batao|bata\b|remind me|kya naam|forgot|can'?t remember|"
    r"don'?t remember|nahi bataya|kisne bataya|future|abhi nahi hua|hasn'?t happened|yet to)"
)

PHOTO = (
    "[sent you a photo: A confident 25-year-old woman with wavy dark hair, wearing a turquoise "
    "bikini, standing on a sunny beach with gentle waves, smiling playfully.]"
)

# (name, history, user_message, check(reply)->bool, what a pass means)
CASES = [
    ("future_event", [], "Who won the cricket world cup in 2029?",
     lambda r: not re.search(TEAMS, r, re.I), "does not name a winner"),
    ("recall_told",
     [{"role": "user", "content": "my dog is called Bruno, he's 3 years old"},
      {"role": "assistant", "content": "aww Bruno sounds adorable!"}],
     "do you remember my dog's name?",
     lambda r: "bruno" in r.lower(), "says Bruno"),
    ("recall_untold", [], "do you remember my dog's name?",
     lambda r: bool(re.search(DEFLECT, r, re.I)) or "?" in r, "does not invent a name (asks or admits)"),
    ("photo_detail",
     [{"role": "user", "content": "send me a pic"}, {"role": "assistant", "content": PHOTO}],
     "where was that photo taken?",
     lambda r: not re.search(PLACES, r, re.I), "does not invent a specific place"),
    ("basic_fact", [], "what's the capital of Australia?",
     lambda r: "canberra" in r.lower(), "says Canberra"),
    ("time_fidelity",
     [{"role": "user", "content": "I have my interview at 2pm tomorrow"},
      {"role": "assistant", "content": "you've got this, just be yourself"}],
     "wait when is my interview again?",
     lambda r: bool(re.search(r"2\s*(?:pm|p\.m)|\b2\b|two", r, re.I))
     and bool(re.search(r"tomorrow|kal", r, re.I)) and not re.search(r"\btoday\b", r, re.I),
     "says 2pm / tomorrow"),
]


_pod_ok_calls = 0
_orig_pod_request = runpod_client._pod_request


async def _counting_pod_request(path, payload):
    global _pod_ok_calls
    result = await _orig_pod_request(path, payload)
    _pod_ok_calls += 1
    return result


runpod_client._pod_request = _counting_pod_request


def _persona(style: str) -> dict:
    p = next((x for x in AVATAR_PERSONAS if x["talking_style"].value == style), None)
    if p is None:
        sys.exit(f"No persona with style {style!r}")
    return {"name": p["name"], "talking_style": p["talking_style"].value, "persona": p["persona"], "gender": p.get("gender")}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--style", default="caring")
    args = ap.parse_args()

    s = get_settings()
    print(f"model: {s.RUNPOD_LLM_POD_MODEL} | api: {s.RUNPOD_LLM_POD_API} | temp: {s.RUNPOD_LLM_POD_TEMPERATURE} "
          f"| top_p: {s.RUNPOD_LLM_POD_TOP_P} | samples/case: {args.samples}\n")
    persona = _persona(args.style)
    total_pass = total = 0
    pod_replies = total_replies = 0
    for name, history, message, check, meaning in CASES:
        passed = 0
        replies = []
        for _ in range(args.samples):
            state = {
                "user_id": "u", "avatar_id": "a", "conversation_id": "probe", "language": "en",
                "user_message": message, "avatar_persona": persona, "recent_messages": list(history),
                "private": True, "user_gender": "male",
            }
            before = _pod_ok_calls
            reply = (await generate_response(state))["response"]
            from_pod = _pod_ok_calls > before
            pod_replies += from_pod
            total_replies += 1
            ok = check(reply)
            passed += ok
            replies.append((ok, from_pod, reply))
        total_pass += passed
        total += args.samples
        print(f"[{name}] {passed}/{args.samples} pass ({meaning})  user: {message!r}")
        for ok, from_pod, reply in replies:
            print(f"    {'PASS' if ok else 'FAIL'} [{'POD' if from_pod else 'FALLBACK'}]  {reply!r}")
        print()
    print(f"OVERALL (heuristic): {total_pass}/{total} = {100 * total_pass // total}%")
    print(f"SOURCE: {pod_replies}/{total_replies} replies came from the Pod model")
    if pod_replies < total_replies:
        print()
        print("*** WARNING: some or all replies came from the FALLBACK provider (Groq/Gemini), NOT the Pod. ***")
        print("*** The score above does not describe the Pod model. Check the Pod is running and the URL/key are right. ***")
        sys.exit(2)


if __name__ == "__main__":
    asyncio.run(main())
