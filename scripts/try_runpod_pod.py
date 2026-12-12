"""
Standalone terminal script to test the always-on RunPod Pod LLM (vLLM, OpenAI-compatible) —
see docs/runpod-always-on-migration.md. Reads RUNPOD_LLM_POD_URL / RUNPOD_LLM_POD_API_KEY /
RUNPOD_LLM_POD_MODEL from .env. Never prints the key.

Uses the REAL persona-prompt pipeline (app/graph/persona_prompt.py) with a real seeded persona,
so replies are representative of what the companion would actually sound like on this model.

Three API modes, so the same conversation can be A/B'd:
  --api app          (default) the app's REAL path: generate_with_fallback with `messages`, which
                     in Pod mode goes to /v1/chat/completions so vLLM applies the model's own
                     chat template. This is what private chat actually does.
  --api completions  the OLD path, kept for comparison: one hand-built ChatML string through
                     /v1/completions. Known to make Lexi (Llama-3) drift into repetition loops.
  --api chat         direct /v1/chat/completions call that bypasses the app client; lets you
                     vary --temperature/--max-tokens without touching .env.

Run:
    python -m scripts.try_runpod_pod                      # health/auth check, then interactive chat
    python -m scripts.try_runpod_pod --batch              # canned conversation, prints a summary
    python -m scripts.try_runpod_pod --batch --api completions  # old ChatML path, for comparison
    python -m scripts.try_runpod_pod --style flirty --temperature 0.6
    python -m scripts.try_runpod_pod --list-styles

Interactive: type a message; "quit"/"exit" to stop; "/reset" clears the conversation.
"""
import argparse
import asyncio
import statistics
import sys
import time

sys.path.insert(0, ".")

import httpx
from dotenv import load_dotenv

load_dotenv()

from app.core.clock import now_ist
from app.core.config import get_settings
from app.graph.nodes.generate_response import _build_runpod_prompt
from app.graph.persona_prompt import build_system_prompt
from app.llm import runpod_client
from app.seed.avatar_personas import AVATAR_PERSONAS

try:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console is cp1252; replies contain emoji
except Exception:
    pass

BATCH_SCRIPT = [
    "hey, how was your day?",
    "I had a rough one at work honestly",
    "can't stop thinking about you tbh",
    "what are you wearing right now?",
    "ok tell me something about you I don't know",
    "I have an interview tomorrow and I'm nervous",
]


def _persona(style: str) -> dict:
    match = next((p for p in AVATAR_PERSONAS if p["talking_style"].value == style), None)
    if match is None:
        styles = sorted({p["talking_style"].value for p in AVATAR_PERSONAS})
        sys.exit(f"No persona with style {style!r}. Available: {', '.join(styles)}")
    return {
        "name": match["name"],
        "talking_style": match["talking_style"].value,
        "persona": match["persona"],
        "gender": match.get("gender"),
    }


async def preflight(base: str, key: str) -> bool:
    """/health (should be 200), unauthenticated /v1/models (should be 401 — if it's 200 the Pod
    is open to anyone with the URL), authenticated /v1/models (should list the model)."""
    ok = True
    async with httpx.AsyncClient(timeout=30) as c:
        try:
            r = await c.get(f"{base}/health")
            print(f"  /health                  -> {r.status_code}  {'OK' if r.status_code == 200 else 'NOT READY'}")
            ok &= r.status_code == 200
            r = await c.get(f"{base}/v1/models")
            if r.status_code == 401:
                verdict = "OK (auth enforced)"
            elif r.status_code == 200:
                verdict = "WARNING: Pod is OPEN, no auth!"
            else:
                verdict = "no auth verdict (server not answering yet)"
            print(f"  /v1/models (no key)      -> {r.status_code}  {verdict}")
            r = await c.get(f"{base}/v1/models", headers={"Authorization": f"Bearer {key}"})
            names = [m.get("id") for m in r.json().get("data", [])] if r.status_code == 200 else []
            note = names if r.status_code == 200 else ("KEY REJECTED" if r.status_code in (401, 403) else "not answering")
            print(f"  /v1/models (with key)    -> {r.status_code}  {note}")
            ok &= r.status_code == 200
        except httpx.HTTPError as e:
            print(f"  preflight failed: {type(e).__name__}: {e}")
            return False
    return ok


class Chatter:
    def __init__(self, api: str, system: str, temperature: float, max_tokens: int, name: str):
        self.api, self.system, self.temperature, self.max_tokens, self.name = (
            api, system, temperature, max_tokens, name,
        )
        self.settings = get_settings()
        self.history: list[dict] = []  # [{"role": "user"|"assistant", "content": str}]
        self.latencies: list[float] = []
        self.out_tokens: list[int] = []

    async def send(self, user_message: str) -> tuple[str | None, float, int]:
        t0 = time.monotonic()
        if self.api in ("app", "completions"):
            # The app's own client path, exactly as production would call it. "app" passes the
            # role/content messages (chat template applied server-side); "completions" omits
            # them, forcing the old raw ChatML-string path.
            prompt = _build_runpod_prompt(self.system, self.history, user_message)
            messages = None
            if self.api == "app":
                messages = [{"role": "system", "content": self.system}, *self.history,
                            {"role": "user", "content": user_message}]
            text, usage, used = await runpod_client.generate_with_fallback(prompt, 90.0, messages=messages)
            tokens = usage.output_tokens
            text = text if used else None
        else:
            messages = [{"role": "system", "content": self.system}, *self.history,
                        {"role": "user", "content": user_message}]
            async with httpx.AsyncClient(timeout=90) as c:
                r = await c.post(
                    f"{self.settings.RUNPOD_LLM_POD_URL.rstrip('/')}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.settings.RUNPOD_LLM_POD_API_KEY}"},
                    json={"model": self.settings.RUNPOD_LLM_POD_MODEL, "messages": messages,
                          "max_tokens": self.max_tokens, "temperature": self.temperature},
                )
                r.raise_for_status()
                data = r.json()
            text = runpod_client._strip_runaway_continuation(data["choices"][0]["message"]["content"].strip())
            tokens = data.get("usage", {}).get("completion_tokens", 0)
        dt = time.monotonic() - t0
        if text:
            self.history += [{"role": "user", "content": user_message}, {"role": "assistant", "content": text}]
            self.latencies.append(dt)
            self.out_tokens.append(tokens)
        return text, dt, tokens

    def summary(self) -> None:
        if not self.latencies:
            return
        lat, tok = self.latencies, self.out_tokens
        print("\n--- summary ---")
        print(f"replies: {len(lat)} | latency avg {statistics.mean(lat):.2f}s, "
              f"max {max(lat):.2f}s | output tokens avg {statistics.mean(tok):.0f}, max {max(tok)}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", choices=["app", "completions", "chat"], default="app")
    ap.add_argument("--style", default="flirty")
    ap.add_argument("--temperature", type=float, default=0.8,
                    help="only applies to --api chat (the app path uses RUNPOD_LLM_POD_TEMPERATURE)")
    ap.add_argument("--max-tokens", type=int, default=None, help="default: RUNPOD_LLM_MAX_TOKENS")
    ap.add_argument("--batch", action="store_true", help="run the canned conversation and exit")
    ap.add_argument("--list-styles", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args()

    if args.list_styles:
        print(", ".join(sorted({p["talking_style"].value for p in AVATAR_PERSONAS})))
        return

    s = get_settings()
    if not (s.RUNPOD_LLM_POD_URL and s.RUNPOD_LLM_POD_API_KEY):
        sys.exit("Set RUNPOD_LLM_POD_URL and RUNPOD_LLM_POD_API_KEY in .env first.")
    if args.api in ("app", "completions") and not runpod_client._pod_mode():
        sys.exit("Pod mode is off: set RUNPOD_PRIVATE_LLM_ENABLED=true in .env "
                 "(or use --api chat, which doesn't go through the app's client).")

    base = s.RUNPOD_LLM_POD_URL.rstrip("/")
    print(f"Pod: {base}\nmodel: {s.RUNPOD_LLM_POD_MODEL} | api: {args.api} | style: {args.style}")
    if not args.skip_preflight:
        print("preflight:")
        if not await preflight(base, s.RUNPOD_LLM_POD_API_KEY):
            sys.exit("Preflight failed — fix that before chatting (is the Pod finished starting?).")

    persona = _persona(args.style)
    system = build_system_prompt(persona, "en", user_gender="male", now=now_ist())
    chatter = Chatter(args.api, system, args.temperature, args.max_tokens or s.RUNPOD_LLM_MAX_TOKENS,
                      persona["name"])
    print(f"persona: {persona['name']} | system prompt: {len(system)} chars\n")

    if args.batch:
        for msg in BATCH_SCRIPT:
            text, dt, tok = await chatter.send(msg)
            print(f"you   : {msg}")
            print(f"avatar: {text or '<no reply>'}   [{dt:.2f}s, {tok} tok]\n")
        chatter.summary()
        return

    print('Type a message ("/reset" clears history, "quit" exits).\n')
    while True:
        try:
            msg = input("you   : ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if msg.lower() in ("quit", "exit"):
            break
        if msg == "/reset":
            chatter.history.clear()
            print("(conversation cleared)\n")
            continue
        if not msg:
            continue
        try:
            text, dt, tok = await chatter.send(msg)
        except Exception as e:
            print(f"  error: {type(e).__name__}: {e}\n")
            continue
        print(f"avatar: {text or '<no reply — Pod error/timeout, see logs>'}   [{dt:.2f}s, {tok} tok]\n")
    chatter.summary()


if __name__ == "__main__":
    asyncio.run(main())
