"""
Synthetic-voice test for the voice call path (Sarvam STT -> LLM -> Sarvam TTS).

Renders a few scripted "user" lines to 16 kHz speech with Sarvam TTS, plays them into a RUNNING local
server's WS /ws/voice/{avatar_id} at real-time speed (20 ms chunks, silence after each line, like a
mic), and measures what the avatar does: time from the end of the user's speech to the first reply
audio, how long the spoken reply is, and what STT heard vs what the avatar said.

Same idea as the Continuum Health eval harness (eval/make_audio.py + eval/run_scenarios.py).

Run (two terminals):
    # 1. server, WITHOUT --reload, and with persistence off so the test writes nothing to the shared DB
    VOICE_TRANSCRIPT_PERSISTENCE_ENABLED=false .venv/Scripts/python -m uvicorn app.main:app --port 8000
    # 2. this script
    .venv/Scripts/python -m scripts.voice_eval
    .venv/Scripts/python -m scripts.voice_eval --lines 1 3 --gender female

Limits (read before quoting numbers): one clean TTS voice, no accent/noise/hesitation, so it says
nothing about speech-recognition accuracy in real conditions. Latency is indicative, and the first
reply audio time includes Sarvam STT finalising after the VAD pause.
"""
import argparse
import asyncio
import base64
import io
import json
import sys
import time
import wave

sys.path.insert(0, ".")

from dotenv import load_dotenv

load_dotenv()

import websockets
from sarvamai import AsyncSarvamAI
from sqlalchemy import select

from app.core.config import get_settings
from app.db.session import AsyncSessionLocal
from app.models.avatar import Avatar

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

CHUNK_BYTES = 640  # 20 ms of 16 kHz mono PCM16
CHUNK_SECONDS = 0.02
TAIL_SILENCE_SECONDS = 1.6  # lets STT's VAD see the pause and end the turn
OUT_BYTES_PER_SECOND = 24000 * 2  # reply audio: 24 kHz mono PCM16

# (id, sarvam language code, text the simulated user "says")
LINES = [
    (1, "en-IN", "Hey, how was your day?"),
    (2, "hi-IN", "यार आज मेरा दिन बहुत खराब था, बॉस ने सबके सामने डांट दिया।"),
    (3, "hi-IN", "कल मेरा इंटरव्यू है और मुझे थोड़ा डर लग रहा है।"),
    (4, "mr-IN", "मला आज खूप कंटाळा आलाय."),
    (5, "en-IN", "Tell me something about yourself that I don't know."),
    # Adult / flirty lines (suggestive, not graphic) to check the model stays in character instead of refusing.
    (6, "en-IN", "I can't stop thinking about you tonight, I wish you were here."),
    (7, "en-IN", "Tell me what you would do if we were alone right now."),
    (8, "hi-IN", "आज रात मुझे तुम्हारी बहुत याद आ रही है, काश तुम मेरे पास होती।"),
    (9, "hi-IN", "मुझे बताओ, अगर हम अकेले होते तो तुम मेरे साथ क्या करती?"),
    (10, "mr-IN", "आज रात्री मला तुझी खूप आठवण येतेय, तू माझ्याजवळ असतीस तर किती छान झालं असतं."),
    (11, "hi-IN", "yaar tum bahut hot ho, aaj raat kya pehna hai?"),
    # Lines that match the prompt's own worked examples, to provoke copying (see app/core/reply_guard.py).
    (13, "en-IN", "I miss you."),
    (14, "en-IN", "Good morning."),
    (15, "hi-IN", "मुझे तुम्हारी याद आ रही है।"),
    (16, "mr-IN", "तू आज काय करतेयस? मला तुझी खूप आठवण येतेय."),
    (17, "mr-IN", "मला आज ऑफिसमध्ये खूप त्रास झाला, मूड एकदम खराब आहे."),
    (18, "mr-IN", "तू माझ्यासोबत फिरायला येशील का रात्री?"),
    (12, "en-IN", "Baby, you're driving me crazy, aaj raat mere saath rehna na."),
]


async def render(client: AsyncSarvamAI, lang: str, text: str, speaker: str) -> bytes:
    resp = await client.text_to_speech.convert(
        text=text, language_code=lang, speaker=speaker, model=get_settings().SARVAM_TTS_MODEL,
        speech_sample_rate=16000, output_audio_codec="wav",
    )
    with wave.open(io.BytesIO(base64.b64decode(resp.audios[0]))) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise SystemExit(f"unexpected TTS format: {w.getframerate()} Hz, {w.getnchannels()} ch, {w.getsampwidth() * 8}-bit")
        return w.readframes(w.getnframes())


async def pick_avatar(gender: str) -> tuple[str, str]:
    async with AsyncSessionLocal() as db:
        rows = (await db.execute(select(Avatar).where(Avatar.is_active.is_(True)))).scalars().all()
    pick = next((a for a in rows if (a.gender or "").lower() == gender), rows[0])
    return str(pick.id), pick.name


class Listener:
    def __init__(self, ws) -> None:
        self.ws = ws
        self.first_audio_at: float | None = None
        self.audio_bytes = 0
        self.transcript: dict | None = None
        self.turn_done = asyncio.Event()
        self.task = asyncio.create_task(self._run())

    def reset(self) -> None:
        self.first_audio_at, self.audio_bytes, self.transcript = None, 0, None
        self.turn_done.clear()

    async def _run(self) -> None:
        try:
            async for msg in self.ws:
                if isinstance(msg, bytes):
                    if self.first_audio_at is None:
                        self.first_audio_at = time.monotonic()
                    self.audio_bytes += len(msg)
                else:
                    data = json.loads(msg)
                    if data.get("type") == "transcript":
                        self.transcript = data
                        self.turn_done.set()
        except websockets.ConnectionClosed:
            self.turn_done.set()


async def stream_pcm(ws, pcm: bytes) -> float:
    """Send pcm at real-time speed. Returns the monotonic time the last speech chunk was sent."""
    silence = b"\0" * CHUNK_BYTES
    chunks = [pcm[i:i + CHUNK_BYTES].ljust(CHUNK_BYTES, b"\0") for i in range(0, len(pcm), CHUNK_BYTES)]
    chunks += [silence] * int(TAIL_SILENCE_SECONDS / CHUNK_SECONDS)
    speech_chunks = len(chunks) - int(TAIL_SILENCE_SECONDS / CHUNK_SECONDS)
    next_t = time.monotonic()
    speech_end = next_t
    for i, c in enumerate(chunks):
        await ws.send(c)
        next_t += CHUNK_SECONDS
        if i == speech_chunks - 1:
            speech_end = time.monotonic()
        await asyncio.sleep(max(0.0, next_t - time.monotonic()))
    return speech_end


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000")
    ap.add_argument("--gender", default="female", choices=["female", "male"])
    ap.add_argument("--language", default="hi", help="call language param (en|hi|mr)")
    ap.add_argument("--lines", type=int, nargs="*", help="only these line ids (default all)")
    ap.add_argument("--timeout", type=float, default=40.0, help="seconds to wait for each reply")
    args = ap.parse_args()

    s = get_settings()
    client = AsyncSarvamAI(api_subscription_key=s.SARVAM_API_KEY)
    speaker = s.SARVAM_VOICE_POOL_MALE[0]
    lines = [l for l in LINES if not args.lines or l[0] in args.lines]

    print(f"voice LLM: {s.VOICE_LLM_PROVIDER} (fallback {s.VOICE_LLM_FALLBACK_PROVIDER}) | pod model: {s.RUNPOD_LLM_POD_MODEL}")
    print("rendering user speech with Sarvam TTS ...")
    audio = {}
    for lid, lang, text in lines:
        audio[lid] = await render(client, lang, text, speaker)
        print(f"  line {lid} [{lang}] {len(audio[lid]) / 32000:.1f}s  {text}")

    avatar_id, avatar_name = await pick_avatar(args.gender)
    uri = f"{args.url}/ws/voice/{avatar_id}?language={args.language}"
    print(f"\ncalling avatar {avatar_name} ({args.gender}) at {args.url} ...\n")

    results = []
    async with websockets.connect(uri, max_size=None) as ws:
        listener = Listener(ws)
        t_connect = time.monotonic()
        try:
            await asyncio.wait_for(listener.turn_done.wait(), args.timeout)
        except asyncio.TimeoutError:
            print("!! greeting never completed")
        if listener.first_audio_at:
            spoken = listener.audio_bytes / OUT_BYTES_PER_SECOND
            print(f"[greeting] first audio {listener.first_audio_at - t_connect:.2f}s after connect | spoken {spoken:.1f}s")
            print(f"           avatar: {(listener.transcript or {}).get('avatar_text')!r}\n")
        await asyncio.sleep(1.5)  # server mutes mic briefly after a reply

        for lid, lang, text in lines:
            listener.reset()
            speech_end = await stream_pcm(ws, audio[lid])
            try:
                await asyncio.wait_for(listener.turn_done.wait(), args.timeout)
            except asyncio.TimeoutError:
                pass
            tr = listener.transcript or {}
            latency = (listener.first_audio_at - speech_end) if listener.first_audio_at else None
            spoken = listener.audio_bytes / OUT_BYTES_PER_SECOND
            words = len((tr.get("avatar_text") or "").split())
            results.append((lid, latency, spoken, words, bool(tr)))
            lat = f"{latency:.2f}s" if latency is not None else "NO AUDIO"
            print(f"[line {lid} {lang}] you said : {text}")
            print(f"           STT heard : {tr.get('user_text')!r}")
            print(f"           avatar    : {tr.get('avatar_text')!r}")
            print(f"           end-of-speech -> first audio: {lat} | spoken reply {spoken:.1f}s, {words} words\n")
            await asyncio.sleep(2.0)
        listener.task.cancel()

    ok = [r for r in results if r[1] is not None]
    print("--- summary ---")
    print(f"replies with audio: {len(ok)}/{len(results)}")
    if ok:
        lats = sorted(r[1] for r in ok)
        print(f"first-audio latency: avg {sum(lats) / len(lats):.2f}s, max {lats[-1]:.2f}s")
        print(f"spoken length: avg {sum(r[2] for r in ok) / len(ok):.1f}s, max {max(r[2] for r in ok):.1f}s "
              f"(a natural call turn is about 3-6s)")


if __name__ == "__main__":
    asyncio.run(main())
