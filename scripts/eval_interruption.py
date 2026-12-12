"""Who gets to interrupt the avatar, and what starts a reply? A repeatable test set with background voices.

Clips are spoken by Sarvam voices (plus the user's own recorded clips if present), set to known levels,
mixed with other voices and noises, and cached in var/voice_debug/interrupt_eval/.

    python -m scripts.eval_interruption            # interruption rules, offline once the clips exist
    python -m scripts.eval_interruption --stt      # also: which clips Sarvam turns into a reply
"""
import argparse
import asyncio
import base64
import io
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

from sarvamai import AsyncSarvamAI  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.voice.barge_in import RATE, CallerLevel, InterruptionDetector  # noqa: E402

CACHE = Path("var/voice_debug/interrupt_eval")
USER_LINES = {
    "wait": "रुको रुको, मेरी बात सुनो।",
    "tell": "अच्छा सुनो, मुझे कुछ बताना है।",
    "hinglish": "wait yaar, पहले मेरा question सुनो ना।",
    "marathi": "थांब जरा, माझं ऐक ना आधी।",
    "stop": "नहीं बस, अब रुक जाओ।",
}
USER_VOICES = ("aditya", "neha")
OTHER_LINES = {
    "tv": "आज शाम की खबरों में, शहर में भारी बारिश की चेतावनी जारी की गई है।",
    "family": "अरे खाना बन गया है, जल्दी आ जाओ सब लोग, ठंडा हो जाएगा।",
    "friend": "मैंने तो उसे पहले ही बोला था कि वो गाड़ी मत खरीदना।",
}
OTHER_VOICES = {"tv": "ritu", "family": "priya", "friend": "rahul"}
BACKCHANNELS = {"hmm": "हम्म।", "haan": "हाँ।", "achha": "अच्छा।", "ok": "ओके।"}
AVATAR_LINE = "अच्छा जी, अब याद आई मेरी? बताओ ना, आज पूरा दिन क्या किया?"


# ---------------- audio helpers ----------------
def speech_rms(x: np.ndarray) -> float:
    frames = [x[i:i + 320].astype(float) for i in range(0, len(x) - 320, 320)]
    rms = np.array([np.sqrt(np.mean(f ** 2)) for f in frames]) if frames else np.array([0.0])
    active = rms[rms > 0.1 * rms.max()]
    return float(np.sqrt(np.mean(active ** 2))) if len(active) else 1.0


def dbfs(x: np.ndarray) -> float:
    return 20 * np.log10(speech_rms(x) / 32768 + 1e-9)


def at_level(x: np.ndarray, level: float) -> np.ndarray:
    return (x.astype(float) * 10 ** ((level - dbfs(x)) / 20)).clip(-32768, 32767).astype(np.int16)


def mix(*tracks: np.ndarray) -> np.ndarray:
    length = max(len(t) for t in tracks)
    total = sum(np.pad(t.astype(float), (0, length - len(t))) for t in tracks)
    return total.clip(-32768, 32767).astype(np.int16)


def noises() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)

    def shaped(seconds, level, smooth=1):
        x = rng.standard_normal(int(seconds * RATE))
        if smooth > 1:
            x = np.convolve(x, np.ones(smooth) / smooth, mode="same")
        return (x / np.sqrt(np.mean(x ** 2)) * 32768 * 10 ** (level / 20)).clip(-32768, 32767).astype(np.int16)

    typing = np.zeros(int(2.0 * RATE))
    for k in range(10):
        i = int((0.1 + 0.18 * k) * RATE)
        typing[i:i + 400] = rng.standard_normal(400) * np.linspace(1, 0, 400) * 6000
    return {
        "knock": shaped(0.3, -19, 12), "door slam": shaped(0.2, -10, 6), "typing": typing.clip(-32768, 32767).astype(np.int16),
        "hiss": shaped(1.5, -29), "fan": shaped(3.0, -34, 40), "traffic": mix(shaped(3.0, -36, 80), shaped(3.0, -48)),
    }


async def speak(client, name: str, text: str, voice: str) -> np.ndarray:
    path = CACHE / f"{name}.wav"
    if not path.exists():
        pcm = bytearray()
        async for chunk in client.text_to_speech.convert_stream(
            text=text, language_code="mr-IN" if "marathi" in name else "hi-IN", speaker=voice, model="bulbul:v3",
            speech_sample_rate=RATE, output_audio_codec="linear16",
        ):
            pcm += chunk
        CACHE.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(bytes(pcm[: len(pcm) - len(pcm) % 2]))
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def recorded_user_clips() -> dict[str, np.ndarray]:
    path = Path("var/voice_debug/call-20261031-153834-mic.wav")
    if not path.exists():
        return {}
    with wave.open(str(path), "rb") as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    spans = {"call 1": (10.06, 12.08), "call 2": (26.24, 30.36), "call 3": (41.70, 43.66), "call 4": (53.82, 55.84)}
    return {k: audio[int(a * RATE):int(b * RATE)] for k, (a, b) in spans.items()}


async def build_dataset(client) -> list[dict]:
    """Each item: group, name, audio, should (interrupt / reply), user_level (the caller's usual level)."""
    users = {f"{line}-{v}": await speak(client, f"user_{line}_{v}", text, v)
             for line, text in USER_LINES.items() for v in USER_VOICES}
    others = {k: await speak(client, f"other_{k}", text, OTHER_VOICES[k]) for k, text in OTHER_LINES.items()}
    backs = {k: await speak(client, f"back_{k}", text, "aditya") for k, text in BACKCHANNELS.items()}
    avatar = await speak(client, "avatar", AVATAR_LINE, "kavya")
    babble = mix(*[np.tile(o, 2)[: max(map(len, others.values()))] for o in others.values()])
    items = []

    first = next(iter(users.values()))

    def add(group, name, audio, should, user_level=-24):
        items.append({"group": group, "name": name, "audio": audio, "should": should,
                      "reference": at_level(first, user_level)})       # the same caller, earlier in the call

    for level, group in ((-24, "caller, normal voice"), (-32, "caller, soft voice"), (-40, "caller, very soft voice")):
        for name, x in users.items():
            add(group, name, at_level(x, level), True, level)
    for name, x in recorded_user_clips().items():
        add("caller, your recorded call", name, x, True, int(dbfs(x)))
    for name, x in list(users.items())[::2]:
        add("caller over TV/people", f"{name} +babble -40", mix(at_level(x, -24), at_level(babble, -40)), True)
        add("caller over TV/people", f"{name} +TV -34", mix(at_level(x, -24), at_level(others["tv"], -34)), True)
    for level in (-34, -40, -46, -52):
        for name, x in others.items():
            add(f"background voice {level} dB", name, at_level(x, level), False)
        add(f"background voice {level} dB", "several people", at_level(babble, level), False)
    for name, x in noises().items():
        add("noises", name, x, False)
    for name, x in backs.items():
        add('short "hmm / haan / achha"', name, at_level(x, -26), False)
    for level in (-20, -30, -40):
        add(f"her own voice echoing {level} dB", "avatar", at_level(avatar, level), False)
    return items


# ---------------- the rules being compared ----------------
def old_volume_rule(audio: np.ndarray) -> int | None:
    """The rule the test page used until 2026-12-05. Returns ms after the sound starts, or None."""
    x = np.concatenate([np.zeros(RATE // 2), audio]) / 32768
    floor, recent, count = 0.005, [], 0
    for i in range(0, len(x) - 341, 341):
        recent = (recent + [float(np.sqrt(np.mean(x[i:i + 341] ** 2)))])[-5:]
        s = sum(recent) / len(recent)
        if s < floor * 2:
            floor = 0.01 * s + 0.99 * floor
        count = count + 1 if s > max(0.01, floor * 3) else 0
        if count >= 5:
            return max(0, int(i / RATE * 1000) - 500)
    return None


def caller_after(reference: np.ndarray) -> CallerLevel:
    """A call in which the caller has already said one thing, at their usual loudness."""
    caller = CallerLevel()
    caller.observe(np.concatenate([np.zeros(RATE // 2, np.int16), reference]).tobytes())
    caller.heard(caller.take_utterance())
    return caller


def silero_rule(min_ms: int, follow_caller: bool = False):
    def run(audio: np.ndarray, reference: np.ndarray) -> int | None:
        floor = caller_after(reference).floor() if follow_caller else None
        detector = InterruptionDetector(0.6, min_ms, min_dbfs=floor)
        data = np.concatenate([np.zeros(RATE // 2, np.int16), audio, np.zeros(RATE // 4, np.int16)])
        for i in range(0, len(data), 1600):
            if detector.feed(data[i:i + 1600].tobytes()):
                return max(0, int((i + 1600) / RATE * 1000) - 500)
        return None
    return run


def answered(audio: np.ndarray, reference: np.ndarray) -> bool:
    """While she is silent: would these words, if speech-to-text writes them down, get a reply?"""
    caller = caller_after(reference)
    caller.observe(np.concatenate([np.zeros(RATE // 2, np.int16), audio]).tobytes())
    return caller.is_caller(caller.take_utterance())


RULES = {
    "old page rule": lambda audio, reference: old_volume_rule(audio),
    "silero 500ms": silero_rule(500),
    "silero + caller's level": silero_rule(500, follow_caller=True),
}


# ---------------- speech-to-text: what starts a reply ----------------
async def heard_by_sarvam(client, audio: np.ndarray) -> str:
    s, text = get_settings(), []
    ctx = client.speech_to_text_streaming.connect(
        language_code="unknown", model=s.SARVAM_STT_MODEL, mode=s.SARVAM_STT_MODE, sample_rate=str(RATE),
        input_audio_codec="pcm_s16le", vad_signals="true")
    sock = await ctx.__aenter__()
    sock.on("message", lambda m: text.append(m.data.transcript) if getattr(m, "type", "") == "data" and m.data.transcript else None)
    listener = asyncio.create_task(sock.start_listening())
    try:
        data = np.concatenate([np.zeros(RATE // 2, np.int16), audio, np.zeros(int(1.6 * RATE), np.int16)]).tobytes()
        for i in range(0, len(data), 3200):
            await sock.transcribe(audio=base64.b64encode(data[i:i + 3200]).decode(), encoding="audio/wav", sample_rate=RATE)
            await asyncio.sleep(0.05)
        await asyncio.sleep(2.5)
    finally:
        listener.cancel()
        await ctx.__aexit__(None, None, None)
    return " ".join(text).strip()


async def main(with_stt: bool):
    client = AsyncSarvamAI(api_subscription_key=get_settings().SARVAM_API_KEY)
    items = await build_dataset(client)
    groups = list(dict.fromkeys(i["group"] for i in items))
    print(f"{len(items)} clips\n")
    print("WHILE SHE IS SPEAKING: how many clips interrupt her (typical delay)")
    print(f"{'group':36} {'wanted':7}" + "".join(f"{name:>26}" for name in RULES))
    totals = {name: [0, 0, 0, 0] for name in RULES}      # wanted hit, wanted total, unwanted hit, unwanted total
    for group in groups:
        chosen = [i for i in items if i["group"] == group]
        row = f"{group:36} {'yes' if chosen[0]['should'] else 'no':7}"
        for name, rule in RULES.items():
            results = [rule(i["audio"], i["reference"]) for i in chosen]
            hits = [r for r in results if r is not None]
            delay = f" ({int(np.median(hits))}ms)" if hits and chosen[0]["should"] else ""
            row += f"{f'{len(hits)}/{len(chosen)}{delay}':>26}"
            if "echoing" not in group:
                k = 0 if chosen[0]["should"] else 2
                totals[name][k] += len(hits)
                totals[name][k + 1] += len(chosen)
        print(row)
    print()
    for name, (hit, wanted, false, unwanted) in totals.items():
        print(f"{name:26} caller heard {100 * hit / wanted:5.1f}%   wrongly interrupted {100 * false / unwanted:5.1f}%   (echo listed separately)")

    print("\nWHILE SHE IS SILENT: speech clips that would get a reply, with the caller-level check")
    print("(before the check, every clip speech-to-text writes down got one: run with --stt to see which)")
    for group in groups:
        chosen = [i for i in items if i["group"] == group]
        if group != "noises" and "echoing" not in group:
            got = sum(answered(i["audio"], i["reference"]) for i in chosen)
            print(f"{group:36} wanted {'yes' if chosen[0]['should'] else 'no':3}  answered {got}/{len(chosen)}")

    if with_stt:
        print("\nWHAT SPEECH-TO-TEXT WRITES DOWN (without any check, each of these gets a reply)")
        wanted = [i for i in items if i["group"] in ("caller, very soft voice",)][:3]
        other = [i for i in items if i["group"].startswith("background") or i["group"] in ("noises", 'short "hmm / haan / achha"')]
        sem = asyncio.Semaphore(3)

        async def one(i):
            async with sem:
                return await heard_by_sarvam(client, i["audio"])

        chosen = wanted + other
        for item, heard in zip(chosen, await asyncio.gather(*[one(i) for i in chosen])):
            print(f"{item['group']:36} {item['name']:22} {dbfs(item['audio']):4.0f} dB  {heard or '-'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stt", action="store_true")
    asyncio.run(main(parser.parse_args().stt))
