"""Voice pipeline fallbacks: Gemini TTS fallback and Groq Whisper STT fallback (Option A).

Sarvam (`bulbul:v4-flash` TTS and `saaras:v4` STT) remains primary; these helpers are
invoked only when Sarvam fails or disconnects during a call.
"""
import asyncio
import io
import logging
import wave
from collections import deque
from collections.abc import Awaitable, Callable

import httpx
import numpy as np

from app.voice.barge_in import FRAME_MS, FRAME_SAMPLES, RATE, SileroModel

logger = logging.getLogger("app.voice.fallbacks")

GROQ_TRANSCRIPTIONS_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


def _strip_wav_header(audio: bytes) -> bytes:
    """Strip a 44-byte RIFF/WAVE header if present so callers always receive raw PCM16."""
    if len(audio) > 44 and audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
        data_idx = audio.find(b"data")
        if 0 <= data_idx <= 64 and data_idx + 8 <= len(audio):
            pcm = audio[data_idx + 8 :]
            return pcm[: len(pcm) - len(pcm) % 2]
        pcm = audio[44:]
        return pcm[: len(pcm) - len(pcm) % 2]
    return audio[: len(audio) - len(audio) % 2]


async def gemini_tts_pcm(
    text: str,
    voice_name: str,
    api_key: str,
    model: str,
) -> bytes:
    """Synthesize `text` via Gemini TTS and return raw 24 kHz mono PCM16 bytes."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
            )
        ),
    )
    response = await client.aio.models.generate_content(
        model=model,
        contents=f"Speak this line naturally without adding any extra words: {text}",
        config=config,
    )
    chunks: list[bytes] = []
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline = getattr(part, "inline_data", None)
            data = getattr(inline, "data", None) if inline is not None else None
            if isinstance(data, (bytes, bytearray)) and data:
                chunks.append(_strip_wav_header(bytes(data)))
    return b"".join(chunks)


def pcm16_to_wav(pcm16: bytes, sample_rate: int = RATE) -> bytes:
    """Wrap raw mono 16-bit PCM bytes in a WAV container for Whisper multipart upload."""
    aligned = pcm16[: len(pcm16) - len(pcm16) % 2]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(aligned)
    return buf.getvalue()


async def groq_whisper_transcribe(
    pcm16: bytes,
    api_key: str,
    model: str = "whisper-large-v3-turbo",
    language: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    """Transcribe a buffered 16 kHz mono PCM16 utterance via Groq Whisper."""
    wav_bytes = pcm16_to_wav(pcm16, RATE)
    headers = {"Authorization": f"Bearer {api_key}"}
    data: dict[str, str] = {"model": model, "response_format": "json"}
    if language and language in ("en", "hi", "mr"):
        data["language"] = language
    files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
    async with httpx.AsyncClient(timeout=15.0, transport=transport) as client:
        resp = await client.post(GROQ_TRANSCRIPTIONS_URL, headers=headers, data=data, files=files)
        resp.raise_for_status()
        payload = resp.json()
    return (payload.get("text") or "").strip()


class GroqSttFallback:
    """VAD-gated utterance buffer that transcribes via Groq Whisper when Sarvam STT is down."""

    def __init__(
        self,
        api_key: str,
        model: str,
        on_transcript: Callable[[str], Awaitable[None] | None],
        language: str | None = None,
        vad_threshold: float = 0.5,
        silence_ms: int = 640,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._on_transcript = on_transcript
        self._language = language
        self._vad_threshold = vad_threshold
        self._silence_frames = max(1, silence_ms // FRAME_MS)
        self._transport = transport
        try:
            self._vad = SileroModel()
        except Exception:
            self._vad = None
        self._pcm_tail = bytearray()
        self._preroll: deque[bytes] = deque(maxlen=10)
        self._speech_buf = bytearray()
        self._in_speech = False
        self._silent_count = 0
        self._tasks: set[asyncio.Task] = set()

    def _is_speech(self, frame_bytes: bytes) -> bool:
        samples = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if self._vad is not None:
            return self._vad(samples) >= self._vad_threshold
        rms_db = float(10 * np.log10(np.mean(samples * samples) + 1e-12))
        return rms_db > -40.0

    def feed(self, pcm16_bytes: bytes) -> None:
        self._pcm_tail += pcm16_bytes
        frame_bytes = FRAME_SAMPLES * 2
        while len(self._pcm_tail) >= frame_bytes:
            chunk = bytes(self._pcm_tail[:frame_bytes])
            del self._pcm_tail[:frame_bytes]
            self._process_frame(chunk)

    def _process_frame(self, chunk: bytes) -> None:
        speaking = self._is_speech(chunk)
        if speaking:
            if not self._in_speech:
                self._in_speech = True
                for pre in self._preroll:
                    self._speech_buf += pre
                self._preroll.clear()
            self._speech_buf += chunk
            self._silent_count = 0
            return

        if not self._in_speech:
            self._preroll.append(chunk)
            return

        self._speech_buf += chunk
        self._silent_count += 1
        if self._silent_count >= self._silence_frames:
            utterance = bytes(self._speech_buf)
            self._speech_buf.clear()
            self._in_speech = False
            self._silent_count = 0
            if self._vad is not None:
                self._vad.reset()
            self._dispatch(utterance)

    def _dispatch(self, utterance: bytes) -> None:
        # Ignore tiny <250ms blips.
        if len(utterance) < RATE * 2 // 4:
            return

        async def _run() -> None:
            try:
                text = await groq_whisper_transcribe(
                    utterance,
                    self._api_key,
                    model=self._model,
                    language=self._language,
                    transport=self._transport,
                )
                if text:
                    res = self._on_transcript(text)
                    if asyncio.iscoroutine(res):
                        await res
            except Exception:
                logger.warning("Groq Whisper STT fallback failed", exc_info=True)

        task = asyncio.create_task(_run())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def close(self) -> None:
        for t in list(self._tasks):
            if not t.done():
                t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
