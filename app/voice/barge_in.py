"""Is the caller really talking over the avatar? (2026-12-05)

Calls felt very easy to interrupt: the test page stopped her on any sound a little above silence, and
the server started listening again once it had *sent* a reply, not once the caller had *heard* it.
Silero VAD (a small neural model, MIT licence, in app/voice/models/) tells speech from knocks, typing
and hiss. Measured on a recorded call: real speech holds for 0.9 s or more even when very soft, a
stray "hmm" about 0.35 s, noises not at all. So only speech lasting VOICE_BARGE_IN_MIN_MS interrupts.

It cannot tell the caller from the avatar's own voice coming out of the speaker. That is what the
phone's or browser's echo cancellation is for, and is_echo() catches what still gets through.
"""
import re
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).parent / "models" / "silero_vad.onnx"
RATE = 16000
FRAME_SAMPLES = 512          # 32 ms, the only frame size the model takes at 16 kHz
FRAME_MS = 32
_CONTEXT_SAMPLES = 64
_ALLOWED_DIP_FRAMES = 3      # a short dip inside a word does not restart the count
PREROLL_BYTES = int(RATE * 1.2) * 2


@lru_cache
def _inference_session():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"], sess_options=options)


class SileroModel:
    """One call's streaming state for the shared model: speech probability of each 32 ms frame."""

    def __init__(self) -> None:
        self._session = _inference_session()
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), np.float32)
        self._context = np.zeros((1, _CONTEXT_SAMPLES), np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._context, frame[None, :]], axis=1)
        out, self._state = self._session.run(
            None, {"input": x, "state": self._state, "sr": np.array(RATE, np.int64)}
        )
        self._context = x[:, -_CONTEXT_SAMPLES:]
        return float(out[0, 0])


def _dbfs(powers) -> float:
    return float(10 * np.log10(np.mean(powers) + 1e-12))


class _SpeechFrames:
    """Cuts a stream into model frames and gives (is it speech, its power) for each."""

    def __init__(self, threshold: float, model=None) -> None:
        self._threshold = threshold
        self._model = model or SileroModel()
        self._pending = bytearray()

    def reset(self) -> None:
        self._model.reset()
        self._pending = bytearray()

    def raw_frames(self, pcm16: bytes):
        self._pending += pcm16
        size = FRAME_SAMPLES * 2
        while len(self._pending) >= size:
            raw = bytes(self._pending[:size])
            del self._pending[:size]
            frame = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
            yield self._model(frame) >= self._threshold, float(np.mean(np.square(frame))), raw

    def frames(self, pcm16: bytes):
        for speech, power, _raw in self.raw_frames(pcm16):
            yield speech, power


class InterruptionDetector:
    """Fed the caller's audio (16 kHz PCM16) while the avatar is audible."""

    def __init__(self, threshold: float, min_ms: int, model=None, min_dbfs: float | None = None) -> None:
        self._speech = _SpeechFrames(threshold, model)
        self._needed = max(1, min_ms // FRAME_MS)
        self.min_dbfs = min_dbfs      # speech quieter than this is somebody else in the room
        self.reset()

    def reset(self) -> None:
        self._speech.reset()
        self._recent = bytearray()
        self._powers: deque[float] = deque(maxlen=self._needed)
        self._run = self._dip = 0

    def feed(self, pcm16: bytes) -> bool:
        """True once the caller has been speaking long enough, and loudly enough, to interrupt."""
        self._recent += pcm16
        del self._recent[:-PREROLL_BYTES]
        for speech, power in self._speech.frames(pcm16):
            if speech:
                self._run, self._dip = self._run + 1, 0
                self._powers.append(power)
            else:
                self._dip += 1
                if self._dip > _ALLOWED_DIP_FRAMES:
                    self._run = 0
                    self._powers.clear()
            if self._run >= self._needed and (self.min_dbfs is None or _dbfs(self._powers) >= self.min_dbfs):
                return True
        return False

    def preroll(self) -> bytes:
        """The last second or so of audio, so the words that caused the interruption are not lost."""
        return bytes(self._recent)


class CallerLevel:
    """How loud this caller usually is. Speech-to-text writes down a television or a conversation across
    the room just as well as the caller, so something far quieter than the caller is not answered.

    Loudness is that of the loudest half second of speech. The floor follows the caller: a soft
    speaker gets a lower one."""

    MARGIN_DB = 8.0
    LOWEST_FLOOR, HIGHEST_FLOOR = -46.0, -10.0
    BEFORE_FIRST_WORDS = -46.0
    _WINDOW = 15                 # speech frames, about half a second

    def __init__(self, model=None) -> None:
        self._speech = _SpeechFrames(0.6, model)
        self._recent: deque[float] = deque(maxlen=self._WINDOW)
        self._ambient: deque[float] = deque(maxlen=40)
        self._ambient_db: float = -60.0
        self._utterance_dbs: list[float] = []
        self.usual: float | None = None
        self._calibrated: bool = False

    def observe_ambient(self, power: float) -> None:
        if 10 * np.log10(power + 1e-12) >= -36.0:
            return
        self._ambient.append(power)
        if len(self._ambient) >= 8:
            self._ambient_db = min(-38.0, _dbfs(self._ambient))

    @property
    def ambient_db(self) -> float:
        return self._ambient_db

    def observe(self, pcm16: bytes) -> None:
        """Caller audio heard while the avatar is silent."""
        for speech, power in self._speech.frames(pcm16):
            if speech:
                self._recent.append(power)
                if len(self._recent) >= self._WINDOW // 2:
                    self._utterance_dbs.append(_dbfs(self._recent))
            else:
                self.observe_ambient(power)

    def take_utterance(self) -> float | None:
        """The loudness of what was said since the last call, or None if no speech was measured."""
        if not self._utterance_dbs:
            self._recent.clear()
            return None
        s = sorted(self._utterance_dbs)
        level = s[min(len(s) - 1, int(len(s) * 0.65))]
        self._utterance_dbs.clear()
        self._recent.clear()
        return level

    def floor(self) -> float:
        if self.usual is None:
            return self.BEFORE_FIRST_WORDS
        return min(self.HIGHEST_FLOOR, max(self.LOWEST_FLOOR, self.usual - self.MARGIN_DB))

    def is_caller(self, level: float | None) -> bool:
        return level is None or level >= self.floor()

    def set_calibrated(self, usual_db: float) -> None:
        self.usual = min(-12.0, max(-42.0, float(usual_db)))
        self._calibrated = True
        self._utterance_dbs.clear()
        self._recent.clear()

    def heard(self, level: float | None) -> None:
        if level is None:
            return
        if self.usual is None:
            self.usual = min(-18.0, level)
        elif self._calibrated:
            if level >= self.usual - 10.0:
                self.usual = 0.95 * self.usual + 0.05 * min(level, self.usual + 2.0)
        elif level > self.usual:
            self.usual = 0.40 * self.usual + 0.60 * min(level, -18.0)
        elif level >= self.usual - 13.0:
            self.usual = 0.85 * self.usual + 0.15 * level


class ForegroundGate:
    """Only forwards mic audio to STT when Silero VAD + loudness match the foreground caller."""

    _OPEN_SPEECH_FRAMES = 4
    _HANGOVER_FRAMES = 20
    _PREROLL_BYTES = int(RATE * 0.85) * 2
    _TRAILING_SILENCE = b"\x00" * (int(RATE * 0.20) * 2)

    def __init__(self, caller: CallerLevel, strict: bool = True, model=None) -> None:
        self._caller = caller
        self._strict = strict
        self._speech = _SpeechFrames(0.45, model)
        self._preroll = bytearray()
        self._powers: deque[float] = deque(maxlen=6)
        self._open_powers: deque[float] = deque(maxlen=5)
        self._open = False
        self._run = 0
        self._silence_run = 0
        self._subfloor_streak = 0

    @property
    def is_open(self) -> bool:
        return self._open

    def reset(self) -> None:
        self._speech.reset()
        self._preroll.clear()
        self._powers.clear()
        self._open_powers.clear()
        self._open = False
        self._run = 0
        self._silence_run = 0
        self._subfloor_streak = 0

    def _gate_floor(self) -> float:
        base = self._caller.floor()
        uninit_min = -43.0 if self._caller.usual is None else -46.0
        return max(base, self._caller.ambient_db + 7.5, uninit_min)

    def feed(self, pcm16: bytes) -> list[bytes]:
        if not self._strict:
            return [pcm16]

        floor = self._gate_floor()
        if self._open:
            out_frames = bytearray()
            for speech, power, raw in self._speech.raw_frames(pcm16):
                if not speech:
                    self._caller.observe_ambient(power)
                frame_db = float(10 * np.log10(power + 1e-12))
                self._open_powers.append(power)
                avg_db = _dbfs(self._open_powers)
                if speech and frame_db >= floor - 8.0 and avg_db >= floor - 5.0:
                    self._silence_run = 0
                    self._subfloor_streak = 0
                    out_frames += raw
                elif speech:
                    self._subfloor_streak += 1
                    self._silence_run += 1
                    out_frames += raw if self._subfloor_streak <= 2 else (b"\x00" * len(raw))
                else:
                    self._subfloor_streak = 0
                    self._silence_run += 1
                    out_frames += raw
            if self._silence_run >= self._HANGOVER_FRAMES:
                self._open = False
                self._run = 0
                self._silence_run = 0
                self._subfloor_streak = 0
                self._powers.clear()
                self._open_powers.clear()
                self._preroll.clear()
                return [bytes(out_frames) + self._TRAILING_SILENCE]
            return [bytes(out_frames)] if out_frames else []

        self._preroll += pcm16
        if len(self._preroll) > self._PREROLL_BYTES:
            del self._preroll[:-self._PREROLL_BYTES]

        for speech, power, _raw in self._speech.raw_frames(pcm16):
            if not speech:
                self._caller.observe_ambient(power)
            frame_db = float(10 * np.log10(power + 1e-12))
            self._powers.append(power)
            avg_db = _dbfs(self._powers)
            if speech and frame_db >= floor - 2.0 and avg_db >= floor:
                self._run += 1
            else:
                self._run = max(0, self._run - 1)
            if self._run >= self._OPEN_SPEECH_FRAMES:
                self._open = True
                self._silence_run = 0
                self._open_powers.clear()
                out = bytes(self._preroll)
                self._preroll.clear()
                return [out]
        return []


# ---------------- what was heard ----------------
_WORD = re.compile(r"[a-z]+|[ऀ-ॿ]+")
_FILLERS = {"hm", "hmm", "hmmm", "mm", "mmm", "um", "umm", "uh", "ah", "हम्म", "हूँ", "हूं", "उम्म"}


def is_filler(text: str) -> bool:
    """Only a "hmm" kind of sound: no reason to drop an answer that is already on its way."""
    words = _WORD.findall(text.lower())
    return bool(words) and all(w in _FILLERS for w in words)


def is_echo(heard: str, said: str) -> bool:
    """Is what was "heard" mostly the avatar's own sentence coming back through the microphone?"""
    heard_words, said_words = _WORD.findall(heard.lower()), set(_WORD.findall(said.lower()))
    if len(heard_words) < 3 or not said_words:
        return False
    return sum(w in said_words for w in heard_words) / len(heard_words) >= 0.7
