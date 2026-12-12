import asyncio
from types import SimpleNamespace

import numpy as np

from app.voice.barge_in import FRAME_SAMPLES, CallerLevel, InterruptionDetector, is_echo, is_filler


class _Model:
    """Stands in for Silero: any frame that is not pure silence counts as speech."""

    def reset(self):
        pass

    def __call__(self, frame):
        return 0.9 if np.abs(frame).max() > 0 else 0.0


def _audio(ms: int, dbfs: float | None) -> bytes:
    n = int(16 * ms)
    if dbfs is None:
        return np.zeros(n, np.int16).tobytes()
    return np.full(n, int(32768 * 10 ** (dbfs / 20)), np.int16).tobytes()


def test_only_speech_longer_than_a_hmm_interrupts():
    assert not InterruptionDetector(0.6, 500, _Model()).feed(_audio(330, -24) + _audio(600, None))
    assert InterruptionDetector(0.6, 500, _Model()).feed(_audio(600, -24))
    dipped = InterruptionDetector(0.6, 500, _Model())
    assert dipped.feed(_audio(300, -24) + _audio(64, None) + _audio(300, -24))       # a short dip inside a word


def test_speech_far_quieter_than_the_floor_does_not_interrupt():
    quiet = InterruptionDetector(0.6, 500, _Model(), min_dbfs=-36)
    assert not quiet.feed(_audio(2000, -42))
    assert quiet.feed(_audio(700, -24))
    assert len(quiet.preroll()) == int(16000 * 1.2) * 2


def test_the_floor_follows_the_caller():
    caller = CallerLevel(_Model())
    assert caller.is_caller(-45)                        # nothing known yet: only near silence is dropped
    caller.observe(_audio(800, -24))
    caller.heard(caller.take_utterance())
    assert caller.is_caller(-28) and not caller.is_caller(-42)
    soft = CallerLevel(_Model())
    soft.observe(_audio(800, -40))
    soft.heard(soft.take_utterance())
    assert soft.is_caller(-42)
    assert soft.take_utterance() is None and soft.is_caller(None)


def test_the_real_model_ignores_silence_and_noise():
    noise = (np.random.default_rng(1).standard_normal(32000) * 1500).astype(np.int16).tobytes()
    for audio in (_audio(2000, None), noise):
        assert not InterruptionDetector(0.6, 500).feed(audio)
    assert FRAME_SAMPLES == 512


def test_fillers_and_her_own_voice_are_recognised():
    assert is_filler("Hmm.") and is_filler("हम्म हम्म")
    assert not is_filler("हम") and not is_filler("hmm रुको")      # "हम" is the word "we"
    said = "अच्छा जी, अब याद आई मेरी? आज पूरा दिन क्या किया?"
    assert is_echo("अब याद आई मेरी आज पूरा", said)
    assert not is_echo("रुको मुझे कुछ बताना है", said) and not is_echo("याद आई", said)


class _Stt:
    def __init__(self):
        self.sent = 0

    async def transcribe(self, audio, **kw):
        self.sent += 1


def _session(monkeypatch):
    from app.voice import sarvam_session as ss

    monkeypatch.setattr(ss, "AsyncSarvamAI", lambda **k: SimpleNamespace())
    sess = ss.SarvamVoiceSession({"name": "Riya", "gender": "female", "persona": "p"}, "hi", "kavya", "male")
    sess._detector = InterruptionDetector(0.6, 500, _Model())
    sess._caller = CallerLevel(_Model())
    sess._stt_socket = _Stt()
    sess._debug_dir = None
    return sess


def _drain(sess):
    items = []
    while not sess._queue.empty():
        items.append(sess._queue.get_nowait()[0])
    return items


def test_the_mic_stays_closed_while_she_is_heard_and_speech_over_her_interrupts(monkeypatch):
    sess = _session(monkeypatch)

    async def run():
        sess._queue.put_nowait(("audio", b"\x01\x00" * 24000 * 3))        # three seconds of her voice
        async for _ in sess.receive():
            break
        assert sess._audible()                                            # sent in an instant, still being heard
        sess._queue.put_nowait(("audio", b"\x01\x00" * 100))              # more of the reply, not sent yet
        await sess.send_audio_chunk(_audio(1000, None))                   # silence or noise: nothing happens
        assert sess._stt_socket.sent == 0 and sess._audible()
        for _ in range(8):
            await sess.send_audio_chunk(_audio(100, -24))
        assert not sess._audible() and sess._stt_socket.sent >= 1         # their words reach speech-to-text
        assert _drain(sess) == ["interrupted"]                            # the unsent audio was dropped

    asyncio.run(run())


def test_turns_are_joined_filtered_or_ignored(monkeypatch):
    sess = _session(monkeypatch)
    started = []

    async def fake_turn(text, is_opener=False):
        started.append(text)
        await asyncio.sleep(0.2)

    monkeypatch.setattr(sess, "_run_turn", fake_turn)

    async def run():
        sess._caller.observe(_audio(800, -24))
        sess._start_turn("बढ़िया, आप बताइए")
        await asyncio.sleep(0)
        sess._start_turn("Hmm")                                   # a hmm while the answer is coming
        sess._start_turn("और आज क्या किया")                          # more words: one answer for both
        await asyncio.sleep(0)
        assert started == ["बढ़िया, आप बताइए", "बढ़िया, आप बताइए और आज क्या किया"]
        sess._turn_task.cancel()
        await asyncio.sleep(0)
        sess._caller.observe(_audio(800, -44))
        sess._start_turn("आज शाम की खबरों में")                       # a television across the room
        await asyncio.sleep(0)
        assert len(started) == 2
        sess._after_barge_in, sess._reply_text = True, "अच्छा जी, अब याद आई मेरी?"
        sess._start_turn("अच्छा जी अब याद आई")                        # her own voice came back
        await asyncio.sleep(0)
        assert len(started) == 2 and sess._detector is None

    asyncio.run(run())


def test_foreground_gate_blocks_close_bystander():
    from app.voice.barge_in import ForegroundGate

    caller = CallerLevel(_Model())
    caller.set_calibrated(-20.0)                                        # floor becomes -25.0 dB
    gate = ForegroundGate(caller, strict=True, model=_Model())
    # Close bystander at -29 dB (below -25 dB floor) never opens the gate
    assert gate.feed(_audio(400, -29)) == []
    assert not gate.is_open
    # Caller at -18 dB opens the gate cleanly
    assert len(gate.feed(_audio(256, -18))) >= 1
    assert gate.is_open
