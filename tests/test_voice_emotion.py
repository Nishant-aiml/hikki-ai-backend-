from app.voice.sarvam_session import VOICE_EMOTIONS, _EmotionTagParser, clean_for_speech


def _run(chunks):
    p = _EmotionTagParser()
    out = "".join(p.feed(c) for c in chunks) + p.flush()
    return p.emotion, out


def test_tag_in_one_chunk():
    assert _run(["[teasing] अरे क्या हुआ?"]) == ("teasing", "अरे क्या हुआ?")


def test_tag_split_across_chunks():
    assert _run(["[te", "asing", "] hmm", " bore?"]) == ("teasing", "hmm bore?")


def test_no_tag_passes_text_through_untouched():
    assert _run(["अरे ", "क्या हुआ?"]) == (None, "अरे क्या हुआ?")


def test_bracket_that_never_closes_is_not_swallowed():
    emotion, out = _run(["[this is not a tag at all and goes on", " forever"])
    assert emotion is None and out.startswith("[this is not a tag")


def test_tag_only_reply_yields_empty_text():
    assert _run(["[soft]"]) == ("soft", "")


def test_every_mapped_emotion_stays_in_sarvams_ranges():
    for pace, pitch, loud in VOICE_EMOTIONS.values():
        assert 0.8 <= pace <= 1.2 and -0.2 <= pitch <= 0.2 and 0.7 <= loud <= 1.3


def test_clean_for_speech_drops_emoji_and_extra_spaces():
    assert clean_for_speech("अरे  \U0001F60F क्या हुआ \U0001F97A") == "अरे क्या हुआ"


def test_tts_params_v3_has_temperature_and_no_pitch_or_loudness():
    from app.voice.sarvam_session import tts_voice_params

    calm = tts_voice_params("bulbul:v3", 1.0, 0.1, 1.0, 0.8, "sad")
    lively = tts_voice_params("bulbul:v3", 1.0, 0.1, 1.0, 0.8, "excited")
    assert set(calm) == {"pace", "temperature"}
    assert lively["temperature"] > calm["temperature"]
    assert 0.3 <= calm["temperature"] <= lively["temperature"] <= 1.0


def test_tts_params_v2_keeps_pitch_and_loudness():
    from app.voice.sarvam_session import tts_voice_params

    assert set(tts_voice_params("bulbul:v2", 1.0, 0.1, 1.0, 0.8, "warm")) == {"pace", "pitch", "loudness"}


def test_voice_prompt_is_lean_and_keeps_the_clock_last():
    from datetime import datetime

    from app.graph.persona_prompt import build_system_prompt, build_voice_prompt

    persona = {"name": "Riya", "gender": "female", "persona": "You are Riya, a playful 25-year-old.", "talking_style": "playful"}
    now = datetime(2026, 10, 31, 14, 43)
    lean = build_voice_prompt(persona, "hi", user_gender="male", now=now)
    full = build_system_prompt(persona, "hi", modality="voice", user_gender="male", now=now)
    assert len(lean) < len(full) * 0.7
    assert "emotion tag" in lean and "Devanagari" in lean and "WOMAN" in lean
    assert lean.index("Right now") > lean.index("Samples of the attitude")


def test_tts_temperature_never_goes_above_sarvams_safe_range():
    from app.voice.sarvam_session import VOICE_EMOTION_TEMPERATURE_OFFSET, tts_voice_params

    for emotion in list(VOICE_EMOTION_TEMPERATURE_OFFSET) + [None]:
        assert 0.4 <= tts_voice_params("bulbul:v3", 1.0, 0, 1.0, 0.95, emotion)["temperature"] <= 0.8


def test_clean_for_speech_drops_quote_marks_but_keeps_apostrophes():
    assert clean_for_speech("तो बस ‘कुछ नहीं’ है? don’t \"ok\"") == "तो बस कुछ नहीं है? don’t ok"


def test_dump_spoken_reply_writes_wav_and_loudness_json(tmp_path):
    import array
    import json
    import wave

    from app.voice.sarvam_session import dump_spoken_reply

    quiet, loud = [100] * 2400, [30000] * 2400  # 0.1 s each at 24 kHz
    pcm = array.array("h", quiet + loud).tobytes()
    dump_spoken_reply(str(tmp_path), pcm, 24000, {"text": "हम्म", "emotion": "warm"})
    wav_file, json_file = sorted(tmp_path.glob("*.wav"))[0], sorted(tmp_path.glob("*.json"))[0]
    with wave.open(str(wav_file)) as w:
        assert w.getframerate() == 24000 and w.getnframes() == 4800
    info = json.loads(json_file.read_text(encoding="utf-8"))
    assert info["seconds"] == 0.2 and info["peak"] == 30000 and info["text"] == "हम्म"
    assert info["rms_per_100ms"] == [100, 30000] and info["last_100ms_rms"] == 30000


def test_dump_spoken_reply_never_raises(tmp_path):
    from app.voice.sarvam_session import dump_spoken_reply

    blocker = tmp_path / "file"
    blocker.write_text("x")
    dump_spoken_reply(str(blocker / "sub"), b"\0\0", 24000, {})  # directory can't be created


def test_pcm_aligner_never_emits_a_half_sample_and_loses_no_bytes():
    from app.voice.sarvam_session import PcmAligner

    # The real split seen from Sarvam: 8943 + 7775 bytes, plus 340-byte slivers.
    stream = bytes(range(256)) * 200
    sizes = [16378, 8700, 340, 8943, 7775, 340, 340]
    chunks, pos = [], 0
    for n in sizes:
        chunks.append(stream[pos:pos + n])
        pos += n
    total = stream[:pos]

    aligner, frames = PcmAligner(), []
    for c in chunks:
        frames.append(aligner.feed(c))
    frames.append(aligner.flush())

    assert all(len(f) % 2 == 0 for f in frames)
    assert b"".join(frames) == total[: len(total) - len(total) % 2]
    assert len(total) % 2 == 0 and b"".join(frames) == total  # nothing lost when the stream is even


def test_pcm_aligner_merges_tiny_frames():
    from app.voice.sarvam_session import PcmAligner

    aligner = PcmAligner(min_frame=1920)
    assert aligner.feed(b"\x01\x02" * 100) == b""      # 200 bytes: held back
    assert len(aligner.feed(b"\x01\x02" * 1000)) == 2200
    assert aligner.flush() == b""


def test_ensure_terminal_punctuation():
    from app.voice.sarvam_session import ensure_terminal_punctuation as e

    assert e("अरे क्या हाल है") == "अरे क्या हाल है।"
    assert e("good morning sleepyhead") == "good morning sleepyhead."
    assert e("क्या हुआ?") == "क्या हुआ?" and e("वाह!") == "वाह!" and e("हम्म...") == "हम्म..."
    assert e("सच में।  ") == "सच में।" and e("") == ""


def test_voice_prompt_asks_for_punctuation_and_variety():
    from app.graph.persona_prompt import VOICE_CALL_RULES

    assert "end the reply with" in VOICE_CALL_RULES and "Never open two replies" in VOICE_CALL_RULES


def test_tts_params_v4_flash_uses_pace_pitch_loudness():
    from app.voice.sarvam_session import tts_voice_params

    assert set(tts_voice_params("bulbul:v4-flash", 1.0, 0.1, 1.0, 0.7, "warm")) == {"pace", "pitch", "loudness"}


def test_sarvam_voice_override_wins_for_every_avatar():
    import uuid
    from types import SimpleNamespace

    from app.voice.live_session import resolve_sarvam_voice_name

    s = SimpleNamespace(SARVAM_VOICE_OVERRIDE="roopa_hi_companion", SARVAM_TTS_MODEL="bulbul:v3",
                        SARVAM_VOICE_POOL_FEMALE=["ritu"], SARVAM_VOICE_POOL_MALE=["aditya"])
    assert resolve_sarvam_voice_name(uuid.uuid4(), "male", s, name="arjun") == "roopa_hi_companion"
    s.SARVAM_VOICE_OVERRIDE = None
    assert resolve_sarvam_voice_name(uuid.uuid4(), "male", s, name="arjun") == "aditya"


def test_every_avatar_has_its_own_voice_of_the_right_gender_on_v4_flash():
    import uuid
    from types import SimpleNamespace

    from app.voice.live_session import resolve_sarvam_voice_name

    s = SimpleNamespace(SARVAM_VOICE_OVERRIDE=None, SARVAM_TTS_MODEL="bulbul:v4-flash",
                        SARVAM_VOICE_POOL_FEMALE=["ritu"], SARVAM_VOICE_POOL_MALE=["aditya"])
    female = ["Ananya", "Neha", "Priya", "Riya", "Shweta", "Simran", "Tina"]
    male = ["Arjun", "Kabir", "Rohan"]
    voices = {n: resolve_sarvam_voice_name(uuid.uuid4(), "female" if n in female else "male", s, name=n)
              for n in female + male}
    assert len(set(voices.values())) == 10
    assert len({v.split("_")[0] for v in voices.values()}) == 10                # ten different speakers
    assert voices["Riya"] == "roopa_hi_companion"
    men = {"aditya", "kabir", "shubh", "mohit", "rahul", "aayan"}
    assert all(voices[n].split("_")[0] in men for n in male)
    assert not any(voices[n].split("_")[0] in men for n in female)
    newcomer = resolve_sarvam_voice_name(uuid.uuid4(), "male", s, name="Dev")   # not in the roster yet
    assert newcomer.split("_")[0] in men and newcomer not in voices.values()

    seeded_females = [f"{n} (DRAFT NAME)" for n in ("Shweta", "Meher", "Anika", "Kavya", "Simran", "Priya", "Diya")]
    seeded_males = [f"{n} (DRAFT NAME)" for n in ("Arjun", "Kabir", "Rohan")]
    seeded_voices = {
        n: resolve_sarvam_voice_name(uuid.uuid4(), "female" if n in seeded_females else "male", s, name=n)
        for n in seeded_females + seeded_males
    }
    assert len(set(seeded_voices.values())) == 10
    assert len({v.split("_")[0] for v in seeded_voices.values()}) == 10


def test_stt_language_code_modes():
    from app.voice.sarvam_session import stt_language_code as f

    assert f("unknown", "hi") == "unknown"
    assert f("call", "hi", True) == "hi-IN" and f("call", "mr", True) == "mr-IN" and f("call", "en", True) == "en-IN"
    assert f("call", "ta", True) == "unknown"
    assert f("hi-IN", "mr") == "hi-IN"


def test_stt_language_only_pins_when_the_client_chose_a_language():
    from app.voice.sarvam_session import stt_language_code as f

    assert f("call", "hi", explicit=False) == "unknown"      # default Hindi call: do not pin Marathi speech to Hindi
    assert f("call", "mr", explicit=True) == "mr-IN"
    assert f("unknown", "mr", explicit=True) == "unknown"


def test_greetings_have_correct_grammar_for_each_avatar_and_caller_gender():
    from app.voice import greetings

    hi_f = [t for _, t in greetings.candidates("hi", "female", "male")]
    hi_m = [t for _, t in greetings.candidates("hi", "male", "male")]
    assert any("रही थी" in t for t in hi_f) and not any("रहा था" in t for t in hi_f)
    assert any("रहा था" in t for t in hi_m) and not any("रही थी" in t for t in hi_m)
    mr_fu = " ".join(t for _, t in greetings.candidates("mr", "female", "female"))
    mr_mu = " ".join(t for _, t in greetings.candidates("mr", "female", "male"))
    assert "आलीस" in mr_fu and "कशी आहेस" in mr_fu and "आलास" in mr_mu and "कसा आहेस" in mr_mu
    assert "{" not in mr_fu + mr_mu                                       # every placeholder was filled
    assert greetings.greeting_language("ta") == "hi" and greetings.tts_language_code("mr") == "mr-IN"


def test_greeting_pick_prefers_an_already_cached_opener():
    from app.voice import greetings

    options = greetings.candidates("hi", "female", "male")
    for _ in range(20):
        assert greetings.pick(options, lambda o: o is options[1]) == options[1]
    assert greetings.pick(options, lambda o: False) in options


class _FakeStreamLLM:
    """Writes a two-sentence reply slowly, and records when it finished."""

    def __init__(self, events):
        self.events = events

    async def astream_text(self, messages):
        import asyncio

        yield "[warm] अरे, तुम आ गए! "
        await asyncio.sleep(0.15)
        self.events.append("sentence1_written")
        yield "बोलो, कैसे हो आज? "
        await asyncio.sleep(0.4)
        yield "और क्या चल रहा है?"
        self.events.append("llm_done")


class _FakeTts:
    def __init__(self, events):
        self.events = events
        self.texts = []

    async def convert_stream(self, **kw):
        self.texts.append(kw["text"])
        self.events.append(f"tts_start:{len(self.texts)}")
        yield b"\x01\x00" * 2000


def _stubbed_session(monkeypatch, events):
    from types import SimpleNamespace

    from app.voice import sarvam_session as ss

    monkeypatch.setattr(ss, "AsyncSarvamAI", lambda **k: SimpleNamespace(text_to_speech=_FakeTts(events)))
    sess = ss.SarvamVoiceSession({"name": "Riya", "gender": "female", "persona": "p"}, "hi", "kavya", "male")
    sess._llm = _FakeStreamLLM(events)
    sess._settings = sess._settings.model_copy(update={"VOICE_STREAM_SENTENCES": True, "VOICE_MAX_SPOKEN_SENTENCES": 3})
    return sess


def test_voice_starts_speaking_before_the_reply_is_fully_written(monkeypatch):
    import asyncio

    events = []
    sess = _stubbed_session(monkeypatch, events)
    asyncio.run(sess._run_turn("कैसी हो"))
    assert events.index("tts_start:1") < events.index("llm_done"), events      # speech began while the model was still writing
    assert sess._client.text_to_speech.texts[0].startswith("अरे, तुम आ गए")
    assert len(sess._client.text_to_speech.texts) >= 2                          # later sentences follow, in order
    kinds = []
    while not sess._queue.empty():
        kinds.append(sess._queue.get_nowait()[0])
    assert kinds[0] == "audio" and kinds[-1] == "turn_complete"
    assert sess._history[-1][0] == "assistant" and "अरे, तुम आ गए" in sess._history[-1][1]


def test_one_call_mode_waits_for_the_whole_reply(monkeypatch):
    import asyncio

    events = []
    sess = _stubbed_session(monkeypatch, events)
    sess._settings = sess._settings.model_copy(update={"VOICE_STREAM_SENTENCES": False})
    asyncio.run(sess._run_turn("कैसी हो"))
    assert events.index("llm_done") < events.index("tts_start:1"), events
    assert len(sess._client.text_to_speech.texts) == 1
