import asyncio
from types import SimpleNamespace

from app.voice.speech_text import (
    SpokenPicker,
    caller_sounds_low,
    prepare_for_speech,
    speech_chunks,
    tune_emotion,
)


def test_nothing_bracketed_reaches_the_voice():
    assert prepare_for_speech("[soft] बता ना <laugh> मैं (हँसते हुए) हूँ *smiles*") == "बता ना मैं हूँ"
    assert prepare_for_speech("नया *weekend* प्लान है?") == "नया weekend प्लान है?"      # emphasis keeps its word


def test_punctuation_is_made_speakable():
    assert prepare_for_speech("अरे...क्या हुआ?!") == "अरे... क्या हुआ?"
    assert prepare_for_speech("क्या बात है!!! \n\nबताओ ना") == "क्या बात है! बताओ ना"
    assert prepare_for_speech("आज थक गए\nआराम करो") == "आज थक गए। आराम करो"
    assert prepare_for_speech("सुनो — एक बात; ज़रूरी है") == "सुनो, एक बात, ज़रूरी है"


# Real Hinglish the removed word rewrites broke, plus everyday lines. None may change at all.
_UNTOUCHED = (
    "ओह, कोई गलती हो गई क्या?", "वाह, आज तो बहुत मस्ती हो रही है!", "ये app काफ़ी उपयोगी है, है ना?",
    "लगता है कोई बात हुई हो, बताओ?", "अगर party चल रही हो तो मुझे भी बुलाना।", "तुम बताओ कोई गलती हो गई क्या?",
    "सबको मेरी तरफ़ से hi बोलना।", "हाँ, पर आज नहीं।", "अच्छा जी, फिर क्या हुआ?", "तू bike le hi आया, kya बात है",
    "Abhi से बात हुई क्या?", "बस 5-6 घंटे, फिर free हूँ।", "Pune (Baner) में रहती हूँ।", "क्या तुम तरस रही हो?",
    "डरती है तू? कल तो तू धमाल करेगी।", "That sounds great, tell me more?",
)


def test_everyday_hinglish_passes_through_unchanged():
    for line in _UNTOUCHED:
        assert prepare_for_speech(line) == line, line
        assert " ".join(speech_chunks(line, final=True)[0]) == line, line


def test_a_short_opener_stays_with_its_sentence_and_ellipsis_does_not_split():
    chunks, rest = speech_chunks("अरे... क्या हुआ? आज आवाज़ बड़ी धीमी लग रही है। बता ना, मैं हूँ।", final=True)
    assert chunks == ["अरे... क्या हुआ? आज आवाज़ बड़ी धीमी लग रही है।", "बता ना, मैं हूँ।"] and rest == ""


def test_streamed_chunking_matches_and_loses_nothing():
    text = "क्या! सच में? अरे वाह, मुझे पता था तू कर लेगा! अब treat कब दे रहा है?"
    buffer, got = "", []
    for ch in text:
        buffer += ch
        done, buffer = speech_chunks(buffer, final=False)
        got += done
    got += speech_chunks(buffer, final=True)[0]
    assert got == speech_chunks(text, final=True)[0]
    assert " ".join(got) == text


def test_lively_tone_is_calmed_only_when_the_caller_sounds_low():
    for line in ("आज boss ने सबके सामने डाँटा", "kal mera interview hai, darr lag raha hai", "मी खूप थकलोय आज",
                 "यार मूड ख़राब है", "i am so tired"):
        assert tune_emotion("playful", line) == "warm", line
    assert tune_emotion("excited", "मुझे job मिल गई!") == "excited"
    assert tune_emotion("sad", "आज boss ने डाँटा") == "sad"
    assert not caller_sounds_low("मैंने order कर दिया")      # "डर" inside another word does not count


def _pick(chunks, cap=2):
    picker, said = SpokenPicker(cap), []
    for chunk in chunks:
        now, done = picker.offer(chunk)
        said += now
        if done:
            return said
    return said + picker.finish()


def test_a_short_reply_keeps_its_answer_and_its_question():
    reply = ["अच्छा सवाल पूछा तुमने।", "मुझे तो पाव भाजी बहुत पसंद है।", "तुम्हारा favourite क्या है?", "और बताओ?"]
    assert _pick(reply) == reply[:3]
    assert _pick(["आज मज़ा आ गया मुझे।", "पूरा दिन अच्छा रहा।"]) == ["आज मज़ा आ गया मुझे।", "पूरा दिन अच्छा रहा।"]


def test_a_long_reply_drops_the_filler_but_keeps_the_question():
    long = "और " * 25 + "बस।"
    assert _pick(["वाह, क्या बात है!", long, "अब treat कब दोगे?"]) == ["वाह, क्या बात है!", "अब treat कब दोगे?"]
    assert _pick(["वाह, क्या बात है!", long]) == ["वाह, क्या बात है!", long]          # no question: still said
    assert _pick(["पहला वाक्य यहाँ है।", "दूसरा वाक्य यहाँ है।", long, "कब?"]) == [
        "पहला वाक्य यहाँ है।", "दूसरा वाक्य यहाँ है।"]                      # stops waiting for a question
    assert _pick(["a b?", "c d?"], cap=0) == ["a b?", "c d?"] and _pick(["a b.", "c d?"], cap=1) == ["a b."]


class _Llm:
    async def astream_text(self, messages):
        for piece in ("[playful] ओह... क्या हुआ? [soft] आज तो बहुत बुरा लगा होगा। ", "*sighs* बताओ ना, ", "boss ने क्या कहा?"):
            yield piece


class _Tts:
    def __init__(self):
        self.calls = []

    async def convert_stream(self, **kw):
        self.calls.append(kw)
        yield b"\x01\x00" * 2000


def _run(monkeypatch, layer: bool):
    from app.voice import sarvam_session as ss

    monkeypatch.setattr(ss, "AsyncSarvamAI", lambda **k: SimpleNamespace(text_to_speech=_Tts()))
    sess = ss.SarvamVoiceSession({"name": "Riya", "gender": "female", "persona": "p"}, "hi", "kavya", "male")
    sess._llm = _Llm()
    sess._settings = sess._settings.model_copy(update={
        "VOICE_SPEECH_LAYER": layer, "VOICE_STREAM_SENTENCES": True, "VOICE_MAX_SPOKEN_SENTENCES": 2,
        "SARVAM_TTS_MODEL": "bulbul:v4-flash",
    })
    asyncio.run(sess._run_turn("आज boss ने सबके सामने डाँटा"))
    frames = []
    while not sess._queue.empty():
        kind, payload = sess._queue.get_nowait()
        if kind == "audio":
            frames.append(payload)
    return sess, sess._client.text_to_speech.calls, frames


def test_layer_speaks_the_whole_reply_cleanly_with_a_pause_between_sentences(monkeypatch):
    sess, calls, frames = _run(monkeypatch, layer=True)
    spoken = " ".join(c["text"] for c in calls)
    assert "[" not in spoken and "*" not in spoken
    assert "boss ने क्या कहा?" in spoken                                     # the question survives the cap
    silence = [f for f in frames if f and not any(f)]
    assert len(silence) == len(calls) - 1 and len(calls) == 2
    warm_pace = sess._delivery_params("warm")["pace"]
    assert all(c["pace"] == warm_pace for c in calls)                        # [playful] calmed for bad news


def test_layer_off_keeps_the_previous_behaviour(monkeypatch):
    _, calls, frames = _run(monkeypatch, layer=False)
    assert calls[0]["text"].startswith("ओह...") and "क्या कहा" not in " ".join(c["text"] for c in calls)
    assert not [f for f in frames if f and not any(f)]
