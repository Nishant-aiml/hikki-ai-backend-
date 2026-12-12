import pytest

from app.i18n import bridge
from app.i18n.detect import EN, HI_DEV, HINGLISH, MR_DEV, MR_ROMAN, UNKNOWN, classify, conversation_lang
from app.llm.client import TokenUsage


@pytest.fixture(autouse=True)
def _no_llm_language_detect(monkeypatch):
    """conversation_lang() now tries an LLM judgment first (app/i18n/detect.py,
    detect_language_llm) — these tests exercise the word-list fallback behavior specifically, so
    stub the LLM call out to a miss (None) rather than hitting a real provider in unit tests.
    Tests that want to exercise the LLM-judged path override this explicitly."""
    import app.i18n.detect as detect_module

    async def _miss(text, *, private=False):
        return None, TokenUsage()

    monkeypatch.setattr(detect_module, "detect_language_llm", _miss)


@pytest.mark.parametrize("text,expected", [
    ("aaj mala khup kantala aalay, kahi suchat nahi", MR_ROMAN),
    ("tu kay karte aahes ata?", MR_ROMAN),
    ("today was so boring yaar, mala kahi suchat nahi", MR_ROMAN),
    ("आज मला तुझी खूप आठवण येतेय, काय करतेयस?", MR_DEV),
    ("मी ऑफिसमधून आलो, खूप थकलोय. तू जेवलीस का?", MR_DEV),
    ("आज बहुत अकेला महसूस हो रहा है, तुम कहाँ हो?", HI_DEV),
    ("yaar kal raat neend hi nhi aayi, tumhare baare me soch rha tha", HINGLISH),
    ("kya kar rahe ho", HINGLISH),
    ("honestly i just want someone to talk to tonight", EN),
    ("\U0001F97A", UNKNOWN),
])
def test_classify(text, expected):
    assert classify(text) == expected


@pytest.mark.parametrize("text", [
    "so bore today",                       # "bore" is a plain English/Hinglish loanword, not Marathi
    "yaar bore ho gaya hoon",
    "kal se bore ho raha hai",
    "bahut bore lag raha hai",
    "mujhe aaj bore laga",
    "itna trasdayak din tha yaar",          # त्रास/trasdayak is shared Hindi/Marathi vocabulary
])
def test_classify_does_not_misread_shared_loanwords_as_marathi(text):
    # Regression (2026-12-01): "bore" and "trase"/"trasdayak" were briefly in _MARATHI_ROMAN and
    # misclassified plain Hinglish/English as Marathi ("so bore today" -> mr_roman) — removed
    # because they aren't actually Marathi-exclusive, per this file's own stated design rule.
    assert classify(text) != MR_ROMAN


async def test_ambiguous_message_inherits_the_recent_language():
    history = [{"role": "user", "content": "mala khup kantala aalay"}, {"role": "assistant", "content": "x"}]
    assert (await conversation_lang("hmm", history))[0] == MR_ROMAN
    assert (await conversation_lang("\U0001F97A", []))[0] == HINGLISH
    assert (await conversation_lang("kya kar rahe ho", history))[0] == MR_ROMAN     # a short Hindi phrase after Marathi sticks (QA)
    assert (await conversation_lang("aaj mera din bahut accha tha tum batao kya kiya", history))[0] == HINGLISH   # a full switch wins


def test_polite_marathi_becomes_informal():
    assert bridge.informalize_marathi("Tumhi kay karat ahat? Mi tumachyasathi kahi tari karte, sanga na") == \
        "tu kay karat ahes? Mi tujhyasathi kahi tari karte, sang na"
    assert bridge.informalize_marathi("तुम्ही काय करताय, तुमच्यासोबत बोलायचं आहे, सांगा") == "तू काय करताय, तुझ्यासोबत बोलायचं आहे, सांग"


def test_informalize_leaves_ordinary_words_alone():
    assert bridge.informalize_marathi("mala tula bhetaila avadel, mazya ghari ye") == "mala tula bhetaila avadel, mazya ghari ye"


def test_informalize_handles_aika_imperative():
    # Added 2026-11-30 alongside the other common-verb imperatives (sanga/kara/bagha/bola).
    assert bridge.informalize_marathi("ऐका ना काय म्हणतोय") == "ऐक ना काय म्हणतोय"
    assert bridge.informalize_marathi("aika na kay mhanto") == "aik na kay mhanto"


@pytest.mark.parametrize("text", [
    "झालं का सगळं?", "मला असं वाटतंय की उशीर होईल", "आज मस्त, छान वाटलं",
    "म्हणजे नक्की काय बोलायचं आहे तुला", "मला ते पाहिजे", "सकाळपासून कंटाळा आलाय",
    "तुझ्या सोबत बोलायला आवडतं", "असं काही नाही",
])
def test_classify_catches_golden_dataset_marathi_vocabulary(text):
    # These words were added to _MARATHI_DEV on 2026-11-30 after mining marathi_companion_sample.jsonl
    # — each is Marathi-distinctive (not a Hindi word), so a miss here means that turn never reaches
    # the bridge in app/i18n/bridge.py at all.
    assert classify(text) == MR_DEV


def test_marathi_crisis_line_is_appended_verbatim_and_not_translated():
    reply = bridge.with_crisis_line("मी इथे आहे")
    assert reply.endswith(bridge.MARATHI_CRISIS_LINE)
    assert "14416" in reply
    assert reply.startswith("मी इथे आहे")


async def test_localize_is_a_noop_for_hinglish_and_when_disabled(monkeypatch):
    assert await bridge.localize_reply("hmm kya hua|||bata", HINGLISH, avatar_gender="female") == "hmm kya hua|||bata"
    monkeypatch.setattr(bridge, "enabled", lambda: False)
    assert await bridge.localize_reply("hmm kya hua", MR_ROMAN, avatar_gender="female") == "hmm kya hua"


async def test_localize_translates_each_bubble_keeps_emoji_and_falls_back_on_failure(monkeypatch):
    monkeypatch.setattr(bridge, "enabled", lambda: True)
    calls = []

    async def fake(text, target, *, gender, output_script, timeout):
        calls.append((text, target, gender, output_script))
        return None if "fail" in text else f"MR({text})"

    monkeypatch.setattr(bridge, "_translate", fake)
    out = await bridge.localize_reply("arre kya hua \U0001F97A|||please fail", MR_ROMAN, avatar_gender="female")
    assert out == "MR(arre kya hua) \U0001F97A|||please fail"      # second bubble keeps the original
    assert calls[0][1:] == ("mr-IN", "female", "roman")
    out_voice = await bridge.localize_reply("kya hua", MR_ROMAN, avatar_gender="female", voice=True)
    assert calls[-1][3] == "spoken-form-in-native" and out_voice == "MR(kya hua)"


async def test_marathi_sticks_through_a_stray_hindi_word_but_not_a_real_switch():
    from app.i18n.detect import HI_DEV, MR_DEV, conversation_lang as c

    mr = "मला आज खूप कंटाळा आलाय"
    h = lambda *m: [{"role": "user", "content": x} for x in m]
    assert (await c("हाँ ठीक है", h(mr)))[0] == MR_DEV                       # one short Hindi message: still Marathi
    assert (await c("क्या हुआ", h(mr, "हाँ ठीक है")))[0] == MR_DEV            # second one: still within the grace
    assert (await c("तुम बताओ", h(mr, "हाँ ठीक है", "क्या हुआ")))[0] == HI_DEV  # a third in a row: really Hindi now
    assert (await c("आज मेरा दिन बहुत अच्छा रहा तुम बताओ क्या किया", h(mr)))[0] == HI_DEV   # a full Hindi sentence switches at once
    assert (await c("आज मेरा दिन अच्छा था", h("कैसे हो", "मैं ठीक हूँ")))[0] == HI_DEV      # nothing Marathi before: unchanged


async def test_llm_judgment_overrides_wordlist_and_logs_disagreement(monkeypatch, caplog):
    """When the LLM call succeeds and disagrees with the word-list guess, its answer wins and the
    disagreement is logged for the review loop (app.i18n.detect.review) — see
    LANGUAGE_DETECT_LLM_ENABLED in app/core/config.py."""
    import logging

    import app.i18n.detect as detect_module

    async def _llm_says_marathi(text, *, private=False):
        return MR_ROMAN, TokenUsage(input_tokens=5, output_tokens=1, total_tokens=6)

    monkeypatch.setattr(detect_module, "detect_language_llm", _llm_says_marathi)
    with caplog.at_level(logging.WARNING, logger="app.i18n.detect.review"):
        # A brand-new Marathi word the word lists don't know would word-list-classify as HINGLISH;
        # the stubbed LLM call insists it's Marathi, and that should win.
        lang, usage = await conversation_lang("totally novel marathi slang the wordlist cant catch", [])
    assert lang == MR_ROMAN
    assert usage.total_tokens == 6
    assert any("disagreement" in r.message for r in caplog.records)


async def test_llm_miss_falls_back_to_wordlist_silently(caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="app.i18n.detect.review"):
        lang, usage = await conversation_lang("kya kar rahe ho", [])
    assert lang == HINGLISH
    assert usage == TokenUsage()
    assert not any("disagreement" in r.message for r in caplog.records)


async def test_use_llm_false_never_calls_the_llm_judge(monkeypatch):
    """Voice (app/voice/sarvam_session.py) passes use_llm=False so this call can never add LLM
    latency before a call turn's reply even starts — found by a peer session's review, 2026-11-30."""
    import app.i18n.detect as detect_module

    async def _boom(text, *, private=False):
        raise AssertionError("detect_language_llm should not be called when use_llm=False")

    monkeypatch.setattr(detect_module, "detect_language_llm", _boom)
    lang, usage = await conversation_lang("aaj mala khup kantala aalay", [], use_llm=False)
    assert lang == MR_ROMAN
    assert usage == TokenUsage()
