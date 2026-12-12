from app.core.reply_guard import needs_rewrite
from app.graph.persona_prompt import reply_example_lines
from app.i18n.detect import language_cue

EX = reply_example_lines()


def test_verbatim_example_is_flagged():
    assert needs_rewrite("arre kya hua mere baby ko? \U0001f97a|||bata kisne mood kharab kiya, main uski class leti hoon", ["arre kya hua mere baby ko?", "bata kisne mood kharab kiya, main uski class leti hoon"], []) == "copied_example"


def test_lightly_edited_example_is_still_flagged():
    assert needs_rewrite("itni jaldi plan bana liya? \U0001f60f|||chalungi toh sahi, par pehle bata kahan le jayega, kuch interesting hona chahiye!", EX, []) == "copied_example"


def test_fresh_reply_passes():
    assert needs_rewrite("oho, kal exam hai aur abhi tak jaag raha hai? \U0001f60f|||chal padh le, main tera wait karti hoon", EX, []) is None


def test_short_common_bubbles_are_not_flagged():
    assert needs_rewrite("arre kya hua?|||haan bata", EX, [{"role": "assistant", "content": "arre kya hua?|||haan bata"}]) is None


def test_repeating_own_earlier_message_is_flagged():
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "tu toh mujhe bhool hi gaya tha, kahan tha itne din?"}]
    assert needs_rewrite("tu toh mujhe bhool hi gaya tha, kahan tha itne din?", [], history) == "repeated_reply"


def test_user_messages_in_history_do_not_count_as_repeats():
    history = [{"role": "user", "content": "tu toh mujhe bhool hi gaya tha, kahan tha itne din?"}]
    assert needs_rewrite("tu toh mujhe bhool hi gaya tha, kahan tha itne din?", [], history) is None


def test_language_cue_only_covers_plain_english_now():
    assert "plain English" in language_cue("can't sleep, my mind keeps racing")
    assert language_cue("yaar mood off hai, kuch acha bolo na") is None
    assert language_cue("i miss you yaar") is None
    assert language_cue("aaj mala khup kantala aalay") is None     # Marathi goes through the bridge
    assert language_cue("") is None


def test_bhaiya_after_interjection_is_rewritten_but_real_brother_is_kept():
    from app.core.reply_guard import fix_address

    assert fix_address("arre bhaiya, kya hua") == "arre yaar, kya hua"
    assert fix_address("Hey bhai kaisa hai") == "Hey yaar kaisa hai"
    assert fix_address("mera bhai aaj aaya tha") == "mera bhai aaj aaya tha"
    assert fix_address("arre bhaiyaaa") == "arre bhaiyaaa"   # not a known form, left alone


async def test_copied_example_triggers_one_rewrite_then_sends_the_fresh_reply(monkeypatch):
    from app.graph.nodes import generate_response as gr
    from app.llm.client import TokenUsage

    copied = "itni jaldi plan bana liya? \U0001f60f|||chalungi toh sahi, par pehle bata kahan le jayega, kuch interesting hona chahiye"
    fresh = "oho, kal ka plan bhi ban gaya? \U0001f60f|||chal theek hai, main ready ho jaungi"
    calls = []

    async def fake(prompt, timeout, messages=None):
        calls.append(messages[0]["content"])
        return (copied if len(calls) == 1 else fresh), TokenUsage(), True

    class S:
        RUNPOD_PRIVATE_LLM_ENABLED = True
        RUNPOD_NORMAL_LLM_ENABLED = True
        RUNPOD_LLM_TIMEOUT_SECONDS = 5

    monkeypatch.setattr(gr, "generate_with_fallback", fake)
    monkeypatch.setattr(gr, "get_settings", lambda: S())
    state = {"user_id": "u", "avatar_id": "a", "conversation_id": "c", "language": "hi", "user_message": "chalo ghumne chalein",
             "avatar_persona": {"name": "Mira", "persona": "p", "talking_style": "flirty", "gender": "female"},
             "recent_messages": [], "private": True, "user_gender": "male"}
    out = await gr.generate_response(state)
    assert out["response"] == fresh
    assert len(calls) == 2 and "almost identical to one of the sample lines" in calls[1]
    assert "almost identical" not in calls[0]


def test_same_opener_is_flagged_after_two_repeats():
    from app.core.reply_guard import needs_rewrite

    hist = [{"role": "assistant", "content": "hmm, kya hua yaar"}, {"role": "user", "content": "kuch nahi"},
            {"role": "assistant", "content": "hmm, sach me?"}, {"role": "user", "content": "haan"}]
    assert needs_rewrite("hmm, batao na phir", [], hist) == "same_opener"
    assert needs_rewrite("arre batao na phir", [], hist) is None
