from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.llm.runpod_client import _merge_same_role, _to_openai_messages


def test_consecutive_user_messages_are_merged() -> None:
    out = _merge_same_role([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "hi"},
        {"role": "user", "content": "are you there?"},
        {"role": "assistant", "content": "yes"},
        {"role": "user", "content": "good"},
    ])
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user"]
    assert out[1]["content"] == "hi" + chr(10) + "are you there?"


def test_already_alternating_is_unchanged_and_input_not_mutated() -> None:
    src = [{"role": "system", "content": "s"}, {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert _merge_same_role(src) == src
    src2 = [{"role": "user", "content": "x"}, {"role": "user", "content": "y"}]
    _merge_same_role(src2)
    assert src2 == [{"role": "user", "content": "x"}, {"role": "user", "content": "y"}]


def test_langchain_messages_path_also_merges() -> None:
    out = _to_openai_messages([SystemMessage(content="s"), HumanMessage(content="a"), HumanMessage(content="b"), AIMessage(content="c")])
    assert [m["role"] for m in out] == ["system", "user", "assistant"]
    assert out[1]["content"] == "a" + chr(10) + "b"


def test_history_starting_with_the_avatars_greeting_gets_a_leading_user_turn():
    out = _merge_same_role([
        {"role": "system", "content": "s"},
        {"role": "assistant", "content": "heyy, aaj ka din kaisa shuru hua?"},
        {"role": "user", "content": "hello"},
    ])
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user"]
    assert out[1]["content"] == "(conversation started)"


def test_history_already_starting_with_user_is_unchanged():
    src = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
    assert _merge_same_role(src) == src
