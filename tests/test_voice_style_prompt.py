from app.graph.persona_prompt import build_system_prompt


def _persona(gender):
    return {"name": "Mira", "persona": "base persona", "talking_style": "flirty", "gender": gender}


def test_female_avatar_gets_strict_feminine_forms():
    text = build_system_prompt(_persona("female"), "hi", modality="text")
    assert "You are a WOMAN" in text and "karti hoon" in text and "NEVER write \"karta hoon\"" in text


def test_male_avatar_gets_strict_masculine_forms():
    text = build_system_prompt(_persona("male"), "hi", modality="text")
    assert "You are a MAN" in text and "NEVER write \"karti hoon\"" in text


def test_other_gender_gets_no_forced_forms():
    assert "Your own gender in grammar" not in build_system_prompt(_persona("other"), "hi", modality="text")


def test_voice_prompt_has_short_examples_and_no_text_bubbles():
    text = build_system_prompt(_persona("female"), "hi", modality="voice")
    assert "How your spoken replies should sound" in text
    assert "डर किस बात का" in text
    assert "|||" not in text.split("How your spoken replies should sound")[1]
    assert text.index("Never guess") > text.index("How your spoken replies should sound")


def test_text_prompt_has_bubble_examples_before_never_guess():
    text = build_system_prompt(_persona("female"), "hi", modality="text")
    assert text.index("How your replies should look") < text.index("Never guess")


def test_voice_prompt_asks_for_emotion_tags_and_devanagari():
    text = build_system_prompt(_persona("female"), "hi", modality="voice")
    assert "emotion tag" in text and "[teasing]" in text and "Devanagari" in text
    assert "emotion tag" not in build_system_prompt(_persona("female"), "hi", modality="text")


def test_example_lines_for_the_copy_guard_have_no_tags():
    from app.graph.persona_prompt import reply_example_lines

    assert not any(line.startswith("[") for line in reply_example_lines())
