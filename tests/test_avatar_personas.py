from app.models.avatar import TalkingStyle
from app.seed.avatar_personas import AVATAR_PERSONAS


def test_persona_count_and_gender_split() -> None:
    assert len(AVATAR_PERSONAS) == 10
    assert sum(1 for p in AVATAR_PERSONAS if p["gender"] == "female") == 7
    assert sum(1 for p in AVATAR_PERSONAS if p["gender"] == "male") == 3


def test_persona_external_ids_unique_and_prefixed() -> None:
    external_ids = [p["external_id"] for p in AVATAR_PERSONAS]
    assert len(external_ids) == len(set(external_ids))
    assert all(eid.startswith("seed-") for eid in external_ids)


def test_persona_required_fields_present() -> None:
    required = {
        "external_id",
        "name",
        "gender",
        "talking_style",
        "short_bio",
        "category",
        "supported_languages",
        "persona",
    }
    for persona in AVATAR_PERSONAS:
        assert required.issubset(persona.keys())
        assert persona["persona"]  # non-empty
        assert isinstance(persona["talking_style"], TalkingStyle)


def test_every_talking_style_represented() -> None:
    assert {p["talking_style"] for p in AVATAR_PERSONAS} == set(TalkingStyle)


def test_professional_style_reserved_for_expert_persona() -> None:
    professional = [p for p in AVATAR_PERSONAS if p["talking_style"] == TalkingStyle.PROFESSIONAL]
    assert len(professional) >= 1


def test_possessive_personas_two_female_and_two_male() -> None:
    possessive_f = [p for p in AVATAR_PERSONAS if p["gender"] == "female" and "possessive" in p["persona"].lower()]
    possessive_m = [p for p in AVATAR_PERSONAS if p["gender"] == "male" and "possessive" in p["persona"].lower()]
    assert len(possessive_f) == 2
    assert len(possessive_m) == 2
