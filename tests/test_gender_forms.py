import pytest

from app.core.gender_forms import fix_gender_forms, fix_marathi_gender_forms


@pytest.mark.parametrize("src,expected", [
    ("kya karta hoon main?", "kya karti hoon main?"),
    ("abhi bas tujhe yaad kar raha hoon", "abhi bas tujhe yaad kar rahi hoon"),
    ("main thak gaya hoon yaar", "main thak gayi hoon yaar"),
    ("main kal aaunga na", "main kal aaungi na"),
    ("main aaj busy tha", "main aaj busy thi"),
    ("main soch raha tha ki tu aayega", "main soch rahi thi ki tu aayega"),
    ("main sochta tha tu bhool gaya", "main sochti thi tu bhool gaya"),
    ("Karta hoon main ye", "Karti hoon main ye"),
    ("मैं तुम्हें याद करता हूँ", "मैं तुम्हें याद करती हूँ"),
    ("मैं सोच रहा हूँ तुम्हारे बारे में", "मैं सोच रही हूँ तुम्हारे बारे में"),
    ("मैं कल आऊँगा", "मैं कल आऊँगी"),
    ("मैं बहुत थका हूँ", "मैं बहुत थकी हूँ"),
    ("मैं आज बिज़ी था", "मैं आज बिज़ी थी"),
])
def test_female_avatar_masculine_forms_are_fixed(src, expected):
    assert fix_gender_forms(src, "female", "Mira") == expected


@pytest.mark.parametrize("text", [
    "tu kar raha hai kya abhi?",                    # addressed to the user, not the avatar
    "main Mira hoon na",                            # her own name
    "main Kavita hoon",                             # a name ending in -ta
    "tu kab aayega yaar, mujhe pata nahi tha",      # 'tha' without a first-person subject
    "kuch nahi, bas aise hi baat kar rahi hoon",    # already feminine
    "main theek hoon baby",                         # no gendered form
])
def test_female_avatar_leaves_other_text_alone(text):
    assert fix_gender_forms(text, "female", "Mira") == text


def test_name_ending_in_ta_is_not_rewritten_for_the_avatars_own_name():
    assert fix_gender_forms("main Ishita hoon", "female", "Ishita") == "main Ishita hoon"


@pytest.mark.parametrize("src,expected", [
    ("main aati hoon na", "main aata hoon na"),
    ("main kar rahi hoon", "main kar raha hoon"),
    ("main thak gayi hoon", "main thak gaya hoon"),
    ("main kal aaungi", "main kal aaunga"),
    ("main busy thi", "main busy tha"),
    ("मैं हीरो थी।", "मैं हीरो था।"),
    ("main hero thi", "main hero tha"),
    ("मैं बचपन से ही असली हीरो थी।", "मैं बचपन से ही असली हीरो था।"),
    ("hero thi main", "hero tha main"),
    ("फिर देखती हूँ।", "फिर देखता हूँ।"),
    ("मैं घर गई हूँ।", "मैं घर गया हूँ।"),
    ("मैं कल आऊँगी।", "मैं कल आऊँगा।"),
    ("मैं हीरो बन गई थी।", "मैं हीरो बन गया था।"),
    ("main thak gayi thi", "main thak gaya tha"),
])
def test_male_avatar_feminine_forms_are_fixed(src, expected):
    assert fix_gender_forms(src, "male", "Arjun") == expected


def test_male_avatar_nouns_ending_in_ti_are_not_rewritten():
    assert fix_gender_forms("main teri shakti hoon", "male", "Arjun") == "main teri shakti hoon"


def test_unknown_gender_and_empty_text_unchanged():
    assert fix_gender_forms("karta hoon", "other") == "karta hoon"
    assert fix_gender_forms("karta hoon", None) == "karta hoon"
    assert fix_gender_forms("", "female") == ""


# --- Marathi: runs on the FINAL translated text, not the Hinglish draft (see the module comment
# on fix_marathi_gender_forms for why fix_gender_forms() above can't do this job for Marathi). ---

@pytest.mark.parametrize("src,expected", [
    ("आज खूप दमलो, घरी जाऊन झोपलो", "आज खूप दमले, घरी जाऊन झोपले"),       # unambiguous past participle, no मी needed
    ("मी ऑफिसमधून आलो, खूप थकलोय", "मी ऑफिसमधून आले, खूप थकलेय"),         # golden-dataset line (build.py) + the "-य" contraction
    ("gelo office madhun, khup thaklo", "gele office madhun, khup thakle"),  # Roman
    ("मी काय करतो आता", "मी काय करते आता"),                                 # habitual, needs the मी anchor
])
def test_female_avatar_marathi_masculine_forms_are_fixed(src, expected):
    assert fix_marathi_gender_forms(src, "female") == expected


@pytest.mark.parametrize("src,expected", [
    ("मी कंटाळून झोपले", "मी कंटाळून झोपलो"),
    ("mi khup aale, thakle aaj", "mi khup aalo, thaklo aaj"),
    ("मी आज काय करते", "मी आज काय करतो"),
])
def test_male_avatar_marathi_feminine_forms_are_fixed(src, expected):
    assert fix_marathi_gender_forms(src, "male") == expected


def test_marathi_only_the_curated_verb_list_is_touched_not_every_lo_le_word():
    # "uthle" (woke up) isn't in _MR_PART_ROMAN — scope is deliberately a curated list, not a
    # generic -lo/-le suffix rule (see the ergativity note on fix_marathi_gender_forms).
    assert fix_marathi_gender_forms("mi uthle lavkar", "male") == "mi uthle lavkar"


@pytest.mark.parametrize("text", [
    "तो काय करतो आहे",                 # third person, no मी nearby — never touched
    "ती घरी गेली",                      # third person feminine past — different suffix (-ली), untouched anyway
    "तू काय करतेस आता",                 # addressed to the user (2nd person), never touched
    "मी चित्र काढलं, बघ ना",            # transitive past (ergative, agrees with object) — deliberately not touched
    "मला कोणते आवडते ते सांग",          # "कोणते" ("which") is not a verb — must not be flipped to कोणतो
])
def test_marathi_leaves_ambiguous_and_out_of_scope_text_alone(text):
    assert fix_marathi_gender_forms(text, "female") == text
    assert fix_marathi_gender_forms(text, "male") == text


def test_marathi_unknown_gender_and_empty_text_unchanged():
    assert fix_marathi_gender_forms("मी गेलो", "other") == "मी गेलो"
    assert fix_marathi_gender_forms("मी गेलो", None) == "मी गेलो"
    assert fix_marathi_gender_forms("", "female") == ""
