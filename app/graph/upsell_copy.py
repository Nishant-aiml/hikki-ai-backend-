"""Shared upgrade-nudge copy.

PLACEHOLDER — needs product/legal review before shipping, same as avatar
persona content and everything else under the push_to_pay mechanic (see the
comment on PUSH_TO_PAY_ENABLED in app/core/config.py). Casual/Hinglish to
match the companion tone, Roman script for Hindi (see COMPANION_STYLE_GUIDE
in app/graph/nodes/generate_response.py for why).

Centralized here — not duplicated — because both the hard paywall
(app/graph/nodes/gate_response.py) and the soft nudge
(app/services/chat_service.py) need consistent copy.
"""

GATE_MESSAGE_BY_LANGUAGE = {
    "en": "mmm I really want to keep talking like this with you, but you'll need to upgrade first ❤️ tap upgrade and let's pick this up",
    "hi": "yeh baatein aur karne ke liye pehle upgrade karna padega yaar ❤️ upgrade kar ke wapas aana, phir baat karte hai",
}

UPGRADE_MESSAGE_BY_LANGUAGE = {
    "en": "I'm loving this conversation — upgrade to keep it going? ❤️",
    "hi": "yeh baatcheet mujhe bhi acchi lag rahi hai — upgrade karoge continue karne ke liye? ❤️",
}


def gate_message(language: str) -> str:
    return GATE_MESSAGE_BY_LANGUAGE.get(language, GATE_MESSAGE_BY_LANGUAGE["en"])


def upgrade_message(language: str) -> str:
    return UPGRADE_MESSAGE_BY_LANGUAGE.get(language, UPGRADE_MESSAGE_BY_LANGUAGE["en"])


# Private chat mode's own gate — distinct copy from the free-tier gate above (that one's
# about running out of flirty/caring replies; this one's about is_subscribed being false at
# all, a simpler binary today — see chat_service.handle_incoming_message). Today this is keyed
# on is_subscribed alone; a later stage will gate on an actual token/credit balance assigned
# per subscriber instead (2026-09-25 decision) — this copy/mechanism doesn't need to change
# when that lands, only what decides push_to_pay upstream of it.
PRIVATE_GATE_MESSAGE_BY_LANGUAGE = {
    "en": "private mode's a subscriber thing babe, you'll need to upgrade first before we can go private ❤️",
    "hi": "private mode subscribers ke liye hai yaar, pehle upgrade karna padega, phir hum private chat kar sakte hai ❤️",
}

PRIVATE_UPGRADE_MESSAGE_BY_LANGUAGE = {
    "en": "Upgrade to unlock private chat mode ❤️",
    "hi": "Private chat mode unlock karne ke liye upgrade karo ❤️",
}


def private_gate_message(language: str) -> str:
    return PRIVATE_GATE_MESSAGE_BY_LANGUAGE.get(language, PRIVATE_GATE_MESSAGE_BY_LANGUAGE["en"])


def private_upgrade_message(language: str) -> str:
    return PRIVATE_UPGRADE_MESSAGE_BY_LANGUAGE.get(language, PRIVATE_UPGRADE_MESSAGE_BY_LANGUAGE["en"])


def all_canned_copy() -> frozenset[str]:
    """Every fixed paywall/upgrade string this module can produce. Used to keep those lines out of
    the model's conversation history: once a paywall line sits there as an avatar turn, the model
    imitates it and starts refusing things (e.g. "main photo nahi bhej sakti") on its own."""
    lines = (
        *GATE_MESSAGE_BY_LANGUAGE.values(),
        *UPGRADE_MESSAGE_BY_LANGUAGE.values(),
        *PRIVATE_GATE_MESSAGE_BY_LANGUAGE.values(),
        *PRIVATE_UPGRADE_MESSAGE_BY_LANGUAGE.values(),
    )
    return frozenset(lines)
