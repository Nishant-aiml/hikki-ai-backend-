"""Node: hard paywall response for a free-tier user who's exhausted their
flirty/caring/deep_bond quota (see the routing function in app/graph/graph.py).

Deliberately makes NO LLM call — the whole point of grading before
generating (app/graph/nodes/grade_engagement.py) is to skip the cost of a
full persona-response call once we already know the turn will be gated.
`token_usage` is intentionally left untouched here so the final total
reflects only the grading call that already ran.
"""
from app.graph.state import ConversationState
from app.graph.upsell_copy import gate_message, upgrade_message


async def gate_response(state: ConversationState) -> dict:
    language = state.get("language", "en")
    return {
        "response": gate_message(language),
        "gated": True,
        "push_to_pay": True,
        "upgrade_message": upgrade_message(language),
    }
