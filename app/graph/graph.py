"""The conversation graph.

    START -> load_context -> grade_engagement -> [routing] -> detect_notable_event -> END

    where [routing] goes to exactly one of:
        generate_response  (normal case — real persona reply)
        gate_response       (free-tier quota exhausted on a gated signal — no LLM call)

Grading runs before response generation on purpose: it's a small, cheap
classification call, and its result decides whether the (more expensive)
full persona-response call is even worth making this turn. See
app/graph/nodes/grade_engagement.py and route_after_grading below.
"""
import logging
from functools import lru_cache
from typing import Literal

from langgraph.graph import END, START, StateGraph

from app.core.config import Settings, get_settings
from app.graph.checkpointer import get_checkpointer
from app.graph.nodes.detect_image_intent import detect_image_intent
from app.graph.nodes.detect_notable_event import detect_notable_event
from app.graph.nodes.gate_response import gate_response
from app.graph.nodes.generate_response import generate_response
from app.graph.nodes.grade_engagement import grade_engagement
from app.graph.nodes.load_context import load_context
from app.graph.nodes.trigger_image_generation import trigger_image_generation
from app.graph.state import GATED_SIGNALS, ConversationState

logger = logging.getLogger("app.graph")


def route_after_grading(state: ConversationState, settings: Settings | None = None) -> Literal["gate", "generate"]:
    """Decide whether this turn gets a real persona reply or the canned paywall response.

    Every condition here is a code-level rule, not something delegated to the
    LLM's judgment — same "never trust the model alone for a business/safety
    rule" posture as the rest of this mechanic.

    `settings` is injectable (defaults to the real cached `get_settings()`)
    purely so tests can pass a specific config without fighting `lru_cache`
    or monkeypatching env vars — LangGraph itself always calls this with
    just `state`, so the default applies at runtime.
    """
    settings = settings or get_settings()
    if not settings.PUSH_TO_PAY_ENABLED:
        return "generate"

    # Expert-type avatars never participate in this mechanic at all.
    if state.get("avatar_persona", {}).get("talking_style") == "professional":
        return "generate"

    if state.get("is_premium"):
        return "generate"

    # "vulnerable" is deliberately not in GATED_SIGNALS — a distressed user is structurally
    # never routed to the gate, not merely discouraged from it.
    if state.get("engagement_signal") not in GATED_SIGNALS:
        return "generate"

    if state.get("free_engagement_count", 0) >= settings.FREE_TIER_ENGAGEMENT_LIMIT:
        return "gate"

    return "generate"


def route_after_response(state: ConversationState) -> Literal["trigger_image", "skip"]:
    """Only fires the real generation job when detect_image_intent.py decided THIS turn is a
    new image request (never while one's already pending — see that node's docstring). Runs
    after generate_response, not before, so the turn's reply text is already decided by the
    time this routes — the background job doesn't block the user getting a reply.
    """
    return "trigger_image" if state.get("image_intent") else "skip"


def build_graph():
    builder = StateGraph(ConversationState)

    builder.add_node("load_context", load_context)
    builder.add_node("grade_engagement", grade_engagement)
    builder.add_node("detect_image_intent", detect_image_intent)
    builder.add_node("generate_response", generate_response)
    builder.add_node("gate_response", gate_response)
    builder.add_node("trigger_image_generation", trigger_image_generation)
    builder.add_node("detect_notable_event", detect_notable_event)

    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "grade_engagement")
    builder.add_conditional_edges(
        "grade_engagement", route_after_grading, {"gate": "gate_response", "generate": "detect_image_intent"}
    )
    builder.add_edge("detect_image_intent", "generate_response")
    builder.add_conditional_edges(
        "generate_response",
        route_after_response,
        {"trigger_image": "trigger_image_generation", "skip": "detect_notable_event"},
    )
    builder.add_edge("trigger_image_generation", "detect_notable_event")
    builder.add_edge("gate_response", "detect_notable_event")
    builder.add_edge("detect_notable_event", END)

    return builder.compile(checkpointer=get_checkpointer())


@lru_cache
def get_conversation_graph():
    return build_graph()
