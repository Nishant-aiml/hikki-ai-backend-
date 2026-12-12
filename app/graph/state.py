"""Shared state passed between LangGraph nodes for one chat turn.

One graph invocation = one user message in, one avatar response out. Prior
turns are recovered via the checkpointer (keyed by `thread_id` = conversation
id), not carried in full on every call.
"""
from typing import Any, NotRequired, TypedDict

# engagement_signal values that count against the free-tier quota and can trigger the hard
# gate in app/graph/nodes/gate_response.py + the routing function in app/graph/graph.py.
# "neutral"/"curious" stay unlimited; "vulnerable" is deliberately excluded — a user in
# distress is structurally never gated or nudged, not just discouraged from it by a prompt.
GATED_SIGNALS = {"flirty", "caring", "deep_bond"}


class NotableEvent(TypedDict):
    event_kind: str
    raw_snippet: str
    confidence: float


class ConversationState(TypedDict):
    # --- inputs (set by the caller before graph.ainvoke) ---
    user_id: str
    avatar_id: str
    conversation_id: str
    language: str
    user_message: str
    # Free-tier gating inputs — read from the User row by chat_service.py, since the graph
    # itself has no DB access to that table. See app/graph/graph.py route_after_grading.
    is_premium: bool
    free_engagement_count: int
    # Best-effort gender for correct Hindi verb-conjugation/pronoun grammar toward the user
    # (see app/graph/persona_prompt.py) — read by chat_service.get_user_gender, which defaults
    # to "male" when unknown (accounts_user has no gender column yet as of 2026-09-25; Hikki's
    # team is adding one later — this starts reading real values automatically once it exists,
    # no code change needed). Not used to steer romantic/flirty framing, only grammar.
    user_gender: str
    # True when this turn is private-mode (see app/services/private_chat.py) — chat_service.py
    # never persists a private turn's Message rows to Postgres, so load_context.py needs to
    # know to pull this session's prior turns from the private in-process cache instead, blended
    # after the real (non-private) history it already loaded from companion_chatmessage.
    private: bool
    # Private-session facts about the user (app/services/private_memory.py), loaded by load_context
    # for private turns only. Never set for a normal turn.
    private_facts: NotRequired[dict[str, str]]

    # --- populated by load_context node ---
    avatar_persona: NotRequired[dict[str, Any]]
    recent_messages: NotRequired[list[dict[str, str]]]  # [{"role": "user"|"assistant", "content": "..."}]

    # --- populated by grade_engagement node (runs BEFORE generate_response) ---
    # Emotional-tone classification of the user's message (e.g. "neutral", "caring", "flirty",
    # "vulnerable") — a dedicated, cheap classification call so the routing decision below can
    # be made before paying for the (more expensive) full persona-response generation call.
    engagement_signal: NotRequired[str]

    # --- populated by generate_response OR gate_response (routing picks exactly one) ---
    response: NotRequired[str]
    # True only when gate_response ran (free-tier quota exhausted on a gated signal) — the
    # persona-response LLM call was skipped entirely for this turn, response is a canned
    # paywall message. See app/graph/graph.py's conditional edge.
    gated: NotRequired[bool]
    push_to_pay: NotRequired[bool]
    upgrade_message: NotRequired[str | None]
    # {"input_tokens": int, "output_tokens": int, "total_tokens": int} — running total across
    # every LLM call made this turn (grading + response generation, when both run). Surfaced to
    # the client on the chat WS response. See app/llm/client.py TokenUsage.
    token_usage: NotRequired[dict[str, int]]

    # --- populated by detect_notable_event node (feeds a future notification feature) ---
    notable_event: NotRequired[NotableEvent | None]

    # --- populated by detect_image_intent node (runs after grading, before generate_response) ---
    # True only when THIS message is asking for a new photo right now — never true while a
    # generation is already pending for this conversation (see pending_image_prompt below); in
    # that case detect_image_intent skips re-classifying entirely and this stays False/unset.
    image_intent: NotRequired[bool]
    # The short adult, non-nude and non-explicit visual description to generate with, set only
    # when image_intent is True. None/unset otherwise.
    image_prompt: NotRequired[str | None]
    # Set when a background generation is already in flight for this conversation (read from
    # ai_conversation_state.pending_image_prompt by detect_image_intent) — lets generate_response
    # react naturally if the user asks about it ("patience rakho yaar") instead of restarting a
    # second generation or ignoring the question. None/unset when nothing is pending.
    pending_image_prompt: NotRequired[str | None]
    # True when THIS message asked for a photo but the user has no image quota left (plan allowance
    # used up, no top-up credits). No generation starts; generate_response then declines in
    # character and nudges toward an upgrade or top-up. See app/services/media_quota.py.
    image_quota_exceeded: NotRequired[bool]
    # Set by chat_service from the request's image_allowed flag (backend's decision). Defaults to true.
    image_allowed: NotRequired[bool]
