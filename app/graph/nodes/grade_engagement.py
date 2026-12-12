"""Node: grade the user's message for engagement/monetization signal.

Runs BEFORE generate_response, on purpose — grading is a small, cheap
structured-output call, and its result decides (via the conditional edge in
app/graph/graph.py) whether the graph even needs to pay for the full
persona-response generation call at all. When a free-tier user has already
exhausted their quota on a gated signal, we skip straight to
gate_response.py's canned paywall message instead of generating a real
in-character reply and throwing it away.

This node only looks at the user's incoming message (plus recent context for
disambiguation) — it does not see the persona's reply, since that doesn't
exist yet at this point in the graph.
"""
import logging
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.graph.state import ConversationState
from app.llm.client import LLMClient, client_for_side_call

logger = logging.getLogger("app.graph.grade_engagement")

GRADING_PROMPT = """
You are grading a single message in an ongoing conversation between a user
and their AI companion, purely to classify its emotional tone — you are not
replying to the user.

Pick the closest fit for `engagement_signal`:
- "neutral": small talk, logistics, nothing emotionally charged.
- "curious": the user is asking about the companion, showing interest.
- "caring": the user is checking in, expressing warmth or concern.
- "flirty": playful, romantic, or flirtatious banter.
- "deep_bond": emotionally intimate, invested, a sense of real closeness.
- "vulnerable": the user is expressing genuine distress, loneliness as a cry
  for help, crisis, or anything in that territory. Err toward this label
  whenever there's real doubt — under-classifying distress as something
  lighter is the worse mistake to make here.

Grade only the CURRENT user message below, using the recent conversation
only for context on what it's replying to.
"""


class EngagementGrade(BaseModel):
    engagement_signal: Literal["neutral", "curious", "caring", "flirty", "deep_bond", "vulnerable"] = Field(
        description="Closest-fit emotional tone of the user's current message."
    )


async def grade_engagement(state: ConversationState, llm_client: LLMClient | None = None) -> dict:
    client = llm_client or client_for_side_call(state.get("private", False))

    messages = [SystemMessage(content=GRADING_PROMPT)]
    for turn in state.get("recent_messages", [])[-6:]:  # short window — this is just disambiguation context
        if turn["role"] == "user":
            messages.append(HumanMessage(content=turn["content"]))
        else:
            messages.append(AIMessage(content=turn["content"]))
    messages.append(HumanMessage(content=f"Current user message to grade: {state['user_message']}"))

    grade, usage = await client.agenerate_structured(messages, EngagementGrade)

    return {
        "engagement_signal": grade.engagement_signal,
        "token_usage": usage.model_dump(),
    }
