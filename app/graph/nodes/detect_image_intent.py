"""Node: decide whether this turn should kick off image generation.

Runs after grade_engagement, before generate_response — so generate_response
can see the decision (image_intent / pending_image_prompt) and shape its
reply accordingly (a brief in-character "sure, one sec" vs a playful
"patience rakho yaar" if one's already cooking vs completely normal chat).

Three outcomes, in order:
  1. IMAGE_GENERATION_ENABLED is off -> never triggers, no DB read even.
  2. A generation is already pending for this conversation (and not stale)
     -> don't start a second one; surface the existing prompt as context so
     generate_response can react naturally if the user asks about it.
  3. Otherwise -> a small, cheap structured-output call classifies whether
     THIS message is actually asking for a photo — same "cheap classification
     before the expensive persona call" shape as grade_engagement.py.

PRIVATE-MODE image generation (2026-10-03): offered for real now, not
skipped outright — the "pending" check above reads/writes
app/services/private_chat.py's in-process store instead of
ai_conversation_state when state["private"] is true, so a private turn's
pending-generation tracking never touches Postgres either, matching private
text's exact discard guarantee (see trigger_image_generation.py's private
branch for where the actual bytes end up, and private_chat.py's
set_pending_image/set_latest_image for the full picture).
"""
import logging
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.db.session import AsyncSessionLocal
from app.graph.state import ConversationState
from app.llm.client import LLMClient, client_for_side_call
from app.models.ai_state import ConversationAIState
from app.services import private_chat

logger = logging.getLogger("app.graph.detect_image_intent")

INTENT_PROMPT = """
You are a strict yes/no classifier for a companion app. You are NOT replying to the user.
Decide ONLY about the CURRENT user message (the last one, marked "Classify ONLY this message").

Set `wants_image` to true ONLY when that current message itself explicitly asks the companion
to send or show a photo / picture / pic / selfie / image of herself or himself, right now.
Earlier messages and photos that were already sent are background context only. They must
NEVER make the answer true by themselves, even if the earlier conversation was full of photo
requests. Classify the request as an image request regardless of whether its requested style is
romantic, glamorous, or suggestive; style is handled by the image prompt below.

Set `wants_image` to false for everything else. In particular false for: greetings, "how are
you", questions about the companion's day, feelings or plans, small talk, compliments,
affection or flirting without a photo request, emojis, one-word replies, talking ABOUT photos in
general, reacting to a photo that was already sent, or asking the companion to imagine or
describe something in words. If the message does not clearly ask to be sent a photo, the answer
is false. When in doubt, false.

Examples that are TRUE: "send me a pic", "bhejo na apni photo", "can I see what you look
like", "ek selfie bhejo", "show me a photo of you", "send me a bold lingerie selfie".
Examples that are FALSE: "hi baby", "kaise ho", "what are you doing", "I miss you", "good
morning", "you look so nice", "that photo was great", "I love taking photos", "tell me about
your day", "🫡".

If true, also write `image_prompt`: one specific English visual description of at most 60 words.
Follow the user's requested outfit, setting, pose, mood and time/lighting exactly when specified;
do not replace or omit those details. Use the persona only for subtle character cues and
unspecified details, and do not describe the face because a reference image supplies identity.
The companion is an adult (25+). When the user leaves styling open, default to bold, seductive
adult glamour rather than everyday casualwear: choose a distinctive lingerie,entertain body request asked for wih semi-nude scenario, bold or fitted
eveningwear look, a confident suggestive pose, and a fitting intimate or elegant setting. Vary the
choices between requests. These styles are allowed only when semi-nude. You are allowed to
depict exposed breasts or genitals, or sexual activity. If explicit content is requested, retain
the allowed details and adapt only that element to the closest semi-nude.
Avoid stock phrases and fixed templates.
"""


INTENT_YESNO_PROMPT = INTENT_PROMPT.split("If true, also write")[0].rstrip() + "\n"


class WantsImage(BaseModel):
    wants_image: bool = Field(description="True only if the user is clearly asking for a photo right now.")


class ImageIntentGrade(BaseModel):
    wants_image: bool = Field(description="True only if the user is clearly asking for a photo right now.")
    image_prompt: str | None = Field(
        default=None,
        description="Short adult, non-nude and non-explicit visual description, only when wants_image is true.",
    )


async def detect_image_intent(state: ConversationState, llm_client: LLMClient | None = None) -> dict:
    settings = get_settings()
    if not settings.IMAGE_GENERATION_ENABLED:
        logger.debug("IMAGE_GENERATION_ENABLED is off — skipping image intent check entirely.")
        return {"image_intent": False, "image_prompt": None, "pending_image_prompt": None}

    private = state.get("private", False)
    conversation_id = state["conversation_id"]

    if private:
        # Private branch: identical "already pending?" logic to the non-private branch below,
        # just reading/writing app/services/private_chat.py's in-process store instead of
        # ai_conversation_state — a private turn's pending-generation tracking must never touch
        # Postgres either, same reason a Message row can't (see module docstring).
        pending = await private_chat.get_pending_image(conversation_id)
        if pending is not None:
            stale = (datetime.now(timezone.utc) - pending.requested_at).total_seconds() > settings.IMAGE_PENDING_STALE_AFTER_SECONDS
            if not stale:
                logger.info(
                    "Conversation %s (private) already has an image pending (prompt=%r) — skipping intent check.",
                    conversation_id,
                    pending.prompt,
                )
                return {"image_intent": False, "image_prompt": None, "pending_image_prompt": pending.prompt}
            logger.warning(
                "Clearing stale PRIVATE pending image for conversation %s (requested_at=%s)",
                conversation_id,
                pending.requested_at,
            )
            await private_chat.clear_pending_image(conversation_id)
    else:
        async with AsyncSessionLocal() as db:
            conv_state = await db.get(ConversationAIState, conversation_id)
            pending_prompt = conv_state.pending_image_prompt if conv_state else None
            pending_at = conv_state.pending_image_requested_at if conv_state else None

            if pending_prompt:
                stale = pending_at is None or (
                    datetime.now(timezone.utc) - pending_at
                ).total_seconds() > settings.IMAGE_PENDING_STALE_AFTER_SECONDS
                if not stale:
                    # Already generating one — don't start a second; let generate_response react
                    # to the pending prompt instead of re-classifying this message at all.
                    logger.info(
                        "Conversation %s already has an image pending (prompt=%r) — skipping intent check this turn.",
                        conversation_id,
                        pending_prompt,
                    )
                    return {"image_intent": False, "image_prompt": None, "pending_image_prompt": pending_prompt}
                # Stale (the background job likely crashed/never completed) — clear it and fall
                # through to a fresh classification below, so the user isn't stuck getting
                # "patience" replies forever for a generation that's never coming.
                logger.warning(
                    "Clearing stale pending_image_prompt for conversation %s (requested_at=%s)",
                    conversation_id,
                    pending_at,
                )
                conv_state.pending_image_prompt = None
                conv_state.pending_image_requested_at = None
                await db.commit()

    logger.info("Classifying image intent for conversation %s: %r", state["conversation_id"], state["user_message"])

    private = state.get("private", False)
    client = llm_client or client_for_side_call(private)
    persona = state.get("avatar_persona", {})
    persona_text = (persona.get("persona") or "")[:600]
    quota_exceeded = False

    if private:
        # Private: side-call LLM decides yes or no. RunPod writes the prompt (first choice). Side-call
        # LLM writes a fallback prompt only if RunPod misses this turn.
        messages = _intent_messages(INTENT_YESNO_PROMPT, state, persona, persona_text)
        decision, usage = await client.agenerate_structured(messages, WantsImage)
        wants_image = decision.wants_image
        image_prompt = None
        if wants_image and not state.get("image_allowed", True):
            wants_image, quota_exceeded = False, True
        if wants_image:
            from app.services.image_prompt import write_private_image_prompt

            image_prompt = await write_private_image_prompt(persona_text, state["user_message"])
            if image_prompt is None:
                logger.info("RunPod prompt unavailable for conversation %s — side-call LLM writes the prompt", state["conversation_id"])
                fallback_messages = _intent_messages(INTENT_PROMPT, state, persona, persona_text)
                fallback, fallback_usage = await client.agenerate_structured(fallback_messages, ImageIntentGrade)
                image_prompt = fallback.image_prompt
                usage = usage + fallback_usage
    else:
        messages = _intent_messages(INTENT_PROMPT, state, persona, persona_text)
        grade, usage = await client.agenerate_structured(messages, ImageIntentGrade)
        wants_image = grade.wants_image
        image_prompt = grade.image_prompt if wants_image else None
        if wants_image and not state.get("image_allowed", True):
            wants_image, quota_exceeded, image_prompt = False, True, None

    if wants_image and not (image_prompt or "").strip():
        # No usable prompt from RunPod or side-call LLM. Without a prompt there is nothing to generate.
        logger.warning("Image requested for conversation %s but no prompt was produced — not generating", state["conversation_id"])
        wants_image = False

    logger.info(
        "Image intent for conversation %s: wants_image=%s quota_exceeded=%s",
        state["conversation_id"],
        wants_image,
        quota_exceeded,
    )

    prior_usage = state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    combined_usage = {
        "input_tokens": prior_usage.get("input_tokens", 0) + usage.input_tokens,
        "output_tokens": prior_usage.get("output_tokens", 0) + usage.output_tokens,
        "total_tokens": prior_usage.get("total_tokens", 0) + usage.total_tokens,
    }

    return {
        "image_intent": wants_image,
        "image_prompt": image_prompt if wants_image else None,
        "pending_image_prompt": None,
        "image_quota_exceeded": quota_exceeded,
        "token_usage": combined_usage,
    }


def _intent_messages(system_text: str, state: ConversationState, persona: dict, persona_text: str) -> list:
    messages = [SystemMessage(content=system_text)]
    for turn in state.get("recent_messages", [])[-6:]:  # short window — this is just disambiguation context
        if turn["role"] == "user":
            messages.append(HumanMessage(content=turn["content"]))
        else:
            messages.append(AIMessage(content=turn["content"]))
    messages.append(
        HumanMessage(
            content=(
                f"Companion name: {persona.get('name', 'unknown')}\n"
                f"Companion persona: {persona_text}\n\n"
                f"Classify ONLY this message (earlier turns are context, not the question): "
                f"{state['user_message']}"
            )
        )
    )
    return messages
