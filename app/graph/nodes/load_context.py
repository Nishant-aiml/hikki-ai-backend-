"""Node 1: load conversation context/memory.

Pulls the avatar's persona config and recent message history from Postgres
so the turn has context even on a fresh checkpoint (new process, cache
eviction, etc). The LangGraph checkpointer (see app/graph/checkpointer.py)
additionally persists full graph state across turns within a session —
this node is what backs that with durable, queryable storage.
"""
import logging

from sqlalchemy import select

from app.core.chunking import as_readable_text
from app.core.refusal import is_refusal
from app.graph.upsell_copy import all_canned_copy
from app.db.session import AsyncSessionLocal
from app.graph.state import ConversationState
from app.models.ai_state import CHANNEL_IMAGE, MessageChannel
from app.models.avatar import Avatar
from app.models.message import Message
from app.services.private_chat import get_facts as get_private_facts
from app.services.private_chat import get_history as get_private_history

logger = logging.getLogger("app.graph.load_context")

RECENT_MESSAGE_LIMIT = 60


def _model_visible_text(message: Message, channel: str | None) -> str:
    """What the model sees for a past message. A generated image is stored with its English
    generation prompt as `content` (that's what the API returns and what history clients show),
    so without this the model would read that prompt as a sentence it said itself, and would have
    no idea a photo was actually sent. Rendered here for the model only, never in the API."""
    if channel == CHANNEL_IMAGE:
        return f"[sent you a photo: {message.content}]"
    return as_readable_text(message.content)


async def load_context(state: ConversationState) -> dict:
    async with AsyncSessionLocal() as db:
        avatar = await db.get(Avatar, state["avatar_id"])
        if avatar is None:
            raise ValueError(f"Avatar {state['avatar_id']} not found")

        rows = (
            await db.scalars(
                select(Message)
                .where(Message.conversation_id == state["conversation_id"], Message.is_deleted.is_(False))
                .order_by(Message.created_at.desc())
                .limit(RECENT_MESSAGE_LIMIT)
            )
        ).all()
        channel_rows = (
            await db.execute(
                select(MessageChannel.message_id, MessageChannel.channel).where(
                    MessageChannel.message_id.in_([m.id for m in rows])
                )
            )
        ).all() if rows else []
    channel_by_id = {message_id: channel for message_id, channel in channel_rows}
    canned = all_canned_copy()
    rows = [m for m in rows if not (m.sender.value != "user" and as_readable_text(m.content) in canned)]
    # A provider's own refusal boilerplate ("I'm sorry, but I can't help with that.") that was
    # saved as a reply must never be re-sent as context: left in, the model reads its own earlier
    # refusals as the pattern to continue and refuses every later turn too (found live,
    # 2026-10-14). Dropped from what the MODEL sees only; stored rows are untouched.
    rows = [m for m in rows if not (m.sender.value != "user" and is_refusal(as_readable_text(m.content)))]

    recent_messages = [
        {
            "role": "user" if m.sender.value == "user" else "assistant",
            "content": _model_visible_text(m, channel_by_id.get(m.id)),
        }
        for m in reversed(rows)
    ]

    if state.get("private"):
        # Prior turns from THIS private session, oldest first — never includes the turn
        # currently in flight (chat_service.py only appends to the private cache after the
        # graph has already run, so there's nothing to double up with the user_message
        # generate_response.py appends itself). Placed after the real history above so an
        # existing conversation doesn't lose continuity the moment private mode turns on.
        # Capped to the same window as real history — an unbounded private session would
        # otherwise grow the prompt without limit (context window / token-rate risk).
        private_history = [
            turn
            for turn in await get_private_history(state["conversation_id"])
            if not (turn["role"] != "user" and is_refusal(turn["content"]))
        ]
        recent_messages = recent_messages + private_history[-RECENT_MESSAGE_LIMIT:]
    private_facts = await get_private_facts(state["conversation_id"]) if state.get("private") else None

    update = {
        "avatar_persona": {
            "name": avatar.name,
            # One free-text system prompt (Hikki's own design) — used directly as the base of
            # the system prompt in generate_response.py, not rendered through a template.
            "persona": avatar.persona,
            "talking_style": avatar.talking_style.value,
            # Was never threaded through before 2026-09-27 despite being a real, populated
            # column — see persona_prompt.py's GENDER_TEXTING_NUANCE for what this is used for
            # (a light research-grounded texting-style lean, never a personality override).
            "gender": avatar.gender,
        },
        "recent_messages": recent_messages,
    }
    if private_facts is not None:
        update["private_facts"] = private_facts
    return update
