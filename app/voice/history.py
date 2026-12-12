"""Earlier conversation for a new voice call (2026-10-31, QA: "she is not getting the previous context").

Until now every call started with an empty memory: nothing said in earlier calls or in text chat was
visible to the voice model, so she could not pick anything up. This loads the last few messages of the
conversation (text and voice share one table, see chat_service.persist_voice_turn) and hands them to the
session as its starting history. Kept short on purpose: every message here is prompt the Pod must read
before it can speak (it reads about 590 tokens a second).
"""
import logging
import uuid

from sqlalchemy import select

from app.core.config import get_settings
from app.core.refusal import is_refusal
from app.db.session import AsyncSessionLocal
from app.graph.nodes.load_context import _model_visible_text
from app.models.message import Message
from app.models.ai_state import MessageChannel

logger = logging.getLogger("app.voice.history")

MAX_CHARS_PER_MESSAGE = 300


async def load_recent_turns(conversation_id: uuid.UUID) -> list[tuple[str, str]]:
    """(role, text) pairs, oldest first, "user" or "assistant". Empty on any problem: a call must never
    fail to start because its memory could not be read."""
    limit = get_settings().VOICE_CONTEXT_MESSAGES
    if limit <= 0:
        return []
    try:
        async with AsyncSessionLocal() as db:
            rows = (
                await db.scalars(
                    select(Message)
                    .where(Message.conversation_id == conversation_id, Message.is_deleted.is_(False))
                    .order_by(Message.created_at.desc())
                    .limit(limit)
                )
            ).all()
            channels = (
                await db.execute(
                    select(MessageChannel.message_id, MessageChannel.channel).where(
                        MessageChannel.message_id.in_([m.id for m in rows])
                    )
                )
            ).all() if rows else []
        channel_by_id = dict(channels)
        turns: list[tuple[str, str]] = []
        for m in reversed(rows):
            role = "user" if m.sender.value == "user" else "assistant"
            text = _model_visible_text(m, channel_by_id.get(m.id)).strip()
            if not text or (role == "assistant" and is_refusal(text)):
                continue
            turns.append((role, text[:MAX_CHARS_PER_MESSAGE]))
        return turns
    except Exception:
        logger.warning("Could not load earlier conversation for the call", exc_info=True)
        return []
