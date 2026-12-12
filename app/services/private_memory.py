"""Private-session fact memory (manual, in-process, never persisted).

After each private turn, a small structured-output call pulls durable facts the USER explicitly
stated about themselves (name, pets, job, city, plans, likes/dislikes, people they mention).
Facts are merged into app/services/private_chat.py's session store and injected into the system
prompt on later private turns (see generate_response.py). This exists because a raw completion
model (RunPod) forgot the user's name within a few turns; a per-session fact list keeps those
details in front of the model without relying on the raw transcript alone.

Runs as a tracked background task so it adds no latency to the reply the user is waiting for.
If the extraction call fails, nothing is stored and the chat continues unaffected.
"""
import asyncio
import logging
import uuid

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.llm.client import client_for_side_call
from app.services import private_chat

logger = logging.getLogger("app.services.private_memory")

_background_tasks: set[asyncio.Task] = set()

EXTRACTION_PROMPT = """
You extract durable facts about the USER from ONE of their chat messages, for a companion app.

Only record things the user explicitly said about themselves or their life: name, pets, job or
studies, city, plans, preferences, likes and dislikes, people they mention by name, and important
recent events. Use short lowercase keys like "name", "pet", "job", "city", "plan", "likes",
"dislikes", "person:<name>". Keep each value short and in the user's own words.

Do NOT infer, guess, or record anything the companion said. Do NOT record greetings, moods or
small talk. If the message contains no durable fact, return an empty list.
"""


class FactItem(BaseModel):
    key: str = Field(description="Short lowercase label, e.g. name, pet, job, plan, person:<name>.")
    value: str = Field(description="The fact, in the user's own words, short.")


class FactExtraction(BaseModel):
    facts: list[FactItem] = Field(default_factory=list)


async def _extract_and_store(conversation_id: uuid.UUID, user_message: str) -> None:
    client = client_for_side_call(private=True)
    messages = [SystemMessage(content=EXTRACTION_PROMPT), HumanMessage(content=f"User message: {user_message}")]
    extraction, _usage = await client.agenerate_structured(messages, FactExtraction)
    new_facts = {item.key: item.value for item in extraction.facts}
    if new_facts:
        await private_chat.merge_facts(conversation_id, new_facts)
        logger.info("Private memory updated for conversation %s: %s", conversation_id, sorted(new_facts))


def remember_from_turn(conversation_id: uuid.UUID, user_message: str) -> None:
    """Fire-and-forget. Never raises into the chat path."""

    async def _run() -> None:
        try:
            await _extract_and_store(conversation_id, user_message)
        except Exception:
            logger.warning("Private memory extraction failed for conversation %s", conversation_id, exc_info=True)

    task = asyncio.create_task(_run())
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


def render_facts_for_prompt(facts: dict[str, str]) -> str:
    if not facts:
        return ""
    lines = "\n".join(f"- {key}: {value}" for key, value in facts.items())
    return (
        "## What you already know about this user (from this private chat)\n\n"
        f"{lines}\n\n"
        "Use these correctly. If the user asks what you remember, answer from this list. "
        "Never contradict it unless they tell you something different.\n"
    )
