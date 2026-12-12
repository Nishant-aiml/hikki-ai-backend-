"""Node: fire off the actual image generation job in the background.

Only reached when detect_image_intent.py set image_intent=True this turn.
Runs AFTER generate_response, not before — the turn's reply (a brief,
in-character "sure, one sec~" acknowledgment, see persona_prompt.py's image
context section) is already decided by then; this node's only job is to mark
the conversation as "image pending" and kick off the real generation without
making the user wait for it inline. RunPod cold starts/generation can take
well past a normal chat turn's 1-3s budget (see docs/runpod-integration-
notes.txt) — a synchronous await here would turn every image-requesting turn
into a multi-second-to-multi-minute hang.

Fire-and-forget, tracked the same way app/api/websockets/voice_ws.py tracks
its own background DB-persistence task (a module-level set holding strong
refs + a done-callback to discard them once finished, so asyncio doesn't
garbage-collect an in-flight task early).

PRIVATE-MODE branch (2026-10-03): mirrors the non-private flow exactly —
mark pending, generate in the background, store the result, clear pending —
just every one of those four steps targets app/services/private_chat.py's
in-process store instead of ai_conversation_state/Postgres. See
image_service.generate_private_image_bytes for the generation-without-
persistence half of this.
"""
import asyncio
import base64
import logging
import uuid
from datetime import datetime, timezone

from app.db.session import AsyncSessionLocal
from app.graph.state import ConversationState
from app.models.ai_state import ConversationAIState
from app.services import image_service, private_chat

logger = logging.getLogger("app.graph.trigger_image_generation")

_background_tasks: set[asyncio.Task] = set()


async def trigger_image_generation(state: ConversationState) -> dict:
    conversation_id = uuid.UUID(state["conversation_id"])
    user_id = uuid.UUID(state["user_id"])
    prompt = state["image_prompt"]
    private = state.get("private", False)

    logger.info(
        "Triggering background image generation for conversation %s (private=%s): prompt=%r",
        conversation_id,
        private,
        prompt,
    )

    if private:
        await private_chat.set_pending_image(conversation_id, prompt)

        async def _run_private() -> None:
            started = datetime.now(timezone.utc)
            try:
                async with AsyncSessionLocal() as job_db:
                    image_bytes, content_type = await image_service.generate_private_image_bytes(
                        job_db, conversation_id, prompt
                    )
                await private_chat.set_latest_image(
                    conversation_id, prompt, base64.b64encode(image_bytes).decode("ascii"), content_type
                )
                # Recorded as a turn so the model remembers it sent a photo and what it showed
                # (same "[sent you a photo: ...]" form load_context uses for normal images).
                await private_chat.append_turn(conversation_id, "assistant", f"[sent you a photo: {prompt}]")
                elapsed = (datetime.now(timezone.utc) - started).total_seconds()
                logger.info(
                    "Background PRIVATE image generation finished for conversation %s in %.1fs", conversation_id, elapsed
                )
            except Exception:
                logger.exception("Background PRIVATE image generation failed for conversation %s", conversation_id)
            finally:
                # Always clear, success or failure — same "don't leave the user stuck getting
                # patience replies forever" discipline as the non-private branch below. No
                # "still ours?" race guard needed here the way the non-private branch has one:
                # a private session can only have ONE image request in flight at a time by
                # construction (detect_image_intent.py's pending check already prevents a
                # second one from starting while this one's running).
                await private_chat.clear_pending_image(conversation_id)

        task = asyncio.create_task(_run_private())
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)
        return {}

    async with AsyncSessionLocal() as db:
        conv_state = await db.get(ConversationAIState, conversation_id)
        if conv_state is not None:
            conv_state.pending_image_prompt = prompt
            conv_state.pending_image_requested_at = datetime.now(timezone.utc)
            await db.commit()

    async def _run() -> None:
        started = datetime.now(timezone.utc)
        try:
            async with AsyncSessionLocal() as job_db:
                result = await image_service.generate_image_message(job_db, user_id, conversation_id, prompt)
            elapsed = (datetime.now(timezone.utc) - started).total_seconds()
            logger.info(
                "Background image generation finished for conversation %s in %.1fs: message_id=%s",
                conversation_id,
                elapsed,
                result.message.id,
            )
        except Exception:
            logger.exception("Background image generation failed for conversation %s", conversation_id)
        finally:
            # Clear the pending flag regardless of success/failure — a failed job shouldn't
            # leave the user stuck getting "patience" replies forever for nothing. Only clears
            # it if it's still OUR prompt (not a newer request that's since overwritten it) —
            # guards against a rare race if a second request somehow started before this one
            # finished clearing.
            async with AsyncSessionLocal() as clear_db:
                clear_conv_state = await clear_db.get(ConversationAIState, conversation_id)
                if clear_conv_state is not None and clear_conv_state.pending_image_prompt == prompt:
                    clear_conv_state.pending_image_prompt = None
                    clear_conv_state.pending_image_requested_at = None
                    await clear_db.commit()

    task = asyncio.create_task(_run())
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)

    return {}
