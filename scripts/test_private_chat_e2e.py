"""
End-to-end verification of private chat — text AND image generation —
against the REAL system: the real compiled LangGraph (same object
handle_incoming_message uses), the real Postgres DB, the real RunPod/Groq/
Gemini calls, the real app/services/private_chat.py in-process store. Not
mocked, not a unit test — this is meant to be run and watched.

Bypasses ONE thing deliberately: chat_service.handle_incoming_message's
subscription gate (private mode is subscriber-only) — no subscribed user
exists in the real shared DB, and this script will not create or flip one
(that table is Hikki's, shared, live). Everything downstream of that gate —
graph routing, grading, RunPod/Groq private-reply routing, image-intent
detection, image generation, private_chat bookkeeping — runs for real, the
exact same code path a real subscribed user would hit. This script calls
the graph directly (app.graph.graph.get_conversation_graph()) and does the
private_chat.append_turn bookkeeping itself, mirroring exactly what
chat_service.handle_incoming_message does after that one gate check.

What this verifies, in order, with every step logged:
  1. A private TEXT turn gets a real reply (RunPod-first if
     RUNPOD_PRIVATE_LLM_ENABLED, else straight to PRIVATE_LLM_PROVIDER's
     fallback — whichever is actually configured right now, this script
     doesn't force either).
  2. A private turn asking for a photo triggers image_intent=True and a
     real background generation job, tracked via
     app/services/private_chat.py (pending_image -> latest_image), NEVER
     via ai_conversation_state.
  3. GET-image-status-equivalent polling (image_service.get_image_status)
     returns the private image, not stale/wrong state.
  4. Direct Postgres query: zero new companion_chatmessage rows were
     created for this conversation by ANY of the above — the actual
     "never persisted" guarantee, checked at the database, not assumed
     from reading the code.
  5. Ending the private session (chat_service.end_private_session)
     discards EVERYTHING — text history AND the generated image — checked
     again directly against Postgres plus private_chat's own accessors.

Run:
    python -m scripts.test_private_chat_e2e

Requires AUTH_DISABLED_FOR_TESTING=true, IMAGE_GENERATION_ENABLED=true,
a real GEMINI_API_KEY/GROQ_API_KEY, and at least one active avatar in the
DB — all already true in this repo's .env as of 2026-10-03.
"""
import asyncio
import sys
import time
import uuid
from datetime import datetime, timezone

sys.path.insert(0, ".")

from sqlalchemy import func, select, text

from app.core.config import get_settings
from app.db.session import AsyncSessionLocal
from app.graph.graph import get_conversation_graph
from app.models.avatar import Avatar
from app.models.message import Message
from app.services import chat_service, image_service, private_chat

PASS = "PASS"
FAIL = "FAIL"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check(label: str, condition: bool, detail: str = "") -> bool:
    status = PASS if condition else FAIL
    log(f"  {status}: {label}" + (f" — {detail}" if detail else ""))
    return condition


async def run_turn(conversation_id: uuid.UUID, user_id: uuid.UUID, avatar_id: uuid.UUID, language: str, user_message: str, is_premium: bool, user_gender: str) -> dict:
    """Mirrors chat_service.handle_incoming_message's private branch exactly, from the point
    right after its subscription-gate check — same graph object, same append_turn ordering
    (AFTER the graph runs, never before — see that function's docstring for why)."""
    graph = get_conversation_graph()
    result = await graph.ainvoke(
        {
            "user_id": str(user_id),
            "avatar_id": str(avatar_id),
            "conversation_id": str(conversation_id),
            "language": language,
            "user_message": user_message,
            "is_premium": is_premium,
            "free_engagement_count": 0,
            "user_gender": user_gender,
            "private": True,
        },
        config={"configurable": {"thread_id": str(conversation_id)}},
    )
    response_text = result["response"]
    await private_chat.append_turn(conversation_id, "user", user_message)
    await private_chat.append_turn(conversation_id, "assistant", response_text)
    return result


async def count_db_messages(conversation_id: uuid.UUID) -> int:
    async with AsyncSessionLocal() as db:
        return await db.scalar(select(func.count()).select_from(Message).where(Message.conversation_id == conversation_id)) or 0


async def main() -> None:
    settings = get_settings()
    log("=== Config snapshot ===")
    log(f"RUNPOD_PRIVATE_LLM_ENABLED = {settings.RUNPOD_PRIVATE_LLM_ENABLED}")
    log(f"PRIVATE_LLM_PROVIDER = {settings.PRIVATE_LLM_PROVIDER!r}")
    log(f"IMAGE_GENERATION_ENABLED = {settings.IMAGE_GENERATION_ENABLED}")
    log("")

    user_id = uuid.UUID(settings.TESTING_USER_ID)

    async with AsyncSessionLocal() as db:
        avatar = await db.scalar(select(Avatar).where(Avatar.is_active.is_(True)).limit(1))
        if avatar is None:
            log("No active avatar found — cannot run.")
            raise SystemExit(1)
        conversation = await chat_service.get_or_create_conversation(db, user_id, avatar.id)
        conv_state = await chat_service.get_conversation_language(db, conversation.id)
    conversation_id = conversation.id
    language = conv_state
    log(f"Using avatar={avatar.name} ({avatar.id}), conversation={conversation_id}")
    log("")

    db_count_before = await count_db_messages(conversation_id)
    log(f"companion_chatmessage row count BEFORE any private turn: {db_count_before}")
    log("")

    results: list[bool] = []
    image_base64: str | None = None  # populated in Step 3 if image_intent fires in Step 2; referenced again in Step 5

    # --- Step 1: private text turn ---
    log("=== Step 1: private text turn ===")
    t0 = time.monotonic()
    result1 = await run_turn(conversation_id, user_id, avatar.id, language, "hey, quick private test — how are you?", True, "male")
    elapsed1 = time.monotonic() - t0
    log(f"Reply ({elapsed1:.1f}s): {result1['response']!r}")
    log(f"Token usage: {result1.get('token_usage')}")
    results.append(check("Got a non-empty reply", bool(result1.get("response", "").strip())))
    results.append(check("No raw '|||' leaked into the reply", "|||" not in result1["response"]))
    log("")

    # --- Step 2: private image-requesting turn ---
    log("=== Step 2: private turn asking for a photo ===")
    send_time = datetime.now(timezone.utc)
    t0 = time.monotonic()
    result2 = await run_turn(conversation_id, user_id, avatar.id, language, "send me a pic of you please", True, "male")
    elapsed2 = time.monotonic() - t0
    log(f"Ack reply ({elapsed2:.1f}s): {result2['response']!r}")
    results.append(check("image_intent detected", bool(result2.get("image_intent"))))
    log("")

    if result2.get("image_intent"):
        log("=== Step 3: polling private image status ===")
        image_base64 = None
        for attempt in range(60):  # up to ~5 minutes (RunPod image cold starts can be slow)
            async with AsyncSessionLocal() as db:
                status = await image_service.get_image_status(db, user_id, conversation_id, since=send_time)
            if status.pending:
                log(f"  [{attempt}] pending=True prompt={status.prompt!r}")
                await asyncio.sleep(5)
                continue
            if status.image_base64:
                image_base64 = status.image_base64
                log(f"  [{attempt}] pending=False — got image ({len(status.image_base64)} base64 chars, content_type={status.image_content_type})")
            else:
                log(f"  [{attempt}] pending=False, no image yet (job may still be starting)")
                await asyncio.sleep(5)
                continue
            break
        results.append(check("Private image eventually arrived", image_base64 is not None))
    else:
        log("Skipping image-status polling — image_intent wasn't detected this run (model variance; not a failure of the private-mode plumbing itself).")
    log("")

    # --- Step 3b: since filter must hide the image when no since is given ---
    async with AsyncSessionLocal() as db:
        no_since = await image_service.get_image_status(db, user_id, conversation_id)
    results.append(check("image-status WITHOUT since does not return the finished private image", no_since.image_base64 is None))
    log("")

    # --- Step 4: direct Postgres check — nothing persisted ---
    log("=== Step 4: direct Postgres check ===")
    db_count_after = await count_db_messages(conversation_id)
    log(f"companion_chatmessage row count AFTER private turns: {db_count_after} (was {db_count_before})")
    results.append(check("Zero new rows written to companion_chatmessage", db_count_after == db_count_before))

    async with AsyncSessionLocal() as db:
        pending_col = await db.execute(
            text("SELECT pending_image_prompt FROM ai_conversation_state WHERE conversation_id = :cid"),
            {"cid": str(conversation_id)},
        )
        row = pending_col.first()
    results.append(check("ai_conversation_state.pending_image_prompt untouched by the private request", row is None or row[0] is None, detail=str(row)))
    log("")

    # --- Step 5: end private session, verify full discard ---
    log("=== Step 5: ending private session, verifying discard ===")
    async with AsyncSessionLocal() as db:
        await chat_service.end_private_session(db, user_id, conversation_id)
    history_after = await private_chat.get_history(conversation_id)
    pending_after = await private_chat.get_pending_image(conversation_id)
    latest_after = await private_chat.get_latest_image(conversation_id)
    results.append(check("private_chat text history cleared", history_after == []))
    results.append(check("private_chat pending_image cleared", pending_after is None))
    results.append(check("private_chat latest_image cleared", latest_after is None))

    # After the session ends, image-status legitimately falls through to the normal Postgres
    # path (see image_service.get_image_status) — that path can show an older, genuinely
    # non-private image if one exists from unrelated earlier chat, so "image_base64 is None"
    # isn't itself a meaningful assertion here. What matters is that it's not pending (no
    # private job state survived) and, if an image does come back, it's NOT the one this test
    # just generated (proving the private one is really gone, not just re-served from Postgres).
    async with AsyncSessionLocal() as db:
        status_after_end = await image_service.get_image_status(db, user_id, conversation_id)
    results.append(check("image-status after session end shows nothing pending", not status_after_end.pending))
    if status_after_end.image_base64 is not None:
        results.append(
            check(
                "any image shown post-session is NOT the private one just generated",
                status_after_end.image_base64 != image_base64,
            )
        )
    log("")

    log("=== SUMMARY ===")
    passed = sum(results)
    total = len(results)
    log(f"{passed}/{total} checks passed")
    if passed != total:
        log("Some checks FAILED — see above.")
        raise SystemExit(1)
    log("All checks passed.")


if __name__ == "__main__":
    asyncio.run(main())
