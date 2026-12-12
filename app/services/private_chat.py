"""Private chat mode: turn history for a private-mode conversation lives here
(in-process memory), never in `companion_chatmessage` (Postgres) — that's
the entire point of the feature. See
app/services/chat_service.handle_incoming_message for the branch that
decides whether a turn goes here or to Postgres.

In-process, not Redis (2026-09-25 decision — Redis isn't provisioned in
this environment yet, see docs/devops-questions.md). ⚠️ Real constraint
that comes with that: this only holds correctly with a single API process.
If this ever runs behind multiple uvicorn workers or multiple server
instances, a private session started on one process is invisible to a
request that lands on another — the user would appear to "lose" their
private history mid-session. Fine for how this is deployed today; revisit
this module (swap the dict below for Redis, the interface below wouldn't
need to change) the moment that stops being true.

Two ways a private session's data goes away:
  1. Explicit: the client calls DELETE .../private-session the moment the
     user exits private mode in the app (see conversations.py) — immediate,
     deterministic cleanup.
  2. Safety net: every session carries a sliding TTL (SESSION_TTL_SECONDS,
     refreshed on every append), checked lazily on access — so an abandoned
     session (app killed, network dropped, client never calls the explicit
     endpoint) still can't outlive real inactivity — never relies on the
     client's explicit call alone for something meant to actually disappear.
"""
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

SESSION_TTL_SECONDS = 60 * 60  # 1 hour of inactivity — refreshed on every turn, see append_turn


@dataclass
class _PendingImage:
    prompt: str
    requested_at: datetime  # wall-clock, matches ai_conversation_state.pending_image_requested_at's
    # type exactly so detect_image_intent.py's staleness math (IMAGE_PENDING_STALE_AFTER_SECONDS)
    # is identical between the private and non-private branches, not a second clock convention.


@dataclass
class _LatestImage:
    message_id: uuid.UUID
    prompt: str
    image_base64: str
    content_type: str
    created_at: datetime


@dataclass
class _Session:
    turns: list[dict[str, str]] = field(default_factory=list)
    expires_at: float = 0.0
    # Chat-triggered image generation (2026-10-03, app/graph/nodes/detect_image_intent.py +
    # trigger_image_generation.py's private branch) — the in-process equivalent of
    # ai_conversation_state.pending_image_prompt / the CHANNEL_IMAGE Message row the non-private
    # flow uses, so a private turn can offer image generation without EVER writing either to
    # Postgres. Cleared the same way the text history above is: explicit DELETE .../private-
    # session, or the same session-wide TTL — a private image never outlives the private session
    # itself, by construction (it lives inside this same _Session object, not a separate store).
    pending_image: "_PendingImage | None" = None
    latest_image: "_LatestImage | None" = None
    # Manual, private-only memory of facts the user stated about themselves (name, pets, plans…),
    # extracted per turn by app/services/private_memory.py. Lives here, not in LangGraph's
    # checkpointer, because the checkpointer may persist to Redis and would break the
    # never-persisted guarantee for private content. Discarded with the rest of the session.
    facts: dict[str, str] = field(default_factory=dict)


# Process-local only — see the module docstring for why, and the constraint that comes with it.
_sessions: dict[str, _Session] = {}


def _key(conversation_id: uuid.UUID | str) -> str:
    return str(conversation_id)


def _get_live_session(conversation_id: uuid.UUID | str) -> _Session | None:
    """Returns the session only if it exists and hasn't expired — an expired session is
    dropped right here (lazy cleanup, no background task needed) rather than lingering in
    memory until something else happens to touch it."""
    key = _key(conversation_id)
    session = _sessions.get(key)
    if session is None:
        return None
    if time.monotonic() >= session.expires_at:
        del _sessions[key]
        return None
    return session


async def append_turn(conversation_id: uuid.UUID | str, role: str, content: str) -> None:
    """Appends one turn (role: "user" or "assistant") to this conversation's private-session
    list and refreshes the TTL — called once per side of a turn, after the graph has already
    produced its reply, never before (see chat_service.py: this is intentionally NOT called
    before the graph runs, so load_context's read of prior private turns for this same turn
    never includes the turn currently in flight — generate_response.py already appends the
    current user_message itself)."""
    key = _key(conversation_id)
    session = _get_live_session(conversation_id) or _sessions.setdefault(key, _Session())
    session.turns.append({"role": role, "content": content})
    session.expires_at = time.monotonic() + SESSION_TTL_SECONDS


async def get_history(conversation_id: uuid.UUID | str) -> list[dict[str, str]]:
    """Prior private-session turns for this conversation, oldest first, in the same
    {"role": ..., "content": ...} shape load_context.py already uses for Postgres-sourced
    history — empty list for a fresh session or one that's expired/been cleared."""
    session = _get_live_session(conversation_id)
    return list(session.turns) if session else []


async def clear_session(conversation_id: uuid.UUID | str) -> None:
    """Deletes this conversation's private-session history outright — called when the user
    exits private mode in the app (see DELETE .../private-session in conversations.py). Safe
    to call on a session that doesn't exist or already expired — a no-op, not an error. Also
    discards any pending/completed private image (see _Session above) — there is no separate
    "clear the image" call anywhere, by design: an image generated during a private session
    cannot outlive that session, full stop, the same guarantee text turns already have."""
    _sessions.pop(_key(conversation_id), None)


async def set_pending_image(conversation_id: uuid.UUID | str, prompt: str) -> None:
    """Marks a private image generation as in-flight for this conversation — the private-mode
    equivalent of writing ai_conversation_state.pending_image_prompt (see
    app/graph/nodes/trigger_image_generation.py's private branch). Refreshes the session TTL
    like append_turn does, since this counts as real activity."""
    key = _key(conversation_id)
    session = _get_live_session(conversation_id) or _sessions.setdefault(key, _Session())
    session.pending_image = _PendingImage(prompt=prompt, requested_at=datetime.now(timezone.utc))
    session.expires_at = time.monotonic() + SESSION_TTL_SECONDS


async def get_pending_image(conversation_id: uuid.UUID | str) -> _PendingImage | None:
    """None if nothing's pending, the session expired, or it was never started — same "None
    means no" contract as app/models/ai_state.py's pending_image_prompt column."""
    session = _get_live_session(conversation_id)
    return session.pending_image if session else None


async def clear_pending_image(conversation_id: uuid.UUID | str) -> None:
    """Called when a private generation finishes (success OR failure) or is found stale — same
    "always clear regardless of outcome" discipline as trigger_image_generation.py's non-private
    branch, so a failed job never leaves the user stuck getting "patience" replies forever."""
    session = _get_live_session(conversation_id)
    if session is not None:
        session.pending_image = None


async def set_latest_image(conversation_id: uuid.UUID | str, prompt: str, image_base64: str, content_type: str) -> uuid.UUID:
    """Stores a completed private generation's result — the private-mode equivalent of
    generate_image_message's Message/MessageChannel(channel=CHANNEL_IMAGE) write, minus ever
    touching Postgres. Returns a freshly-minted message_id (there's no real Message row to point
    at) purely so GET .../image-status can hand the client the same shape it already expects
    (ImageStatusResult.message_id), used only for the client's own "have I already shown this
    one" de-dup — never looked up anywhere server-side. Overwrites any previous latest_image for
    this conversation — only the most recent private image is ever kept, same as the non-private
    flow only ever surfacing the single newest CHANNEL_IMAGE message.

    If the session already expired/was cleared by the time a background job finishes (e.g. the
    user exited private mode mid-generation), this recreates a fresh session rather than
    silently dropping the result — the alternative (dropping it) would leave a generation the
    user is actively waiting on simply vanish with no error and no explanation.
    """
    key = _key(conversation_id)
    session = _get_live_session(conversation_id) or _sessions.setdefault(key, _Session())
    message_id = uuid.uuid4()
    session.latest_image = _LatestImage(
        message_id=message_id,
        prompt=prompt,
        image_base64=image_base64,
        content_type=content_type,
        created_at=datetime.now(timezone.utc),
    )
    session.expires_at = time.monotonic() + SESSION_TTL_SECONDS
    return message_id


async def get_latest_image(conversation_id: uuid.UUID | str) -> _LatestImage | None:
    session = _get_live_session(conversation_id)
    return session.latest_image if session else None


MAX_FACTS = 30
MAX_FACT_VALUE_CHARS = 200


async def get_facts(conversation_id: uuid.UUID | str) -> dict[str, str]:
    session = _get_live_session(conversation_id)
    return dict(session.facts) if session else {}


async def merge_facts(conversation_id: uuid.UUID | str, new_facts: dict[str, str]) -> None:
    """Adds or overwrites facts for this private session. Same key overwrites (the user corrected
    or updated something). Capped in count and value length so the prompt can't grow unbounded."""
    key = _key(conversation_id)
    session = _get_live_session(conversation_id) or _sessions.setdefault(key, _Session())
    for fact_key, value in new_facts.items():
        clean_key = fact_key.strip().lower()[:40]
        clean_value = value.strip()[:MAX_FACT_VALUE_CHARS]
        if not clean_key or not clean_value:
            continue
        if clean_key not in session.facts and len(session.facts) >= MAX_FACTS:
            continue
        session.facts[clean_key] = clean_value
    session.expires_at = time.monotonic() + SESSION_TTL_SECONDS
