"""FastAPI application entrypoint.

Run with: uvicorn app.main:app --reload
"""
import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.api.deps import limiter
from app.api.routes import admin, auth, avatars, conversations, internal, users
from app.api.websockets import voice_ws
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging

settings = get_settings()

API_DESCRIPTION = """
Backend API for the Cerevora AI Virtual Companion App. Built for a native
mobile client, not a browser: plain JSON REST with Bearer-token auth (no
cookies/CSRF). Chat is a normal request/response call, not a persistent
connection — one HTTP request per message turn.

## Auth flow

1. `POST /api/auth/signup` — create an account (`consent_accepted: true` is required).
2. `POST /api/auth/login` — exchange email/password for an `access_token` + `refresh_token`.
3. Send `Authorization: Bearer <access_token>` on every other request. Use the
   **Authorize** button above to paste a token and try protected endpoints
   directly from this page.
4. `POST /api/auth/refresh` — exchange a `refresh_token` for a new pair once the access token expires.

A token already issued by Hikki's existing backend works here too, without going through 1–2 at all — see `app/services/external_auth.py`.

## Sending a chat message

```
POST /api/conversations/{conversation_id}/messages
{"content": "<text>"}
```

Returns the avatar's reply in the same response — no streaming, typically
1-3 seconds (it's a real LLM call under the hood). `push_to_pay: true` means
`message.content` is a paywall notice rather than an in-character reply.

## Voice calling (not shown below — WebSocket routes aren't part of OpenAPI)

```
WS /ws/voice/{avatar_id}?token=<access_token>
```

Unlike text chat, this is a real persistent connection — genuine
low-latency audio streaming needs one. Send raw 16kHz mono PCM16 binary
frames; receive 24kHz mono PCM16 binary frames back (the avatar's spoken
reply), interleaved with two JSON frame types:

- `{"type": "transcript", "user_text": ..., "avatar_text": ...}` once per completed turn.
- `{"type": "interrupted"}` the instant the user barges in on the avatar mid-reply —
  stop/flush whatever audio is already buffered immediately, the next binary frames
  belong to the new turn. A client can optionally send `{"type": "interrupt"}` back
  the other way to short-circuit waiting on this server's own (network-round-trip-bound)
  detection, if it does its own local mic-volume-based interruption — see
  `docs/voice-api-reference.pdf` for the full writeup.

**Known limits:** any call hard-disconnects at 15 minutes (Gemini Live's own cap,
no session-resumption built here yet). A free-tier Google Cloud project caps at
3 concurrent voice sessions project-wide (1,000 once billing is enabled) — confirm
billing status before load-testing multiple simultaneous calls.

## Conventions

- **Errors**: every error response is `{"detail": ..., "code": "..."}` — `code` is a stable machine-readable slug (e.g. `not_found`, `unauthorized`), `detail` is the human-readable message. Request-validation failures (422) use FastAPI's standard per-field error list instead.
- **Pagination**: list endpoints take `limit`/`offset` query params and return `{"items": [...], "total": ..., "limit": ..., "offset": ...}`.
- **Rate limits**: `/api/auth/signup` (5/min), `/api/auth/login` (10/min), `/api/auth/refresh` (20/min) per client IP — a limit hit returns `429`.
"""

TAGS_METADATA = [
    {"name": "auth", "description": "Signup, login, token refresh, and the current session's identity."},
    {"name": "users", "description": "Current-user profile, data export, and account deletion."},
    {"name": "avatars", "description": "The 10 avatar personas available to chat with."},
    {"name": "conversations", "description": "Conversation threads, sending/reading chat messages, and per-conversation language."},
    {"name": "admin", "description": "Superuser-only: manage user accounts and avatar personas. Requires an account with is_superuser=true — see scripts/promote_admin.py."},
    {"name": "internal", "description": "Machine-to-machine endpoints, not part of the mobile client's API — e.g. a backend-owned cron triggering a proactive follow-up check."},
    {"name": "health", "description": "Liveness/info endpoints — no auth required."},
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()

    if settings.AUTH_DISABLED_FOR_TESTING:
        if settings.APP_ENV == "prod":
            raise RuntimeError(
                "AUTH_DISABLED_FOR_TESTING=true with APP_ENV=prod — refusing to start. "
                "This mode skips all token verification; it must never run in production."
            )
        logging.getLogger("app.startup").warning(
            "AUTH_DISABLED_FOR_TESTING is ON — every request resolves to TESTING_USER_ID=%s "
            "with no token check at all. Set it back to false in .env once EXTERNAL_JWT_SECRET_KEY "
            "is fixed.",
            settings.TESTING_USER_ID,
        )

    # Background, never blocking startup: render the avatars' opening greetings so the first call is instant.
    from app.llm.runpod_client import warm_runpod_pod
    from app.voice.sarvam_session import prewarm_greetings

    async def _runpod_keepalive_loop() -> None:
        while True:
            await warm_runpod_pod()
            await asyncio.sleep(45)

    prewarm_task = asyncio.create_task(prewarm_greetings())
    runpod_keepalive_task = asyncio.create_task(_runpod_keepalive_loop())

    yield

    prewarm_task.cancel()
    runpod_keepalive_task.cancel()


app = FastAPI(
    title=settings.APP_NAME,
    description=API_DESCRIPTION,
    version="0.1.0",
    openapi_tags=TAGS_METADATA,
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)

app.include_router(auth.router)
app.include_router(users.router)
app.include_router(avatars.router)
app.include_router(conversations.router)
app.include_router(internal.router)
app.include_router(admin.router)
app.include_router(voice_ws.router)


@app.get("/", tags=["health"], summary="API info", description="Basic API identification — name, version, and where to find the docs/health check.")
async def root() -> dict:
    return {"name": settings.APP_NAME, "version": app.version, "docs": "/docs", "health": "/health"}


@app.get("/health", tags=["health"], summary="Liveness check", description="Returns 200 if the process is up. Does not check DB/Redis/LLM connectivity — suitable for a load balancer health check.")
async def health() -> dict:
    return {"status": "ok", "env": settings.APP_ENV}


# TEMPORARY, dev-only: a hand-rolled page for manually testing the voice WS from a phone browser
# (captures the mic, streams PCM to /ws/voice, plays the reply) — not a real feature, not linked
# from anywhere, excluded from the OpenAPI schema on purpose. Served from this app's own origin
# specifically so it can open a WebSocket back to /ws/voice without hitting any cross-origin
# restriction. Delete this route once voice calling has a real mobile client to test with instead.
@app.get("/voice-test", include_in_schema=False)
async def voice_test_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "voice_test.html")


# Same dev-only rationale as /voice-test above, for text chat + chat-triggered image generation
# (plain REST, not a WebSocket — this page just calls the same endpoints a real mobile client
# would: POST .../messages, GET .../image-status). Not a real feature, not linked from anywhere,
# excluded from the OpenAPI schema. Delete once there's a real mobile client to test with instead.
@app.get("/chat-test", include_in_schema=False)
async def chat_test_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "chat_test.html")
