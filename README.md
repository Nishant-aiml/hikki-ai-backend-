# Cerevora AI Virtual Companion — Backend

Current scope: avatar setup, auth, and the core chat engine (real-time text
chat with persona-consistent, context-aware responses). Voice, video, image
sharing, and proactive notifications are not built yet.

This is a backend-API-only repo — no frontend is scaffolded here. The API is
built to be consumed by a mobile app: JSON REST + Bearer-token auth (no
cookies) and a token-in-query-param WebSocket for chat, both chosen to keep
native mobile client integration simple.

**Production base URL**: `https://ai.idevifysolutions.com` — this service, deployed and live. Chat is plain REST (`POST /api/conversations/{id}/messages`), not a WebSocket. Hikki's own separate Django backend is at `https://hikkib.idevifysolutions.com`. See [`docs/devops-questions.md`](./docs/devops-questions.md) for still-open infra questions (Redis provisioning, migration handling, etc.).

## Database: shares Hikki's existing schema, doesn't own it

This app reads and writes directly against Hikki's real Django/DRF backend's tables — `User`→`accounts_user`, `Avatar`→`companion_companion`, `Conversation`→`companion_conversation`, `Message`→`companion_chatmessage`, premium status computed from `accounts_package`/`accounts_usersubscription`. **This app never creates or alters those tables** — only Django's own migrations do that; Alembic here only manages the two small tables this app *does* own:

- `ai_conversation_state` (per-conversation response language + push_to_pay cooldown timestamp)
- `ai_user_state` (per-user push_to_pay free-tier lifetime counter)

Both FK onto Hikki's tables for referential integrity. Everything else this app needs (identity, companions, conversation/message history, subscriptions) already has a home in Hikki's schema, so it's read/written there directly rather than duplicated. Practical implications:

- `scripts/promote_admin.py` and `POST /api/auth/signup` write real rows into `accounts_user` — passwords are hashed in **Django's own PBKDF2 format** (see `app/core/security.py`), not bcrypt, so any account this app creates stays loginable through Hikki's own `/auth/login/` too, not just this app's.
- `DELETE /api/users/me` and the admin equivalent **soft-delete** (`is_deleted`/`deleted_at`/`is_active=false`) rather than hard-`DELETE`, matching the convention those columns already imply on a table Hikki's own app also reads.
- `app/seed/avatar_personas.py` / `seed_avatars.py` are **dev-only** — real companion rows already exist in the shared DB (created through Hikki's own product flow). Never run the seed script against that database; every seeded row uses an `external_id` prefixed `seed-` specifically so it can never collide with a real one.
- Two SQLAlchemy `Enum()` columns (`Avatar.talking_style`, `Message.sender`) needed `values_callable=...` to match Django's lowercase column values (`"flirty"`) instead of SQLAlchemy's enum-matching default (the Python enum's *name*, `"FLIRTY"`) — worth knowing if a similar enum-backed column gets added later.

## Stack

- **FastAPI** (async) — API layer
- **LangChain + LangGraph** — conversation engine, persona injection, stateful graph with checkpointing
- **PostgreSQL** (SQLAlchemy 2.0 async + Alembic) — persistent data
- **Redis** — optional LangGraph checkpoint backend (falls back to in-memory)
- **LLM provider**: Gemini or Groq, swappable via env — see [LLM provider](#llm-provider)

## Project layout

```
app/
  core/          # config, security (JWT/bcrypt), logging, typed exceptions
  db/             # SQLAlchemy engine/session + declarative base
  models/         # SQLAlchemy models: User, Avatar, Conversation, Message, InteractionHistory
  schemas/        # Pydantic request/response schemas
  services/       # business logic (auth_service, chat_service) — routes stay thin
  api/
    routes/        # REST endpoints (auth, users, avatars, conversations)
    websockets/     # WS /ws/chat/{avatar_id} — real-time chat
    deps.py         # get_current_user, DB session, rate limiter
  graph/          # LangGraph conversation engine
    state.py        # ConversationState (TypedDict) passed between nodes
    nodes/          # load_context -> generate_response -> detect_notable_event
    graph.py        # graph wiring
    checkpointer.py # memory/redis checkpointer selection
  llm/            # single LLM client wrapper — provider is config, not hardcoded
  i18n/           # multilingual scaffolding (en/hi) — extension point, not full translation
  seed/           # 10 avatar persona placeholders + idempotent seed script
alembic/          # DB migrations (source of truth for schema in staging/prod)
scripts/          # scripts/init_db.py — quick create_all for local dev only
tests/
docs/             # devops-questions.md, etc.
```

## Setup

1. **Python 3.11+**, PostgreSQL running locally, Redis optional (only needed if `CHECKPOINT_BACKEND=redis`).
2. ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements-dev.txt
   ```
3. Copy the env template and fill in secrets:
   ```bash
   cp .env.example .env
   ```
   At minimum set `JWT_SECRET_KEY`, `DATABASE_URL`, and one of `GEMINI_API_KEY` / `GROQ_API_KEY` (matching `LLM_PROVIDER`). See `docs/devops-questions.md` for where these values should actually come from beyond a laptop.
4. Create the schema — pick one:
   - **Quick local dev**: `python -m scripts.init_db`
   - **Migration-driven** (recommended, matches staging/prod): `alembic revision --autogenerate -m "init"` then `alembic upgrade head`
5. Seed the 10 placeholder avatar personas:
   ```bash
   python -m app.seed.seed_avatars
   ```
6. Run the API:
   ```bash
   uvicorn app.main:app --reload
   ```
   Docs at `http://localhost:8000/docs`. Health check at `GET /health`.

## LLM provider

Selected via `LLM_PROVIDER` env (`gemini` default, or `groq`) — see
`app/llm/client.py`. Nothing else in the app talks to the LangChain chat
model directly, so switching provider, or adding a new one (Anthropic,
OpenAI, ...) later, means editing that one file.

Gemini is the default because it's natively multimodal (text/image/video
input) — the better long-term fit once image sharing and video land.
`app/llm/messages.py` already has the extension point for attaching media to
a turn; no image/video handling logic is implemented yet, and image
generation specifically is not started pending a content-moderation/age-gating decision.

## Conversation engine (LangGraph)

```
START -> load_context -> grade_engagement -> [routing] -> detect_notable_event -> END

  [routing] goes to exactly one of:
    generate_response   (normal case — real persona reply, 1 LLM call)
    gate_response         (free-tier quota exhausted on a gated signal — 0 LLM calls)
```

- **load_context**: loads the avatar's persona config + recent message history from Postgres.
- **grade_engagement**: a small, cheap structured-output call that classifies the user's *incoming* message (`engagement_signal`: neutral/curious/caring/flirty/deep_bond/vulnerable) — deliberately runs *before* the persona reply is generated, so the routing step can decide whether that (more expensive) call is even worth making this turn.
- **routing** (`route_after_grading` in `graph.py`): a plain code function, not an LLM — routes to `gate_response` only when ALL of: the feature is enabled, the avatar isn't a `professional`-style Expert persona, the user isn't premium, `engagement_signal` is one of `{flirty, caring, deep_bond}` (`vulnerable` is structurally excluded, not just discouraged), and the user's lifetime count of such replies has hit `FREE_TIER_ENGAGEMENT_LIMIT`. Otherwise routes to `generate_response`.
- **generate_response**: renders a per-avatar system prompt (persona + a shared casual "companion" style guide + the avatar's fixed `talking_style` directive + anti-hallucination guardrails + language instruction) and generates the in-character reply. Only concerned with being in character — no monetization logic lives here anymore.
- **gate_response**: no LLM call — returns a canned paywall response (language-aware copy, see `app/graph/upsell_copy.py`).
- **detect_notable_event**: minimal keyword-based stub. Feeds a future notification system — writes to `InteractionHistory` only, does **not** build a scheduler (not built yet).

Session state is persisted via a LangGraph checkpointer, keyed by
`thread_id = conversation_id` (`CHECKPOINT_BACKEND=memory|redis`).

### Conversational style

Personas are prompted to text like a real companion, not a formal assistant:
short replies, contractions, asking things back, and mirroring the user's
language/script — including writing Hindi words in Roman/Latin script for
Hinglish (`"kya kar rahi ho"`, not Devanagari) to match how people actually
text, not how LLMs default. See `COMPANION_STYLE_GUIDE` in
`app/graph/nodes/generate_response.py`.

Each avatar also has a fixed `talking_style` (`Avatar.talking_style`: flirty/
caring/playful/dominant/supportive/professional) that layers a more specific
directive on top of the shared style guide — `professional` is for Expert-
type avatars (advice/mentor personas) and is the one style that also
structurally opts an avatar out of the upgrade-nudge mechanic below.

### Engagement-based upgrade nudge & free-tier gating ("push to pay")

⚠️ **Needs product/legal sign-off before shipping to real users** — trigger
criteria, copy, and every number below are placeholders. Two distinct
mechanisms, both driven off `engagement_signal`:

1. **Hard gate** — once a non-premium user's lifetime count of flirty/caring/deep_bond replies hits `FREE_TIER_ENGAGEMENT_LIMIT`, further replies of those signal types are blocked: the graph routes to `gate_response` instead of generating a real reply, `push_to_pay` is forced `true`, and this fires on *every* such turn (no cooldown) until the user upgrades — that's the actual "these characteristics talks only continue if paid" rule, not a suggestion.
2. **Soft nudge** — while still under quota, `chat_service.handle_incoming_message` may attach `push_to_pay: true` + a short upgrade message to an otherwise-normal reply, gated by a **per-signal cooldown** (`PUSH_TO_PAY_COOLDOWN_BY_SIGNAL_MINUTES`, e.g. flirty=15min, caring=30min — falls back to `PUSH_TO_PAY_DEFAULT_COOLDOWN_MINUTES` for signals not listed) so it can't fire on every turn.

Three guardrails are enforced in code, not just prompted for:

- **Vulnerability is structural, not a patched-on override** — `"vulnerable"` was never included in the gated-signal set to begin with, so a distressed user can't reach either mechanism regardless of quota/cooldown state.
- **Premium users are fully exempt** — `is_premium` is checked before either mechanism does anything.
- **Professional/Expert avatars are fully exempt** — checked via `Avatar.talking_style` before either mechanism does anything.

This exists because India's CCPA 2023 Dark Patterns Guidelines name "Nagging" as a prohibited pattern, and triggering a monetization nudge off detected emotional/romantic engagement is a materially more sensitive design than a generic usage-based upsell. Set `PUSH_TO_PAY_ENABLED=false` to disable the entire mechanic without touching the graph. `is_premium` has no payment-gateway integration yet — it's flipped manually via `PATCH /api/admin/users/{id}` until a real billing integration exists.

### Token usage

Every chat WS `"message"` response includes `token_usage: {input_tokens, output_tokens, total_tokens}` — the running total across every LLM call made that turn (just the grading call when gated; grading + response generation otherwise). Populated from the provider's own usage reporting (`AIMessage.usage_metadata` via LangChain) — falls back to zeros rather than failing the request if a provider doesn't report it. REST endpoints never call the LLM, so this field only ever appears on the chat WS.

## External auth (Hikki passthrough)

Users already authenticate against Hikki's existing Django/DRF backend — this API doesn't make them log in twice. A bearer token is accepted here if it's either:

1. **This API's own token** (from `POST /api/auth/login` or `scripts/promote_admin.py`) — admin/local-testing accounts, or
2. **A token Hikki's backend already issued.** Verified two ways, both required: (a) signature + claims check against `EXTERNAL_JWT_SECRET_KEY`/`EXTERNAL_JWT_ALGORITHM` (SimpleJWT default: HS256, signed with Django's `SECRET_KEY`), then (b) a lookup against `token_blacklist_outstandingtoken`/`token_blacklist_blacklistedtoken` — the **same Postgres database** this API already connects to via `DATABASE_URL`, not a second connection. Signature verification alone can't see a token that's been logout-blacklisted but hasn't expired yet; only the DB check catches that.

On success, the user is resolved — or shadow-provisioned, enriched from Hikki's `accounts_user` table — as a local `User` row using **the same UUID** as Hikki's `accounts_user.id`. No separate id-mapping table: this API's user id *is* Hikki's user id for any account that arrives this way. See `app/services/external_auth.py`.

Leave `EXTERNAL_JWT_SECRET_KEY` empty to disable this entirely (this API then only accepts its own tokens). ⚠️ **Assumptions needing confirmation against Hikki's actual `SIMPLE_JWT` Django settings**: HS256, signing key = `SECRET_KEY` (not a separate `SIGNING_KEY`), and the user-id claim is named `user_id` (SimpleJWT's default — `EXTERNAL_JWT_USER_ID_CLAIM` if it's actually named something else).

## API surface

| Endpoint | Purpose |
|---|---|
| `POST /api/auth/signup` | Create account (requires `consent_accepted: true`) |
| `POST /api/auth/login` | Returns access + refresh tokens |
| `POST /api/auth/refresh` | Exchange a refresh token for a new pair |
| `GET /api/auth/me` | Current user |
| `GET/PATCH /api/users/me` | View/update profile |
| `GET /api/users/me/export` | Export my data |
| `DELETE /api/users/me` | Delete my account + data |
| `GET /api/avatars` | List active avatar personas |
| `GET /api/avatars/{id}` | Avatar detail |
| `GET/POST /api/conversations` | List / start a conversation with an avatar |
| `PATCH /api/conversations/{id}/language` | Change a conversation's reply language |
| `POST /api/conversations/{id}/messages` | Send a chat message, get the reply back in the same response — plain REST, not a WebSocket (see [Conversation engine](#conversation-engine-langgraph)) |
| `GET /api/conversations/{id}/messages` | Paginated message history |
| `GET/PATCH/DELETE /api/admin/users[/{id}]` | Superuser-only: list/inspect/deactivate/delete any account |
| `GET/POST /api/admin/avatars`, `PATCH /api/admin/avatars/{id}` | Superuser-only: manage avatar personas (incl. inactive ones) |

All authenticated endpoints expect `Authorization: Bearer <access_token>` —
either this API's own token or one already issued by Hikki's backend (see
[External auth](#external-auth-hikki-passthrough) above).

### Admin access

There's no self-serve way to get `is_superuser=true` over the API. Bootstrap
(or promote) an admin account directly:

```bash
python -m scripts.promote_admin --email admin@example.com --password "SomeStrongPass123"
```

Creates the account if it doesn't exist yet, or flips `is_superuser=true` on
an existing one. Then log in via `POST /api/auth/login` as normal — the
resulting access token works on `/api/admin/*` too.

## Testing each Milestone 1 checklist item independently

- **Auth**: `pytest tests/test_security.py`, or `POST /api/auth/signup` → `POST /api/auth/login` via `/docs`.
- **10 avatar personas (7F/3M)**: `pytest tests/test_avatar_personas.py`, or `GET /api/avatars` after seeding.
- **Multilingual scaffolding**: set `preferred_language`/conversation `language` to `"hi"`; `app/i18n/config.get_language_instruction` is injected into the persona prompt.
- **Interaction history model**: inspect the `interaction_history` table after a chat message containing a keyword like "interview" or "exam".
- **Real-time chat + persistence**: connect to `/ws/chat/{avatar_id}?token=...`, send `{"content": "hi"}`, confirm a `Message` row is created for both sides and the reply is `{"type": "message", "user_id", "session_id", "response", "push_to_pay", "upgrade_message", "token_usage"}`.
- **Context retention**: send multiple messages in one conversation and confirm later replies reference earlier ones (via `recent_messages` in `load_context`).
- **Personality consistency / guardrails**: inspect the system prompt built in `app/graph/nodes/generate_response.py`.
- **Push-to-pay routing/gating/cooldown**: `pytest tests/test_routing.py tests/test_push_to_pay_cooldown.py tests/test_grade_engagement.py tests/test_gate_response.py tests/test_generate_response.py`.

## Tests

```bash
pytest
```

## Assumptions

No frontend included — API-only, built for a mobile-app client; flat repo layout (no `backend/` subfolder) since there's no other sibling app in this repo; JWT access+refresh via Bearer tokens (no cookies); WebSocket auth via query-param token; avatar persona content is placeholder pending product sign-off; Alembic is the schema source of truth for staging/prod, `scripts/init_db.py` is a dev-only shortcut; admin access is granted via `scripts/promote_admin.py`, not a self-serve endpoint.
