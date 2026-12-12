"""Signup/login business logic — kept out of the route handlers so it's
independently unit-testable and reusable (e.g. from a future admin CLI).

Local signup/login (this file's `signup`/`login`) is an admin/testing path
only — see app/schemas/auth.py SignupRequest. Real users are provisioned by
Hikki's own registration flow and authenticate via `resolve_user_from_bearer_token`
falling back to a Hikki-issued token (app/services/external_auth.py), never
through `signup`/`login` here.
"""
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.exceptions import ConflictError, UnauthorizedError
from app.core.security import TokenError, create_access_token, create_refresh_token, decode_token, hash_password, verify_password
from app.models.user import User
from app.schemas.auth import LoginRequest, SignupRequest, TokenResponse
from app.services.external_auth import verify_external_token


async def signup(db: AsyncSession, payload: SignupRequest) -> User:
    existing = await db.scalar(select(User).where(User.email == payload.email))
    if existing is not None:
        raise ConflictError("An account with this email already exists.")

    user = User(
        email=payload.email,
        password=hash_password(payload.password),
        nickname=payload.nickname,
        date_joined=datetime.now(timezone.utc),
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user


async def login(db: AsyncSession, payload: LoginRequest) -> tuple[User, TokenResponse]:
    user = await db.scalar(select(User).where(User.email == payload.email))
    if user is None or not verify_password(payload.password, user.password):
        raise UnauthorizedError("Invalid email or password.")
    if not user.is_active:
        raise UnauthorizedError("This account has been deactivated.")

    tokens = TokenResponse(
        access_token=create_access_token(str(user.id)),
        refresh_token=create_refresh_token(str(user.id)),
    )
    return user, tokens


async def refresh_access_token(db: AsyncSession, user_id: str) -> TokenResponse:
    return TokenResponse(
        access_token=create_access_token(user_id),
        refresh_token=create_refresh_token(user_id),
    )


async def get_testing_user(db: AsyncSession) -> User:
    """Only ever called when AUTH_DISABLED_FOR_TESTING is on (see
    app/api/deps.py get_current_user) — resolves every request to one fixed
    real account instead of verifying a token at all. Fails loudly rather
    than silently if misconfigured, since a silent None here would otherwise
    look like an ordinary 401 and hide that testing mode is even on."""
    settings = get_settings()
    if not settings.TESTING_USER_ID:
        raise UnauthorizedError("AUTH_DISABLED_FOR_TESTING is on but TESTING_USER_ID is not set in .env.")
    user = await db.get(User, settings.TESTING_USER_ID)
    if user is None:
        raise UnauthorizedError(f"TESTING_USER_ID '{settings.TESTING_USER_ID}' does not exist.")
    return user


async def resolve_user_from_bearer_token(db: AsyncSession, token: str) -> User | None:
    """Single entry point for turning a bearer token into a `User`, used by the REST
    `get_current_user` dependency (app/api/deps.py). Tries this API's own tokens first
    (issued by POST /api/auth/login or scripts/promote_admin.py — local/admin accounts), then
    falls back to a Hikki-issued token (see app/services/external_auth.py) — this API's own
    login isn't the only, or even the primary, way to authenticate against it.
    """
    try:
        payload = decode_token(token)
        if payload.get("type") == "access":
            user = await db.get(User, payload["sub"])
            if user is not None and user.is_active:
                return user
    except TokenError:
        pass

    user = await verify_external_token(token, db)
    if user is not None and user.is_active:
        return user

    return None
