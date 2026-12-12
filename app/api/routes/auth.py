"""Auth endpoints. Plain JSON in/out with Bearer tokens (no cookies) —
keeps native mobile-client integration simple: no cookie jar / CSRF
handling required, just store the tokens and send `Authorization: Bearer`.
"""
from fastapi import APIRouter, Request, status

from app.api.deps import CurrentUser, DbSession, limiter
from app.core.exceptions import UnauthorizedError
from app.core.security import TokenError, decode_token
from app.schemas.auth import LoginRequest, RefreshRequest, SignupRequest, TokenResponse
from app.schemas.user import UserRead
from app.services import auth_service
from app.services.user_service import get_full_user_read

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post(
    "/signup",
    response_model=UserRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create an account",
    description=(
        "Creates a user account. `consent_accepted` must be `true`. Returns the created user "
        "profile; call `POST /api/auth/login` next to get tokens. Rate limited to 5 requests/minute per IP."
    ),
)
@limiter.limit("5/minute")
async def signup(request: Request, payload: SignupRequest, db: DbSession) -> UserRead:
    user = await auth_service.signup(db, payload)
    return await get_full_user_read(db, user)


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Log in",
    description="Exchanges email/password for an access token (short-lived) and a refresh token (long-lived). Rate limited to 10/minute per IP.",
)
@limiter.limit("10/minute")
async def login(request: Request, payload: LoginRequest, db: DbSession) -> TokenResponse:
    _, tokens = await auth_service.login(db, payload)
    return tokens


@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="Refresh tokens",
    description="Exchanges a valid refresh token for a new access/refresh token pair, without requiring the password again. Rate limited to 20/minute per IP.",
)
@limiter.limit("20/minute")
async def refresh(request: Request, payload: RefreshRequest, db: DbSession) -> TokenResponse:
    try:
        decoded = decode_token(payload.refresh_token)
    except TokenError as exc:
        raise UnauthorizedError("Invalid or expired refresh token.") from exc
    if decoded.get("type") != "refresh":
        raise UnauthorizedError("Expected a refresh token.")

    return await auth_service.refresh_access_token(db, decoded["sub"])


@router.get(
    "/me",
    response_model=UserRead,
    summary="Get current session's identity",
    description="Returns the profile of the user identified by the bearer access token. Useful for a mobile client to verify a stored token is still valid on app launch.",
)
async def me(current_user: CurrentUser, db: DbSession) -> UserRead:
    return await get_full_user_read(db, current_user)
