"""Shared FastAPI dependencies: DB session, current-user auth, rate limiter.

Uses `HTTPBearer` (rather than reading the `Authorization` header manually)
so Swagger UI recognizes protected endpoints and shows the padlock +
"Authorize" button — same wire format either way (`Authorization: Bearer
<token>`), this only changes how FastAPI documents it.
"""
from typing import Annotated

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.exceptions import ForbiddenError, UnauthorizedError
from app.db.session import get_db
from app.models.user import User
from app.services.auth_service import get_testing_user, resolve_user_from_bearer_token

limiter = Limiter(key_func=get_remote_address)

DbSession = Annotated[AsyncSession, Depends(get_db)]

# auto_error=False so a missing/malformed header raises our own UnauthorizedError
# (consistent {"detail", "code"} envelope) instead of FastAPI's default 403 shape.
_bearer_scheme = HTTPBearer(
    auto_error=False,
    description="An access token from POST /api/auth/login, OR a token already issued by Hikki's "
    "existing backend — see app/services/external_auth.py.",
)


async def get_current_user(
    db: DbSession,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)] = None,
) -> User:
    # TEMPORARY: see AUTH_DISABLED_FOR_TESTING in app/core/config.py. No Authorization header
    # needed at all while this is on — every request resolves to TESTING_USER_ID.
    if get_settings().AUTH_DISABLED_FOR_TESTING:
        return await get_testing_user(db)

    if credentials is None:
        raise UnauthorizedError("Missing or malformed Authorization header.")

    user = await resolve_user_from_bearer_token(db, credentials.credentials)
    if user is None:
        raise UnauthorizedError("Invalid or expired token.")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


async def get_current_admin(current_user: CurrentUser) -> User:
    if not current_user.is_superuser:
        raise ForbiddenError("Admin privileges required.")
    return current_user


CurrentAdmin = Annotated[User, Depends(get_current_admin)]
