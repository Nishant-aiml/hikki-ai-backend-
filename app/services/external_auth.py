"""Validate bearer tokens issued by Hikki's existing Django/DRF backend, so
this API doesn't require a second login on top of Hikki's own auth.

Verification is signature + expiry + token_type == "access" — no database
lookup. This intentionally matches how Django's own SimpleJWT authenticates
API requests: `JWTAuthentication` doesn't consult the blacklist table for
access tokens either. `token_blacklist_outstandingtoken`/`blacklistedtoken`
(rest_framework_simplejwt's blacklist app) only ever tracks **refresh**
tokens — blacklisting blocks a refresh token from minting new access tokens
at refresh-time, it does not retroactively invalidate access tokens already
issued from it. An earlier version of this module checked that table for
every incoming request; it never could have matched a genuine access token,
since access tokens are structurally never written there. Access tokens are
short-lived specifically because early revocation isn't possible for them —
that's the standard JWT tradeoff, not a gap introduced here. Rejecting
anything that isn't `token_type == "access"` (a refresh token being handed
to this API is likely broader-privileged than intended for a bearer-auth
header) is the actual safety net, not a DB check.

On success, resolves the `User` row directly by id — `User` maps onto
Hikki's own `accounts_user` table (see app/models/user.py), so the row
already exists (created by Hikki's own registration flow); no
shadow-provisioning needed here.
"""
import logging

import jwt
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.models.user import User

logger = logging.getLogger("app.services.external_auth")


async def verify_external_token(token: str, db: AsyncSession, settings: Settings | None = None) -> User | None:
    """`settings` is injectable purely for testing the signature-check paths without touching
    `lru_cache`d real env config — production callers always get the real settings via the
    default. See route_after_grading in app/graph/graph.py for the same pattern.
    """
    settings = settings or get_settings()
    if not settings.EXTERNAL_JWT_SECRET_KEY:
        return None  # feature not configured — caller falls back to this API's own tokens only

    try:
        payload = jwt.decode(token, settings.EXTERNAL_JWT_SECRET_KEY, algorithms=[settings.EXTERNAL_JWT_ALGORITHM])
    except jwt.PyJWTError as exc:
        logger.debug("External token failed signature/claims verification: %s", exc)
        return None

    if payload.get("token_type") != "access":
        logger.debug("External token is not an access token (token_type=%r) — rejecting.", payload.get("token_type"))
        return None

    claimed_user_id = payload.get(settings.EXTERNAL_JWT_USER_ID_CLAIM)
    if not claimed_user_id:
        logger.warning(
            "External token missing '%s' claim — check EXTERNAL_JWT_USER_ID_CLAIM against "
            "Hikki's actual SIMPLE_JWT settings.",
            settings.EXTERNAL_JWT_USER_ID_CLAIM,
        )
        return None

    return await db.get(User, claimed_user_id)
