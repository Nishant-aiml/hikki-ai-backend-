from datetime import datetime, timedelta, timezone

import jwt

from app.core.config import Settings
from app.services.external_auth import verify_external_token


def _settings(**overrides) -> Settings:
    defaults = dict(
        EXTERNAL_JWT_SECRET_KEY="hikki-shared-secret",
        EXTERNAL_JWT_ALGORITHM="HS256",
        EXTERNAL_JWT_USER_ID_CLAIM="user_id",
    )
    defaults.update(overrides)
    return Settings(**defaults)


async def test_disabled_when_no_secret_configured() -> None:
    # No DB should even be touched here — None is a valid `db` for this branch since it returns
    # before ever using it.
    result = await verify_external_token("anything", db=None, settings=_settings(EXTERNAL_JWT_SECRET_KEY=None))
    assert result is None


async def test_rejects_bad_signature() -> None:
    forged = jwt.encode({"token_type": "access", "user_id": "u1"}, "wrong-secret", algorithm="HS256")
    result = await verify_external_token(forged, db=None, settings=_settings())
    assert result is None


async def test_rejects_expired_token() -> None:
    expired = jwt.encode(
        {"token_type": "access", "user_id": "u1", "exp": datetime.now(timezone.utc) - timedelta(hours=1)},
        "hikki-shared-secret",
        algorithm="HS256",
    )
    result = await verify_external_token(expired, db=None, settings=_settings())
    assert result is None


async def test_rejects_token_missing_user_id_claim() -> None:
    no_user_id = jwt.encode({"token_type": "access"}, "hikki-shared-secret", algorithm="HS256")
    assert await verify_external_token(no_user_id, db=None, settings=_settings()) is None


async def test_rejects_refresh_token() -> None:
    # A validly-signed, non-expired REFRESH token must still be rejected — only access tokens
    # are meant to authenticate API requests. This is the actual safety net now (see the
    # module docstring on why this replaced the old token_blacklist DB check).
    refresh = jwt.encode({"token_type": "refresh", "user_id": "u1"}, "hikki-shared-secret", algorithm="HS256")
    assert await verify_external_token(refresh, db=None, settings=_settings()) is None


async def test_rejects_token_missing_token_type_claim() -> None:
    no_type = jwt.encode({"user_id": "u1"}, "hikki-shared-secret", algorithm="HS256")
    assert await verify_external_token(no_type, db=None, settings=_settings()) is None
