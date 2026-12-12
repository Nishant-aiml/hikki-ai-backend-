"""Password hashing and JWT issuance/verification.

`User.password` (see app/models/user.py) maps directly onto Hikki's
`accounts_user.password` column, which Django's own auth writes in its own
format (`pbkdf2_sha256$<iterations>$<salt>$<hash>`) — hand-rolled here via
stdlib `hashlib.pbkdf2_hmac` rather than a dependency, since it's one
well-documented, stable format. `hash_password`/`verify_password` default to
this format so any account this app itself creates (scripts/promote_admin.py)
stays verifiable by Django's own login too, not just this app's. `verify_password`
also accepts bcrypt for backward compatibility with any account hashed before
this alignment. Uses PyJWT for this app's own token handling — unrelated to
Hikki's own SimpleJWT tokens, which are verified separately in
app/services/external_auth.py.
"""
import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import bcrypt
import jwt

from app.core.config import get_settings

settings = get_settings()

_DJANGO_PBKDF2_ITERATIONS = 600_000  # Django 4.2+ default for PBKDF2PasswordHasher


def _django_pbkdf2_hash(password: str, salt: str, iterations: int) -> str:
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
    return base64.b64encode(digest).decode("ascii").strip()


def hash_password(plain_password: str) -> str:
    salt = secrets.token_hex(11)  # ~22 chars, matches Django's typical salt length
    hashed = _django_pbkdf2_hash(plain_password, salt, _DJANGO_PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_DJANGO_PBKDF2_ITERATIONS}${salt}${hashed}"


def verify_password(plain_password: str, stored_hash: str) -> bool:
    if stored_hash.startswith("pbkdf2_sha256$"):
        try:
            _, iterations_str, salt, expected_hash = stored_hash.split("$", 3)
            computed = _django_pbkdf2_hash(plain_password, salt, int(iterations_str))
        except (ValueError, IndexError):
            return False
        return hmac.compare_digest(computed, expected_hash)

    if stored_hash.startswith(("$2a$", "$2b$", "$2y$")):
        return bcrypt.checkpw(plain_password.encode("utf-8"), stored_hash.encode("utf-8"))

    return False  # unusable-password sentinel (e.g. Django's "!...") or unrecognized format


def _create_token(subject: str, expires_delta: timedelta, token_type: Literal["access", "refresh"]) -> str:
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": subject,
        "type": token_type,
        "iat": now,
        "exp": now + expires_delta,
    }
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def create_access_token(user_id: str) -> str:
    return _create_token(user_id, timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES), "access")


def create_refresh_token(user_id: str) -> str:
    return _create_token(user_id, timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS), "refresh")


class TokenError(Exception):
    pass


def decode_token(token: str) -> dict[str, Any]:
    try:
        return jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
    except jwt.PyJWTError as exc:
        raise TokenError(str(exc)) from exc
