import base64
import hashlib

import bcrypt
import pytest

from app.core.security import (
    TokenError,
    create_access_token,
    decode_token,
    hash_password,
    verify_password,
)


def test_password_hash_roundtrip() -> None:
    hashed = hash_password("correct horse battery staple")
    assert verify_password("correct horse battery staple", hashed)
    assert not verify_password("wrong password", hashed)


def test_hash_password_uses_django_pbkdf2_format() -> None:
    # User.password maps directly onto Hikki's accounts_user.password column — must stay
    # verifiable by Django's own login too, not just this app's, so any account this app
    # creates has to hash in Django's own format.
    hashed = hash_password("correct horse battery staple")
    algorithm, iterations, salt, _ = hashed.split("$", 3)
    assert algorithm == "pbkdf2_sha256"
    assert int(iterations) > 0
    assert salt


def test_verify_password_accepts_externally_generated_django_hash() -> None:
    # Simulates a password hash Django's own PBKDF2PasswordHasher produced (not this app's
    # hash_password) — verify_password must accept it without ever having created it itself.
    salt = "somesalt123"
    iterations = 600_000
    digest = hashlib.pbkdf2_hmac("sha256", b"my-real-password", salt.encode(), iterations)
    encoded_hash = base64.b64encode(digest).decode("ascii").strip()
    django_style = f"pbkdf2_sha256${iterations}${salt}${encoded_hash}"

    assert verify_password("my-real-password", django_style)
    assert not verify_password("wrong-password", django_style)


def test_verify_password_still_accepts_bcrypt_for_backward_compat() -> None:
    bcrypt_hash = bcrypt.hashpw(b"legacy-password", bcrypt.gensalt()).decode("utf-8")
    assert verify_password("legacy-password", bcrypt_hash)
    assert not verify_password("wrong-password", bcrypt_hash)


def test_verify_password_rejects_unusable_password_sentinel() -> None:
    # Django's set_unusable_password() stores a value starting with "!" — accounts that never
    # set a real password (e.g. phone/OTP-only signups) must never "match" any input.
    assert not verify_password("anything", "!unusable-sentinel-value")


def test_access_token_roundtrip() -> None:
    token = create_access_token("user-123")
    payload = decode_token(token)
    assert payload["sub"] == "user-123"
    assert payload["type"] == "access"


def test_decode_garbage_token_raises() -> None:
    with pytest.raises(TokenError):
        decode_token("not-a-real-token")
