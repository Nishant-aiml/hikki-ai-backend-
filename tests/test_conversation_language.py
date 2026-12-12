import pytest

from app.core.exceptions import ValidationAppError
from app.services.chat_service import validate_language


def test_none_is_a_noop() -> None:
    validate_language(None)  # caller wants the app default — must not raise


def test_supported_codes_pass() -> None:
    validate_language("en")
    validate_language("hi")


def test_unsupported_code_rejected() -> None:
    with pytest.raises(ValidationAppError):
        validate_language("fr")


def test_unsupported_code_lists_supported_in_message() -> None:
    with pytest.raises(ValidationAppError) as exc_info:
        validate_language("xx")
    assert "en" in exc_info.value.detail
    assert "hi" in exc_info.value.detail
