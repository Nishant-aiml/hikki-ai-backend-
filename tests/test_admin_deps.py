import pytest

from app.api.deps import get_current_admin
from app.core.exceptions import ForbiddenError
from app.models.user import User


def _make_user(is_superuser: bool) -> User:
    return User(email="x@example.com", password="hash", is_superuser=is_superuser)


async def test_non_admin_rejected() -> None:
    with pytest.raises(ForbiddenError):
        await get_current_admin(_make_user(is_superuser=False))


async def test_admin_passes_through() -> None:
    admin = _make_user(is_superuser=True)
    result = await get_current_admin(admin)
    assert result is admin
