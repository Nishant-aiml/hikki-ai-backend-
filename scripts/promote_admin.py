"""Create-or-promote a superuser account, for bootstrapping/testing the
/api/admin/* endpoints. Deliberately a script, not an API endpoint — there's
no self-serve way to grant admin rights over HTTP.

Usage:
    python -m scripts.promote_admin --email admin@example.com --password "SomeStrongPass123"

If the email already has an account, it's promoted in place (password left
alone unless --password is given). Otherwise a new account is created with
consent_accepted=True (an operator/admin account, not an end user going
through the consent flow) and is_superuser=True.
"""
import argparse
import asyncio
from datetime import datetime, timezone

from sqlalchemy import select

import app.models  # noqa: F401 — registers models before any query
from app.core.security import hash_password
from app.db.session import AsyncSessionLocal
from app.models.user import User


async def promote_admin(email: str, password: str | None, nickname: str | None) -> None:
    async with AsyncSessionLocal() as db:
        user = await db.scalar(select(User).where(User.email == email))

        if user is None:
            if not password:
                raise SystemExit(f"No account exists for {email} — pass --password to create one.")
            user = User(
                email=email,
                password=hash_password(password),
                nickname=nickname or "",
                date_joined=datetime.now(timezone.utc),
                is_superuser=True,
            )
            db.add(user)
            action = "Created"
        else:
            user.is_superuser = True
            if password:
                user.password = hash_password(password)
            action = "Promoted"

        await db.commit()
        await db.refresh(user)
        print(f"{action} superuser: {user.email} (id={user.id})")
        print("Log in via POST /api/auth/login to get an access token for /api/admin/* endpoints.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--email", required=True)
    parser.add_argument("--password", help="Required when creating a new account; optional otherwise (resets it if given).")
    parser.add_argument("--nickname", dest="nickname", default=None)
    args = parser.parse_args()

    asyncio.run(promote_admin(args.email, args.password, args.nickname))
