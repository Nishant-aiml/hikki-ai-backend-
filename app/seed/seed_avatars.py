"""Idempotent seed script for LOCAL/DEV DATABASES ONLY: `python -m app.seed.seed_avatars`

⚠️ Do NOT run this against Hikki's real database — real companion rows
already exist there. See the warning in app/seed/avatar_personas.py.

Inserts the 10 placeholder avatar personas if they don't already exist
(matched by `external_id`, which is always "seed-*" — never collides with a
real row), updates them in place if they do. Safe to re-run.
"""
import asyncio
import logging

from sqlalchemy import select

from app.db.session import AsyncSessionLocal
from app.models.avatar import Avatar
from app.seed.avatar_personas import AVATAR_PERSONAS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app.seed.avatars")


async def seed_avatars() -> None:
    async with AsyncSessionLocal() as db:
        for persona in AVATAR_PERSONAS:
            existing = await db.scalar(select(Avatar).where(Avatar.external_id == persona["external_id"]))
            if existing:
                for key, value in persona.items():
                    setattr(existing, key, value)
                logger.info("Updated avatar: %s", persona["external_id"])
            else:
                db.add(Avatar(**persona))
                logger.info("Created avatar: %s", persona["external_id"])
        await db.commit()


if __name__ == "__main__":
    asyncio.run(seed_avatars())
