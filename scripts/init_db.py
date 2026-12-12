"""Dev convenience: create all tables directly from the SQLAlchemy models,
skipping Alembic. Fast for local iteration.

Do NOT use this in staging/prod — `alembic upgrade head` is the source of
truth for schema changes there (see alembic/). Run:

    python -m scripts.init_db
"""
import asyncio

import app.models  # noqa: F401 — registers every model on Base.metadata
from app.db.base import Base
from app.db.session import engine


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("Tables created.")


if __name__ == "__main__":
    asyncio.run(init_db())
