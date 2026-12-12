"""One-off migration: adds the two pending-image-generation columns to the
live ai_conversation_state table (app/models/ai_state.py).

This app doesn't have tracked Alembic migrations against the real DB yet
(alembic/versions/ is empty — the 3 app-owned tables were created via
scripts/init_db.py's create_all, which only creates missing tables, never
alters existing ones). This script is a direct, additive ALTER TABLE instead
— both new columns are nullable, so this cannot break or lose any existing
row/data; it only adds two new, initially-empty columns.

Run once, from the repo root, using the exact same DATABASE_URL the app
itself already connects with (app/db/session.py / .env):

    python -m scripts.migrate_add_pending_image_columns

Safe to run more than once — IF NOT EXISTS makes a second run a no-op.
"""
import asyncio

from sqlalchemy import text

from app.db.session import AsyncSessionLocal

MIGRATION_SQL = """
ALTER TABLE ai_conversation_state
ADD COLUMN IF NOT EXISTS pending_image_prompt TEXT NULL,
ADD COLUMN IF NOT EXISTS pending_image_requested_at TIMESTAMPTZ NULL
"""


async def main() -> None:
    async with AsyncSessionLocal() as db:
        await db.execute(text(MIGRATION_SQL))
        await db.commit()

        rows = (
            await db.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'ai_conversation_state' ORDER BY ordinal_position"
                )
            )
        ).all()
        print("ai_conversation_state columns now:", [r[0] for r in rows])


if __name__ == "__main__":
    asyncio.run(main())
