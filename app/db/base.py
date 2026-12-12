"""Declarative base for all models.

Deliberately has no knowledge of individual models — every model module
does `from app.db.base import Base`, so importing models *from here* would
create a circular import. Anything that needs every model registered on
`Base.metadata` (Alembic, `scripts/init_db.py`) should `import app.models`
first, which imports each model module and thereby registers it.
"""
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass
