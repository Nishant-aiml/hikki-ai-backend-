"""Avatar persona model — maps directly onto Hikki's existing
`companion_companion` table, not a table this app owns or migrates.

Kept the Python-side class name `Avatar` (and the `/api/avatars` API
surface) rather than renaming everything to "Companion" — that's a bigger,
separate terminology decision than the DB-alignment this file makes; an
internal model class name doesn't have to match the underlying table name.

Real companion rows already exist here (Hikki's own product content) — see
app/seed/avatar_personas.py for why that seed script is now dev-only, not a
source of real persona data.
"""
import enum

from sqlalchemy import JSON, Boolean, Enum, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.mixins import TimestampMixin, UUIDPkMixin


class TalkingStyle(str, enum.Enum):
    """Fixed persona trait — how this avatar carries itself in conversation.

    Distinct from `engagement_signal` in app/graph/nodes/generate_response.py,
    which classifies the emotional tone of a single exchange dynamically.
    This is set once per avatar and shapes the system prompt (see
    STYLE_DIRECTIVES in generate_response.py). PROFESSIONAL is for "Expert"-
    type avatars (advice/mentor personas) and is also the signal chat_service
    uses to skip the flirty/caring/deep_bond paywall mechanic entirely —
    that pairing doesn't make sense for an expert-advice persona. Matches
    Hikki's own `TalkingStyleEnum` values exactly.
    """

    FLIRTY = "flirty"
    CARING = "caring"
    PLAYFUL = "playful"
    DOMINANT = "dominant"
    SUPPORTIVE = "supportive"
    PROFESSIONAL = "professional"  # for Experts


class Avatar(UUIDPkMixin, TimestampMixin, Base):
    __tablename__ = "companion_companion"

    name: Mapped[str] = mapped_column(String(100), nullable=False)
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    gender: Mapped[str] = mapped_column(String(16), nullable=False)  # "female" | "male" | "other"
    profile_pic: Mapped[str | None] = mapped_column(String(512), nullable=True)

    # One free-text system prompt (Hikki's own design — not split into
    # tone/communication_style/template the way this app's own placeholder personas were).
    # Rendered directly as the base of the LangGraph persona-response node's system prompt,
    # with this app's own companion-style guide + talking_style directive + guardrails layered
    # on top at runtime — see app/graph/nodes/generate_response.py.
    persona: Mapped[str] = mapped_column(Text, nullable=False)
    short_bio: Mapped[str] = mapped_column(String(255), default="", nullable=False)

    talking_style: Mapped[TalkingStyle] = mapped_column(
        # values_callable: the column stores lowercase values ("flirty", "playful", ...) —
        # SQLAlchemy's Enum() defaults to matching by the Python enum's *name* ("FLIRTY",
        # "PLAYFUL", ...) instead, which would raise a LookupError on every read without this.
        Enum(TalkingStyle, values_callable=lambda enum_cls: [e.value for e in enum_cls], native_enum=False),
        default=TalkingStyle.SUPPORTIVE,
        nullable=False,
    )
    # e.g. ["English", "Hinglish"] — informational; actual per-turn language mirroring is
    # handled by the prompt itself (see COMPANION_STYLE_GUIDE), not enforced from this field.
    supported_languages: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    category: Mapped[str] = mapped_column(String(50), default="", nullable=False)
    total_chats: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_featured: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    external_id: Mapped[str | None] = mapped_column(String(100), nullable=True)

    # Hikki also has companion_companion_tags / companion_companion_testimonials M2M join
    # tables — not modeled here (not needed for the chat engine); add if/when tag-based
    # discovery or testimonials become this app's concern too.

    conversations: Mapped[list["Conversation"]] = relationship(back_populates="avatar")
