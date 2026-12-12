import uuid

from pydantic import BaseModel, ConfigDict, Field

from app.models.avatar import TalkingStyle


class AvatarRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    age: int | None
    gender: str
    profile_pic: str | None
    persona: str
    short_bio: str
    talking_style: TalkingStyle
    supported_languages: list
    category: str
    total_chats: int
    is_active: bool
    is_featured: bool
    order: int


class AvatarSummary(BaseModel):
    """Lighter listing shape for GET /api/avatars — omits persona detail."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    age: int | None
    gender: str
    profile_pic: str | None
    short_bio: str
    talking_style: TalkingStyle
    category: str


class AvatarCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    age: int | None = None
    gender: str = Field(min_length=1, max_length=16)
    profile_pic: str | None = None
    persona: str = Field(min_length=1)
    short_bio: str = ""
    talking_style: TalkingStyle = TalkingStyle.SUPPORTIVE
    supported_languages: list = Field(default_factory=list)
    category: str = ""
    is_active: bool = True
    is_featured: bool = False
    order: int = 0
    external_id: str | None = None


class AvatarAdminUpdate(BaseModel):
    """Partial update — omit a field to leave it unchanged."""

    name: str | None = None
    age: int | None = None
    gender: str | None = None
    profile_pic: str | None = None
    persona: str | None = None
    short_bio: str | None = None
    talking_style: TalkingStyle | None = None
    supported_languages: list | None = None
    category: str | None = None
    is_active: bool | None = None
    is_featured: bool | None = None
    order: int | None = None
