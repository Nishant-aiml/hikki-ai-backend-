import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class ConversationCreate(BaseModel):
    avatar_id: uuid.UUID
    # Seeds ai_conversation_state.language on first creation. Omit to use the app default;
    # an unsupported code is rejected (422), not silently downgraded — see
    # app/services/chat_service.py validate_language. Change it later via
    # PATCH /api/conversations/{id}/language.
    language: str | None = None


class ConversationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    avatar_id: uuid.UUID
    is_active: bool
    last_message_at: datetime | None
    created_at: datetime
    # Not a column on `Conversation` itself — lives on ai_conversation_state, joined in by
    # app/services/chat_service.py's read-builders. Always populated (falls back to the app
    # default), never null.
    language: str


class ConversationLanguageUpdate(BaseModel):
    language: str
