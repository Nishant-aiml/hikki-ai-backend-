from pydantic import BaseModel, EmailStr, Field


class SignupRequest(BaseModel):
    """Local signup — admin/testing accounts only. Real users are created by
    Hikki's own /auth/register/ + OTP flow and authenticate here via a
    Hikki-issued token (see app/services/external_auth.py), never this.
    """

    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    nickname: str = ""


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshRequest(BaseModel):
    refresh_token: str
