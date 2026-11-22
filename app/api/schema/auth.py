from datetime import datetime
from typing import Optional
from pydantic import BaseModel, EmailStr, Field, ConfigDict


class UserRegisterRequest(BaseModel):
    email: EmailStr = Field(..., description="Email đăng ký của người dùng")
    password: str = Field(..., min_length=6, description="Mật khẩu tối thiểu 6 ký tự")


class UserLoginRequest(BaseModel):
    email: EmailStr = Field(..., description="Email đăng nhập của người dùng")
    password: str = Field(..., description="Mật khẩu của người dùng")


class TokenResponse(BaseModel):
    access_token: str = Field(..., description="JWT Access Token")
    token_type: str = Field(default="bearer", description="Loại token")
    user_id: str = Field(..., description="ID của người dùng")
    api_key: Optional[str] = Field(default=None, description="API Key của người dùng")

class UserResponse(BaseModel):
    user_id: str = Field(..., description="ID của người dùng")
    email: Optional[str] = Field(None, description="Email của người dùng")
    role: Optional[str] = Field(default="user", description="Vai trò của người dùng")
    created_at: Optional[datetime] = Field(None, description="Thời gian tạo tài khoản")

    model_config = ConfigDict(from_attributes=True)
