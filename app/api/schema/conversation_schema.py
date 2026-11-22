import uuid
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, ConfigDict


class MessageItem(BaseModel):
    id: uuid.UUID
    conversation_id: uuid.UUID
    role: str
    content: Optional[str] = ""
    metadata_json: Optional[Dict[str, Any]] = Field(default_factory=dict)
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ConversationItem(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    title: str
    summary: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class CreateConversationRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=255, description="Tiêu đề cuộc trò chuyện (tuỳ chọn)")
    first_message: Optional[str] = Field(default=None, description="Tin nhắn đầu tiên để tự động sinh tiêu đề nếu bỏ trống")


class CreateConversationResponse(BaseModel):
    conversation: ConversationItem
    status: Literal["success", "failed"] = "success"


class UpdateTitleRequest(BaseModel):
    new_title: str = Field(..., min_length=1, max_length=255, description="Tiêu đề mới cho cuộc trò chuyện")


class UpdateTitleResponse(BaseModel):
    conversation: ConversationItem
    status: Literal["success", "failed"] = "success"


class ListConversationResponse(BaseModel):
    conversations: List[ConversationItem]
    next_cursor: Optional[Dict[str, Any]] = None
    has_more: bool = False
    status: Literal["success", "failed"] = "success"


class GetDetailConversationResponse(BaseModel):
    conversation: ConversationItem
    messages: List[MessageItem]
    next_cursor: Optional[Dict[str, Any]] = None
    has_more: bool = False
    status: Literal["success", "failed"] = "success"


class AddMessageRequest(BaseModel):
    role: Literal["user", "assistant", "system", "tool"] = Field(default="user", description="Vai trò của người gửi")
    content: str = Field(..., description="Nội dung tin nhắn")
    metadata_json: Optional[Dict[str, Any]] = Field(default=None, description="Metadata đính kèm tin nhắn (tool_calls, intent, tasks...)")


class AddMessageResponse(BaseModel):
    message: MessageItem
    status: Literal["success", "failed"] = "success"
