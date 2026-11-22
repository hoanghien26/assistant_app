import uuid
from datetime import datetime
from typing import Any, Dict, Optional
from sqlalchemy import JSON, DateTime, ForeignKey, String, Text, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class Message(Base):
    __tablename__ = "Message"

    # UUID Primary Key
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    # Khoá ngoại liên kết tới Conversation.id
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("Conversation.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Vai trò gửi tin (user / assistant / system / tool)
    role: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    # Nội dung tin nhắn
    content: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    # Metadata chứa tool calls, intents, task_ids,...
    metadata_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        "metadata",
        JSON,
        nullable=True,
        default=dict,
        server_default="{}",
    )

    # Thời gian tạo
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=datetime.utcnow,
        server_default=func.now(),
        index=True,
    )

    # Quan hệ ngược lại với Conversation
    conversation: Mapped["Conversation"] = relationship(
        "Conversation",
        back_populates="messages",
    )
