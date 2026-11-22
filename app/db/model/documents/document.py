
import uuid
from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    TIMESTAMP,
    ForeignKey,
    Text,
    String,
    Integer,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class Document(Base):
    __tablename__ = "Document"

    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("User.UserID", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    filename: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    storage_path: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True
    )
    language: Mapped[Optional[str]] = mapped_column(Text, nullable= False)

    # Status:
    # pending: Đang chờ xử lý.
    # processing: Đang trích xuất và embedding.
    # completed: Đã xử lý thành công.
    # failed: Xử lý thất bại.
    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="pending",
        server_default="pending",
    )

    embedding_model: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True
    )

    collection_name: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True
    )

    createAT: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    updateAT: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    chunks: Mapped[List["DocumentChunk"]] = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    @property
    def id(self) -> str:
        return str(self.document_id)
