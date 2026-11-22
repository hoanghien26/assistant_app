import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional
from sqlalchemy import (
    ARRAY,
    JSON,
    TIMESTAMP,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base


class User(Base):
    __tablename__ = "User"

    UserID: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    Email: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default=None)
    Password: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    Role: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    createAT: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP, nullable=True, server_default=func.now()
    )
    updateAT: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP, nullable=True, server_default=func.now()
    )
    api_key: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    @property
    def id(self) -> str:
        return str(self.UserID)