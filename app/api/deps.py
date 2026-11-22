from typing import Optional
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.db.model.user import User
from app.db.repository.user_repo import UserRepository
from app.db.repository.conversation.conversation_repo import ConversationRepository
from app.db.repository.conversation.message_repo import MessageRepository
from app.db.repository.documents import DocumentRepository, DocumentChunkRepository
from app.core.security import decode_access_token

# HTTPBearer trích xuất Authorization: Bearer <token> từ header
security_bearer = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_bearer),
    db: AsyncSession = Depends(get_db),
) -> User:
    """
    Dependency xác thực người dùng hiện tại từ JWT Bearer token (Async).
    Được dùng để bảo vệ tất cả endpoint yêu cầu đăng nhập.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Không thể xác thực thông tin đăng nhập hoặc token đã hết hạn.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if not credentials or not credentials.credentials:
        raise credentials_exception

    token = credentials.credentials
    payload = decode_access_token(token)
    if not payload:
        raise credentials_exception

    user_id: Optional[str] = payload.get("sub")
    if not user_id:
        raise credentials_exception

    user_repo = UserRepository(db)
    user = await user_repo.get_by_id(user_id)
    if not user:
        raise credentials_exception

    return user


async def get_optional_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_bearer),
    db: AsyncSession = Depends(get_db),
) -> Optional[User]:
    """
    Dependency lấy người dùng hiện tại nếu có JWT Bearer token hợp lệ,
    nếu không có hoặc token không hợp lệ thì trả về None thay vì ném lỗi 401.
    """
    if not credentials or not credentials.credentials:
        return None

    token = credentials.credentials
    payload = decode_access_token(token)
    if not payload:
        return None

    user_id: Optional[str] = payload.get("sub")
    if not user_id:
        return None

    user_repo = UserRepository(db)
    return await user_repo.get_by_id(user_id)


async def get_user_repo(db: AsyncSession = Depends(get_db)) -> UserRepository:
    """Dependency cung cấp UserRepository gắn với session hiện tại."""
    return UserRepository(db)


async def get_conversation_repo(db: AsyncSession = Depends(get_db)) -> ConversationRepository:
    """Dependency cung cấp ConversationRepository gắn với session hiện tại."""
    return ConversationRepository(db)


async def get_message_repo(db: AsyncSession = Depends(get_db)) -> MessageRepository:
    """Dependency cung cấp MessageRepository gắn với session hiện tại."""
    return MessageRepository(db)


async def get_document_repo(db: AsyncSession = Depends(get_db)) -> DocumentRepository:
    """Dependency cung cấp DocumentRepository gắn với session hiện tại."""
    return DocumentRepository(db)


async def get_chunk_repo(db: AsyncSession = Depends(get_db)) -> DocumentChunkRepository:
    """Dependency cung cấp DocumentChunkRepository gắn với session hiện tại."""
    return DocumentChunkRepository(db)

