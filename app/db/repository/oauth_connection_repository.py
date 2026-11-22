import uuid
import logging
from datetime import datetime
from typing import Optional, List, Union
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete
from app.db.model.oauth_connection import OAuthConnection

logger = logging.getLogger(__name__)


class OAuthConnectionRepository:
    """Repository quản lý các kết nối OAuth (Notion, ...) bất đồng bộ."""

    def __init__(self, session: AsyncSession):
        self.session = session

    def _normalize_uuid(self, user_id: Union[str, uuid.UUID]) -> uuid.UUID:
        if isinstance(user_id, str):
            return uuid.UUID(user_id)
        return user_id

    async def get_by_user_id_and_provider(
        self,
        user_id: Union[str, uuid.UUID],
        provider: str = "notion",
    ) -> Optional[OAuthConnection]:
        """Lấy connection theo user_id và provider."""
        try:
            uid = self._normalize_uuid(user_id)
            stmt = select(OAuthConnection).where(
                OAuthConnection.user_id == uid,
                OAuthConnection.provider == provider,
            )
            result = await self.session.execute(stmt)
            return result.scalar_one_or_none()
        except Exception as e:
            logger.error(f"Lỗi lấy OAuth connection theo user_id và provider: {e}")
            raise e

    async def upsert_connection(
        self,
        user_id: Union[str, uuid.UUID],
        provider: str,
        access_token_encrypted: str,
        provider_workspace_id: Optional[str] = None,
        workspace_name: Optional[str] = None,
        workspace_icon: Optional[str] = None,
        bot_id: Optional[str] = None,
        refresh_token_encrypted: Optional[str] = None,
        expires_at: Optional[datetime] = None,
    ) -> OAuthConnection:
        """
        Thêm mới hoặc cập nhật kết nối OAuth (chống tạo duplicate khi user reconnect).
        """
        try:
            uid = self._normalize_uuid(user_id)
            conn = await self.get_by_user_id_and_provider(uid, provider)
            if conn:
                # Update existing connection
                conn.access_token_encrypted = access_token_encrypted
                conn.provider_workspace_id = provider_workspace_id
                conn.workspace_name = workspace_name
                conn.workspace_icon = workspace_icon
                conn.bot_id = bot_id
                conn.refresh_token_encrypted = refresh_token_encrypted
                conn.expires_at = expires_at
                self.session.add(conn)
            else:
                # Create new connection
                conn = OAuthConnection(
                    id=uuid.uuid4(),
                    user_id=uid,
                    provider=provider,
                    access_token_encrypted=access_token_encrypted,
                    provider_workspace_id=provider_workspace_id,
                    workspace_name=workspace_name,
                    workspace_icon=workspace_icon,
                    bot_id=bot_id,
                    refresh_token_encrypted=refresh_token_encrypted,
                    expires_at=expires_at,
                )
                self.session.add(conn)

            await self.session.commit()
            await self.session.refresh(conn)
            return conn
        except Exception as e:
            await self.session.rollback()
            logger.error(f"Lỗi upsert OAuth connection: {e}")
            raise e

    async def delete_by_user_id_and_provider(
        self,
        user_id: Union[str, uuid.UUID],
        provider: str = "notion",
    ) -> bool:
        """Xóa kết nối OAuth của người dùng với provider tương ứng."""
        try:
            uid = self._normalize_uuid(user_id)
            conn = await self.get_by_user_id_and_provider(uid, provider)
            if not conn:
                return False
            await self.session.delete(conn)
            await self.session.commit()
            return True
        except Exception as e:
            await self.session.rollback()
            logger.error(f"Lỗi xóa OAuth connection: {e}")
            raise e

    async def get_all_by_user_id(
        self,
        user_id: Union[str, uuid.UUID],
    ) -> List[OAuthConnection]:
        """Lấy tất cả các kết nối OAuth của user_id."""
        try:
            uid = self._normalize_uuid(user_id)
            stmt = select(OAuthConnection).where(OAuthConnection.user_id == uid)
            result = await self.session.execute(stmt)
            return list(result.scalars().all())
        except Exception as e:
            logger.error(f"Lỗi lấy danh sách OAuth connections theo user_id: {e}")
            raise e