import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from sqlalchemy import select, and_, or_
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.model.conversation.conversation import Conversation

logger = logging.getLogger(__name__)


def _to_uuid(val: Union[str, uuid.UUID]) -> uuid.UUID:
    if isinstance(val, uuid.UUID):
        return val
    return uuid.UUID(str(val))


class ConversationRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_conversation(
        self,
        user_id: Union[str, uuid.UUID],
        title: Optional[str] = None,
    ) -> Conversation:
        """Tạo cuộc trò chuyện mới cho user."""
        try:
            uid = _to_uuid(user_id)
            conv = Conversation(
                user_id=uid,
                title=title or "Cuộc trò chuyện mới",
            )
            self.db.add(conv)
            await self.db.commit()
            await self.db.refresh(conv)
            return conv
        except Exception as e:
            logger.error(f"Lỗi khi tạo conversation: {e}")
            await self.db.rollback()
            raise e

    async def list_conversation_by_user(
        self,
        user_id: Union[str, uuid.UUID],
        limit: int = 30,
        next_cursor: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """
        Lấy danh sách conversation của user theo cursor-based pagination (updated_at desc, id desc).
        Đảm bảo Tenant Isolation: chỉ lấy conversation của user_id được chỉ định.
        """
        try:
            uid = _to_uuid(user_id)
            stmt = select(Conversation).where(Conversation.user_id == uid)

            if next_cursor and next_cursor.get("updated_at") and next_cursor.get("conversation_id"):
                cursor_time = next_cursor["updated_at"]
                if isinstance(cursor_time, str):
                    try:
                        cursor_time = datetime.fromisoformat(cursor_time)
                    except Exception:
                        pass
                cursor_id = _to_uuid(next_cursor["conversation_id"])

                stmt = stmt.where(
                    or_(
                        Conversation.updated_at < cursor_time,
                        and_(
                            Conversation.updated_at == cursor_time,
                            Conversation.id < cursor_id,
                        ),
                    )
                )

            stmt = stmt.order_by(
                Conversation.updated_at.desc(),
                Conversation.id.desc(),
            ).limit(limit + 1)

            result = await self.db.execute(stmt)
            conversations = list(result.scalars().all())

            has_more = len(conversations) > limit
            if has_more:
                conversations = conversations[:limit]

            if conversations:
                last_conv = conversations[-1]
                cursor = {
                    "conversation_id": str(last_conv.id),
                    "updated_at": last_conv.updated_at.isoformat() if hasattr(last_conv.updated_at, "isoformat") else str(last_conv.updated_at),
                }
            else:
                cursor = None

            return {
                "conversations": conversations,
                "next_cursor": cursor,
                "has_more": has_more,
            }
        except Exception:
            logger.exception("Lỗi khi lấy danh sách conversation")
            raise

    async def get_conversation_by_id(
        self,
        conversation_id: Union[str, uuid.UUID],
        user_id: Union[str, uuid.UUID],
    ) -> Optional[Conversation]:
        """Lấy conversation theo id với bảo đảm Tenant Isolation."""
        try:
            cid = _to_uuid(conversation_id)
            uid = _to_uuid(user_id)
            stmt = select(Conversation).where(
                Conversation.id == cid,
                Conversation.user_id == uid,
            )
            result = await self.db.execute(stmt)
            return result.scalar_one_or_none()
        except Exception as e:
            logger.error(f"Lỗi khi lấy conversation theo id: {e}")
            raise e

    async def update_title(
        self,
        conversation_id: Union[str, uuid.UUID],
        user_id: Union[str, uuid.UUID],
        new_title: str,
    ) -> Optional[Conversation]:
        """Cập nhật tiêu đề cuộc trò chuyện với bảo đảm Tenant Isolation."""
        try:
            conversation = await self.get_conversation_by_id(conversation_id, user_id)
            if conversation and new_title:
                conversation.title = new_title
                await self.db.commit()
                await self.db.refresh(conversation)
            return conversation
        except Exception as e:
            logger.error(f"Lỗi khi cập nhật conversation: {e}")
            await self.db.rollback()
            raise e

    async def delete_conversation(
        self,
        conversation_id: Union[str, uuid.UUID],
        user_id: Union[str, uuid.UUID],
    ) -> bool:
        """Xóa cuộc trò chuyện theo id với bảo đảm Tenant Isolation (Cascade xóa message con)."""
        try:
            conversation = await self.get_conversation_by_id(conversation_id, user_id)
            if conversation:
                await self.db.delete(conversation)
                await self.db.commit()
                return True
            return False
        except Exception as e:
            logger.error(f"Lỗi khi xóa conversation: {e}")
            await self.db.rollback()
            raise e

    async def summary_conversation(
        self,
        conversation_id: Union[str, uuid.UUID],
        user_id: Union[str, uuid.UUID],
        summary: str,
    ) -> Optional[Conversation]:
        """Cập nhật tóm tắt nội dung cuộc trò chuyện."""
        try:
            conversation = await self.get_conversation_by_id(conversation_id, user_id)
            if conversation:
                conversation.summary = summary
                await self.db.commit()
                await self.db.refresh(conversation)
            return conversation
        except Exception as e:
            logger.error(f"Lỗi khi lưu summary conversation: {e}")
            await self.db.rollback()
            raise e
