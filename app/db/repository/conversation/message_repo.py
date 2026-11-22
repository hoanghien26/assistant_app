import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union
from sqlalchemy import select, and_, or_
from sqlalchemy.ext.asyncio import AsyncSession
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage,
)

from app.db.model.conversation.message import Message

logger = logging.getLogger(__name__)


def _to_uuid(val: Union[str, uuid.UUID]) -> uuid.UUID:
    if isinstance(val, uuid.UUID):
        return val
    return uuid.UUID(str(val))


class MessageRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def add_message(
        self,
        conversation_id: Union[str, uuid.UUID],
        role: Literal["user", "assistant", "system", "tool"],
        content: Optional[str] = "",
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> Message:
        """Thêm tin nhắn mới vào cuộc trò chuyện."""
        try:
            cid = _to_uuid(conversation_id)
            message = Message(
                conversation_id=cid,
                role=role,
                content=content or "",
                metadata_json=metadata_json or {},
            )
            self.db.add(message)
            await self.db.commit()
            await self.db.refresh(message)
            return message
        except Exception as e:
            await self.db.rollback()
            logger.error(f"Error creating message: {e}")
            raise e

    async def list_messages_by_conversation(
        self,
        conversation_id: Union[str, uuid.UUID],
        limit: int = 50,
        next_cursor: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """
        Lấy danh sách tin nhắn theo conversation_id áp dụng cursor pagination.
        Sắp xếp theo thứ tự thời gian tăng dần (cũ đến mới) khi hiển thị trên UI.
        """
        try:
            cid = _to_uuid(conversation_id)
            stmt = select(Message).where(Message.conversation_id == cid)

            if next_cursor and next_cursor.get("created_at") and next_cursor.get("message_id"):
                cursor_time = next_cursor["created_at"]
                if isinstance(cursor_time, str):
                    try:
                        cursor_time = datetime.fromisoformat(cursor_time)
                    except Exception:
                        pass
                cursor_id = _to_uuid(next_cursor["message_id"])

                stmt = stmt.where(
                    or_(
                        Message.created_at < cursor_time,
                        and_(
                            Message.created_at == cursor_time,
                            Message.id < cursor_id,
                        ),
                    )
                )

            stmt = stmt.order_by(Message.created_at.desc(), Message.id.desc()).limit(limit + 1)
            result = await self.db.execute(stmt)
            messages = list(result.scalars().all())

            has_more = len(messages) > limit
            if has_more:
                messages = messages[:limit]

            if messages:
                last_msg = messages[-1]
                cursor = {
                    "message_id": str(last_msg.id),
                    "created_at": last_msg.created_at.isoformat() if hasattr(last_msg.created_at, "isoformat") else str(last_msg.created_at),
                }
            else:
                cursor = None

            # Đảo ngược lại để trả về theo đúng thứ tự thời gian từ cũ -> mới cho UI
            chronological_messages = list(reversed(messages))

            return {
                "messages": chronological_messages,
                "next_cursor": cursor,
                "has_more": has_more,
            }
        except Exception as e:
            logger.error(f"Error listing messages: {e}")
            raise e

    async def get_recent_messages(
        self,
        conversation_id: Union[str, uuid.UUID],
        last_k: int = 10,
    ) -> List[BaseMessage]:
        """
        Lấy last_k tin nhắn gần nhất và chuyển đổi thành danh sách BaseMessage của LangChain.
        Quan trọng: Đảo ngược lại thứ tự thời gian (cũ đến mới) để nạp vào LLM Context chuẩn xác!
        """
        try:
            cid = _to_uuid(conversation_id)
            query = (
                select(Message)
                .where(Message.conversation_id == cid)
                .order_by(Message.created_at.desc(), Message.id.desc())
                .limit(last_k)
            )
            result = await self.db.execute(query)
            db_messages = list(result.scalars().all())

            # Đảo ngược lại thứ tự: từ cũ nhất -> mới nhất để LLM hiểu đúng mạch hội thoại
            db_messages.reverse()

            message_list: List[BaseMessage] = []
            for msg in db_messages:
                content = msg.content or ""
                meta = msg.metadata_json or {}
                if msg.role == "user":
                    message_list.append(HumanMessage(content=content))
                elif msg.role == "assistant":
                    message_list.append(AIMessage(content=content))
                elif msg.role == "system":
                    message_list.append(SystemMessage(content=content))
                elif msg.role == "tool":
                    tool_call_id = meta.get("tool_call_id") or f"call_{str(msg.id)[:8]}"
                    message_list.append(ToolMessage(content=content, tool_call_id=tool_call_id))
                else:
                    message_list.append(HumanMessage(content=content))

            return message_list
        except Exception as e:
            logger.error(f"Error getting recent messages: {e}")
            raise e
