import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from sqlalchemy import select, and_, or_
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.model.documents.document import Document

logger = logging.getLogger(__name__)


def _to_uuid(val: Union[str, uuid.UUID]) -> uuid.UUID:
    if isinstance(val, uuid.UUID):
        return val
    return uuid.UUID(str(val))


class DocumentRepository:
    """Repository quản lý các Document bất đồng bộ với kiểm soát Multi-Tenant Isolation."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_document(
        self,
        user_id: Union[str, uuid.UUID],
        filename: Optional[str] = None,
        storage_path: Optional[str] = None,
        language: Optional[str] = "vi",
        embedding_model: Optional[str] = None,
        collection_name: Optional[str] = None,
        status: str = "pending",
    ) -> Document:
        """Tạo một Document mới gắn với user_id."""
        try:
            uid = _to_uuid(user_id)
            doc = Document(
                document_id=uuid.uuid4(),
                user_id=uid,
                filename=filename,
                storage_path=storage_path,
                language=language or "vi",
                embedding_model=embedding_model,
                collection_name=collection_name,
                status=status,
            )
            self.db.add(doc)
            await self.db.commit()
            await self.db.refresh(doc)
            return doc
        except Exception as e:
            logger.error(f"Lỗi khi tạo Document: {e}")
            await self.db.rollback()
            raise e

    async def get_document_by_id(
        self,
        document_id: Union[str, uuid.UUID],
        user_id: Optional[Union[str, uuid.UUID]] = None,
    ) -> Optional[Document]:
        """
        Lấy Document theo document_id.
        Nếu user_id được cung cấp, áp dụng Tenant Isolation (chỉ lấy tài liệu thuộc user).
        """
        try:
            did = _to_uuid(document_id)
            stmt = select(Document).where(Document.document_id == did)
            if user_id is not None:
                uid = _to_uuid(user_id)
                stmt = stmt.where(Document.user_id == uid)
            result = await self.db.execute(stmt)
            return result.scalar_one_or_none()
        except Exception as e:
            logger.error(f"Lỗi khi lấy Document theo id: {e}")
            raise e

    async def get_document_with_chunks(
        self,
        document_id: Union[str, uuid.UUID],
        user_id: Optional[Union[str, uuid.UUID]] = None,
    ) -> Optional[Document]:
        """
        Lấy Document cùng toàn bộ chunks bằng eager loading (selectinload)
        tránh lỗi MissingGreenlet trong Async SQLAlchemy.
        """
        try:
            did = _to_uuid(document_id)
            stmt = (
                select(Document)
                .options(selectinload(Document.chunks))
                .where(Document.document_id == did)
            )
            if user_id is not None:
                uid = _to_uuid(user_id)
                stmt = stmt.where(Document.user_id == uid)
            result = await self.db.execute(stmt)
            return result.scalar_one_or_none()
        except Exception as e:
            logger.error(f"Lỗi khi lấy Document kèm chunks: {e}")
            raise e

    async def list_documents_by_user(
        self,
        user_id: Union[str, uuid.UUID],
        status: Optional[str] = None,
        collection_name: Optional[str] = None,
        limit: int = 30,
        next_cursor: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """
        Lấy danh sách Document của user áp dụng phân trang Cursor (updateAT desc, document_id desc).
        Đảm bảo Multi-Tenant Isolation.
        """
        try:
            uid = _to_uuid(user_id)
            stmt = select(Document).where(Document.user_id == uid)

            if status:
                stmt = stmt.where(Document.status == status)

            if collection_name:
                stmt = stmt.where(Document.collection_name == collection_name)

            if next_cursor and next_cursor.get("updateAT") and next_cursor.get("document_id"):
                cursor_time = next_cursor["updateAT"]
                if isinstance(cursor_time, str):
                    try:
                        cursor_time = datetime.fromisoformat(cursor_time)
                    except Exception:
                        pass
                cursor_id = _to_uuid(next_cursor["document_id"])

                stmt = stmt.where(
                    or_(
                        Document.updateAT < cursor_time,
                        and_(
                            Document.updateAT == cursor_time,
                            Document.document_id < cursor_id,
                        ),
                    )
                )

            stmt = stmt.order_by(
                Document.updateAT.desc(),
                Document.document_id.desc(),
            ).limit(limit + 1)

            result = await self.db.execute(stmt)
            documents = list(result.scalars().all())

            has_more = len(documents) > limit
            if has_more:
                documents = documents[:limit]

            if documents:
                last_doc = documents[-1]
                cursor = {
                    "document_id": str(last_doc.document_id),
                    "updateAT": (
                        last_doc.updateAT.isoformat()
                        if hasattr(last_doc.updateAT, "isoformat")
                        else str(last_doc.updateAT)
                    ),
                }
            else:
                cursor = None

            return {
                "documents": documents,
                "next_cursor": cursor,
                "has_more": has_more,
            }
        except Exception as e:
            logger.error(f"Lỗi khi lấy danh sách Document: {e}")
            raise e

    async def update_status(
        self,
        document_id: Union[str, uuid.UUID],
        status: str,
        user_id: Optional[Union[str, uuid.UUID]] = None,
    ) -> Optional[Document]:
        """Cập nhật trạng thái Document (pending, processing, completed, failed)."""
        try:
            doc = await self.get_document_by_id(document_id, user_id=user_id)
            if doc:
                doc.status = status
                await self.db.commit()
                await self.db.refresh(doc)
            return doc
        except Exception as e:
            logger.error(f"Lỗi khi cập nhật status Document: {e}")
            await self.db.rollback()
            raise e

    async def update_document(
        self,
        document_id: Union[str, uuid.UUID],
        user_id: Optional[Union[str, uuid.UUID]] = None,
        filename: Optional[str] = None,
        storage_path: Optional[str] = None,
        embedding_model: Optional[str] = None,
        collection_name: Optional[str] = None,
        status: Optional[str] = None,
    ) -> Optional[Document]:
        """Cập nhật các trường thông tin của Document."""
        try:
            doc = await self.get_document_by_id(document_id, user_id=user_id)
            if doc:
                if filename is not None:
                    doc.filename = filename
                if storage_path is not None:
                    doc.storage_path = storage_path
                if embedding_model is not None:
                    doc.embedding_model = embedding_model
                if collection_name is not None:
                    doc.collection_name = collection_name
                if status is not None:
                    doc.status = status

                await self.db.commit()
                await self.db.refresh(doc)
            return doc
        except Exception as e:
            logger.error(f"Lỗi khi cập nhật Document: {e}")
            await self.db.rollback()
            raise e

    async def delete_document(
        self,
        document_id: Union[str, uuid.UUID],
        user_id: Optional[Union[str, uuid.UUID]] = None,
    ) -> bool:
        """Xóa Document theo document_id (cascade xóa toàn bộ DocumentChunk liên quan)."""
        try:
            doc = await self.get_document_by_id(document_id, user_id=user_id)
            if doc:
                await self.db.delete(doc)
                await self.db.commit()
                return True
            return False
        except Exception as e:
            logger.error(f"Lỗi khi xóa Document: {e}")
            await self.db.rollback()
            raise e


    async def get_name_collection_embedding(
        self,
        user_id: Union[str, uuid.UUID],
        document_id: Union[str, uuid.UUID],
    ) -> Optional[str]:
        """Lấy collection_name của Document theo document_id và user_id."""
        try:
            doc = await self.get_document_by_id(document_id, user_id=user_id)
            if doc:
                return doc.collection_name, doc.language
            return None
        except Exception as e:
            logger.error(f"Lỗi khi lấy collection embedding: {e}")
            raise e