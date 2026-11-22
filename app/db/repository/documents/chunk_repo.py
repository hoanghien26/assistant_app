import logging
import uuid
from typing import Any, Dict, List, Optional, Union

from sqlalchemy import select, delete, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.model.documents.chunk import DocumentChunk

logger = logging.getLogger(__name__)


def _to_uuid(val: Union[str, uuid.UUID]) -> uuid.UUID:
    if isinstance(val, uuid.UUID):
        return val
    return uuid.UUID(str(val))


class DocumentChunkRepository:
    """Repository quản lý các DocumentChunk (các đoạn văn bản và metadata cho RAG)."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_chunk(
        self,
        document_id: Union[str, uuid.UUID],
        chunk_index: int,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DocumentChunk:
        """Tạo mới một DocumentChunk."""
        try:
            did = _to_uuid(document_id)
            chunk = DocumentChunk(
                chunk_id=uuid.uuid4(),
                document_id=did,
                chunk_index=chunk_index,
                content=content,
                metadata_=metadata or {},
            )
            self.db.add(chunk)
            await self.db.commit()
            await self.db.refresh(chunk)
            return chunk
        except Exception as e:
            logger.error(f"Lỗi khi tạo DocumentChunk: {e}")
            await self.db.rollback()
            raise e

    async def bulk_create_chunks(
        self,
        document_id: Union[str, uuid.UUID],
        chunks_data: List[Dict[str, Any]],
    ) -> List[DocumentChunk]:
        """
        Tạo hàng loạt (bulk create) DocumentChunk cho một document.
        chunks_data là danh sách dict có cấu trúc:
        [
            {"chunk_index": 0, "content": "...", "metadata": {...}},
            ...
        ]
        """
        if not chunks_data:
            return []

        try:
            did = _to_uuid(document_id)
            chunks: List[DocumentChunk] = []
            for item in chunks_data:
                meta = item.get("metadata") or item.get("metadata_") or {}
                chunk = DocumentChunk(
                    chunk_id=uuid.uuid4(),
                    document_id=did,
                    chunk_index=item["chunk_index"],
                    content=item["content"],
                    metadata_=meta,
                )
                chunks.append(chunk)

            self.db.add_all(chunks)
            await self.db.commit()
            for c in chunks:
                await self.db.refresh(c)
            return chunks
        except Exception as e:
            logger.error(f"Lỗi khi bulk create DocumentChunk: {e}")
            await self.db.rollback()
            raise e

    async def get_chunk_by_id(
        self,
        chunk_id: Union[str, uuid.UUID],
    ) -> Optional[DocumentChunk]:
        """Lấy DocumentChunk theo chunk_id."""
        try:
            cid = _to_uuid(chunk_id)
            stmt = select(DocumentChunk).where(DocumentChunk.chunk_id == cid)
            result = await self.db.execute(stmt)
            return result.scalar_one_or_none()
        except Exception as e:
            logger.error(f"Lỗi khi lấy DocumentChunk theo id: {e}")
            raise e

    async def get_chunk_by_index(
        self,
        document_id: Union[str, uuid.UUID],
        chunk_index: int,
    ) -> Optional[DocumentChunk]:
        """Lấy DocumentChunk theo cặp (document_id, chunk_index)."""
        try:
            did = _to_uuid(document_id)
            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == did,
                DocumentChunk.chunk_index == chunk_index,
            )
            result = await self.db.execute(stmt)
            return result.scalar_one_or_none()
        except Exception as e:
            logger.error(f"Lỗi khi lấy DocumentChunk theo chunk_index: {e}")
            raise e

    async def list_chunks_by_document(
        self,
        document_id: Union[str, uuid.UUID],
        limit: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> List[DocumentChunk]:
        """Lấy danh sách các chunk của document, sắp xếp theo chunk_index tăng dần."""
        try:
            did = _to_uuid(document_id)
            stmt = (
                select(DocumentChunk)
                .where(DocumentChunk.document_id == did)
                .order_by(DocumentChunk.chunk_index.asc())
            )
            if offset is not None:
                stmt = stmt.offset(offset)
            if limit is not None:
                stmt = stmt.limit(limit)

            result = await self.db.execute(stmt)
            return list(result.scalars().all())
        except Exception as e:
            logger.error(f"Lỗi khi lấy danh sách chunk theo document_id: {e}")
            raise e

    async def count_chunks_by_document(
        self,
        document_id: Union[str, uuid.UUID],
    ) -> int:
        """Đếm tổng số chunk của một document."""
        try:
            did = _to_uuid(document_id)
            stmt = (
                select(func.count())
                .select_from(DocumentChunk)
                .where(DocumentChunk.document_id == did)
            )
            result = await self.db.execute(stmt)
            return result.scalar_one() or 0
        except Exception as e:
            logger.error(f"Lỗi khi đếm chunk theo document_id: {e}")
            raise e

    async def update_chunk(
        self,
        chunk_id: Union[str, uuid.UUID],
        content: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[DocumentChunk]:
        """Cập nhật nội dung hoặc metadata của DocumentChunk."""
        try:
            chunk = await self.get_chunk_by_id(chunk_id)
            if chunk:
                if content is not None:
                    chunk.content = content
                if metadata is not None:
                    chunk.metadata_ = metadata
                await self.db.commit()
                await self.db.refresh(chunk)
            return chunk
        except Exception as e:
            logger.error(f"Lỗi khi cập nhật DocumentChunk: {e}")
            await self.db.rollback()
            raise e

    async def delete_chunk_by_id(
        self,
        chunk_id: Union[str, uuid.UUID],
    ) -> bool:
        """Xóa một DocumentChunk theo chunk_id."""
        try:
            chunk = await self.get_chunk_by_id(chunk_id)
            if chunk:
                await self.db.delete(chunk)
                await self.db.commit()
                return True
            return False
        except Exception as e:
            logger.error(f"Lỗi khi xóa DocumentChunk: {e}")
            await self.db.rollback()
            raise e

    async def delete_chunks_by_document(
        self,
        document_id: Union[str, uuid.UUID],
    ) -> int:
        """Xóa toàn bộ các chunk thuộc một document (phục vụ khi re-indexing/re-chunking)."""
        try:
            did = _to_uuid(document_id)
            stmt = delete(DocumentChunk).where(DocumentChunk.document_id == did)
            result = await self.db.execute(stmt)
            await self.db.commit()
            return result.rowcount or 0
        except Exception as e:
            logger.error(f"Lỗi khi xóa toàn bộ chunk theo document_id: {e}")
            await self.db.rollback()
            raise e


# Alias ngắn gọn
ChunkRepository = DocumentChunkRepository

