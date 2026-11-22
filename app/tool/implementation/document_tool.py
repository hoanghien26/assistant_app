"""
app/tool/implementation/document_tool.py
=========================================
Tool tìm kiếm tài liệu trong Qdrant cho agent.

Luồng thực thi:
1. Lấy collection_name + language từ DocumentRepository (theo document_id + user_id)
2. Encode query → dense vector qua EmbeddingOrchestrator (hỗ trợ fallback tự động)
3. Encode sparse vector qua BM25 (qdrant_db)
4. Hybrid search trong Qdrant (dense + sparse RRF)
5. Rerank kết quả qua RerankOrchestrator (hỗ trợ fallback tự động)
6. Trả về danh sách RankedDocument

Thiết kế:
- Không phụ thuộc cứng vào model cụ thể — dùng Orchestrator để tự chọn/fallback
- Multi-tenant: luôn filter theo user_id + document_id
- Lỗi được phân loại theo FailureDomain để circuit breaker xử lý đúng
"""

import logging
from typing import Any, Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.knowledge.vectordb.vector_database import qdrant_db
from app.knowledge.schemas import RetrivedDocument, RankedDocument
from app.tool.registry.models import ToolDefinition, FailureDomain

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HELPER: lazy singleton cho orchestrators (tránh import circular + khởi tạo sớm)
# ---------------------------------------------------------------------------

_embedding_orchestrator = None
_rerank_orchestrator = None


def _get_embedding_orchestrator():
    global _embedding_orchestrator
    if _embedding_orchestrator is None:
        from app.models.embedding.orchestrator import EmbeddingOrchestrator
        _embedding_orchestrator = EmbeddingOrchestrator()
    return _embedding_orchestrator


def _get_rerank_orchestrator():
    global _rerank_orchestrator
    if _rerank_orchestrator is None:
        from app.models.reranker.orchestrator import RerankOrchestrtor
        _rerank_orchestrator = RerankOrchestrtor()
    return _rerank_orchestrator


# ---------------------------------------------------------------------------
# CORE FUNCTION
# ---------------------------------------------------------------------------

async def search_qdrant_document(
    query: str,
    user_id: str,
    document_id: str,
    top_k: int = 10,
    extra_filters: Optional[Dict[str, Any]] = None,
    db: Optional[AsyncSession] = None,
) -> List[RankedDocument]:
    """
    Tìm kiếm tài liệu trong Qdrant với hybrid search + reranking.

    Args:
        query: Câu truy vấn của người dùng.
        user_id: ID người dùng (Multi-Tenant Isolation).
        document_id: ID tài liệu cần tìm.
        top_k: Số kết quả tối đa trả về sau reranking.
        extra_filters: Bộ lọc metadata bổ sung (page, heading...).
        db: AsyncSession SQLAlchemy (inject từ dependency).

    Returns:
        Danh sách RankedDocument đã rerank, giới hạn top_k.

    Raises:
        ValueError: document không tồn tại hoặc không thuộc user.
        RuntimeError: tất cả embedding/rerank models bị lỗi.
    """
    if not query or not query.strip():
        raise ValueError("Query không được rỗng")

    # --- Bước 1: Lấy metadata document từ DB ---
    if db is None:
        raise RuntimeError("db session là bắt buộc cho document search")

    from app.db.repository.documents.document_repo import DocumentRepository
    repo = DocumentRepository(db)
    result = await repo.get_name_collection_embedding(
        user_id=user_id,
        document_id=document_id,
    )

    if result is None:
        raise ValueError(
            f"Document '{document_id}' không tồn tại hoặc không thuộc user '{user_id}'"
        )

    collection_name, language = result
    if not collection_name:
        raise ValueError(
            f"Document '{document_id}' chưa được index (collection_name rỗng)"
        )

    language = language or "multilingual"

    logger.info(
        "[DocumentTool] Search: document_id=%s, collection=%s, lang=%s, top_k=%d",
        document_id,
        collection_name,
        language,
        top_k,
    )

    # --- Bước 2: Encode query → dense vector ---
    embedding_orchestrator = _get_embedding_orchestrator()
    query_vector: List[float] = await embedding_orchestrator.encode(
        text=query,
        user_id=user_id,
        language=language,
        criterion=["cost", "priority"],  # RRF: ưu tiên model rẻ + chất lượng
        num_fallback=3,
    )

    # --- Bước 3: Encode sparse (BM25) ---
    sparse_vecs = qdrant_db.encode_sparse([query])
    sparse_query = sparse_vecs[0] if sparse_vecs else None

    # --- Bước 4: Hybrid search Qdrant ---
    # Lấy nhiều hơn top_k để reranker có đủ ứng viên
    retrieval_top_k = min(top_k * 3, 50)

    # Build filters: luôn filter theo document_id (user_id đã được enforce)
    merged_filters: Dict[str, Any] = dict(extra_filters or {})
    merged_filters["document_id"] = document_id

    retrieved_docs: List[RetrivedDocument] = await qdrant_db.search(
        name=collection_name,
        query_vector=query_vector,
        sparse_query=sparse_query,
        top_k=retrieval_top_k,
        user_id=user_id,
        extra_filters=merged_filters,
    )

    if not retrieved_docs:
        logger.warning(
            "[DocumentTool] Qdrant returned 0 results for document_id=%s", document_id
        )
        return []

    logger.info(
        "[DocumentTool] Retrieved %d candidates, now reranking...", len(retrieved_docs)
    )

    # --- Bước 5: Rerank ---
    rerank_orchestrator = _get_rerank_orchestrator()
    ranked_results: List[RankedDocument] = await rerank_orchestrator.execute(
        query=query,
        documents=retrieved_docs,
        top_k=top_k,
        user_id=user_id,
        language=language,
        criterion=["cost", "priority"],
        num_fallback=3,
    )

    logger.info(
        "[DocumentTool] Reranked to %d results for document_id=%s",
        len(ranked_results),
        document_id,
    )

    return ranked_results


# ---------------------------------------------------------------------------
# TOOL DEFINITION (đăng ký vào Tool Registry)
# ---------------------------------------------------------------------------

async def _document_search_handler(
    query: str,
    user_id: str,
    document_id: str,
    top_k: int = 10,
    extra_filters: Optional[Dict[str, Any]] = None,
    db: Optional[AsyncSession] = None,
) -> List[Dict[str, Any]]:
    """
    Handler wrapper: gọi search_qdrant_document và serialize kết quả thành dict
    để agent có thể xử lý được (RankedDocument → plain dict).
    """
    ranked_docs = await search_qdrant_document(
        query=query,
        user_id=user_id,
        document_id=document_id,
        top_k=top_k,
        extra_filters=extra_filters,
        db=db,
    )

    return [
        {
            "id": doc.document.id,
            "text": doc.document.text,
            "rerank_score": doc.rerank_score,
            "retrieval_score": doc.document.retrieval_score,
            "metadata": dict(doc.document.metadata or {}),
        }
        for doc in ranked_docs
    ]


search_document_tool = ToolDefinition(
    name="search_document_in_qdrant",
    description=(
        "Search for relevant information in the user's uploaded documents "
        "using semantic vector search (dense + sparse hybrid) and reranking.\n\n"

        "WHEN TO USE:\n"
        "- Use this tool when the user asks questions about information "
        "that may be contained in their uploaded documents.\n"
        "- Use it to retrieve relevant passages, facts, definitions, "
        "explanations, or evidence from the user's document collection.\n"
        "- Use it when the user asks to summarize, explain, compare, "
        "or extract information based on uploaded documents.\n"
        "- Use it when the user explicitly refers to their uploaded files, "
        "documents, or stored knowledge.\n"
        "- Use it when you need to retrieve information from uploaded documents "
        "to create questions for the user.\n\n"

        "WHEN NOT TO USE:\n"
        "- Do not use this tool for web or internet searches.\n"
        "- Do not use it for general knowledge questions that do not "
        "require information from the user's documents.\n"
        "- Do not use it for tasks unrelated to document retrieval.\n\n"

        "IMPORTANT:\n"
        "- Search only within the current user's document collection.\n"
        "- Use the retrieved passages as evidence when answering "
        "document-related questions.\n"
        "- If the retrieved information is insufficient or irrelevant, "
        "do not fabricate an answer or assume the documents contain "
        "the requested information.\n"
        "- Results are ranked by semantic relevance — use the top results first."
    ),
    source="local",
    agent=None,
    input_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "The search query used to retrieve relevant passages "
                    "from uploaded documents. "
                    "It should capture the key concepts and information "
                    "needed to answer the user's request. "
                    "Use the same language as the relevant document when possible."
                ),
            },
            "document_id": {
                "type": "string",
                "description": (
                    "The ID of the specific document to search within. "
                    "Required to scope the search to a single document."
                ),
            },
            "top_k": {
                "type": "integer",
                "description": (
                    "The maximum number of ranked chunks to return after reranking. "
                    "Use 10 for normal queries. "
                    "Use a larger value (up to 30) when the question requires broad "
                    "coverage, multiple pieces of evidence, or comparison "
                    "across different sections. "
                    "Use a smaller value (3-5) for narrow factual queries."
                ),
                "minimum": 1,
                "maximum": 30,
                "default": 10,
            },
            "extra_filters": {
                "type": "object",
                "description": (
                    "Optional metadata filters to narrow the search scope. "
                    "Only provide filters when the user explicitly specifies "
                    "constraints. "
                    "Do not include document_id or user_id as these "
                    "are managed internally. "
                    "Omit or use an empty object when no filtering is needed."
                ),
                "properties": {
                    "page": {
                        "type": "integer",
                        "description": (
                            "Filter chunks by page number when the user "
                            "explicitly refers to a particular page."
                        ),
                    },
                    "heading": {
                        "type": "string",
                        "description": (
                            "Filter chunks by section heading when the user "
                            "explicitly refers to a particular section."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        },
        "required": ["query", "document_id"],
        "additionalProperties": False,
    },
    required_scopes=[],
    handler=_document_search_handler,
    failure_domain=FailureDomain.TOOL,
)


__all__ = [
    "search_qdrant_document",
    "search_document_tool",
]
