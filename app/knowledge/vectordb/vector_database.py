"""
Vector Store Service - Qdrant for agent long-term memory.
Async, hybrid search (dense + BM25/sparse), multi-collection.
"""
from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from typing import Any

from fastembed import SparseTextEmbedding
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance, FieldCondition, Filter, Fusion, FusionQuery, MatchValue,
    Modifier, PayloadSchemaType, PointIdsList, PointStruct, Prefetch,
    SparseVector, SparseVectorParams, VectorParams,
)
from app.knowledge.schemas import RetrivedDocument
from app.memory.embeddings import hybirdrouter_embed  #sai
DENSE = "text-dense"
SPARSE = "text-sparse"

"""
tổ chức collection-specs theo mô hình embedding để dễ quản lý, tên collection là tên mô hình embedding trong embedding factory
trừ trường hợp memory và llm_router
"""

COLLECTION_SPECS: dict[str, dict] = {
    "memory":    {"dim": 1024, "hybrid": True},
    "documents": {"dim": 1024, "hybrid": True},   
    "llm_router": {"dim": hybirdrouter_embed.embedding_size, "hybrid": False}
}

# cần thêm quản lý kết nối.
class VectorDb(ABC):
    @abstractmethod
    async def ensure_collection(self, name: str, *, recreate: bool = False) -> None: ...

    @abstractmethod
    async def upsert(self, name: str, points: list[dict]) -> int: ...

    @abstractmethod
    async def search(
        self, name: str,
        query_vector: list[float],
        sparse_query: SparseVector | None,
        top_k: int,
        user_id: str | None = None,
        extra_filters: dict | None = None,
    ) -> list[dict]: ...

    @abstractmethod
    async def delete(
        self, name: str, *,
        ids: list[str] | None = None,
        user_id: str | None = None,
        filters: dict | None = None,
    ) -> None: ...

    @abstractmethod
    async def list_all(
        self, name: str, *, user_id: str | None = None, limit: int = 100,
    ) -> list[dict]: ...


class QdrantVectorDb(VectorDb):
    def __init__(
        self, host: str, port: int, *,
        prefer_grpc: bool = True,
        max_concurrency: int = 32,
        bm25_model_name: str = "Qdrant/bm25",
    ):
        self.client = AsyncQdrantClient(host=host, port=port, prefer_grpc=prefer_grpc)
        self._sem = asyncio.Semaphore(max_concurrency)
        self._bm25 = SparseTextEmbedding(model_name=bm25_model_name)
        self._ensured: set[str] = set()

    # ---------- embeddings ----------
    def encode_sparse(self, texts: list[str]) -> list[SparseVector]:
        return [
            SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
            for e in self._bm25.embed(texts)
        ]

    # ---------- schema ----------
    async def ensure_collection(self, name: str,  recreate: bool = False) -> None:
        if name in self._ensured and not recreate:
            return

        spec = COLLECTION_SPECS.get(name, {"dim": 1024, "hybrid": True})
        dim, hybrid = spec["dim"], spec["hybrid"]

        exists = await self.client.collection_exists(name)
        if exists and recreate:
            await self.client.delete_collection(name)
            exists = False

        if not exists:
            await self.client.create_collection(
                collection_name=name,
                vectors_config={DENSE: VectorParams(size=dim, distance=Distance.COSINE)},
                sparse_vectors_config=(
                    {SPARSE: SparseVectorParams(modifier=Modifier.IDF)} if hybrid else None
                ),
            )
            await self.client.create_payload_index(
                collection_name=name,
                field_name="user_id",
                field_schema=PayloadSchemaType.KEYWORD,
            )
        else:
            # validate — KHÔNG tự xóa
            info = await self.client.get_collection(name)
            vectors = info.config.params.vectors
            ok_named = isinstance(vectors, dict) and DENSE in vectors
            ok_sparse = bool(info.config.params.sparse_vectors) if hybrid else True
            if not (ok_named and ok_sparse):
                raise RuntimeError(
                    f"Collection '{name}' schema mismatch "
                    f"(named={ok_named}, sparse={ok_sparse}, expected_hybrid={hybrid}). "
                    f"Pass recreate=True to rebuild."
                )

        self._ensured.add(name)

    # ---------- write ----------
    async def upsert(self, name: str, points: list[dict]) -> int:
        """
        points: list of dict với các key:
          - embedding: list[float]         (bắt buộc)
          - text: str                      (bắt buộc)
          - user_id: str                   (bắt buộc)
          - metadata: dict                 (tùy chọn)
          - id: str                        (tùy chọn, tự sinh nếu thiếu)
          - sparse_indices / sparse_values (tùy chọn; nếu thiếu sẽ encode từ text)
        """
        if not points:
            return 0

        await self.ensure_collection(name)
        hybrid = COLLECTION_SPECS.get(name, {}).get("hybrid", True)

        # Encode sparse theo batch, không gather từng cái
        if hybrid and any("sparse_indices" not in p for p in points):
            sparse_vecs = self.encode_sparse([p.get("text", "") for p in points])
            for p, sv in zip(points, sparse_vecs):
                p.setdefault("sparse_indices", sv.indices)
                p.setdefault("sparse_values", sv.values)

        qdrant_points = []
        for p in points:
            payload = {
                "text": p["text"],
                "user_id": p["user_id"],
                "metadata": p.get("metadata", {}),
            }
            if hybrid:
                vector: Any = {
                    DENSE: p["embedding"],
                    SPARSE: SparseVector(
                        indices=p["sparse_indices"], values=p["sparse_values"]
                    ),
                }
            else:
                vector = {DENSE: p["embedding"]}

            qdrant_points.append(
                PointStruct(
                    id=p.get("id") or str(uuid.uuid4()),
                    vector=vector,
                    payload=payload,
                )
            )

        async with self._sem:
            await self.client.upsert(collection_name=name, points=qdrant_points, wait=True)
        return len(qdrant_points)

    # ---------- read ----------
    async def search(
        self, name: str,
        query_vector: list[float],
        sparse_query: SparseVector | None,
        top_k: int,
        user_id: str | None = None,
        extra_filters: dict | None = None,
    ) -> list[RetrivedDocument]:
        await self.ensure_collection(name)
        hybrid = COLLECTION_SPECS.get(name, {}).get("hybrid", True) and sparse_query is not None

        must = []
        if user_id is not None:
            must.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))
        for k, v in (extra_filters or {}).items():
            must.append(FieldCondition(key=k, match=MatchValue(value=v)))
        qfilter = Filter(must=must) if must else None

        async with self._sem:
            if hybrid:
                response = await self.client.query_points(
                    collection_name=name,
                    prefetch=[
                        Prefetch(query=query_vector, using=DENSE, limit=top_k * 2),
                        Prefetch(query=sparse_query, using=SPARSE, limit=top_k * 2),
                    ],
                    query=FusionQuery(fusion=Fusion.RRF),
                    query_filter=qfilter,
                    limit=top_k,
                    with_payload=True,
                )
            else:
                response = await self.client.query_points(
                    collection_name=name,
                    query=query_vector,
                    using=DENSE,
                    query_filter=qfilter,
                    limit=top_k,
                    with_payload=True,
                )

        return [
            RetrivedDocument(
                id = hit.id,
                retrieval_score =  hit.score,
                text = (hit.payload or {}).get("text"),
                user_id = (hit.payload or {}).get("user_id"),
                metadata = (hit.payload or {}).get("metadata", {}),
            )
            for hit in response.points
        ]

    # ---------- delete ----------
    async def delete(
        self, name: str, *,
        ids: list[str] | None = None,
        user_id: str | None = None,
        filters: dict | None = None,
    ) -> None:
        await self.ensure_collection(name)

        if ids:
            selector: Any = PointIdsList(points=list(ids))
        else:
            must = []
            if user_id is not None:
                must.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))
            for k, v in (filters or {}).items():
                must.append(FieldCondition(key=k, match=MatchValue(value=v)))
            if not must:
                raise ValueError("delete() requires ids, user_id, or filters")
            selector = Filter(must=must)

        async with self._sem:
            await self.client.delete(
                collection_name=name, points_selector=selector, wait=True
            )

    # ---------- list ----------
    async def list_all(
        self, name: str, *, user_id: str | None = None, limit: int = 100,
    ) -> list[dict]:
        await self.ensure_collection(name)

        qfilter = None
        if user_id is not None:
            qfilter = Filter(
                must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
            )

        points, _ = await self.client.scroll(
            collection_name=name,
            scroll_filter=qfilter,
            limit=limit,
            with_payload=True,
        )
        return [
            {
                "id": p.id,
                "text": (p.payload or {}).get("text"),
                "user_id": (p.payload or {}).get("user_id"),
                "metadata": (p.payload or {}).get("metadata", {}),
            }
            for p in points
        ]

    async def close(self) -> None:
        await self.client.close()


qdrant_db = QdrantVectorDb(host="localhost", port=6333)