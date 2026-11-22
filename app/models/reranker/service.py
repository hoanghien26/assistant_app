import asyncio
from typing import Sequence

from app.models.reranker.interfaces import RerankerStrategy
from app.knowledge.schemas import (
    RetrivedDocument,
    RankedDocument,
)


class RerankingService:

    def __init__(self, strategy: RerankerStrategy):
        self._strategy = strategy

    async def arerank(
        self,
        query: str,
        documents: Sequence[RetrivedDocument],
        top_k: int | None = None,
    ) -> list[RankedDocument]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be greater than 0")

        documents = list(documents)

        if not documents:
            return []

        res = self._strategy.score(
            query=query,
            documents=documents,
        )
        if asyncio.iscoroutine(res):
            scores = await res
        else:
            scores = res

        if len(scores) != len(documents):
            raise RuntimeError(
                "Reranker returned an invalid number of scores"
            )

        ranked_documents = [
            RankedDocument(
                document=document,
                rerank_score=float(score),
            )
            for document, score in zip(documents, scores)
        ]

        ranked_documents.sort(
            key=lambda item: item.rerank_score,
            reverse=True,
        )

        return (
            ranked_documents[:top_k]
            if top_k is not None
            else ranked_documents
        )

    def rerank(
        self,
        query: str,
        documents: Sequence[RetrivedDocument],
        top_k: int | None = None,
    ) -> list[RankedDocument]:
        """Phiên bản synchronous, nếu strategy là async thì chạy qua asyncio loop."""
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be greater than 0")

        documents = list(documents)

        if not documents:
            return []

        res = self._strategy.score(
            query=query,
            documents=documents,
        )
        if asyncio.iscoroutine(res):
            try:
                loop = asyncio.get_running_loop()
                # Nếu đã có running loop, tạo task hoặc dùng nested
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    scores = pool.submit(asyncio.run, res).result()
            except RuntimeError:
                scores = asyncio.run(res)
        else:
            scores = res

        if len(scores) != len(documents):
            raise RuntimeError(
                "Reranker returned an invalid number of scores"
            )

        ranked_documents = [
            RankedDocument(
                document=document,
                rerank_score=float(score),
            )
            for document, score in zip(documents, scores)
        ]

        ranked_documents.sort(
            key=lambda item: item.rerank_score,
            reverse=True,
        )

        return (
            ranked_documents[:top_k]
            if top_k is not None
            else ranked_documents
        )

    async def unload(self) -> None:
        if hasattr(self._strategy, "unload"):
            res = self._strategy.unload()
            if asyncio.iscoroutine(res):
                await res
