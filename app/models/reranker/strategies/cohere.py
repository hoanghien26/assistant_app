import asyncio
import logging
import os
from typing import Any, Sequence

from app.knowledge.schemas import RetrivedDocument

logger = logging.getLogger(__name__)


class CohereRerankerStrategy:
    """Strategy thực hiện re-ranking thông qua Cohere Rerank API (v2 / v1)."""

    def __init__(
        self,
        model_name: str = "rerank-v5.0-fast",
        api_key: str | None = None,
        top_n: int | None = None,
        max_tokens_per_doc: int = 4096,
        relevant_spans: bool = False,
        timeout: float = 30.0,
        max_retries: int = 2,
        **kwargs: Any,
    ):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("COHERE_API_KEY", "")
        self.top_n = top_n
        self.max_tokens_per_doc = max_tokens_per_doc
        self.relevant_spans = relevant_spans
        self.timeout = timeout
        self.max_retries = max_retries

        self._client = None
        self._async_client = None

    def _extract_doc_text(self, doc: Any) -> str:
        if hasattr(doc, "page_content"):
            return doc.page_content
        if isinstance(doc, dict):
            return doc.get("page_content") or doc.get("text") or str(doc)
        return str(doc)

    async def score(
        self,
        query: str,
        documents: Sequence[RetrivedDocument],
    ) -> list[float]:
        if not documents:
            return []

        doc_texts = [self._extract_doc_text(d) for d in documents]

        # Thử sử dụng cohere python SDK nếu được cài đặt
        try:
            import cohere

            if self._async_client is None:
                self._async_client = cohere.AsyncClientV2(api_key=self.api_key)

            response = await self._async_client.rerank(
                model=self.model_name,
                query=query,
                documents=doc_texts,
                top_n=self.top_n or len(doc_texts),
                max_tokens_per_doc=self.max_tokens_per_doc,
            )

            # Map scores lại theo đúng thứ tự documents ban đầu
            score_map = {res.index: float(res.relevance_score) for res in response.results}
            return [score_map.get(i, 0.0) for i in range(len(documents))]

        except ImportError:
            # Fallback sang httpx async client trực tiếp
            import httpx

            url = "https://api.cohere.com/v2/rerank"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model_name,
                "query": query,
                "documents": doc_texts,
                "top_n": self.top_n or len(doc_texts),
                "max_tokens_per_doc": self.max_tokens_per_doc,
            }

            async with httpx.AsyncClient(timeout=self.timeout) as client:
                res = await client.post(url, json=payload, headers=headers)
                res.raise_for_status()
                data = res.json()

            results = data.get("results", [])
            score_map = {item["index"]: float(item["relevance_score"]) for item in results}
            return [score_map.get(i, 0.0) for i in range(len(documents))]

    async def unload(self) -> None:
        """API model không chiếm giữ VRAM GPU."""
        self._async_client = None
        self._client = None
