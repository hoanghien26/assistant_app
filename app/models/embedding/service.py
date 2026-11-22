from typing import Sequence

from app.models.embedding.interfaces import EmbeddingStrategy


class EmbeddingService:
    """Service bao bọc EmbeddingStrategy, cung cấp interface đồng nhất cho ứng dụng."""

    def __init__(self, strategy: EmbeddingStrategy):
        self._strategy = strategy

    @property
    def embedding_size(self) -> int:
        return self._strategy.embedding_size

    async def encode(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Text cannot be empty")
        return await self._strategy.encode(text)

    async def encode_batch(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        if not texts:
            return []
        if batch_size < 1:
            raise ValueError("batch_size must be greater than 0")
        return await self._strategy.encode_batch(texts, batch_size=batch_size)

    def close(self) -> None:
        if hasattr(self._strategy, "close"):
            self._strategy.close()
