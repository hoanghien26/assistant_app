from typing import Protocol, Sequence


class EmbeddingStrategy(Protocol):
    """Protocol định nghĩa interface cho các chiến lược sinh embedding vector."""

    @property
    def embedding_size(self) -> int:
        ...

    async def encode(self, text: str) -> list[float]:
        ...

    async def encode_batch(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        ...
