import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence


class FastEmbedStrategy:
    """Chiến lược sinh vector nhúng sử dụng thư viện FastEmbed (ONNX Runtime)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        max_workers: int = 2,
        **kwargs,
    ):
        try:
            from fastembed import TextEmbedding
        except ImportError as e:
            raise ImportError(
                "Package 'fastembed' is required to use FastEmbedStrategy. "
                "Install it via `pip install fastembed`."
            ) from e

        self.model = TextEmbedding(model_name=model_name, **kwargs)
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

    @property
    def embedding_size(self) -> int:
        return self.model.embedding_size

    async def encode(self, text: str) -> list[float]:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            self.executor,
            lambda: next(self.model.embed([text])).tolist(),
        )
        return result

    async def encode_batch(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            self.executor,
            lambda: [
                v.tolist() for v in self.model.embed(list(texts), batch_size=batch_size)
            ],
        )
        return result

    def close(self) -> None:
        self.executor.shutdown(wait=True)

