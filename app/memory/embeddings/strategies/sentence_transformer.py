import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence


class SentenceTransformerStrategy:
    """Chiến lược sinh vector nhúng sử dụng thư viện SentenceTransformer (PyTorch)."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        max_workers: int = 2,
        **kwargs,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "Package 'sentence-transformers' is required to use SentenceTransformerStrategy. "
                "Install it via `pip install sentence-transformers`."
            ) from e

        self.model = SentenceTransformer(model_name, **kwargs)
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

    @property
    def embedding_size(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    async def encode(self, text: str) -> list[float]:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            self.executor,
            lambda: self.model.encode(text).tolist(),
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
                v.tolist()
                for v in self.model.encode(list(texts), batch_size=batch_size)
            ],
        )
        return result

    def close(self) -> None:
        self.executor.shutdown(wait=True)

