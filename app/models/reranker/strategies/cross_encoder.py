import asyncio
import gc
from typing import Any, Sequence
try:
    import torch
except ImportError:
    torch = None

from app.knowledge.schemas import RetrivedDocument


class CrossEncoderStrategy:

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        max_length: int = 2048,
        batch_size: int = 16,
        trust_remote_code: bool = False,
        **kwargs: Any,
    ):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise ImportError(
                "Package 'sentence-transformers' is required for CrossEncoderStrategy."
            ) from e

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )
        )

        self.model = CrossEncoder(
            model_name,
            device=str(self.device),
            max_length=max_length,
            trust_remote_code=trust_remote_code,
        )

        self.batch_size = batch_size
        self._lock = asyncio.Lock()
        self._unloaded = False

    async def score(
        self,
        query: str,
        documents: Sequence[RetrivedDocument],
    ) -> list[float]:
        if not documents:
            return []

        async with self._lock:
            if self._unloaded or self.model is None:
                raise RuntimeError("Model has been unloaded")

            pairs = [
                (query, document.text)
                for document in documents
            ]

            scores = await asyncio.to_thread(
                self.model.predict,
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )

            return [
                float(score)
                for score in scores.reshape(-1)
            ]

    async def unload(self) -> None:
        async with self._lock:
            if self._unloaded:
                return

            self.model = None
            self._unloaded = True

            gc.collect()

            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()
