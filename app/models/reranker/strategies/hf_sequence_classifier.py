import asyncio
import gc
from typing import Any, Sequence
try:
    import torch
except ImportError:
    torch = None

from app.knowledge.schemas import RetrivedDocument


class HFSequenceClassifierStrategy:

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        max_length: int = 1024,
        batch_size: int = 16,
        use_fp16: bool = True,
        trust_remote_code: bool = False,
        positive_label_id: int = 1,
        **kwargs: Any,
    ):
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
        except ImportError as e:
            raise ImportError(
                "Package 'transformers' is required for HFSequenceClassifierStrategy."
            ) from e

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )
        )

        dtype = (
            torch.float16
            if use_fp16 and self.device.type == "cuda"
            else torch.float32
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )

        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                model_name,
                torch_dtype=dtype,
                trust_remote_code=trust_remote_code,
            )
            .to(self.device)
            .eval()
        )

        self.max_length = max_length
        self.batch_size = batch_size
        self.positive_label_id = positive_label_id

        # Synchronize score() and unload()
        self._lock = asyncio.Lock()
        self._unloaded = False

    async def score(
        self,
        query: str,
        documents: Sequence[RetrivedDocument],
    ) -> list[float]:
        async with self._lock:
            if self._unloaded or self.model is None:
                raise RuntimeError("Model has been unloaded")

            all_scores = []

            for start in range(
                0,
                len(documents),
                self.batch_size,
            ):
                batch = documents[
                    start:start + self.batch_size
                ]

                pairs = [
                    (query, document.text)
                    for document in batch
                ]

                inputs = await asyncio.to_thread(
                    self.tokenizer,
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

                inputs = {
                    key: value.to(self.device)
                    for key, value in inputs.items()
                }

                # Keep inference inside the lock
                with torch.inference_mode():
                    logits = self.model(**inputs).logits

                if logits.ndim == 1 or logits.shape[-1] == 1:
                    scores = logits.reshape(-1)
                else:
                    if not (
                        0 <= self.positive_label_id
                        < logits.shape[-1]
                    ):
                        raise ValueError(
                            "positive_label_id is out of range"
                        )

                    scores = logits[:, self.positive_label_id]

                all_scores.extend(
                    scores.float().cpu().tolist()
                )

            return all_scores

    async def unload(self) -> None:
        async with self._lock:
            if self._unloaded:
                return

            self.model = None
            self.tokenizer = None
            self._unloaded = True

            gc.collect()

            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()
