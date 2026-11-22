import asyncio
import pytest
from app.models.embedding import (
    EmbeddingFactory,
    EmbeddingService,
    EmbeddingStrategy,
    embedding_registry,
)


class MockSlowEmbeddingStrategy:
    """Mock strategy mô phỏng việc load model tốn thời gian."""

    def __init__(self, model_name: str, delay: float = 0.05, **kwargs):
        self.model_name = model_name
        self.delay = delay
        self.load_count = 0

    @property
    def embedding_size(self) -> int:
        return 128

    async def encode(self, text: str) -> list[float]:
        return [0.1] * 128

    async def encode_batch(self, texts, batch_size=32):
        return [[0.1] * 128 for _ in texts]


@pytest.mark.asyncio
async def test_embedding_factory_concurrency():
    EmbeddingFactory.register_provider("mock_slow", MockSlowEmbeddingStrategy)

    # 1. Chạy nhiều coroutine đồng thời cùng get_or_create 1 model
    tasks = [
        EmbeddingFactory.get_or_create(
            name="test_concurrent_model",
            provider="mock_slow",
            model_name="slow-v1",
        )
        for _ in range(10)
    ]

    results = await asyncio.gather(*tasks)

    # Tất cả kết quả trả về phải là CÙNG 1 INSTANCE service duy nhất (không bị tạo lại 10 lần)
    first_service = results[0]
    for service in results[1:]:
        assert service is first_service

    assert embedding_registry.exists("test_concurrent_model")


@pytest.mark.asyncio
async def test_embedding_create_safe():
    svc = await EmbeddingFactory.create_safe(
        name="test_safe_model",
        provider="mock_slow",
        model_name="slow-v1",
    )
    assert isinstance(svc, EmbeddingService)
    assert embedding_registry.exists("test_safe_model")
