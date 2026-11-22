import pytest
from typing import Sequence

from app.memory.embeddings import (
    EmbeddingStrategy,
    EmbeddingService,
    EmbeddingEntry,
    EmbeddingRegistry,
    EmbeddingFactory,
    embedding_registry,
    embeddings_registry,
    hybirdrouter_embed,
)


class MockEmbeddingStrategy:
    """Mock strategy để test Factory và Service mà không phụ thuộc model nặng."""

    def __init__(self, model_name: str = "mock-model", dim: int = 128, **kwargs):
        self.model_name = model_name
        self.dim = dim
        self.kwargs = kwargs

    @property
    def embedding_size(self) -> int:
        return self.dim

    async def encode(self, text: str) -> list[float]:
        return [0.1] * self.dim

    async def encode_batch(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        return [[0.1] * self.dim for _ in texts]


@pytest.mark.asyncio
async def test_embedding_service_methods():
    strategy = MockEmbeddingStrategy(dim=64)
    service = EmbeddingService(strategy=strategy)

    assert service.embedding_size == 64

    # 1. Encode text
    vec = await service.encode("Xin chào AI")
    assert len(vec) == 64
    assert vec[0] == 0.1

    # 2. Encode empty text raises ValueError
    with pytest.raises(ValueError, match="cannot be empty"):
        await service.encode("   ")

    # 3. Encode batch
    batch = await service.encode_batch(["Text 1", "Text 2", "Text 3"], batch_size=2)
    assert len(batch) == 3
    assert len(batch[0]) == 64

    # 4. Encode empty batch returns empty list
    empty_batch = await service.encode_batch([])
    assert empty_batch == []

    # 5. Invalid batch size
    with pytest.raises(ValueError, match="batch_size"):
        await service.encode_batch(["Test"], batch_size=0)


def test_embedding_factory_and_registry():
    # Đăng ký mock provider
    EmbeddingFactory.register_provider("mock", MockEmbeddingStrategy)

    # 1. Tạo instance mới
    svc1 = EmbeddingFactory.create(
        name="test_mock_embed",
        provider="mock",
        model_name="mock-small",
        dim=256,
    )
    assert isinstance(svc1, EmbeddingService)
    assert svc1.embedding_size == 256

    # 2. Kiểm tra Registry
    assert embedding_registry.exists("test_mock_embed") is True
    assert "test_mock_embed" in embedding_registry
    assert "test_mock_embed" in embedding_registry.list_all()

    # Truy cập qua get() và get_service() / indexing
    entry = embedding_registry.get("test_mock_embed")
    assert entry.provider == "mock"
    assert entry.model_name == "mock-small"
    assert entry.service is svc1
    assert embedding_registry.get_service("test_mock_embed") is svc1
    assert embedding_registry["test_mock_embed"] is svc1

    # 3. Gọi lại cùng config -> trả về đúng instance đã cache
    svc1_again = EmbeddingFactory.create(
        name="test_mock_embed",
        provider="mock",
        model_name="mock-small",
        dim=256,
    )
    assert svc1_again is svc1

    # 4. Gọi lại cùng name nhưng khác config -> quăng lỗi ValueError
    with pytest.raises(ValueError, match="already exists with a different configuration"):
        EmbeddingFactory.create(
            name="test_mock_embed",
            provider="mock",
            model_name="mock-large",  # Khác model
            dim=512,
        )

    # 5. Provider không tồn tại
    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        EmbeddingFactory.create(
            name="invalid_embed",
            provider="non_existent_provider",
            model_name="xyz",
        )

    # 6. Đăng ký trùng provider name
    with pytest.raises(ValueError, match="already registered"):
        EmbeddingFactory.register_provider("mock", MockEmbeddingStrategy)


def test_backward_compatibility():
    # Alias
    assert embeddings_registry is embedding_registry
    # Default dim proxy
    assert hybirdrouter_embed.embedding_size == 384

