# backward-compat: re-export từ app.models.embedding.factory
from app.models.embedding.factory import (
    EmbeddingEntry,
    EmbeddingRegistry,
    EmbeddingFactory,
    embedding_registry,
)

__all__ = [
    "EmbeddingEntry",
    "EmbeddingRegistry",
    "EmbeddingFactory",
    "embedding_registry",
]
