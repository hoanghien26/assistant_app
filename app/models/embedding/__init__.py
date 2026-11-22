from app.models.embedding.interfaces import EmbeddingStrategy
from app.models.embedding.service import EmbeddingService
from app.models.embedding.config import (
    CohereEmbeddingKwargs,
    OpenAIEmbeddingKwargs,
    GoogleEmbeddingKwargs,
    LocalEmbeddingKwargs,
    EmbeddingConfig,
    list_embedding,
)
from app.models.embedding.factory import (
    EmbeddingEntry,
    EmbeddingRegistry,
    EmbeddingFactory,
    embedding_registry,
)
from app.models.embedding.orchestrator import (
    EmbeddingOrchestrator,
    EmbeddingRegistry as EmbeddingOrchestratorRegistry,
    embedding_orchestrator_registry,
)
from app.models.embedding.strategies.fastembed import FastEmbedStrategy
from app.models.embedding.strategies.sentence_transformer import (
    SentenceTransformerStrategy,
)

# Backward compatibility aliases
embeddings_registry = embedding_registry
FastEmbedService = FastEmbedStrategy
SentenceTransformerEmbedding = SentenceTransformerStrategy


class _LazyHybridRouterEmbed:
    """Proxy lazy cho hybirdrouter_embed để tránh crash khi chưa có runtime instance."""

    @property
    def embedding_size(self) -> int:
        if embedding_registry.exists("hybirdrouter"):
            return embedding_registry.get("hybirdrouter").service.embedding_size
        return 384  # Default dimension cho BAAI/bge-small-en-v1.5


hybirdrouter_embed = _LazyHybridRouterEmbed()

__all__ = [
    "EmbeddingStrategy",
    "EmbeddingService",
    "EmbeddingConfig",
    "list_embedding",
    "CohereEmbeddingKwargs",
    "OpenAIEmbeddingKwargs",
    "GoogleEmbeddingKwargs",
    "LocalEmbeddingKwargs",
    "EmbeddingEntry",
    "EmbeddingRegistry",
    "EmbeddingFactory",
    "embedding_registry",
    "embeddings_registry",
    "EmbeddingOrchestrator",
    "EmbeddingOrchestratorRegistry",
    "embedding_orchestrator_registry",
    "FastEmbedStrategy",
    "SentenceTransformerStrategy",
    "FastEmbedService",
    "SentenceTransformerEmbedding",
    "hybirdrouter_embed",
]
