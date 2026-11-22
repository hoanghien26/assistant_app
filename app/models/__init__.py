"""
Central model management hub.
Import từ đây để truy cập tất cả models (LLM, Embedding, Reranker, GPU management).
"""
from app.models.schemas import BaseModelConfig, ModelFailureDomain


def get_llm_factory():
    from app.models.llm.factory import LLMFactory
    return LLMFactory


def get_embedding_factory():
    from app.models.embedding.factory import EmbeddingFactory
    return EmbeddingFactory


def get_reranker_orchestrator():
    from app.models.reranker.orchestrator import RerankOrchestrtor
    return RerankOrchestrtor


def get_gpu_registry():
    from app.models.gpu.registry import gpu_registry
    return gpu_registry


def __getattr__(name: str):
    if name == "LLMFactory":
        from app.models.llm.factory import LLMFactory
        return LLMFactory
    if name == "EmbeddingFactory":
        from app.models.embedding.factory import EmbeddingFactory
        return EmbeddingFactory
    if name == "RerankOrchestrtor":
        from app.models.reranker.orchestrator import RerankOrchestrtor
        return RerankOrchestrtor
    if name == "gpu_registry":
        from app.models.gpu.registry import gpu_registry
        return gpu_registry
    if name in ("LLM_ROUTER", "GEMINI_2_5_FLASH"):
        from app.models.llm.factory import LLM_ROUTER, GEMINI_2_5_FLASH
        return LLM_ROUTER if name == "LLM_ROUTER" else GEMINI_2_5_FLASH
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BaseModelConfig",
    "ModelFailureDomain",
    "get_llm_factory",
    "get_embedding_factory",
    "get_reranker_orchestrator",
    "get_gpu_registry",
    "LLMFactory",
    "EmbeddingFactory",
    "RerankOrchestrtor",
    "gpu_registry",
]
