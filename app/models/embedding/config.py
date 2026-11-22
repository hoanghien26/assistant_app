from decimal import Decimal
from typing import Annotated, Any, Literal, Optional, Tuple, Union

from pydantic import BaseModel, Field, ConfigDict, model_validator

from app.models.schemas import BaseModelConfig, ModelCostConfig, ModelFailureDomain


# ==========================================
# 1. API EMBEDDING KWARGS
# ==========================================

class CohereEmbeddingKwargs(BaseModel):
    """Cấu hình tham số cho Cohere Embed API (v3)."""
    kind: Literal["api"] = "api"
    provider: Literal["cohere"] = "cohere"

    model_name: str = "embed-multilingual-v3.0"
    api_key: str = ""

    input_type: Literal[
        "search_document",
        "search_query",
        "classification",
        "clustering",
    ] = "search_document"
    truncate: Literal["NONE", "START", "END"] = "END"

    timeout: float = 30.0
    max_retries: int = 2


class OpenAIEmbeddingKwargs(BaseModel):
    """Cấu hình tham số cho OpenAI Embedding API."""
    kind: Literal["api"] = "api"
    provider: Literal["openai"] = "openai"

    model_name: str = "text-embedding-3-small"
    api_key: str = ""

    dimensions: Optional[int] = None
    timeout: float = 30.0
    max_retries: int = 2


class GoogleEmbeddingKwargs(BaseModel):
    """Cấu hình tham số cho Google Gemini / Vertex Text Embedding API."""
    kind: Literal["api"] = "api"
    provider: Literal["google"] = "google"

    model_name: str = "text-embedding-004"
    api_key: str = ""

    task_type: Optional[str] = "RETRIEVAL_DOCUMENT"
    output_dimensionality: Optional[int] = None
    timeout: float = 30.0
    max_retries: int = 2


# ==========================================
# 2. LOCAL EMBEDDING KWARGS
# ==========================================

class LocalEmbeddingKwargs(BaseModel):
    """Cấu hình tham số cho các mô hình Embedding chạy Local (PyTorch / ONNX Runtime)."""
    kind: Literal["local"] = "local"

    model_name: str = ""

    device: Literal["cpu", "cuda", "mps"] = "cpu"

    batch_size: int = 32
    use_fp16: bool = True

    normalize_embeddings: bool = True

    max_length: int = 512

    query_prefix: str = ""
    document_prefix: str = ""

    trust_remote_code: bool = False


# ==========================================
# 3. EMBEDDING CONFIG
# ==========================================

class EmbeddingConfig(BaseModelConfig):
    model_config = ConfigDict(frozen=True, extra="ignore")

    # Backend key used by factory: "sentence_transformer", "fastembed", "cohere", "openai", "google"
    provider: str

    priority: int = 1

    # Tên model trong backend cùng loại nhưng khác kiểu (local -> api, api -> local) để fallback
    fallback_model_name: Optional[str] = None

    kwargs: Union[
        CohereEmbeddingKwargs,
        OpenAIEmbeddingKwargs,
        GoogleEmbeddingKwargs,
        LocalEmbeddingKwargs,
    ] = Field(default_factory=lambda: LocalEmbeddingKwargs(model_name=""))

    @model_validator(mode="before")
    @classmethod
    def sync_model_name(cls, data: Any) -> Any:
        """Đồng bộ model_name từ root-level (nếu truyền kiểu cũ) vào kwargs."""
        if isinstance(data, dict):
            top_model_name = data.get("model_name")
            current_kw = data.get("kwargs")
            if top_model_name:
                if current_kw is None:
                    data["kwargs"] = LocalEmbeddingKwargs(model_name=top_model_name)
                elif isinstance(current_kw, dict) and not current_kw.get("model_name"):
                    kw_copy = dict(current_kw)
                    kw_copy["model_name"] = top_model_name
                    data["kwargs"] = kw_copy
                elif isinstance(current_kw, LocalEmbeddingKwargs) and not current_kw.model_name:
                    data["kwargs"] = LocalEmbeddingKwargs(
                        **{**current_kw.model_dump(), "model_name": top_model_name}
                    )
        return data

    @property
    def model_name(self) -> str:
        """Helper lấy model_name bất kể cấu hình là local hay API."""
        return getattr(self.kwargs, "model_name", "")

    @property
    def device(self) -> str | None:
        """Helper lấy device nếu là local embedding."""
        return getattr(self.kwargs, "device", None)

    @property
    def batch_size(self) -> int | None:
        """Helper lấy batch_size nếu là local embedding."""
        return getattr(self.kwargs, "batch_size", None)


# ==========================================
# 4. DANH SÁCH MÔ HÌNH EMBEDDING (LIST EMBEDDING)
# ==========================================

list_embedding: dict[str, list[EmbeddingConfig]] = {

    # ==========================================
    # VIETNAMESE
    # ==========================================
    "vi": [
        # 1. Local Primary: BAAI/bge-m3 (SentenceTransformer)
        EmbeddingConfig(
            name="embedding.vi.local.bge_m3",
            provider="sentence_transformer",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=1,
            fallback_model_name="embedding.vi.api.cohere_multilingual",
            cost_tier="low",
            cost=None,  # Local model không tốn chi phí gọi API
            kwargs=LocalEmbeddingKwargs(
                kind="local",
                model_name="BAAI/bge-m3",
                device="cuda",
                batch_size=32,
                use_fp16=True,
                normalize_embeddings=True,
                max_length=512,
                query_prefix="",
                document_prefix="",
            ),
        ),

        # 2. Local Fallback: vinai/phobert-base-v2 (SentenceTransformer)
        EmbeddingConfig(
            name="embedding.vi.local.phobert",
            provider="sentence_transformer",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi",),
            priority=2,
            fallback_model_name="embedding.vi.api.openai_small",
            cost_tier="low",
            cost=None,
            kwargs=LocalEmbeddingKwargs(
                kind="local",
                model_name="vinai/phobert-base-v2",
                device="cuda",
                batch_size=32,
                use_fp16=True,
                normalize_embeddings=True,
                max_length=256,
            ),
        ),

        # 3. API Alternative: Cohere embed-multilingual-v3.0
        EmbeddingConfig(
            name="embedding.vi.api.cohere_multilingual",
            provider="cohere",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=3,
            fallback_model_name="embedding.vi.local.bge_m3",
            cost_tier="medium",
            cost=ModelCostConfig(
                currency="USD",
                input_cost_per_1m_tokens=Decimal("0.10"),
                cost_per_1k_documents=Decimal("0.005"),
            ),
            kwargs=CohereEmbeddingKwargs(
                kind="api",
                provider="cohere",
                model_name="embed-multilingual-v3.0",
                api_key="COHERE_API_KEY",
                input_type="search_document",
                truncate="END",
                timeout=30.0,
                max_retries=2,
            ),
        ),

        # 4. API Secondary: OpenAI text-embedding-3-small
        EmbeddingConfig(
            name="embedding.vi.api.openai_small",
            provider="openai",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=4,
            fallback_model_name="embedding.vi.local.bge_m3",
            cost_tier="low",
            cost=ModelCostConfig(
                currency="USD",
                input_cost_per_1m_tokens=Decimal("0.02"),
                cost_per_1k_documents=Decimal("0.001"),
            ),
            kwargs=OpenAIEmbeddingKwargs(
                kind="api",
                provider="openai",
                model_name="text-embedding-3-small",
                api_key="OPENAI_API_KEY",
                dimensions=1536,
                timeout=30.0,
                max_retries=2,
            ),
        ),
    ],

    # ==========================================
    # ENGLISH
    # ==========================================
    "en": [
        # 1. Local Primary: BAAI/bge-small-en-v1.5 (FastEmbed - ONNX CPU/GPU siêu nhanh)
        EmbeddingConfig(
            name="embedding.en.local.bge_small",
            provider="fastembed",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("en",),
            priority=1,
            fallback_model_name="embedding.en.api.openai_small",
            cost_tier="low",
            cost=None,
            kwargs=LocalEmbeddingKwargs(
                kind="local",
                model_name="BAAI/bge-small-en-v1.5",
                device="cpu",
                batch_size=64,
                normalize_embeddings=True,
                max_length=512,
            ),
        ),

        # 2. Local Fallback: sentence-transformers/all-MiniLM-L6-v2 (SentenceTransformer)
        EmbeddingConfig(
            name="embedding.en.local.minilm",
            provider="sentence_transformer",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("en",),
            priority=2,
            fallback_model_name="embedding.en.api.cohere_english",
            cost_tier="low",
            cost=None,
            kwargs=LocalEmbeddingKwargs(
                kind="local",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                device="cuda",
                batch_size=32,
                use_fp16=True,
                normalize_embeddings=True,
                max_length=256,
            ),
        ),

        # 3. API Primary: OpenAI text-embedding-3-small
        EmbeddingConfig(
            name="embedding.en.api.openai_small",
            provider="openai",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("en", "multilingual"),
            priority=3,
            fallback_model_name="embedding.en.local.bge_small",
            cost_tier="low",
            cost=ModelCostConfig(
                currency="USD",
                input_cost_per_1m_tokens=Decimal("0.02"),
                cost_per_1k_documents=Decimal("0.001"),
            ),
            kwargs=OpenAIEmbeddingKwargs(
                kind="api",
                provider="openai",
                model_name="text-embedding-3-small",
                api_key="OPENAI_API_KEY",
                dimensions=1536,
                timeout=30.0,
                max_retries=2,
            ),
        ),

        # 4. API Secondary: Cohere embed-english-v3.0
        EmbeddingConfig(
            name="embedding.en.api.cohere_english",
            provider="cohere",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("en",),
            priority=4,
            fallback_model_name="embedding.en.local.bge_small",
            cost_tier="medium",
            cost=ModelCostConfig(
                currency="USD",
                input_cost_per_1m_tokens=Decimal("0.10"),
                cost_per_1k_documents=Decimal("0.005"),
            ),
            kwargs=CohereEmbeddingKwargs(
                kind="api",
                provider="cohere",
                model_name="embed-english-v3.0",
                api_key="COHERE_API_KEY",
                input_type="search_document",
                truncate="END",
                timeout=30.0,
                max_retries=2,
            ),
        ),
    ],

    # ==========================================
    # MULTILINGUAL
    # ==========================================
    "multilingual": [
        # 1. Local Primary: BAAI/bge-m3 (SentenceTransformer - 100+ ngôn ngữ)
        EmbeddingConfig(
            name="embedding.multilingual.local.bge_m3",
            provider="sentence_transformer",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=1,
            fallback_model_name="embedding.multilingual.api.cohere_multilingual",
            cost_tier="low",
            cost=None,
            kwargs=LocalEmbeddingKwargs(
                kind="local",
                model_name="BAAI/bge-m3",
                device="cuda",
                batch_size=32,
                use_fp16=True,
                normalize_embeddings=True,
                max_length=512,
            ),
        ),

        # 2. Local Fallback: intfloat/multilingual-e5-base (SentenceTransformer)
        EmbeddingConfig(
            name="embedding.multilingual.local.multilingual_e5",
            provider="sentence_transformer",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=2,
            fallback_model_name="embedding.multilingual.api.openai_large",
            cost_tier="low",
            cost=None,
            kwargs=LocalEmbeddingKwargs(
                kind="local",
                model_name="intfloat/multilingual-e5-base",
                device="cuda",
                batch_size=32,
                use_fp16=True,
                normalize_embeddings=True,
                max_length=512,
                query_prefix="query: ",
                document_prefix="passage: ",
            ),
        ),

        # 3. API High Quality: Cohere embed-multilingual-v3.0
        EmbeddingConfig(
            name="embedding.multilingual.api.cohere_multilingual",
            provider="cohere",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=3,
            fallback_model_name="embedding.multilingual.local.bge_m3",
            cost_tier="medium",
            cost=ModelCostConfig(
                currency="USD",
                input_cost_per_1m_tokens=Decimal("0.10"),
                cost_per_1k_documents=Decimal("0.005"),
            ),
            kwargs=CohereEmbeddingKwargs(
                kind="api",
                provider="cohere",
                model_name="embed-multilingual-v3.0",
                api_key="COHERE_API_KEY",
                input_type="search_document",
                truncate="END",
                timeout=30.0,
                max_retries=2,
            ),
        ),

        # 4. API High Dimension: OpenAI text-embedding-3-large
        EmbeddingConfig(
            name="embedding.multilingual.api.openai_large",
            provider="openai",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=4,
            fallback_model_name="embedding.multilingual.local.bge_m3",
            cost_tier="medium",
            cost=ModelCostConfig(
                currency="USD",
                input_cost_per_1m_tokens=Decimal("0.13"),
                cost_per_1k_documents=Decimal("0.0065"),
            ),
            kwargs=OpenAIEmbeddingKwargs(
                kind="api",
                provider="openai",
                model_name="text-embedding-3-large",
                api_key="OPENAI_API_KEY",
                dimensions=3072,
                timeout=30.0,
                max_retries=2,
            ),
        ),

        # 5. API Cost-effective: Google text-embedding-004
        EmbeddingConfig(
            name="embedding.multilingual.api.google_text",
            provider="google",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=5,
            fallback_model_name="embedding.multilingual.local.bge_m3",
            cost_tier="low",
            cost=ModelCostConfig(
                currency="USD",
                input_cost_per_1m_tokens=Decimal("0.025"),
                cost_per_1k_documents=Decimal("0.00125"),
            ),
            kwargs=GoogleEmbeddingKwargs(
                kind="api",
                provider="google",
                model_name="text-embedding-004",
                api_key="GOOGLE_API_KEY",
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=768,
                timeout=30.0,
                max_retries=2,
            ),
        ),
    ],
}


__all__ = [
    "CohereEmbeddingKwargs",
    "OpenAIEmbeddingKwargs",
    "GoogleEmbeddingKwargs",
    "LocalEmbeddingKwargs",
    "EmbeddingConfig",
    "list_embedding",
]
