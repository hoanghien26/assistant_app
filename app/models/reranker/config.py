
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, Field, ConfigDict, model_validator

from app.models.schemas import BaseModelConfig, ModelFailureDomain


# ==========================================
# COHERE API
# ==========================================

class CohereAPIRerankerKwargs(BaseModel):
    kind: Literal["api"] = "api"

    model_name: str
    api_key: str = ""

    top_n: int | None = None
    max_tokens_per_doc: int = 4096

    relevant_spans: bool = False

    timeout: float = 30.0
    max_retries: int = 2


# Backward-compatibility wrappers & aliases
SpecificAPIRerankerKwargs = CohereAPIRerankerKwargs
CohereRerankerKwargs = CohereAPIRerankerKwargs


class APIRerankerKwargs(BaseModel):
    """Wrapper cho backward compatibility nếu code cũ khởi tạo APIRerankerKwargs."""
    kind: Literal["api"] = "api"
    config: CohereAPIRerankerKwargs


# ==========================================
# LOCAL RERANKER
# ==========================================

class LocalRerankerKwargs(BaseModel):
    kind: Literal["local"] = "local"

    model_name: str = ""

    device: Literal["cpu", "cuda", "mps"] = "cpu"

    batch_size: int = 16
    use_fp16: bool = True
    max_length: int = 512


# ==========================================
# RERANKER CONFIG
# ==========================================

class RerankerConfig(BaseModelConfig):
    model_config = ConfigDict(frozen=True, extra="ignore")

    # Backend key used by factory: "cross_encoder", "hf_classifier", "cohere"
    provider: str

    priority: int = 1

    kwargs: Annotated[
        Union[
            CohereAPIRerankerKwargs,
            LocalRerankerKwargs,
        ],
        Field(discriminator="kind"),
    ] = Field(default_factory=lambda: LocalRerankerKwargs(model_name=""))

    @model_validator(mode="before")
    @classmethod
    def sync_model_name_and_legacy_kwargs(cls, data: Any) -> Any:
        """Đồng bộ model_name từ root-level và unwrap APIRerankerKwargs legacy nếu có."""
        if isinstance(data, dict):
            kw = data.get("kwargs")
            # Tự động unwrap APIRerankerKwargs legacy (nếu truyền config lồng)
            if isinstance(kw, dict) and "config" in kw:
                inner_cfg = kw["config"]
                if isinstance(inner_cfg, dict):
                    data["kwargs"] = CohereAPIRerankerKwargs(**inner_cfg)
                elif hasattr(inner_cfg, "model_dump"):
                    data["kwargs"] = CohereAPIRerankerKwargs(**inner_cfg.model_dump())
            elif isinstance(kw, APIRerankerKwargs):
                data["kwargs"] = kw.config

            top_model_name = data.get("model_name")
            current_kw = data.get("kwargs")
            if top_model_name:
                if current_kw is None:
                    data["kwargs"] = LocalRerankerKwargs(model_name=top_model_name)
                elif isinstance(current_kw, dict) and not current_kw.get("model_name"):
                    kw_copy = dict(current_kw)
                    kw_copy["model_name"] = top_model_name
                    data["kwargs"] = kw_copy
                elif isinstance(current_kw, LocalRerankerKwargs) and not current_kw.model_name:
                    data["kwargs"] = LocalRerankerKwargs(
                        **{**current_kw.model_dump(), "model_name": top_model_name}
                    )
        return data
# phân tích model validator(xem có cần thiết không)
    @property
    def model_name(self) -> str:
        """Helper lấy model_name bất kể cấu hình là local hay API."""
        return getattr(self.kwargs, "model_name", "")

    @property
    def device(self) -> str | None:
        """Helper lấy device nếu là local reranker."""
        return getattr(self.kwargs, "device", None)

    @property
    def batch_size(self) -> int | None:
        """Helper lấy batch_size nếu là local reranker."""
        return getattr(self.kwargs, "batch_size", None)


list_reranking: dict[str, list[RerankerConfig]] = {

    # ==========================================
    # VIETNAMESE
    # ==========================================
    "vi": [
        RerankerConfig(
            name="reranker.vi.primary",
            provider="hf_classifier",
            type_model="reranker",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi",),
            priority=1,
            cost_tier="low",
            cost=None,
            kwargs=LocalRerankerKwargs(
                kind="local",
                model_name="AITeamVN/Vietnamese_Reranker",
                device="cuda",
                batch_size=16,
                use_fp16=True,
                max_length=512,
            ),
        ),

        RerankerConfig(
            name="reranker.vi.multilingual",
            provider="cross_encoder",
            type_model="reranker",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=2,
            cost_tier="medium",
            cost=None,
            kwargs=LocalRerankerKwargs(
                kind="local",
                model_name="BAAI/bge-reranker-v2-m3",
                device="cuda",
                batch_size=16,
                use_fp16=True,
                max_length=512,
            ),
        ),

        RerankerConfig(
            name="reranker.vi.fallback",
            provider="cross_encoder",
            type_model="reranker",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=3,
            cost_tier="medium",
            cost=None,
            kwargs=LocalRerankerKwargs(
                kind="local",
                model_name="Alibaba-NLP/gte-multilingual-reranker-base",
                device="cuda",
                batch_size=16,
                use_fp16=True,
                max_length=512,
            ),
        ),

        RerankerConfig(
            name="reranker.vi.cohere",
            provider="cohere",
            type_model="reranker",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=4,
            cost_tier="medium",
            cost=None,
            kwargs=CohereAPIRerankerKwargs(
                model_name="rerank-v5.0-fast",
                api_key="COHERE_API_KEY",
                top_n=10,
                max_tokens_per_doc=4096,
                timeout=30,
                max_retries=2,
            ),
        ),
    ],

    # ==========================================
    # ENGLISH
    # ==========================================
    "en": [
        RerankerConfig(
            name="reranker.en.primary",
            provider="cross_encoder",
            type_model="reranker",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("en",),
            priority=1,
            cost_tier="low",
            cost=None,
            kwargs=LocalRerankerKwargs(
                kind="local",
                model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
                device="cuda",
                batch_size=16,
                use_fp16=True,
                max_length=512,
            ),
        ),

        RerankerConfig(
            name="reranker.en.multilingual",
            provider="cross_encoder",
            type_model="reranker",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=2,
            cost_tier="medium",
            cost=None,
            kwargs=LocalRerankerKwargs(
                kind="local",
                model_name="BAAI/bge-reranker-v2-m3",
                device="cuda",
                batch_size=16,
                use_fp16=True,
                max_length=512,
            ),
        ),

        RerankerConfig(
            name="reranker.en.cohere",
            provider="cohere",
            type_model="reranker",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("en", "multilingual"),
            priority=3,
            cost_tier="medium",
            cost=None,
            kwargs=CohereAPIRerankerKwargs(
                model_name="rerank-v5.0-fast",
                api_key="COHERE_API_KEY",
                top_n=10,
                max_tokens_per_doc=4096,
                timeout=30,
                max_retries=2,
            ),
        ),
    ],

    # ==========================================
    # MULTILINGUAL
    # ==========================================
    "multilingual": [
        RerankerConfig(
            name="reranker.multilingual.primary",
            provider="cross_encoder",
            type_model="reranker",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=1,
            cost_tier="medium",
            cost=None,
            kwargs=LocalRerankerKwargs(
                kind="local",
                model_name="BAAI/bge-reranker-v2-m3",
                device="cuda",
                batch_size=16,
                use_fp16=True,
                max_length=512,
            ),
        ),

        RerankerConfig(
            name="reranker.multilingual.fallback",
            provider="cross_encoder",
            type_model="reranker",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=2,
            cost_tier="medium",
            cost=None,
            kwargs=LocalRerankerKwargs(
                kind="local",
                model_name="Alibaba-NLP/gte-multilingual-reranker-base",
                device="cuda",
                batch_size=16,
                use_fp16=True,
                max_length=512,
            ),
        ),

        RerankerConfig(
            name="reranker.multilingual.cohere",
            provider="cohere",
            type_model="reranker",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("vi", "en", "multilingual"),
            priority=3,
            cost_tier="medium",
            cost=None,
            kwargs=CohereAPIRerankerKwargs(
                model_name="rerank-v5.0-fast",
                api_key="COHERE_API_KEY",
                top_n=10,
                max_tokens_per_doc=4096,
                timeout=30,
                max_retries=2,
            ),
        ),
    ],
}


__all__ = [
    "CohereAPIRerankerKwargs",
    "CohereRerankerKwargs",
    "APIRerankerKwargs",
    "LocalRerankerKwargs",
    "RerankerConfig",
    "list_reranking",
]
