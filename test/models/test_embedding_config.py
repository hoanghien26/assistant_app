from decimal import Decimal
import pytest

from app.models.embedding.config import (
    CohereEmbeddingKwargs,
    GoogleEmbeddingKwargs,
    LocalEmbeddingKwargs,
    OpenAIEmbeddingKwargs,
    EmbeddingConfig,
    list_embedding,
)
from app.models.schemas import ModelCostConfig, ModelFailureDomain


class TestEmbeddingConfigStructure:

    def test_local_embedding_kwargs_properties(self):
        kw = LocalEmbeddingKwargs(
            model_name="BAAI/bge-m3",
            device="cuda",
            batch_size=16,
            use_fp16=True,
            normalize_embeddings=True,
            query_prefix="query: ",
            document_prefix="passage: ",
        )
        assert kw.kind == "local"
        assert kw.model_name == "BAAI/bge-m3"
        assert kw.device == "cuda"
        assert kw.batch_size == 16
        assert kw.query_prefix == "query: "
        assert kw.document_prefix == "passage: "

    def test_api_embedding_kwargs_classes(self):
        # Cohere
        cohere_kw = CohereEmbeddingKwargs(
            model_name="embed-multilingual-v3.0",
            api_key="cohere-key",
            input_type="search_document",
        )
        assert cohere_kw.kind == "api"
        assert cohere_kw.provider == "cohere"
        assert cohere_kw.model_name == "embed-multilingual-v3.0"

        # OpenAI
        openai_kw = OpenAIEmbeddingKwargs(
            model_name="text-embedding-3-small",
            api_key="openai-key",
            dimensions=1536,
        )
        assert openai_kw.kind == "api"
        assert openai_kw.provider == "openai"
        assert openai_kw.dimensions == 1536

        # Google
        google_kw = GoogleEmbeddingKwargs(
            model_name="text-embedding-004",
            api_key="google-key",
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768,
        )
        assert google_kw.kind == "api"
        assert google_kw.provider == "google"
        assert google_kw.output_dimensionality == 768

    def test_embedding_config_helper_properties(self):
        cfg_local = EmbeddingConfig(
            name="embedding.vi.local.bge_m3",
            provider="sentence_transformer",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            priority=1,
            fallback_model_name="embedding.vi.api.cohere_multilingual",
            kwargs=LocalEmbeddingKwargs(
                model_name="BAAI/bge-m3",
                device="cuda",
                batch_size=32,
            ),
        )
        assert cfg_local.model_name == "BAAI/bge-m3"
        assert cfg_local.device == "cuda"
        assert cfg_local.batch_size == 32
        assert cfg_local.fallback_model_name == "embedding.vi.api.cohere_multilingual"
        assert cfg_local.cost is None

        cfg_api = EmbeddingConfig(
            name="embedding.vi.api.cohere_multilingual",
            provider="cohere",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            priority=2,
            fallback_model_name="embedding.vi.local.bge_m3",
            cost_tier="medium",
            cost=ModelCostConfig(
                currency="USD",
                input_cost_per_1m_tokens=Decimal("0.10"),
            ),
            kwargs=CohereEmbeddingKwargs(
                model_name="embed-multilingual-v3.0",
                api_key="COHERE_KEY",
            ),
        )
        assert cfg_api.model_name == "embed-multilingual-v3.0"
        assert cfg_api.device is None
        assert cfg_api.batch_size is None
        assert cfg_api.fallback_model_name == "embedding.vi.local.bge_m3"
        assert cfg_api.cost.input_cost_per_1m_tokens == Decimal("0.10")


class TestListEmbeddingVerification:

    def test_all_required_languages_present(self):
        assert "vi" in list_embedding
        assert "en" in list_embedding
        assert "multilingual" in list_embedding

    def test_priority_ordering_in_each_language(self):
        for lang, configs in list_embedding.items():
            priorities = [c.priority for c in configs]
            assert priorities == sorted(priorities), f"Ngôn ngữ '{lang}' không được sắp xếp theo priority tăng dần"

    def test_fallback_model_name_cross_linking(self):
        """Đảm bảo mọi model có fallback_model_name hợp lệ trỏ chéo (local -> api, api -> local)."""
        all_model_names = {
            c.name: c for configs in list_embedding.values() for c in configs
        }

        for lang, configs in list_embedding.items():
            for c in configs:
                assert c.fallback_model_name is not None, f"Model '{c.name}' thiếu fallback_model_name"
                assert c.fallback_model_name in all_model_names, (
                    f"Model '{c.name}' có fallback '{c.fallback_model_name}' không tồn tại trong list_embedding"
                )

                target_model = all_model_names[c.fallback_model_name]
                # Kiểm tra khác kiểu (local -> api hoặc api -> local)
                current_kind = c.kwargs.kind
                target_kind = target_model.kwargs.kind
                assert current_kind != target_kind, (
                    f"Model '{c.name}' ({current_kind}) fallback sang '{target_model.name}' ({target_kind}) cùng loại"
                )

    def test_api_models_have_explicit_cost(self):
        """Mô hình API phải có ModelCostConfig với chi phí rõ ràng, mô hình local không có cost."""
        for lang, configs in list_embedding.items():
            for c in configs:
                if c.kwargs.kind == "api":
                    assert c.cost is not None, f"Model API '{c.name}' không có cấu hình cost"
                    assert isinstance(c.cost, ModelCostConfig)
                    assert c.cost.input_cost_per_1m_tokens is not None
                    assert c.cost.input_cost_per_1m_tokens > Decimal("0")
                else:
                    assert c.cost is None, f"Model Local '{c.name}' không nên có cost"

    def test_naming_convention(self):
        """Kiểm tra quy ước đặt tên: embedding.<lang>.<kind>.<name>."""
        for lang, configs in list_embedding.items():
            for c in configs:
                parts = c.name.split(".")
                assert len(parts) == 4, f"Tên '{c.name}' không đúng định dạng 4 phần dot notation"
                assert parts[0] == "embedding"
                assert parts[1] == lang
                assert parts[2] in ("local", "api")
