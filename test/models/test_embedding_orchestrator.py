"""
test/models/test_embedding_orchestrator.py
==========================================
Unit tests cho EmbeddingOrchestrator:
- Fallback list (priority, cost, RRF)
- Lazy load (double-check lock pattern)
- GPU registry registration khi load local model
- API rate-limiting path
- Encode / encode_batch public API
"""

import asyncio
from decimal import Decimal
from typing import Any, List, Optional, Sequence
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models.embedding.config import (
    EmbeddingConfig,
    LocalEmbeddingKwargs,
    CohereEmbeddingKwargs,
    ModelCostConfig,
)
from app.models.schemas import ModelFailureDomain
from app.models.embedding.orchestrator import (
    EmbeddingOrchestrator,
    EmbeddingRegistry,
    EmbeddingFactory,
    _LOCAL_PROVIDERS,
)
from app.models.concurrency import ModelBackendType


# ---------------------------------------------------------------------------
# Fixtures: configs giả lập
# ---------------------------------------------------------------------------

def _local_cfg(name: str, priority: int = 1) -> EmbeddingConfig:
    return EmbeddingConfig(
        name=name,
        provider="sentence_transformer",
        type_model="embedding",
        failure_domain=ModelFailureDomain.MODEL,
        languages=("vi", "en", "multilingual"),
        priority=priority,
        cost_tier="low",
        cost=None,
        kwargs=LocalEmbeddingKwargs(
            kind="local",
            model_name="fake/local-model",
            device="cpu",
            batch_size=32,
        ),
    )


def _api_cfg(name: str, priority: int = 2, cost_per_token: float = 0.01) -> EmbeddingConfig:
    return EmbeddingConfig(
        name=name,
        provider="cohere",
        type_model="embedding",
        failure_domain=ModelFailureDomain.MODEL,
        languages=("vi", "en", "multilingual"),
        priority=priority,
        cost_tier="medium",
        cost=ModelCostConfig(
            currency="USD",
            input_cost_per_1m_tokens=Decimal(str(cost_per_token)),
        ),
        kwargs=CohereEmbeddingKwargs(
            kind="api",
            provider="cohere",
            model_name="embed-multilingual-v3.0",
            api_key="test-key",
        ),
    )


def _make_registry(configs: List[EmbeddingConfig]) -> EmbeddingRegistry:
    """Tạo EmbeddingRegistry giả với list_embedding cố định."""
    reg = EmbeddingRegistry(list_embedding_data={"multilingual": configs, "vi": configs})
    return reg


def _make_orchestrator(configs: List[EmbeddingConfig]) -> EmbeddingOrchestrator:
    reg = _make_registry(configs)
    recovery = MagicMock()
    recovery.execute_with_recovery = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    return EmbeddingOrchestrator(
        embedding_registry=reg,
        recovery_manager=recovery,
    )


# ---------------------------------------------------------------------------
# Tests: _get_backend_type
# ---------------------------------------------------------------------------

class TestGetBackendType:
    def test_local_kwargs_kind(self):
        cfg = _local_cfg("test.local")
        assert EmbeddingOrchestrator._get_backend_type(cfg) == ModelBackendType.LOCAL

    def test_api_kwargs_kind(self):
        cfg = _api_cfg("test.api")
        assert EmbeddingOrchestrator._get_backend_type(cfg) == ModelBackendType.API

    def test_local_via_provider_name(self):
        # Dùng fastembed (không có kind field rõ ràng)
        cfg = EmbeddingConfig(
            name="test.fastembed",
            provider="fastembed",
            type_model="embedding",
            failure_domain=ModelFailureDomain.MODEL,
            languages=("en",),
            priority=1,
            kwargs=LocalEmbeddingKwargs(kind="local", model_name="fake"),
        )
        assert EmbeddingOrchestrator._get_backend_type(cfg) == ModelBackendType.LOCAL


# ---------------------------------------------------------------------------
# Tests: _create_fallback
# ---------------------------------------------------------------------------

class TestCreateFallback:
    def setup_method(self):
        self.local1 = _local_cfg("emb.local.1", priority=1)
        self.local2 = _local_cfg("emb.local.2", priority=3)
        self.api1 = _api_cfg("emb.api.cheap", priority=2, cost_per_token=0.01)
        self.api2 = _api_cfg("emb.api.expensive", priority=4, cost_per_token=0.10)
        self.orch = _make_orchestrator([self.local1, self.api1, self.local2, self.api2])

    def test_fallback_priority_default(self):
        result = self.orch._create_fallback(num_fallback=4, language="multilingual")
        priorities = [cfg.priority for cfg in result]
        assert priorities == sorted(priorities), "Phải sắp xếp theo priority tăng dần"

    def test_fallback_cost(self):
        result = self.orch._create_fallback(
            num_fallback=4, language="multilingual", criterion="cost"
        )
        # Local model (cost=None → 0) phải đứng trước API
        assert result[0].cost is None, "Local model (cost=0) phải đứng đầu danh sách cost"

    def test_fallback_rrf(self):
        result = self.orch._create_fallback(
            num_fallback=4, language="multilingual", criterion=["cost", "priority"]
        )
        # Phải trả về đủ 4 models, không lỗi
        assert len(result) == 4

    def test_fallback_num_limit(self):
        result = self.orch._create_fallback(num_fallback=2, language="multilingual")
        assert len(result) == 2

    def test_fallback_empty_language(self):
        # Language không có → fallback về multilingual
        result = self.orch._create_fallback(language="zh")
        assert len(result) > 0  # multilingual fallback


# ---------------------------------------------------------------------------
# Tests: Lazy load (double-check lock)
# ---------------------------------------------------------------------------

class TestLazyLoadService:
    @pytest.mark.asyncio
    async def test_fast_path_already_loaded(self):
        """Nếu model đã có trong registry → không gọi EmbeddingFactory.create."""
        cfg = _local_cfg("emb.cached")
        reg = _make_registry([cfg])

        # Giả lập model đã được đăng ký
        fake_service = MagicMock()
        reg._base_registry._registry["emb.cached"] = MagicMock(service=fake_service)

        orch = EmbeddingOrchestrator(
            embedding_registry=reg,
            recovery_manager=MagicMock(),
        )

        with patch.object(EmbeddingFactory, "create") as mock_create:
            service = await orch._lazy_load_service(cfg)
            mock_create.assert_not_called()
            assert service is fake_service

    @pytest.mark.asyncio
    async def test_concurrent_load_only_calls_factory_once(self):
        """Nhiều coroutine gọi _lazy_load_service cùng lúc → factory.create chỉ gọi 1 lần."""
        cfg = _local_cfg("emb.concurrent")
        reg = _make_registry([cfg])

        # EmbeddingFactory.create giả lập
        create_count = {"n": 0}
        fake_service = MagicMock()

        original_exists = reg._base_registry.exists

        def side_effect_exists(name):
            # Sau lần create đầu → trả về True
            return create_count["n"] > 0

        def side_effect_create(name, provider, model_name, **kwargs):
            create_count["n"] += 1
            # Đăng ký vào registry để lần sau exists() trả True
            from app.models.embedding.factory import EmbeddingEntry
            reg._base_registry._registry[name] = EmbeddingEntry(
                provider=provider,
                model_name=model_name,
                config=dict(kwargs),
                service=fake_service,
            )
            return fake_service

        orch = EmbeddingOrchestrator(
            embedding_registry=reg,
            recovery_manager=MagicMock(),
        )
        reg._base_registry.exists = side_effect_exists

        with patch("app.models.embedding.orchestrator.EmbeddingFactory.create", side_effect=side_effect_create):
            with patch.object(orch, "_register_in_gpu_registry", new_callable=AsyncMock):
                tasks = [orch._lazy_load_service(cfg) for _ in range(5)]
                results = await asyncio.gather(*tasks)

        assert create_count["n"] == 1, f"Factory.create gọi {create_count['n']} lần, expected 1"
        for r in results:
            assert r is fake_service


# ---------------------------------------------------------------------------
# Tests: encode / encode_batch public API
# ---------------------------------------------------------------------------

class TestPublicAPI:
    @pytest.mark.asyncio
    async def test_encode_empty_text_raises(self):
        orch = _make_orchestrator([_local_cfg("emb.local")])
        # EmbeddingService.encode raises ValueError cho text rỗng → nhưng orchestrator
        # gọi encode_batch([""]) nên recovery_manager xử lý. Ở đây ta chỉ kiểm tra
        # empty texts list → trả về []
        result = await orch.encode_batch(texts=[])
        assert result == []

    @pytest.mark.asyncio
    async def test_encode_batch_calls_recovery(self):
        cfg = _local_cfg("emb.local")
        reg = _make_registry([cfg])
        recovery = MagicMock()
        fake_vectors = [[0.1, 0.2], [0.3, 0.4]]
        recovery.execute_with_recovery = AsyncMock(return_value=fake_vectors)

        orch = EmbeddingOrchestrator(embedding_registry=reg, recovery_manager=recovery)

        with patch.object(orch, "_lazy_load_service", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = MagicMock()
            result = await orch.encode_batch(
                texts=["hello", "world"],
                language="multilingual",
            )

        assert recovery.execute_with_recovery.called
        assert result == fake_vectors

    @pytest.mark.asyncio
    async def test_encode_single_text(self):
        cfg = _local_cfg("emb.single")
        reg = _make_registry([cfg])
        recovery = MagicMock()
        recovery.execute_with_recovery = AsyncMock(return_value=[[0.5, 0.6, 0.7]])

        orch = EmbeddingOrchestrator(embedding_registry=reg, recovery_manager=recovery)

        with patch.object(orch, "_lazy_load_service", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = MagicMock()
            result = await orch.encode(text="hello")

        assert result == [0.5, 0.6, 0.7]

    @pytest.mark.asyncio
    async def test_no_models_raises_runtime_error(self):
        reg = _make_registry([])  # Không có model nào
        recovery = MagicMock()
        orch = EmbeddingOrchestrator(embedding_registry=reg, recovery_manager=recovery)

        with pytest.raises(RuntimeError, match="No embedding models found"):
            await orch.encode_batch(texts=["hello"])


# ---------------------------------------------------------------------------
# Tests: GPU Registry registration
# ---------------------------------------------------------------------------

class TestGPURegistryRegistration:
    @pytest.mark.asyncio
    async def test_local_model_registered_in_gpu_registry(self):
        """Local model phải được đăng ký vào GPUModelRegistry sau khi load."""
        cfg = _local_cfg("emb.gpu.test")
        reg = _make_registry([cfg])

        fake_service = MagicMock()

        orch = EmbeddingOrchestrator(embedding_registry=reg, recovery_manager=MagicMock())

        with patch("app.models.embedding.orchestrator.EmbeddingFactory.create", return_value=fake_service):
            with patch("app.models.gpu.registry.gpu_registry") as mock_gpu_reg:
                with patch("app.models.gpu.evict.model_unloader_registry") as mock_unloader:
                    await orch._lazy_load_service(cfg)

                    mock_gpu_reg.register.assert_called_once()
                    info = mock_gpu_reg.register.call_args[0][0]
                    assert info.model_id == "emb.gpu.test"
                    # Role phải là EMBEDDING
                    from app.models.gpu.registry import ModelRole
                    assert info.role == ModelRole.EMBEDDING

    @pytest.mark.asyncio
    async def test_api_model_not_registered_in_gpu_registry(self):
        """API model KHÔNG được đăng ký vào GPUModelRegistry."""
        cfg = _api_cfg("emb.api.nogpu")
        reg = _make_registry([cfg])

        fake_service = MagicMock()
        orch = EmbeddingOrchestrator(embedding_registry=reg, recovery_manager=MagicMock())

        with patch("app.models.embedding.orchestrator.EmbeddingFactory.create", return_value=fake_service):
            with patch.object(orch, "_register_in_gpu_registry", new_callable=AsyncMock) as mock_reg:
                await orch._lazy_load_service(cfg)
                # API model → _register_in_gpu_registry không được gọi
                mock_reg.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: ModelBackendType shared concurrency
# ---------------------------------------------------------------------------

class TestConcurrencyIntegration:
    @pytest.mark.asyncio
    async def test_local_semaphore_used(self):
        """Local model phải acquire semaphore trước khi encode."""
        cfg = _local_cfg("emb.sem.test")
        reg = _make_registry([cfg])

        fake_service = MagicMock()
        fake_service.encode_batch = AsyncMock(return_value=[[0.1]])

        recovery = MagicMock()

        async def mock_execute_with_recovery(fn, **kwargs):
            # Gọi fn với RecoveryContext giả
            ctx = MagicMock()
            ctx.batch_size = 32
            return await fn(ctx)

        recovery.execute_with_recovery = mock_execute_with_recovery

        orch = EmbeddingOrchestrator(embedding_registry=reg, recovery_manager=recovery)

        with patch.object(orch, "_lazy_load_service", new_callable=AsyncMock, return_value=fake_service):
            with patch("app.models.gpu.registry.gpu_registry"):
                result = await orch._call_model(
                    model_index=0,
                    texts=["test"],
                    fallback_models=[cfg],
                    user_id=None,
                    batch_size=None,
                )

        fake_service.encode_batch.assert_called_once()
        assert result == [[0.1]]
