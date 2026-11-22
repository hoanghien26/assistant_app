"""
app/models/embedding/orchestrator.py
=====================================
Orchestrator quản lý embedding với:
1. Fallback thông minh theo cost / priority / RRF(cost + priority)
2. Phân biệt local vs API: semaphore cho local (tránh VRAM OOM), rate-limit cho API (tránh 429)
3. Lazy load thread-safe: per-model asyncio.Lock (double-check pattern)
4. Tích hợp sâu ModelRecoveryManager: fn nhận RecoveryContext, batch_size scale-down khi OOM
5. GPU Registry + ModelUnloaderRegistry: đăng ký/hủy khi load/unload local model
"""

import asyncio
import dataclasses
import logging
import time
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Dict, List, Literal, Optional, Union

try:
    import torch
except ImportError:
    torch = None

from app.models.embedding.config import EmbeddingConfig, list_embedding
from app.models.embedding.service import EmbeddingService
from app.core.recovery.model_recovery.model_recovery import (
    ModelRecoveryManager,
    RecoveryContext,
    model_recovery_manager,
)
from app.models.concurrency import ModelBackendType, _ModelConcurrencyManager, _ModelLoader

logger = logging.getLogger(__name__)


# Provider được coi là local (inference tại máy)
_LOCAL_PROVIDERS: frozenset = frozenset({
    "sentence_transformer",
    "fastembed",
})


# =============================================================================
# EMBEDDING FACTORY (hỗ trợ cả local lẫn API providers)
# =============================================================================

class EmbeddingFactory:
    """
    Factory khởi tạo EmbeddingService theo provider.
    Hỗ trợ: sentence_transformer, fastembed, cohere, openai, google.
    """

    _registry: Dict[str, type] = {}

    @classmethod
    def _get_strategy_class(cls, provider_key: str):
        """Lazy-import strategy class theo provider."""
        if provider_key in cls._registry:
            return cls._registry[provider_key]

        if provider_key == "sentence_transformer":
            from app.models.embedding.strategies.sentence_transformer import SentenceTransformerStrategy
            cls._registry[provider_key] = SentenceTransformerStrategy
        elif provider_key == "fastembed":
            from app.models.embedding.strategies.fastembed import FastEmbedStrategy
            cls._registry[provider_key] = FastEmbedStrategy
        elif provider_key == "cohere":
            from app.models.embedding.strategies.cohere import CohereEmbeddingStrategy
            cls._registry[provider_key] = CohereEmbeddingStrategy
        elif provider_key == "openai":
            from app.models.embedding.strategies.openai import OpenAIEmbeddingStrategy
            cls._registry[provider_key] = OpenAIEmbeddingStrategy
        elif provider_key == "google":
            from app.models.embedding.strategies.google import GoogleEmbeddingStrategy
            cls._registry[provider_key] = GoogleEmbeddingStrategy
        else:
            raise ValueError(
                f"Unsupported embedding provider: '{provider_key}'. "
                f"Available: sentence_transformer, fastembed, cohere, openai, google"
            )

        return cls._registry[provider_key]

    @classmethod
    def create(
        cls,
        name: str,
        provider: str,
        model_name: str,
        **kwargs: Any,
    ) -> EmbeddingService:
        """Tạo EmbeddingService. Không thread-safe — dùng qua _lazy_load_service."""
        from app.models.embedding.factory import embedding_registry, EmbeddingEntry

        provider_key = provider.lower()
        strategy_class = cls._get_strategy_class(provider_key)

        config = dict(kwargs)

        # Fast-path: instance đã tồn tại
        if embedding_registry.exists(name):
            entry = embedding_registry.get(name)
            if (
                entry.provider == provider_key
                and entry.model_name == model_name
                and entry.config == config
            ):
                return entry.service
            raise ValueError(
                f"Embedding '{name}' already exists with a different configuration."
            )

        # Khởi tạo strategy (sẽ load model — blocking với local)
        strategy = strategy_class(model_name=model_name, **kwargs)

        # Bọc ngoài service
        service = EmbeddingService(strategy=strategy)

        entry = EmbeddingEntry(
            provider=provider_key,
            model_name=model_name,
            config=config,
            service=service,
        )
        embedding_registry.register(name, entry)

        return service

    @classmethod
    def register_provider(cls, provider_name: str, provider_class: type) -> None:
        key = provider_name.lower()
        if key in cls._registry:
            raise ValueError(f"Provider '{key}' already registered")
        cls._registry[key] = provider_class


# =============================================================================
# EMBEDDING REGISTRY (quản lý configs + instances)
# =============================================================================

class EmbeddingRegistry:
    """
    Registry tập trung quản lý:
    - EmbeddingEntry (instance EmbeddingService đã load) — delegate sang factory registry
    - list_embedding (danh sách config theo ngôn ngữ)
    - Utility: get_by_priority, get_by_cost, get_config
    """

    def __init__(
        self,
        list_embedding_data: Optional[Dict[str, List[EmbeddingConfig]]] = None,
        idle_timeout: float = 600.0,
        max_ttl: float = 3600.0,
    ):
        from app.models.embedding.factory import embedding_registry as _base_registry
        self._base_registry = _base_registry  # delegate CRUD cho EmbeddingEntry
        self.list_embedding = (
            list_embedding_data if list_embedding_data is not None else list_embedding
        )
        self.idle_timeout = idle_timeout
        self.max_ttl = max_ttl

    # -- Delegate sang base registry --

    def exists(self, name: str) -> bool:
        return self._base_registry.exists(name)

    def get(self, name: str):
        return self._base_registry.get(name)

    def get_service(self, name: str) -> EmbeddingService:
        return self._base_registry.get_service(name)

    # -- Config lookups --

    def get_config(
        self,
        model_name: str,
        language: Optional[str] = None,
    ) -> EmbeddingConfig:
        """Tìm EmbeddingConfig theo tên model (và tuỳ chọn theo ngôn ngữ)."""
        if language is not None:
            bucket = self.list_embedding.get(language, [])
            for cfg in bucket:
                if cfg.name == model_name:
                    return cfg
        else:
            for bucket in self.list_embedding.values():
                for cfg in bucket:
                    if cfg.name == model_name:
                        return cfg
        raise ValueError(f"Embedding model '{model_name}' not found in list_embedding")

    def get_embedding_by_priority(self, language: str) -> List[EmbeddingConfig]:
        """Danh sách config được sắp xếp theo priority (thấp = ưu tiên cao)."""
        lang = language.lower()
        configs = self.list_embedding.get(lang, self.list_embedding.get("multilingual", []))
        return sorted(configs, key=lambda x: x.priority)

    def get_embedding_by_cost(self, language: str) -> List[EmbeddingConfig]:
        """Danh sách config được sắp xếp theo chi phí (thấp → cao, local = 0 cost)."""
        lang = language.lower()
        configs = self.list_embedding.get(lang, self.list_embedding.get("multilingual", []))
        cost_tier_weight = {"low": 1.0, "medium": 2.0, "high": 3.0}

        def _cost_key(cfg: EmbeddingConfig) -> float:
            # Local model: chi phí 0
            if getattr(cfg, "cost", None) is None:
                return 0.0
            cost_obj = cfg.cost
            for attr in ("cost_per_call", "input_cost_per_1m_tokens", "cost_per_1k_documents", "cost_per_second"):
                val = getattr(cost_obj, attr, None)
                if val is not None:
                    return float(val)
            tier = getattr(cfg, "cost_tier", "medium")
            return cost_tier_weight.get(tier, 2.0)

        return sorted(configs, key=_cost_key)


# Singleton registry (được dùng bởi orchestrator)
embedding_orchestrator_registry = EmbeddingRegistry()


# =============================================================================
# REDESIGNED EmbeddingOrchestrator
# =============================================================================

class EmbeddingOrchestrator:
    """
    Orchestrator quản lý embedding với các cải tiến:

    1. **Fallback thông minh**: RRF(cost, priority) hoặc đơn tiêu chí.
    2. **Phân biệt local vs API**: Semaphore cho local (tránh VRAM OOM),
       rate-limit cho API (tránh 429).
    3. **Lazy load thread-safe**: Per-model asyncio.Lock đảm bảo chỉ load 1 lần
       dù nhiều coroutine gửi request đồng thời.
    4. **Tích hợp ModelRecoveryManager**: fn nhận RecoveryContext,
       batch_size từ ctx áp dụng khi OOM → CHANGE_PARAMS.
    5. **GPU Registry**: đăng ký local model sau khi load, hủy đăng ký khi unload.
    """

    FallbackCriterion = Literal["cost", "priority"]

    def __init__(
        self,
        embedding_registry: Optional[EmbeddingRegistry] = None,
        recovery_manager: Optional[ModelRecoveryManager] = None,
        local_max_concurrent: int = 1,
        api_min_interval_seconds: float = 0.05,
    ):
        """
        Args:
            embedding_registry: Registry chứa configs và instances.
            recovery_manager: Recovery manager, dùng singleton mặc định nếu None.
            local_max_concurrent: Số request tối đa đồng thời cho mỗi local model.
            api_min_interval_seconds: Khoảng cách tối thiểu giữa các API call cùng model.
        """
        self.embedding_registry = embedding_registry or embedding_orchestrator_registry
        self.recovery_manager = recovery_manager or model_recovery_manager
        self.local_max_concurrent = local_max_concurrent
        self.api_min_interval_seconds = api_min_interval_seconds

    # ------------------------------------------------------------------
    # HELPERS
    # ------------------------------------------------------------------

    @staticmethod
    def _get_backend_type(config: EmbeddingConfig) -> ModelBackendType:
        """Phân loại local vs API dựa trên kwargs.kind hoặc provider name."""
        kwargs = getattr(config, "kwargs", None)
        kind = getattr(kwargs, "kind", None)
        if kind == "local":
            return ModelBackendType.LOCAL
        elif kind == "api":
            return ModelBackendType.API

        # Fallback theo provider name
        return (
            ModelBackendType.LOCAL
            if getattr(config, "provider", "").lower() in _LOCAL_PROVIDERS
            else ModelBackendType.API
        )

    @staticmethod
    def _get_device(config: EmbeddingConfig) -> Optional[str]:
        """Trích xuất device từ config nếu có (chỉ local model mới có)."""
        if hasattr(config, "device") and config.device is not None:
            return config.device
        kwargs = getattr(config, "kwargs", None)
        if kwargs is None:
            return None
        if hasattr(kwargs, "device"):
            return getattr(kwargs, "device")
        if isinstance(kwargs, dict):
            return kwargs.get("device")
        return None

    @staticmethod
    def _get_default_batch_size(config: EmbeddingConfig) -> Optional[int]:
        """Trích xuất default batch_size từ config nếu có."""
        if hasattr(config, "batch_size") and config.batch_size is not None:
            return config.batch_size
        kwargs = getattr(config, "kwargs", None)
        if kwargs is None:
            return None
        if hasattr(kwargs, "batch_size"):
            return getattr(kwargs, "batch_size")
        if isinstance(kwargs, dict):
            return kwargs.get("batch_size")
        return None

    # ------------------------------------------------------------------
    # FALLBACK LIST BUILDER
    # ------------------------------------------------------------------

    def _create_fallback(
        self,
        num_fallback: int = 3,
        language: str = "multilingual",
        criterion=None,
        rrf_k: int = 60,
    ) -> List[EmbeddingConfig]:
        """
        Tạo danh sách model fallback theo tiêu chí:
        - None / 'priority': sắp xếp theo priority (thấp → cao).
        - 'cost': sắp xếp theo chi phí (thấp → cao, local model = 0 cost).
        - ['cost', 'priority']: kết hợp bằng Reciprocal Rank Fusion (RRF).
        """
        if criterion is None or criterion == "priority":
            return self.embedding_registry.get_embedding_by_priority(language)[:num_fallback]

        if criterion == "cost":
            return self.embedding_registry.get_embedding_by_cost(language)[:num_fallback]

        is_sequence = isinstance(criterion, (list, tuple, set)) or (
            isinstance(criterion, Sequence) and not isinstance(criterion, str)
        )
        if is_sequence:
            criterion_set = set(criterion)
            has_cost = "cost" in criterion_set
            has_priority = "priority" in criterion_set

            if has_cost and has_priority:
                by_priority = self.embedding_registry.get_embedding_by_priority(language)
                by_cost = self.embedding_registry.get_embedding_by_cost(language)

                rrf_scores: Dict[str, float] = defaultdict(float)
                config_map: Dict[str, EmbeddingConfig] = {}

                for rank, cfg in enumerate(by_priority, start=1):
                    config_map[cfg.name] = cfg
                    rrf_scores[cfg.name] += 1.0 / (rrf_k + rank)

                for rank, cfg in enumerate(by_cost, start=1):
                    config_map[cfg.name] = cfg
                    rrf_scores[cfg.name] += 1.0 / (rrf_k + rank)

                fused_configs = sorted(
                    config_map.values(),
                    key=lambda cfg: rrf_scores[cfg.name],
                    reverse=True,
                )
                return fused_configs[:num_fallback]

            if has_cost:
                return self.embedding_registry.get_embedding_by_cost(language)[:num_fallback]
            if has_priority:
                return self.embedding_registry.get_embedding_by_priority(language)[:num_fallback]

        return self.embedding_registry.get_embedding_by_priority(language)[:num_fallback]

    # ------------------------------------------------------------------
    # LAZY MODEL LOADER
    # ------------------------------------------------------------------

    async def _lazy_load_service(self, config: EmbeddingConfig) -> EmbeddingService:
        """
        Lấy hoặc tạo EmbeddingService cho config đã cho.
        Dùng per-model asyncio.Lock để tránh tạo nhiều instances khi concurrent.
        Sau khi load local model → đăng ký vào GPU Registry.
        """
        # Fast-path: đã có trong registry
        if self.embedding_registry.exists(config.name):
            return self.embedding_registry.get_service(config.name)

        # Slow-path: cần tạo mới — chỉ cho 1 coroutine làm việc này
        load_lock = await _ModelLoader.get_per_model_lock(config.name)
        async with load_lock:
            # Double-check sau khi acquire lock
            if self.embedding_registry.exists(config.name):
                return self.embedding_registry.get_service(config.name)

            logger.info(f"[EmbeddingOrchestrator] Loading model '{config.name}' (lazy)...")

            kwargs = getattr(config, "kwargs", None)
            model_name = getattr(config, "model_name", None) or getattr(kwargs, "model_name", None)

            kwargs_dict: Dict[str, Any] = {}
            if kwargs is not None:
                if hasattr(kwargs, "model_dump"):
                    kwargs_dict = kwargs.model_dump()
                elif hasattr(kwargs, "__dataclass_fields__"):
                    kwargs_dict = dataclasses.asdict(kwargs)
                elif isinstance(kwargs, dict):
                    kwargs_dict = dict(kwargs)
                else:
                    try:
                        kwargs_dict = dict(kwargs)
                    except TypeError:
                        kwargs_dict = vars(kwargs) if hasattr(kwargs, "__dict__") else {}

            # Loại bỏ các key quản lý để tránh lỗi duplicate argument
            kwargs_dict.pop("kind", None)
            kwargs_dict.pop("provider", None)
            extracted_model_name = kwargs_dict.pop("model_name", None)
            final_model_name = model_name or extracted_model_name or config.name

            backend = self._get_backend_type(config)

            # Đo VRAM trước khi load (chỉ local model trên cuda)
            vram_before = 0
            if backend == ModelBackendType.LOCAL and torch is not None and torch.cuda.is_available():
                try:
                    vram_before = torch.cuda.memory_allocated()
                except Exception:
                    pass

            service = EmbeddingFactory.create(
                name=config.name,
                provider=config.provider,
                model_name=final_model_name,
                **kwargs_dict,
            )

            # Đăng ký vào GPU Registry nếu là local model
            if backend == ModelBackendType.LOCAL:
                await self._register_in_gpu_registry(config, service, vram_before)

            logger.info(f"[EmbeddingOrchestrator] Model '{config.name}' loaded successfully.")
            return service

    async def _register_in_gpu_registry(
        self,
        config: EmbeddingConfig,
        service: EmbeddingService,
        vram_before: int,
    ) -> None:
        """Đăng ký local model vào GPUModelRegistry và ModelUnloaderRegistry."""
        try:
            from app.models.gpu.registry import gpu_registry, GPUModelInfo, ModelRole, ModelState
            from app.models.gpu.evict import model_unloader_registry

            device = self._get_device(config) or "cpu"

            # Ước tính VRAM sử dụng
            vram_used = 0
            if torch is not None and torch.cuda.is_available() and device.startswith("cuda"):
                try:
                    vram_used = max(0, torch.cuda.memory_allocated() - vram_before)
                except Exception:
                    vram_used = 0

            priority = getattr(config, "priority", 0)

            info = GPUModelInfo(
                model_id=config.name,
                role=ModelRole.EMBEDDING,
                device=device,
                vram_bytes=vram_used,
                state=ModelState.IDLE,
                ref_count=0,
                instance_count=1,
                last_used_at=time.time(),
                priority=priority,
            )
            gpu_registry.register(info)

            # Đăng ký unloader để evict có thể unload
            model_unloader_registry.register(config.name, service)

            logger.debug(
                f"[EmbeddingOrchestrator] Registered '{config.name}' in GPU registry "
                f"(device={device}, vram={vram_used // 1024 // 1024}MB)"
            )
        except Exception as e:
            # Không để lỗi GPU registry phá vỡ luồng chính
            logger.warning(
                f"[EmbeddingOrchestrator] Could not register '{config.name}' in GPU registry: {e}"
            )

    # ------------------------------------------------------------------
    # INTERNAL: gọi 1 model với recovery
    # ------------------------------------------------------------------

    async def _call_model(
        self,
        model_index: int,
        texts: Sequence[str],
        fallback_models: List[EmbeddingConfig],
        user_id: Optional[str],
        batch_size: Optional[int],
        initial_ctx: Optional[RecoveryContext] = None,
    ) -> List[List[float]]:
        """
        Thực thi embedding với model tại vị trí `model_index` trong danh sách fallback.
        Tích hợp đầy đủ với ModelRecoveryManager:
        - fn nhận ctx: áp dụng batch_size từ ctx (khi OOM → CHANGE_PARAMS)
        - Semaphore cho local model (tránh VRAM OOM khi concurrent)
        - Rate-limit cho API model (tránh 429)
        - evict_fn / empty_cache_fn để FREE_RESOURCES khi OOM VRAM
        - fallback_fn: đệ quy sang model tiếp theo
        """
        if model_index >= len(fallback_models):
            raise RuntimeError("All fallback embedding models exhausted")

        config = fallback_models[model_index]
        backend = self._get_backend_type(config)
        device = self._get_device(config)
        default_bs = batch_size or self._get_default_batch_size(config) or 32

        # Lazy load (thread-safe, với GPU registration)
        service = await self._lazy_load_service(config)

        logger.info(
            f"[EmbeddingOrchestrator] Calling model '{config.name}' "
            f"(backend={backend.value}, index={model_index}/{len(fallback_models)-1})"
        )

        # fn nhận RecoveryContext — áp dụng batch_size từ ctx khi OOM giảm batch
        async def fn(ctx: RecoveryContext) -> List[List[float]]:
            effective_bs = ctx.batch_size if ctx.batch_size else default_bs

            if backend == ModelBackendType.LOCAL:
                # Semaphore đảm bảo tối đa N request đồng thời trên local model
                sem = await _ModelConcurrencyManager.acquire_local(
                    config.name, self.local_max_concurrent
                )
                async with sem:
                    # Cập nhật GPU registry khi đang dùng
                    try:
                        from app.models.gpu.registry import gpu_registry
                        async with gpu_registry.use_model(config.name):
                            return await service.encode_batch(list(texts), batch_size=effective_bs)
                    except Exception:
                        # Nếu chưa đăng ký GPU registry (CPU mode), fallback trực tiếp
                        return await service.encode_batch(list(texts), batch_size=effective_bs)
            else:
                # Rate-limit: đảm bảo min interval giữa các call liên tiếp
                await _ModelConcurrencyManager.throttle_api(
                    config.name, self.api_min_interval_seconds
                )
                return await service.encode_batch(list(texts), batch_size=effective_bs)

        # fallback_fn: chuyển sang model tiếp theo với RecoveryContext hiện tại
        async def fallback_fn(ctx: RecoveryContext) -> List[List[float]]:
            return await self._call_model(
                model_index=model_index + 1,
                texts=texts,
                fallback_models=fallback_models,
                user_id=user_id,
                batch_size=batch_size,
                initial_ctx=ctx,
            )

        # Evict functions cho GPU — chỉ có ý nghĩa với local model
        async def evict_fn() -> None:
            try:
                from app.models.gpu.evict import evict_models, select_eviction_targets
                targets = select_eviction_targets(device or "cuda:0")
                await evict_models(targets)
            except Exception:
                logger.debug("[EmbeddingOrchestrator] evict_fn failed", exc_info=True)

        async def empty_cache_fn() -> None:
            try:
                from app.models.gpu.evict import empty_cache
                await empty_cache(device or "cuda:0")
            except Exception:
                logger.debug("[EmbeddingOrchestrator] empty_cache_fn failed", exc_info=True)

        # Khởi tạo RecoveryContext
        init_ctx = initial_ctx or RecoveryContext(batch_size=default_bs)

        return await self.recovery_manager.execute_with_recovery(
            fn=fn,
            model=config,
            user_id=user_id,
            has_fallback=(model_index < len(fallback_models) - 1),
            fallback_fn=fallback_fn,
            evict_fn=evict_fn if backend == ModelBackendType.LOCAL else None,
            empty_cache_fn=empty_cache_fn if backend == ModelBackendType.LOCAL else None,
            initial_ctx=init_ctx,
            current_model_id=config.name,
            device=device,
        )

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------

    async def encode(
        self,
        text: str,
        user_id: Optional[str] = None,
        language: str = "multilingual",
        criterion=None,
        num_fallback: int = 3,
    ) -> List[float]:
        """
        Encode một văn bản thành vector embedding với fallback tự động.

        Args:
            text: Văn bản cần encode.
            user_id: ID người dùng (dùng cho circuit breaker).
            language: Ngôn ngữ để lọc model phù hợp.
            criterion: Tiêu chí sắp xếp fallback ('priority', 'cost', hoặc list cả hai).
            num_fallback: Số model tối đa trong danh sách fallback.

        Returns:
            Vector embedding (list[float]).
        """
        results = await self.encode_batch(
            texts=[text],
            user_id=user_id,
            language=language,
            criterion=criterion,
            num_fallback=num_fallback,
        )
        return results[0]

    async def encode_batch(
        self,
        texts: Sequence[str],
        user_id: Optional[str] = None,
        language: str = "multilingual",
        criterion=None,
        num_fallback: int = 3,
        batch_size: Optional[int] = None,
    ) -> List[List[float]]:
        """
        Encode batch văn bản thành vector embedding với fallback tự động.

        Args:
            texts: Danh sách văn bản cần encode.
            user_id: ID người dùng (dùng cho circuit breaker).
            language: Ngôn ngữ để lọc model phù hợp.
            criterion: Tiêu chí sắp xếp fallback ('priority', 'cost', hoặc list cả hai).
            num_fallback: Số model tối đa trong danh sách fallback.
            batch_size: Kích thước batch override (nếu None, dùng default từ config).

        Returns:
            Danh sách vector embedding.
        """
        if not texts:
            return []

        fallback_models = self._create_fallback(
            num_fallback=num_fallback,
            language=language,
            criterion=criterion,
        )

        if not fallback_models:
            raise RuntimeError(
                f"[EmbeddingOrchestrator] No embedding models found for language '{language}'. "
                "Cannot encode without at least one model."
            )

        return await self._call_model(
            model_index=0,
            texts=texts,
            fallback_models=fallback_models,
            user_id=user_id,
            batch_size=batch_size,
        )


__all__ = [
    "EmbeddingFactory",
    "EmbeddingRegistry",
    "embedding_orchestrator_registry",
    "EmbeddingOrchestrator",
]
