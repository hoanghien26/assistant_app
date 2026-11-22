import asyncio
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
import gc
import logging
import time
from typing import Any, List, Literal, Optional, Tuple, Union
try:
    import torch
except ImportError:
    torch = None

from app.models.reranker.service import RerankingService
from app.models.reranker.config import list_reranking, RerankerConfig
from app.knowledge.schemas import RetrivedDocument, RankedDocument
from app.core.recovery.model_recovery.model_recovery import (
    ModelRecoveryManager,
    RecoveryContext,
    model_recovery_manager,
)
from app.models.concurrency import ModelBackendType, _ModelConcurrencyManager, _ModelLoader

logger = logging.getLogger(__name__)


class RerankingFactory:
    _registry = {}

    @classmethod
    def create(
        cls,
        name: str,
        provider: str,
        model_name: str,
        **kwargs: Any,
    ) -> RerankingService:
        provider_key = provider.lower()
        strategy_class = cls._registry.get(provider_key)

        if strategy_class is None:
            if provider_key == "cross_encoder":
                try:
                    from app.models.reranker.strategies.cross_encoder import (
                        CrossEncoderStrategy,
                    )
                    strategy_class = CrossEncoderStrategy
                    cls._registry["cross_encoder"] = CrossEncoderStrategy
                except ModuleNotFoundError as err:
                    raise ImportError(f"Cannot load CrossEncoderStrategy: {err}") from err
            elif provider_key in ("hf_classifier", "hf_sequence_classifier"):
                try:
                    from app.models.reranker.strategies.hf_sequence_classifier import (
                        HFSequenceClassifierStrategy,
                    )
                    strategy_class = HFSequenceClassifierStrategy
                    cls._registry[provider_key] = HFSequenceClassifierStrategy
                except ModuleNotFoundError as err:
                    raise ImportError(f"Cannot load HFSequenceClassifierStrategy: {err}") from err
            elif provider_key in ("cohere", "cohere_api"):
                try:
                    from app.models.reranker.strategies.cohere import (
                        CohereRerankerStrategy,
                    )
                    strategy_class = CohereRerankerStrategy
                    cls._registry[provider_key] = CohereRerankerStrategy
                except ModuleNotFoundError as err:
                    raise ImportError(f"Cannot load CohereRerankerStrategy: {err}") from err

        if strategy_class is None:
            raise ValueError(
                f"Unsupported reranker provider: {provider}. "
                f"Available providers: {list(cls._registry)}"
            )

        config = dict(kwargs)

        # Kiểm tra instance đã tồn tại
        if reranking_registry.exists(name):
            entry = reranking_registry.get(name)

            # Cùng provider, model và config
            if (
                entry.provider == provider_key
                and entry.model_name == model_name
                and entry.config == config
            ):
                return entry.service

            raise ValueError(
                f"Reranker '{name}' already exists with a different configuration."
            )

        # Khởi tạo Strategy
        strategy = strategy_class(
            model_name=model_name,
            **kwargs,
        )

        # Khởi tạo Service
        service = RerankingService(strategy=strategy)

        # Đăng ký instance
        entry = RerankerEntry(
            provider=provider_key,
            model_name=model_name,
            config=config,
            service=service,
        )

        reranking_registry.register(name, entry)

        return service

    @classmethod
    def register_provider(
        cls,
        provider_name: str,
        provider_class: type,
    ) -> None:
        key = provider_name.lower()

        if key in cls._registry:
            raise ValueError(f"Provider '{key}' already registered")

        cls._registry[key] = provider_class


@dataclass
class RerankerEntry:
    provider: str
    model_name: str
    config: dict[str, Any]
    service: RerankingService
    loaded_at: float = field(default_factory=time.monotonic)
    last_active_at: float = field(default_factory=time.monotonic)

    def touch(self) -> None:
        """Cập nhật thời điểm hoạt động gần nhất."""
        self.last_active_at = time.monotonic()

    @property
    def uptime(self) -> float:
        """Tổng thời gian model đã nằm trong RAM (giây)."""
        return time.monotonic() - self.loaded_at

    @property
    def idle_time(self) -> float:
        """Thời gian model nằm không kể từ lần dùng cuối (giây)."""
        return time.monotonic() - self.last_active_at


class RerankingRegistry:
    def __init__(
        self,
        list_reranking_data: Optional[dict[str, list[RerankerConfig]]] = None,
        idle_timeout: float = 600.0,
        max_ttl: float = 3600.0,
    ):
        self._registry: dict[str, RerankerEntry] = {}
        self.list_reranking = (
            list_reranking_data
            if list_reranking_data is not None
            else list_reranking
        )
        self.idle_timeout = idle_timeout
        self.max_ttl = max_ttl

    def register(
        self,
        name: str,
        entry: RerankerEntry,
    ) -> None:
        if name in self._registry:
            raise ValueError(f"Reranker '{name}' already registered")

        self._registry[name] = entry

    def get(self, name: str) -> RerankerEntry:
        try:
            return self._registry[name]
        except KeyError:
            raise ValueError(f"Reranker '{name}' not registered") from None
        # chưa có thì tạo một model mới và trả về kết quả
    def exists(self, name: str) -> bool:
        return name in self._registry

    def get_reranker_by_priority(self, language: str) -> list[RerankerConfig]:
        language = language.lower()
        configs = self.list_reranking.get(
            language,
            self.list_reranking.get("multilingual", []),
        )
        return sorted(configs, key=lambda x: x.priority)

    def get_reranker_by_cost(self, language: str) -> list[RerankerConfig]:
        language = language.lower()
        configs = self.list_reranking.get(
            language,
            self.list_reranking.get("multilingual", []),
        )
        cost_tier_weight = {"low": 1.0, "medium": 2.0, "high": 3.0}

        def _cost_key(cfg: RerankerConfig) -> float:
            if getattr(cfg, "cost", None) is not None:
                cost_obj = cfg.cost
                for attr in ("cost_per_call", "cost_per_1k_documents", "cost_per_second"):
                    val = getattr(cost_obj, attr, None)
                    if val is not None:
                        return float(val)
            tier = getattr(cfg, "cost_tier", "medium")
            return cost_tier_weight.get(tier, 2.0)

        return sorted(configs, key=_cost_key)

    async def cleanup_idle_models(self) -> None:
        """Dọn các model nhàn rỗi quá lâu."""
        expired_keys = [
            key for key, entry in self._registry.items()
            if entry.idle_time > self.idle_timeout
        ]
        for key in expired_keys:
            await self._registry[key].service.unload()
            del self._registry[key]

    async def evict_idle_models(self, target_device: str = "cuda:0"):
        """Xóa các model đã quá hạn TTL hoặc nhàn rỗi quá lâu."""
        now = time.monotonic()

        expired_ttl = [
            key for key, entry in self._registry.items()
            if now - entry.loaded_at > self.max_ttl
        ]
        expired_idle = [
            key for key, entry in self._registry.items()
            if entry.idle_time > self.idle_timeout
        ]
        to_evict = set(expired_ttl) | set(expired_idle)

        if not to_evict:
            return

        evicted_count = 0

        # Nếu đang chạy trên GPU, force move về CPU trước khi unload
        if target_device.lower().startswith("cuda"):
            for key in to_evict:
                entry = self._registry[key]
                if torch is not None and hasattr(entry.service._strategy, "device"):
                    entry.service._strategy.device = torch.device("cpu")

            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Unload lần lượt
        for key in to_evict:
            try:
                await self._registry[key].service.unload()
                del self._registry[key]
                evicted_count += 1
            except Exception as e:
                logger.warning(
                    "Error unloading model '%s': %s",
                    key,
                    e,
                    exc_info=True,
                )

        logger.info(
            "Evicted %d model(s) (TTL/idle). Registry size: %d",
            evicted_count,
            len(self._registry),
        )


reranking_registry = RerankingRegistry()


# =============================================================================
# Re-export từ app.models.concurrency để backward compat
# =============================================================================
# ModelBackendType, _ModelConcurrencyManager, _ModelLoader đã được import ở trên


# =============================================================================
# REDESIGNED RerankOrchestrtor
# =============================================================================

# Tập hợp provider được coi là local (inference tại máy)
_LOCAL_PROVIDERS: frozenset[str] = frozenset({
    "cross_encoder",
    "hf_classifier",
    "hf_sequence_classifier",
    "sentence_transformer",
})


class RerankOrchestrtor:
    """
    Orchestrator quản lý reranker với các cải tiến:

    1. **Fallback thông minh**: RRF(cost, priority) hoặc đơn tiêu chí.
    2. **Phân biệt local vs API**: Áp dụng semaphore cho local (tránh VRAM OOM),
       rate-limit cho API (tránh 429).
    3. **Lazy load thread-safe**: Per-model asyncio.Lock đảm bảo chỉ load 1 lần
       dù nhiều coroutine gửi request đồng thời.
    4. **Tích hợp sâu với ModelRecoveryManager**: fn nhận RecoveryContext,
       batch_size từ ctx được áp dụng khi OOM → CHANGE_PARAMS, evict_fn/empty_cache_fn
       được truyền đầy đủ để FREE_RESOURCES.
    5. **Backward compat**: Giữ alias `excute = execute`.
    """

    FallbackCriterion = Literal["cost", "priority"]

    def __init__(
        self,
        reranking_registry: Optional["RerankingRegistry"] = None,
        recovery_manager: Optional[ModelRecoveryManager] = None,
        local_max_concurrent: int = 1,
        api_min_interval_seconds: float = 0.05,
    ):
        """
        Args:
            reranking_registry: Registry chứa các reranker đã đăng ký.
            recovery_manager: Recovery manager, dùng singleton mặc định nếu None.
            local_max_concurrent: Số request tối đa đồng thời cho mỗi local model.
                                  Mặc định 1 (sequential) để tránh VRAM OOM.
            api_min_interval_seconds: Khoảng cách tối thiểu (giây) giữa các call API
                                      liên tiếp cùng model. Mặc định 50ms.
        """
        self.reranking_registry = reranking_registry or globals()["reranking_registry"]
        self.recovery_manager = recovery_manager or model_recovery_manager
        self.local_max_concurrent = local_max_concurrent
        self.api_min_interval_seconds = api_min_interval_seconds

    # ------------------------------------------------------------------
    # HELPERS
    # ------------------------------------------------------------------

    @staticmethod
    def _get_backend_type(config: RerankerConfig) -> ModelBackendType:
        """Phân loại local vs API dựa trên kwargs.kind hoặc provider name."""
        kwargs = getattr(config, "kwargs", None)
        kind = getattr(kwargs, "kind", None)
        if kind == "local":
            return ModelBackendType.LOCAL
        elif kind == "api":
            return ModelBackendType.API

        # Fallback theo provider
        return (
            ModelBackendType.LOCAL
            if getattr(config, "provider", "").lower() in _LOCAL_PROVIDERS
            else ModelBackendType.API
        )

    @staticmethod
    def _get_device(config: RerankerConfig) -> Optional[str]:
        """Trích xuất device từ config nếu có."""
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
    def _get_default_batch_size(config: RerankerConfig) -> Optional[int]:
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
        criterion: Optional[Union[FallbackCriterion, Sequence[FallbackCriterion]]] = None,
        rrf_k: int = 60,
    ) -> list[RerankerConfig]:
        """
        Tạo danh sách model fallback theo tiêu chí:
        - None / 'priority': sắp xếp theo priority (cao → thấp).
        - 'cost': sắp xếp theo chi phí (thấp → cao).
        - ['cost', 'priority']: kết hợp bằng Reciprocal Rank Fusion (RRF).
        """
        if criterion is None or criterion == "priority":
            return self.reranking_registry.get_reranker_by_priority(language)[:num_fallback]

        if criterion == "cost":
            return self.reranking_registry.get_reranker_by_cost(language)[:num_fallback]

        is_sequence = isinstance(criterion, (list, tuple, set)) or (
            isinstance(criterion, Sequence) and not isinstance(criterion, str)
        )
        if is_sequence:
            criterion_set = set(criterion)
            has_cost = "cost" in criterion_set
            has_priority = "priority" in criterion_set

            if has_cost and has_priority:
                by_priority = self.reranking_registry.get_reranker_by_priority(language)
                by_cost = self.reranking_registry.get_reranker_by_cost(language)

                rrf_scores: Dict[str, float] = defaultdict(float)
                config_map: Dict[str, RerankerConfig] = {}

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
                return self.reranking_registry.get_reranker_by_cost(language)[:num_fallback]
            if has_priority:
                return self.reranking_registry.get_reranker_by_priority(language)[:num_fallback]

        return self.reranking_registry.get_reranker_by_priority(language)[:num_fallback]

    # ------------------------------------------------------------------
    # LAZY MODEL LOADER
    # ------------------------------------------------------------------

    async def _lazy_load_service(self, config: RerankerConfig) -> RerankingService:
        """
        Lấy hoặc tạo RerankingService cho config đã cho.
        Dùng per-model asyncio.Lock để tránh tạo nhiều instances khi concurrent.
        """
        # Fast-path: đã có trong registry
        if self.reranking_registry.exists(config.name):
            return self.reranking_registry.get(config.name).service

        # Slow-path: cần tạo mới — chỉ cho 1 coroutine làm việc này
        load_lock = await _ModelLoader.get_per_model_lock(config.name)
        async with load_lock:
            # Double-check sau khi acquire lock
            if self.reranking_registry.exists(config.name):
                return self.reranking_registry.get(config.name).service

            logger.info(f"[RerankOrchestrator] Loading model '{config.name}' (lazy)...")
            kwargs = getattr(config, "kwargs", None)
            model_name = getattr(config, "model_name", None) or getattr(kwargs, "model_name", None)

            kwargs_dict: Dict[str, Any] = {}
            if kwargs is not None:
                # Nếu là APIRerankerKwargs (chứa config con): unwrap config
                if getattr(kwargs, "kind", None) == "api" and hasattr(kwargs, "config"):
                    inner = kwargs.config
                    model_name = model_name or getattr(inner, "model_name", None)
                    if hasattr(inner, "model_dump"):
                        kwargs_dict = inner.model_dump()
                    elif isinstance(inner, dict):
                        kwargs_dict = dict(inner)
                    else:
                        kwargs_dict = vars(inner) if hasattr(inner, "__dict__") else {}
                elif hasattr(kwargs, "model_dump"):
                    kwargs_dict = kwargs.model_dump()
                elif hasattr(kwargs, "__dataclass_fields__"):
                    import dataclasses
                    kwargs_dict = dataclasses.asdict(kwargs)
                elif isinstance(kwargs, dict):
                    kwargs_dict = dict(kwargs)
                else:
                    try:
                        kwargs_dict = dict(kwargs)
                    except TypeError:
                        kwargs_dict = vars(kwargs) if hasattr(kwargs, "__dict__") else {}

            # Loại bỏ các key quản lý để tránh lỗi duplicate argument khi truyền vào factory
            kwargs_dict.pop("kind", None)
            kwargs_dict.pop("provider", None)
            extracted_model_name = kwargs_dict.pop("model_name", None)
            final_model_name = model_name or extracted_model_name or config.name

            service = RerankingFactory.create(
                name=config.name,
                provider=config.provider,
                model_name=final_model_name,
                **kwargs_dict,
            )
            logger.info(f"[RerankOrchestrator] Model '{config.name}' loaded successfully.")
            return service

    # ------------------------------------------------------------------
    # INTERNAL: gọi 1 model với recovery
    # ------------------------------------------------------------------

    async def _call_model(
        self,
        model_index: int,
        query: str,
        documents: Sequence[Any],
        top_k: int,
        user_id: Optional[str],
        fallback_models: list[RerankerConfig],
        initial_ctx: Optional[RecoveryContext] = None,
    ) -> list[Any]:
        """
        Thực thi rerank với model tại vị trí `model_index` trong danh sách fallback.
        Tích hợp đầy đủ với ModelRecoveryManager:
        - fn nhận ctx: áp dụng batch_size từ ctx (khi OOM → CHANGE_PARAMS)
        - Semaphore cho local model (tránh VRAM OOM khi concurrent)
        - Rate-limit cho API model (tránh 429)
        - evict_fn / empty_cache_fn để FREE_RESOURCES khi OOM VRAM
        - fallback_fn: đệ quy sang model tiếp theo
        """
        if model_index >= len(fallback_models):
            raise RuntimeError("All fallback reranker models exhausted")

        config = fallback_models[model_index]
        backend = self._get_backend_type(config)
        device = self._get_device(config)
        default_bs = self._get_default_batch_size(config)

        # Lazy load (thread-safe)
        service = await self._lazy_load_service(config)

        logger.info(
            f"[RerankOrchestrator] Calling model '{config.name}' "
            f"(backend={backend.value}, index={model_index}/{len(fallback_models)-1})"
        )

        # fn nhận RecoveryContext — áp dụng batch_size từ ctx khi OOM giảm batch
        async def fn(ctx: RecoveryContext) -> list[Any]:
            # Lấy batch_size từ ctx (đã scale down nếu OOM) hoặc default
            effective_bs = ctx.batch_size if ctx.batch_size else default_bs

            if backend == ModelBackendType.LOCAL:
                # Semaphore đảm bảo tối đa N request đồng thời trên local model
                sem = await _ModelConcurrencyManager.acquire_local(
                    config.name, self.local_max_concurrent
                )
                async with sem:
                    return await service.arerank(
                        query=query,
                        documents=documents,
                        top_k=top_k,
                    )
            else:
                # Rate-limit: đảm bảo min interval giữa các call liên tiếp
                await _ModelConcurrencyManager.throttle_api(
                    config.name, self.api_min_interval_seconds
                )
                return await service.arerank(
                    query=query,
                    documents=documents,
                    top_k=top_k,
                )

        # fallback_fn: chuyển sang model tiếp theo với RecoveryContext hiện tại
        async def fallback_fn(ctx: RecoveryContext) -> list[Any]:
            return await self._call_model(
                model_index=model_index + 1,
                query=query,
                documents=documents,
                top_k=top_k,
                user_id=user_id,
                fallback_models=fallback_models,
                initial_ctx=ctx,
            )

        # Evict functions cho GPU — chỉ có ý nghĩa với local model
        async def evict_fn() -> None:
            try:
                from app.models.gpu.evict import evict_models, select_eviction_targets
                targets = select_eviction_targets(device or "cuda:0")
                await evict_models(targets)
            except Exception:
                logger.debug("[RerankOrchestrator] evict_fn failed", exc_info=True)

        async def empty_cache_fn() -> None:
            try:
                from app.models.gpu.evict import empty_cache
                await empty_cache(device or "cuda:0")
            except Exception:
                logger.debug("[RerankOrchestrator] empty_cache_fn failed", exc_info=True)

        # Khởi tạo RecoveryContext với batch_size mặc định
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

    async def execute(
        self,
        query: str,
        documents: Sequence[Any],
        top_k: int = 5,
        user_id: Optional[str] = None,
        language: str = "multilingual",
        criterion: Optional[Union[FallbackCriterion, Sequence[FallbackCriterion]]] = None,
        num_fallback: int = 3,
    ) -> list[Any]:
        """
        Thực thi rerank với fallback tự động.

        Args:
            query: Câu truy vấn.
            documents: Danh sách tài liệu cần rerank.
            top_k: Số kết quả trả về.
            user_id: ID người dùng (dùng cho circuit breaker).
            language: Ngôn ngữ để lọc model phù hợp.
            criterion: Tiêu chí sắp xếp fallback ('priority', 'cost', hoặc list cả hai).
            num_fallback: Số model tối đa trong danh sách fallback.

        Returns:
            Danh sách tài liệu đã rerank, giới hạn top_k.
        """
        fallback_models = self._create_fallback(
            num_fallback=num_fallback,
            language=language,
            criterion=criterion,
        )

        if not fallback_models:
            logger.warning(
                f"[RerankOrchestrator] No reranker models found for language '{language}'. "
                "Returning raw documents."
            )
            return list(documents[:top_k])

        return await self._call_model(
            model_index=0,
            query=query,
            documents=documents,
            top_k=top_k,
            user_id=user_id,
            fallback_models=fallback_models,
        )

    # Backward-compat alias (typo trong API cũ)
    excute = execute


__all__ = [
    "RerankingFactory",
    "RerankerEntry",
    "RerankingRegistry",
    "reranking_registry",
    "RerankOrchestrtor",
    "ModelBackendType",
    "_ModelConcurrencyManager",
    "_ModelLoader",
]
