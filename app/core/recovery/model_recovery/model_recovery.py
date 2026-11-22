import asyncio
from collections import defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum
import logging
import random
import time
from typing import Dict, List, Optional, Tuple, Any, Callable, Awaitable

from app.core.recovery.errors import ErrorType, RecoveryAction, RecoveryNeeded, TransientError
from app.core.recovery.circuitbreaker import CircuitBreaker, CircuitKey
from app.core.recovery.error_classifier import ErrorClassifier
from app.core.recovery.model_recovery.model_oom import (
    OOMKind,
    OOMSignals,
    RuntimeHints,
    OOMInspector,
)
from app.models.schemas import BaseModelConfig, ModelFailureDomain
from app.utils.gpu_registry import GPUModelRegistry
from app.utils.vram_probe import CompositeMemoryProbe, MemoryProbe

logger = logging.getLogger(__name__)

class ModelRecoveryAction(str, Enum):
    RETRY_BACKOFF = "retry_backoff"
    RETRY = "retry"
    CHANGE_PARAMS = "change_params"
    FREE_RESOURCES = "free_resources"
    FALLBACK = "fallback"
    SKIP = "skip"
    FAIL = "fail"


#====================================================================
# RETRY POLICY
#====================================================================
@dataclass
class RetryDecision:
    should_retry: bool
    delay_seconds: float = 0.0
    reason: str = ""
    

class ModelRetryPolicy:
    RETRYABLE_TYPES = {
        ErrorType.TIMEOUT,
        ErrorType.CONNECTION,
        ErrorType.SERVER_ERROR,
        ErrorType.SERVICE_DOWN,
        ErrorType.RATE_LIMIT,
    }
    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        jitter: bool = True,
    ):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.jitter = jitter

    def decide(
        self,
        error_type: ErrorType,
        retry_count: int,
        retry_after: Optional[int] = None,
    ) -> RetryDecision:
        if error_type not in self.RETRYABLE_TYPES:
            return RetryDecision(False, reason=f"{error_type.value} không retryable")

        if retry_count >= self.max_retries:
            return RetryDecision(False, reason=f"Vượt max_retries ({self.max_retries})")


        # Rate limit: ưu tiên Retry-After
        if error_type == ErrorType.RATE_LIMIT and retry_after:
            delay = min(float(retry_after), self.max_delay)
        else:
            delay = min(self.base_delay * (2 ** retry_count), self.max_delay)

        if self.jitter:
            delay = delay * (0.5 + random.random() * 0.5)

        return RetryDecision(
            True,
            delay_seconds=delay,
            reason=f"Retry #{retry_count + 1} sau {delay:.1f}s",
        )

@dataclass
class RecoveryDecision:
    action: RecoveryAction
    delay_seconds: float = 0.0
    reason: str = ""
    error_type: ErrorType = ErrorType.UNKNOWN
    oom_kind: Optional[OOMKind] = None
    params_override: Dict[str, Any] = field(default_factory=dict)

""" Quyết định chiến lược Recovery dựa trên mỗi loại kind"""
class OOMRecoveryPolicy:
    BATCH_STEPS = (1.0, 0.5, 0.25)   # scale giảm dần
    OOM_DELAY = 1.5                   # cho GPU allocator release

    def decide(self, oom_kind: OOMKind, retry_count: int,
               has_fallback: bool) -> RecoveryDecision:
        if oom_kind == OOMKind.BATCH:
            if retry_count < len(self.BATCH_STEPS) - 1:
                new_scale = self.BATCH_STEPS[retry_count + 1]
                return self._change_params(
                    new_scale, oom_kind,
                    f"Batch OOM → scale={new_scale}", self.OOM_DELAY,
                )
            return self._fallback_or_fail(has_fallback, oom_kind, "batch exhausted")

        if oom_kind == OOMKind.CONTEXT:
            if retry_count < 1:
                return self._change_params(
                    None, oom_kind, "Context OOM → truncate", 0.5,
                    extra={"truncate_context": True},
                )
            return self._fallback_or_fail(has_fallback, oom_kind, "context exhausted")

        if oom_kind == OOMKind.VRAM_CONTENTION:
            if retry_count < 1:
                return RecoveryDecision(
                    action=RecoveryAction.FREE_RESOURCES,
                    delay_seconds=2.0,
                    reason="VRAM contention → evict idle models & retry",
                    error_type=ErrorType.MODEL_OUT_OF_MEMORY,
                    oom_kind=oom_kind,
                    params_override={"evict_idle_models": True},
                )
            return self._fallback_or_fail(has_fallback, oom_kind, "still OOM after evict")

        if oom_kind == OOMKind.FRAGMENTATION:
            if retry_count < 1:
                return RecoveryDecision(
                    action=RecoveryAction.FREE_RESOURCES,
                    delay_seconds=1.0,
                    reason="Fragmentation → empty cache & retry",
                    error_type=ErrorType.MODEL_OUT_OF_MEMORY,
                    oom_kind=oom_kind,
                    params_override={"empty_cache": True},
                )
            return self._fallback_or_fail(has_fallback, oom_kind, "fragmentation persists")

        if oom_kind == OOMKind.MODEL_TOO_LARGE:
            return self._fallback_or_fail(has_fallback, oom_kind, "model too large")

        # UNKNOWN: thử FREE_RESOURCES 1 lần (vô hại) rồi fallback
        if retry_count < 1:
            return RecoveryDecision(
                action=RecoveryAction.FREE_RESOURCES,
                delay_seconds=1.0,
                reason="Unknown OOM → try free resources",
                error_type=ErrorType.MODEL_OUT_OF_MEMORY,
                oom_kind=oom_kind,
                params_override={"evict_idle_models": True},
            )
        return self._fallback_or_fail(has_fallback, oom_kind, "unknown OOM")

    def _change_params(self, scale, kind, reason, delay, extra=None) -> RecoveryDecision:
        override = dict(extra or {})
        if scale is not None:
            override["batch_scale"] = scale
        return RecoveryDecision(
            action=RecoveryAction.CHANGE_PARAMS,
            delay_seconds=delay,
            reason=reason,
            error_type=ErrorType.MODEL_OUT_OF_MEMORY,
            oom_kind=kind,
            params_override=override,
        )

    def _fallback_or_fail(self, has_fallback: bool, kind: OOMKind,
                          reason: str) -> RecoveryDecision:
        return RecoveryDecision(
            action=RecoveryAction.FALLBACK if has_fallback else RecoveryAction.FAIL,
            reason=reason,
            error_type=ErrorType.MODEL_OUT_OF_MEMORY,
            oom_kind=kind,
        )

class ModelRecoveryPolicy:
    ACTION_MAP = {
        ErrorType.TIMEOUT: RecoveryAction.RETRY_BACKOFF,
        ErrorType.CONNECTION: RecoveryAction.RETRY_BACKOFF,
        ErrorType.SERVER_ERROR: RecoveryAction.RETRY_BACKOFF,
        ErrorType.SERVICE_DOWN: RecoveryAction.RETRY_BACKOFF,
        ErrorType.RATE_LIMIT: RecoveryAction.RETRY_BACKOFF,
        ErrorType.MODEL_LOAD_FAILED: RecoveryAction.FALLBACK,
        ErrorType.MODEL_INFERENCE_FAILED: RecoveryAction.FALLBACK,
        ErrorType.CONTEXT_LENGTH_EXCEEDED: RecoveryAction.CHANGE_PARAMS,
        ErrorType.EMBEDDING_DIMENSION_MISMATCH: RecoveryAction.FAIL,
        ErrorType.MODEL_OUT_OF_MEMORY: RecoveryAction.CHANGE_PARAMS,  # qua OOMRecoveryPolicy
        ErrorType.UNKNOWN: RecoveryAction.FAIL,
    }

    def __init__(self, classifier, retry_policy: ModelRetryPolicy,
                 oom_inspector: OOMInspector):
        self.classifier = classifier
        self.retry_policy = retry_policy
        self.oom_inspector = oom_inspector
        self.oom_policy = OOMRecoveryPolicy()

    def decide(self, error: Exception, retry_count: int,
               has_fallback: bool = False, model: Any = None,
               runtime_hints: Optional[RuntimeHints] = None) -> RecoveryDecision:
        error_type = self.classifier.classify(error)

        # OOM path
        if error_type == ErrorType.MODEL_OUT_OF_MEMORY:
            sig = self.classifier.oom_extractor.extract(error)
            kind = self.oom_inspector.inspect(sig, model=model, hints=runtime_hints)
            return self.oom_policy.decide(kind, retry_count, has_fallback)

        # Context length
        if error_type == ErrorType.CONTEXT_LENGTH_EXCEEDED:
            if retry_count < 1:
                return RecoveryDecision(
                    action=RecoveryAction.CHANGE_PARAMS,
                    delay_seconds=0.0,
                    reason="Context length exceeded → truncate",
                    error_type=error_type,
                    params_override={"truncate_context": True},
                )
            return RecoveryDecision(
                action=RecoveryAction.FALLBACK if has_fallback else RecoveryAction.FAIL,
                reason="Context still exceeded",
                error_type=error_type,
            )

        # Transient backoff
        action = self.ACTION_MAP.get(error_type, RecoveryAction.FAIL)
        if action == RecoveryAction.RETRY_BACKOFF:
            rd = self.retry_policy.decide(
                error_type, retry_count,
                retry_after=getattr(error, "retry_after", None),
            )
            if not rd.should_retry:
                return RecoveryDecision(
                    action=RecoveryAction.FALLBACK if has_fallback else RecoveryAction.FAIL,
                    reason=rd.reason, error_type=error_type,
                )
            return RecoveryDecision(
                action=RecoveryAction.RETRY_BACKOFF,
                delay_seconds=rd.delay_seconds, reason=rd.reason,
                error_type=error_type,
            )

        if action == RecoveryAction.FALLBACK and not has_fallback:
            action = RecoveryAction.FAIL
        return RecoveryDecision(
            action=action,
            reason=f"{error_type.value} → {action.value}",
            error_type=error_type,
        )

# =============================================================================
# 7. RECOVERY CONTEXT
# =============================================================================

@dataclass
class RecoveryContext:
    batch_size: Optional[int] = None
    max_tokens: Optional[int] = None
    truncate_context: bool = False
    evict_idle_models: bool = False
    empty_cache: bool = False
    attempt: int = 0
    extra: Dict[str, Any] = None


def apply_params_override(ctx: RecoveryContext, override: Dict[str, Any]) -> RecoveryContext:
    if not override:
        return ctx
    changes = {}
    if (s := override.get("batch_scale")) is not None and ctx.batch_size:
        changes["batch_size"] = max(1, int(ctx.batch_size * s))
    if override.get("truncate_context"):
        changes["truncate_context"] = True
        if ctx.max_tokens:
            changes["max_tokens"] = max(256, ctx.max_tokens // 2)
    if override.get("evict_idle_models"):
        changes["evict_idle_models"] = True
    if override.get("empty_cache"):
        changes["empty_cache"] = True
    return replace(ctx, **changes) if changes else ctx



# =============================================================================
# 8. RECOVERY MANAGER (Facade)
# =============================================================================

@dataclass
class RecoveryStats:
    total_attempts: int = 0
    total_retries: int = 0
    total_failures: int = 0
    actions_taken: Dict[str, int] = field(default_factory=dict)

    def record(self, action: RecoveryAction):
        self.actions_taken[action.value] = self.actions_taken.get(action.value, 0) + 1


class ModelRecoveryManager:
    # Circuit breaker phân biệt user vs device
    RETRYABLE_FOR_USER_CIRCUIT = frozenset({
        ErrorType.TIMEOUT,
        ErrorType.CONNECTION,
        ErrorType.SERVER_ERROR,
        ErrorType.SERVICE_DOWN,
        ErrorType.RATE_LIMIT,
        ErrorType.MODEL_LOAD_FAILED,
        # KHÔNG MODEL_OUT_OF_MEMORY — phụ thuộc input
    })
    DEVICE_CIRCUIT_ERRORS = frozenset({ErrorType.MODEL_OUT_OF_MEMORY})

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        circuit_local_threshold: int = 3,
        circuit_local_recovery: int = 15,
        circuit_global_threshold: int = 30,
        circuit_global_recovery: int = 60,
        circuit_breaker: Optional[CircuitBreaker] = None,
        memory_probe: Optional[MemoryProbe] = None
    ):
        self.classifier = ErrorClassifier()
        self.retry_policy = ModelRetryPolicy(max_retries, base_delay, max_delay)
        self.memory_probe = memory_probe or CompositeMemoryProbe()      
        self.oom_inspector = OOMInspector(memory_probe=self.memory_probe)
        self.recovery_policy = ModelRecoveryPolicy(
            classifier=self.classifier,
            retry_policy=self.retry_policy,
            oom_inspector=self.oom_inspector,
        )
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            default_local_threshold=circuit_local_threshold,
            default_local_recovery=circuit_local_recovery,
            default_global_threshold=circuit_global_threshold,
            default_global_recovery=circuit_global_recovery,
        )
        self.stats = RecoveryStats()

    async def execute_with_recovery(
        self,
        fn: Callable[[RecoveryContext], Awaitable[Any]],
        agent_name: str = "",
        model: Optional[BaseModelConfig] = None,
        user_id: Optional[str] = None,
        has_fallback: bool = False,
        fallback_fn: Optional[Callable[[RecoveryContext], Awaitable[Any]]] = None,
        gpu_registry: Optional[GPUModelRegistry] = None,
        evict_fn: Optional[Callable[[], Awaitable[None]]] = None,
        empty_cache_fn: Optional[Callable[[], Awaitable[None]]] = None,
        initial_ctx: Optional[RecoveryContext] = None,
        current_model_id: Optional[str] = None,
        device: Optional[str] = None,
    ) -> Any:
        effective_agent = agent_name or "default_agent"

        # Circuit check (user circuit)
        if model and user_id:
            is_open, reason = self.circuit_breaker.is_open(
                model=model, user_id=user_id, agent_name=effective_agent,
            )
            if is_open:
                m_name = getattr(model, "name", None) or getattr(model, "model_name", "unknown")
                raise TransientError(f"Circuit '{reason}' cho model {m_name}")

        ctx = initial_ctx or RecoveryContext()
        retry_count = 0

        # Pre-check VRAM → evict trước nếu đang có contention
        await self._maybe_pre_evict(evict_fn, device, gpu_registry)

        while True:
            self.stats.total_attempts += 1
            try:
                result = await fn(ctx)
                if model and user_id:
                    self.circuit_breaker.record_success(model, user_id, effective_agent)
                return result

            except Exception as e:
                error_type = self.classifier.classify(e)

                # Circuit — user circuit chỉ ghi transient, không ghi OOM
                if model and user_id and error_type in self.RETRYABLE_FOR_USER_CIRCUIT:
                    self.circuit_breaker.record_failure(model, user_id, effective_agent)

                hints = self._hints(device, current_model_id, gpu_registry)

                decision = self.recovery_policy.decide(
                    error=e, retry_count=retry_count,
                    has_fallback=has_fallback, model=model,
                    runtime_hints=hints,
                )
                self.stats.record(decision.action)
                kind = f", {decision.oom_kind.value}" if decision.oom_kind else ""
                logger.warning(
                    f"[Recovery] {type(e).__name__} ({error_type.value}{kind}) "
                    f"→ {decision.action.value} | {decision.reason}"
                )

                handled = await self._handle_decision(
                    decision, e, ctx, retry_count, model, user_id,
                    effective_agent, has_fallback, fallback_fn, evict_fn, empty_cache_fn,
                )
                if handled is _RETRY:
                    retry_count += 1
                    ctx.attempt = retry_count
                    self.stats.total_retries += 1
                    continue
                if handled is _RETURN:
                    return self._last_result
                # handled là exception → raise
                self.stats.total_failures += 1
                raise handled

    # ─── helpers ─────────────────────────────────────────────
    _last_result: Any = None

    async def _maybe_pre_evict(self, evict_fn, device, gpu_registry):
        if not evict_fn or not device:
            return
        try:
            hints = self._hints(device, None, gpu_registry)
            should = False
            if hints.vram_used_bytes is not None and hints.vram_total_bytes:
                used_ratio = hints.vram_used_bytes / hints.vram_total_bytes
                should = used_ratio >= self.oom_inspector.CONTENTION_RATIO
            if should:
                logger.warning("[Recovery] Pre-evict idle models (VRAM pressure)")
                await evict_fn()
                await asyncio.sleep(1.0)
        except Exception:
            logger.debug("pre-evict failed", exc_info=True)

    async def _handle_decision(
        self, decision: RecoveryDecision, e: Exception,
        ctx: RecoveryContext, retry_count: int, model, user_id,
        effective_agent: str, has_fallback: bool,
        fallback_fn, evict_fn, empty_cache_fn,
    ):
        act = decision.action

        if act in (RecoveryAction.RETRY_BACKOFF, RecoveryAction.RETRY):
            if decision.delay_seconds:
                await asyncio.sleep(decision.delay_seconds)
            return _RETRY

        if act == RecoveryAction.CHANGE_PARAMS:
            ctx_update = apply_params_override(ctx, decision.params_override)
            ctx.__dict__.update(ctx_update.__dict__)
            if decision.delay_seconds:
                await asyncio.sleep(decision.delay_seconds)
            return _RETRY

        if act == RecoveryAction.FREE_RESOURCES:
            await self._do_free_resources(decision.params_override, evict_fn, empty_cache_fn)
            if decision.delay_seconds:
                await asyncio.sleep(decision.delay_seconds)
            return _RETRY

        if act == RecoveryAction.FALLBACK:
            if not has_fallback or fallback_fn is None:
                return RecoveryNeeded(RecoveryAction.FAIL, e)
            try:
                self._last_result = await fallback_fn(ctx)
                return _RETURN
            except Exception as fb_err:
                return RecoveryNeeded(RecoveryAction.FAIL, fb_err)

        return RecoveryNeeded(act, e)

    async def _do_free_resources(self, override, evict_fn, empty_cache_fn):
        try:
            if override.get("evict_idle_models") and evict_fn:
                logger.info("[Recovery] Evicting idle models")
                await evict_fn()
            if override.get("empty_cache") and empty_cache_fn:
                logger.info("[Recovery] Emptying CUDA cache")
                await empty_cache_fn()
        except Exception:
            logger.warning("[Recovery] FREE_RESOURCES failed", exc_info=True)

    def _hints(self, device, current_model_id, gpu_registry) -> RuntimeHints:
        if not gpu_registry or not device:
            return RuntimeHints()
        mem = self.memory_probe.probe(device)
        evictable = 0
        loaded_procs = 1
        if gpu_registry and device:
            evictable = gpu_registry.evictable_memory_on_device(device)
            loaded_procs = gpu_registry.loaded_count(device)
        return RuntimeHints(
            device=device,
            vram_total_bytes=mem.total_bytes if mem else None,
            vram_used_bytes=mem.used_bytes if mem else None,
            vram_evictable_bytes=evictable,
            loaded_processes_on_device=loaded_procs,
        )
    
    
# Sentinel để phân biệt retry / return / raise
_RETRY = object()
_RETURN = object()

model_recovery_manager = ModelRecoveryManager()