"""
recovery.py
-----------
Hệ thống phân loại lỗi và phục hồi cho Agent.

Kiến trúc:
    ErrorClassifier  →  phân loại Exception thành ErrorType
    RetryPolicy      →  quyết định retry + backoff delay
    RecoveryPolicy   →  quyết định hành động cuối cùng (RecoveryAction)
    CircuitBreaker   →  ngắt mạch khi tool fail liên tục
    RecoveryManager  →  facade gộp tất cả, dùng trong Agent

Tác giả: <your-name>
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple
from app.core.recovery.errors import *
from app.core.recovery.error_classifier import ErrorClassifier
from app.core.recovery.circuitbreaker import CircuitBreaker, CircuitKey
from app.tool.registry.models import FailureDomain, ToolDefinition
logger = logging.getLogger(__name__)


__all__ = [
    # Enums
    "ErrorType",
    "RecoveryAction",
    # Base error
    "AgentError",
    # Transient errors
    "TransientError",
    "TimeoutError_",
    "ServerError",
    "ServiceDownError",
    "RateLimitError",
    # Auth errors
    "AuthExpiredError",
    "AuthInvalidError",
    "PermissionError_",
    # Input/Schema errors
    "ToolNotFoundError",
    "InvalidInputError",
    "SchemaMismatchError",
    # Semantic errors
    "SemanticError",
    "EmptyResultError",
    "AmbiguousError",
    "HallucinationError",
    # Pipeline errors
    "MaxIterationsError",
    "DeadlockError",
    "RecoveryNeeded",
    # Classifier
    "ErrorClassifier",
    # Policies & Breaker
    "RetryDecision",
    "RetryPolicy",
    "RecoveryDecision",
    "RecoveryPolicy",
    "CircuitKey",
    "CircuitBreaker",
    # Manager & Stats
    "RecoveryStats",
    "RecoveryManager",
    "recovery_manager",
]


# =============================================================================
# 4. RETRY POLICY
# =============================================================================

@dataclass
class RetryDecision:
    should_retry: bool
    delay_seconds: float = 0.0
    reason: str = ""


class RetryPolicy:
    """
    Quyết định có nên retry không, và chờ bao lâu (exponential backoff + jitter).

    Chỉ retry những ErrorType trong RETRYABLE_TYPES.
    """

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


# =============================================================================
# 5. RECOVERY POLICY
# =============================================================================

@dataclass
class RecoveryDecision:
    action: RecoveryAction
    delay_seconds: float = 0.0
    reason: str = ""
    error_type: ErrorType = ErrorType.UNKNOWN


class RecoveryPolicy:
    """
    Bộ não quyết định hành động phục hồi dựa trên ErrorType.
    """

    ACTION_MAP: Dict[ErrorType, RecoveryAction] = {
        # Transient → retry với backoff
        ErrorType.TIMEOUT:          RecoveryAction.RETRY_BACKOFF,
        ErrorType.CONNECTION:       RecoveryAction.RETRY_BACKOFF,
        ErrorType.SERVER_ERROR:     RecoveryAction.RETRY_BACKOFF,
        ErrorType.SERVICE_DOWN:     RecoveryAction.RETRY_BACKOFF,
        ErrorType.RATE_LIMIT:       RecoveryAction.RETRY_BACKOFF,

        # Auth
        ErrorType.AUTH_EXPIRED:     RecoveryAction.REFRESH_AUTH,
        ErrorType.AUTH_INVALID:     RecoveryAction.HARD_FAIL,
        ErrorType.PERMISSION:       RecoveryAction.HARD_FAIL,

        # Input
        ErrorType.INVALID_INPUT:    RecoveryAction.REPLAN,
        ErrorType.TOOL_NOT_FOUND:   RecoveryAction.FALLBACK,
        ErrorType.SCHEMA_MISMATCH:  RecoveryAction.REPLAN,

        # Semantic
        ErrorType.EMPTY_RESULT:     RecoveryAction.FALLBACK,
        ErrorType.INSUFFICIENT:     RecoveryAction.REPLAN,
        ErrorType.AMBIGUOUS:        RecoveryAction.ASK_USER,
        ErrorType.HALLUCINATION:    RecoveryAction.REPLAN,

        # Pipeline
        ErrorType.MAX_ITERATIONS:   RecoveryAction.FAIL,
        ErrorType.DEADLOCK:         RecoveryAction.FAIL,

        # Fallback
        ErrorType.UNKNOWN:          RecoveryAction.FAIL,
    }

    def __init__(
        self,
        classifier: ErrorClassifier,
        retry_policy: RetryPolicy,
    ):
        self.classifier = classifier
        self.retry_policy = retry_policy

    def decide(
        self,
        error: Exception,
        retry_count: int,
        has_fallback: bool = False,
    ) -> RecoveryDecision:
        error_type = self.classifier.classify(error)
        action = self.ACTION_MAP.get(error_type, RecoveryAction.FAIL)

        # Nếu là retryable → hỏi RetryPolicy
        if action == RecoveryAction.RETRY_BACKOFF:
            decision = self.retry_policy.decide(
                error_type,
                retry_count,
                retry_after=getattr(error, "retry_after", None),
            )
            if not decision.should_retry:
                # Hết lượt retry → REPLAN (thử cách khác) hoặc FAIL
                new_action = RecoveryAction.REPLAN if retry_count < 3 else RecoveryAction.FAIL
                return RecoveryDecision(
                    action=new_action,
                    delay_seconds=0.0,
                    reason=decision.reason,
                    error_type=error_type,
                )
            return RecoveryDecision(
                action=action,
                delay_seconds=decision.delay_seconds,
                reason=decision.reason,
                error_type=error_type,
            )

        # FALLBACK nhưng không có fallback → REPLAN
        if action == RecoveryAction.FALLBACK and not has_fallback:
            action = RecoveryAction.REPLAN

        return RecoveryDecision(
            action=action,
            delay_seconds=0.0,
            reason=f"{error_type.value} → {action.value}",
            error_type=error_type,
        )


# =============================================================================
# 6. CIRCUIT BREAKER (Đã chuyển ra app/core/recovery/circuitbreaker.py)
# =============================================================================


# =============================================================================
# 7. RECOVERY MANAGER (Facade)
# =============================================================================

@dataclass
class RecoveryStats:
    """Thống kê để tracking/debug."""
    total_attempts: int = 0
    total_retries: int = 0
    total_failures: int = 0
    actions_taken: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def record(self, action: RecoveryAction):
        self.actions_taken[action.value] += 1


class RecoveryManager:
    """
    Facade gộp tất cả: classifier + retry + recovery + circuit breaker.

    Cách dùng:
        manager = RecoveryManager()
        result = await manager.execute_with_recovery(
            fn=lambda: tool.call(...),
            has_fallback=True,
            fallback_fn=lambda: other_tool.call(...),
            refresh_auth_fn=lambda: refresh_token(),
        )
    """
     # ============================================================
    # Lỗi được count vào circuit breaker.
    #
    # Chỉ những lỗi phản ánh tình trạng của TOOL/HẠ TẦNG,
    # không phải lỗi do input/prompt.
    #
    # Cố ý KHÔNG count:
    # - AUTH_EXPIRED/AUTH_INVALID: token user, không liên quan tool health
    # - PERMISSION: role user
    # - INVALID_INPUT, SCHEMA_MISMATCH: LLM sinh params sai
    # - EMPTY_RESULT, INSUFFICIENT: semantic, không phải tool fail
    # ============================================================
    RETRYABLE_FOR_CIRCUIT = frozenset({
        ErrorType.TIMEOUT,
        ErrorType.CONNECTION,
        ErrorType.SERVER_ERROR,
        ErrorType.SERVICE_DOWN,
        ErrorType.RATE_LIMIT,
    })
    # sửa lại agent name trong tool
    def __init__(
        self,
        agent_name: str = "",
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        circuit_local_threshold: int = 3,
        circuit_local_recovery: int = 15,
        circuit_global_threshold: int = 30,
        circuit_global_recovery: int = 60,
        circuit_breaker: Optional[CircuitBreaker] = None,
    ):
        self.agent_name = agent_name
        self.classifier = ErrorClassifier()
        self.retry_policy = RetryPolicy(
            max_retries=max_retries,
            base_delay=base_delay,
            max_delay=max_delay,
        )
        self.recovery_policy = RecoveryPolicy(self.classifier, self.retry_policy)
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            default_local_threshold=circuit_local_threshold,
            default_local_recovery=circuit_local_recovery,
            default_global_threshold=circuit_global_threshold,
            default_global_recovery=circuit_global_recovery,
        )
        self.stats = RecoveryStats()

    async def execute_with_recovery(
        self,
        fn: Callable[[], Any],
        agent_name: str = "",
        tool: Optional[ToolDefinition] = None,
        user_id: Optional[str] = None,
        has_fallback: bool = False,
        fallback_fn: Optional[Callable[[], Any]] = None,
        refresh_auth_fn: Optional[Callable[[], Any]] = None,
        scope_request_fn: Optional[Callable[[List[str]], Any]] = None,
    ) -> Any:
        """
        Chạy fn với đầy đủ cơ chế recovery.

        Args:
            fn: hàm async cần chạy
            circuit_key: key để circuit breaker theo dõi theo miền và toolname
            has_fallback: có tool/method thay thế không
            fallback_fn: hàm async fallback (nếu có)
            refresh_auth_fn: hàm async refresh token

        Returns:
            Kết quả của fn (hoặc fallback_fn nếu fn fail và fallback khả dụng)

        Raises:
            RecoveryNeeded: khi cần REPLAN/ASK_USER/FAIL/SKIP
            Exception: lỗi gốc nếu không recover được
        """
        effective_agent_name = agent_name or self.agent_name or "default_agent"
        # Circuit breaker check
        if tool and user_id:
            is_open, reason = self.circuit_breaker.is_open(
                tool, user_id, effective_agent_name,
            )
            if is_open:
                raise TransientError(
                    f"Circuit '{reason}' cho tool {tool.name} "
                    f"(user={user_id[:8]}, agent={effective_agent_name})"
                )

        retry_count = 0

        while True:
            self.stats.total_attempts += 1
            try:
                result = await fn()
                if tool and user_id:
                    self.circuit_breaker.record_success(
                        tool, user_id, effective_agent_name,
                    )
                return result

            except Exception as e:
                error_type = self.classifier.classify(e)

                # Chỉ record circuit cho lỗi transient
                if tool and user_id and error_type in self.RETRYABLE_FOR_CIRCUIT:
                    self.circuit_breaker.record_failure(
                        tool, user_id, effective_agent_name,
                    )

                decision = self.recovery_policy.decide(
                    error=e,
                    retry_count=retry_count,
                    has_fallback=has_fallback,
                )
                self.stats.record(decision.action)

                logger.warning(
                    f"[Recovery] {type(e).__name__} → "
                    f"{decision.action.value} | {decision.reason}"
                )

                # --- RETRY_BACKOFF ---
                if decision.action == RecoveryAction.RETRY_BACKOFF:
                    await asyncio.sleep(decision.delay_seconds)
                    retry_count += 1
                    self.stats.total_retries += 1
                    continue

                # --- RETRY (không delay) ---
                if decision.action == RecoveryAction.RETRY:
                    retry_count += 1
                    self.stats.total_retries += 1
                    continue

                # --- REFRESH_AUTH ---
                if decision.action == RecoveryAction.REFRESH_AUTH:
                    if refresh_auth_fn is None:
                        raise AuthInvalidError(
                            f"Token hết hạn nhưng không có refresh_auth_fn: {e}"
                        ) from e
                    try:
                        await refresh_auth_fn()
                        retry_count += 1
                        continue
                    except Exception as refresh_err:
                        raise AuthInvalidError(
                            f"Refresh token thất bại: {refresh_err}"
                        ) from refresh_err

                # --- FALLBACK ---
                if decision.action == RecoveryAction.FALLBACK:
                    if fallback_fn is None:
                        # Shouldn't happen vì policy đã đổi FALLBACK → REPLAN
                        raise RecoveryNeeded(RecoveryAction.REPLAN, e)
                    try:
                        return await fallback_fn()
                    except Exception as fb_err:
                        raise RecoveryNeeded(RecoveryAction.REPLAN, fb_err) from fb_err

                # --- Các action còn lại → raise để graph xử lý ---
                self.stats.total_failures += 1
                raise RecoveryNeeded(action=decision.action, original=e) from e


recovery_manager = RecoveryManager()

# =============================================================================
# 8. DEMO / SELF-TEST
# =============================================================================

async def _demo():
    """Demo sử dụng RecoveryManager."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    manager = RecoveryManager(max_retries=2, base_delay=0.1)

    # --- Case 1: Success ngay ---
    async def ok():
        return "OK"
    print("Case 1:", await manager.execute_with_recovery(ok))

    # --- Case 2: Timeout → retry thành công ở lần 2 ---
    attempts = {"n": 0}
    async def flaky():
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise asyncio.TimeoutError("Request timed out")
        return f"OK after {attempts['n']} attempts"
    print("Case 2:", await manager.execute_with_recovery(flaky))

    # --- Case 3: Rate limit có Retry-After ---
    async def rate_limited():
        raise RateLimitError("Too many requests", retry_after=1)
    try:
        await manager.execute_with_recovery(rate_limited)
    except RecoveryNeeded as r:
        print(f"Case 3: {r.action.value}")

    # --- Case 4: Tool not found → fallback ---
    async def missing_tool():
        raise ToolNotFoundError("Tool 'search_v2' không tồn tại")
    async def backup_tool():
        return "Fallback result"
    print("Case 4:", await manager.execute_with_recovery(
        missing_tool, has_fallback=True, fallback_fn=backup_tool,
    ))

    # --- Case 5: Auth expired → refresh → retry ---
    refreshed = {"done": False}
    async def auth_needed():
        if not refreshed["done"]:
            raise AuthExpiredError("Token expired")
        return "OK after refresh"
    async def refresh():
        refreshed["done"] = True
    print("Case 5:", await manager.execute_with_recovery(
        auth_needed, refresh_auth_fn=refresh,
    ))

    # --- Case 6: Ambiguous → ASK_USER ---
    async def ambiguous():
        raise AmbiguousError("Câu hỏi chưa rõ ý")
    try:
        await manager.execute_with_recovery(ambiguous)
    except RecoveryNeeded as r:
        print(f"Case 6: {r.action.value}")

    # --- Stats ---
    print("\nStats:", manager.stats)


if __name__ == "__main__":
    asyncio.run(_demo())


    #tishc hoewpj pipeline