"""
Circuit Breaker with Failure Domain Awareness.

Supports both Agent Tools (ToolDefinition) and Models (LLM, Embedding, Reranker).
Provides failure domain isolation (Agent, User, Tool, Model, Global) and
anti-flapping gradual recovery.
"""

from dataclasses import dataclass
import logging
import time
from typing import Any, Dict, Optional, Tuple, Union

from app.models.schemas import BaseModelConfig, ModelFailureDomain
from app.tool.registry.models import FailureDomain, ToolDefinition

logger = logging.getLogger(__name__)


@dataclass
class CircuitKey:
    """Key với failure domain scope rõ ràng."""

    domain: Union[FailureDomain, ModelFailureDomain, str]
    key: str

    def __str__(self) -> str:
        return self.key


class CircuitBreaker:
    """
    Circuit breaker với failure domain awareness cho cả Tool và Model.

    Tool key:
    - AGENT  → agent:{agent}:{tool}:{user}
    - USER   → user:{user}:{tool}
    - TOOL   → tool:{tool}
    - GLOBAL → global:{tool}

    Model key:
    - MODEL  → model:{type_model}:{model_name}
    - USER   → user:{user}:{model_name}
    - GLOBAL → global:{model_name}
    """

    def __init__(
        self,
        default_local_threshold: int = 3,
        default_local_recovery: int = 15,
        default_global_threshold: int = 30,
        default_global_recovery: int = 60,
        max_keys: int = 10000,
    ):
        self.default_local_threshold = default_local_threshold
        self.default_local_recovery = default_local_recovery
        self.default_global_threshold = default_global_threshold
        self.default_global_recovery = default_global_recovery
        self.max_keys = max_keys

        # key -> (failures, opened_at)
        self._state: Dict[str, Tuple[int, float]] = {}
        self._last_cleanup = time.time()

    # ============================================================
    # Helpers & Key building
    # ============================================================

    def _resolve_target(
        self,
        target: Any = None,
        tool: Any = None,
        model: Any = None,
    ) -> Any:
        if target is not None:
            return target
        if tool is not None:
            return tool
        if model is not None:
            return model
        raise ValueError("Either 'target', 'tool', or 'model' must be provided")

    def build_keys(
        self,
        target: Any = None,
        user_id: str = "",
        agent_name: str = "",
        *,
        tool: Any = None,
        model: Any = None,
    ) -> Tuple[str, str]:
        """
        Trả về (local_key, global_key).

        Local: scope hẹp theo failure domain.
        Global: scope rộng toàn hệ thống (fallback detection).
        """
        item = self._resolve_target(target=target, tool=tool, model=model)

        # Kiểm tra xem item là Model hay Tool
        is_model = hasattr(item, "type_model") or isinstance(item, BaseModelConfig)

        if is_model:
            model_name = getattr(item, "name", None) or getattr(
                item, "model_name", "unknown_model"
            )
            type_model = getattr(item, "type_model", "model")
            domain = getattr(item, "failure_domain", ModelFailureDomain.MODEL)

            # Khớp domain của Model
            domain_value = domain.value if hasattr(domain, "value") else str(domain)
            if domain_value in (ModelFailureDomain.MODEL.value, "tool"):
                local_key = f"model:{type_model}:{model_name}"
            elif domain_value == ModelFailureDomain.USER.value:
                local_key = f"user:{user_id}:{model_name}"
            elif domain_value == ModelFailureDomain.GLOBAL.value:
                local_key = f"global:{model_name}"
            else:
                local_key = f"model:{type_model}:{model_name}"

            global_key = f"global:{model_name}"
            return local_key, global_key

        # Ngược lại xử lý như ToolDefinition
        tool_name = getattr(item, "name", "unknown_tool")
        domain = getattr(item, "failure_domain", FailureDomain.USER)
        domain_value = domain.value if hasattr(domain, "value") else str(domain)

        if domain_value == FailureDomain.AGENT.value:
            local_key = f"agent:{agent_name}:{tool_name}:{user_id}"
        elif domain_value == FailureDomain.USER.value:
            local_key = f"user:{user_id}:{tool_name}"
        elif domain_value == FailureDomain.TOOL.value:
            local_key = f"tool:{tool_name}"
        elif domain_value == FailureDomain.GLOBAL.value:
            local_key = f"global:{tool_name}"
        else:
            local_key = f"user:{user_id}:{tool_name}"

        global_key = f"global:{tool_name}"
        return local_key, global_key

    # ============================================================
    # Core state management
    # ============================================================

    def _get(self, key: str) -> Tuple[int, float]:
        return self._state.get(key, (0, 0.0))

    def _set(self, key: str, failures: int, opened_at: float) -> None:
        self._state[key] = (failures, opened_at)
        self._maybe_cleanup()

    def _maybe_cleanup(self) -> None:
        if len(self._state) < self.max_keys:
            return
        now = time.time()
        stale = [
            k for k, (f, o) in self._state.items() if f == 0 and now - o > 300
        ]
        for k in stale:
            del self._state[k]

    def _is_open(self, key: str, recovery_time: int) -> bool:
        failures, opened_at = self._get(key)
        if opened_at == 0:
            return False
        if time.time() - opened_at > recovery_time:
            self._set(key, 0, 0.0)
            return False
        return True

    def _record_failure(self, key: str, threshold: int) -> None:
        failures, opened_at = self._get(key)
        failures += 1
        # Chỉ set opened_at lần đầu khi chạm threshold
        if failures >= threshold and opened_at == 0:
            opened_at = time.time()
            logger.warning(f"[Circuit] OPEN key={key} (failures={failures})")
        self._set(key, failures, opened_at)

    def _record_success(self, key: str) -> None:
        self._set(key, 0, 0.0)

    # ============================================================
    # Public API
    # ============================================================

    def is_open(
        self,
        target: Any = None,
        user_id: str = "",
        agent_name: str = "",
        *,
        tool: Any = None,
        model: Any = None,
    ) -> Tuple[bool, str]:
        """
        Kiểm tra trạng thái Circuit Breaker.
        Chặn khi local HOẶC global đang open.
        """
        local_key, global_key = self.build_keys(
            target=target,
            user_id=user_id,
            agent_name=agent_name,
            tool=tool,
            model=model,
        )

        if self._is_open(local_key, self.default_local_recovery):
            return True, f"local:{local_key}"
        if self._is_open(global_key, self.default_global_recovery):
            return True, f"global:{global_key}"
        return False, ""

    def record_failure(
        self,
        target: Any = None,
        user_id: str = "",
        agent_name: str = "",
        *,
        tool: Any = None,
        model: Any = None,
    ) -> None:
        """
        Ghi nhận thất bại.
        Chỉ track global nếu local_key != global_key để tránh double-counting.
        """
        item = self._resolve_target(target=target, tool=tool, model=model)
        local_key, global_key = self.build_keys(
            target=item,
            user_id=user_id,
            agent_name=agent_name,
            tool=tool,
            model=model,
        )

        local_thresh = (
            getattr(item, "circuit_local_threshold", None)
            or self.default_local_threshold
        )
        self._record_failure(local_key, local_thresh)

        if global_key != local_key:
            global_thresh = (
                getattr(item, "circuit_global_threshold", None)
                or self.default_global_threshold
            )
            self._record_failure(global_key, global_thresh)

    def record_success(
        self,
        target: Any = None,
        user_id: str = "",
        agent_name: str = "",
        *,
        tool: Any = None,
        model: Any = None,
    ) -> None:
        """
        Ghi nhận thành công.
        Reset local key về 0.
        Giảm dần global key thay vì reset ngay nhằm tránh flapping.
        """
        item = self._resolve_target(target=target, tool=tool, model=model)
        local_key, global_key = self.build_keys(
            target=item,
            user_id=user_id,
            agent_name=agent_name,
            tool=tool,
            model=model,
        )

        self._record_success(local_key)

        failures, opened_at = self._get(global_key)
        if failures > 0:
            self._set(global_key, max(0, failures - 2), opened_at)

    def debug_state(self) -> Dict[str, Tuple[int, float]]:
        """Trả về snapshot state cho monitoring/debug."""
        return dict(self._state)

