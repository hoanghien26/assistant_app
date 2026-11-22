from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Dict, List, Optional


class ModelRole(str, Enum):
    LLM = "llm"
    EMBEDDING = "embedding"
    RERANK = "rerank"
    CLASSIFIER = "classifier"
    OTHER = "other"


class ModelState(str, Enum):
    LOADING = "loading"          # đang load → không evictable
    ACTIVE = "active"            # đang có request → không evictable
    IDLE = "idle"                # load xong, không request → evictable
    UNLOADING = "unloading"      # đang unload → không evictable
    EVICTABLE = "evictable"      # idle lâu, sẵn sàng evict


@dataclass
class GPUModelInfo:
    model_id: str
    role: ModelRole
    device: str
    vram_bytes: int
    state: ModelState
    ref_count: int = 0           # số request đang dùng (LLM generation thường 1)
    instance_count: int = 1      # số process/replica (TP, PP)
    last_used_at: float = 0.0
    priority: int = 0            # cao = khó evict hơn

    @property
    def evictable(self) -> bool:
        return (
            self.state in (ModelState.IDLE, ModelState.EVICTABLE)
            and self.ref_count == 0
        )

    @property
    def effective_vram_bytes(self) -> int:
        return self.vram_bytes * self.instance_count


class GPUModelRegistry:
    """
    Nguồn sự thật duy nhất về VRAM đang dùng.
    Caller (app bootstrap) phải đăng ký mọi model khi load/unload.
    """
    def __init__(self):
        self._models: Dict[str, GPUModelInfo] = {}
        self._lock = threading.Lock()

    def register(self, info: GPUModelInfo) -> None:
        with self._lock:
            self._models[info.model_id] = info

    def unregister(self, model_id: str) -> None:
        with self._lock:
            self._models.pop(model_id, None)

    def update_state(self, model_id: str, state: ModelState,
                     ref_count: Optional[int] = None) -> None:
        with self._lock:
            if m := self._models.get(model_id):
                m.state = state
                if ref_count is not None:
                    m.ref_count = ref_count
                if state in (ModelState.ACTIVE, ModelState.IDLE):
                    m.last_used_at = time.time()

    # ── Các view quan trọng ────────────────────────────────────
    def on_device(self, device: str) -> List[GPUModelInfo]:
        with self._lock:
            return [m for m in self._models.values() if m.device == device]

    def loaded_count(self, device: str) -> int:
        """Số process/replica đang chiếm VRAM trên device (không phải số model_id)."""
        return sum(m.instance_count for m in self.on_device(device))

    def total_vram_on_device(self, device: str) -> int:
        return sum(m.effective_vram_bytes for m in self.on_device(device))

    def evictable_vram_on_device(self, device: str) -> int:
        return sum(m.effective_vram_bytes
                   for m in self.on_device(device) if m.evictable)

    def evictable_memory_on_device(self, device: str) -> int:
        """Alias tương thích cho evictable_vram_on_device."""
        return self.evictable_vram_on_device(device)

    def evictable_models_on_device(self, device: str,
                                   exclude_ids: Optional[set] = None) -> List[GPUModelInfo]:
        exclude_ids = exclude_ids or set()
        with self._lock:
            candidates = [
                m for m in self._models.values()
                if m.device == device and m.evictable and m.model_id not in exclude_ids
            ]
        # Ưu tiên evict model idle lâu, priority thấp
        candidates.sort(key=lambda m: (m.priority, m.last_used_at))
        return candidates

    def try_acquire_for_evict(self, model_id: str) -> bool:
        with self._lock:
            m = self._models.get(model_id)
            if not m or not m.evictable:
                return False
            # Atomic: chỉ evict nếu vẫn idle
            m.state = ModelState.UNLOADING
            return True

    @asynccontextmanager
    async def use_model(self, model_id: str):
        """Context manager tăng ref_count khi dùng, giảm khi xong."""
        with self._lock:
            m = self._models.get(model_id)
            if m:
                m.ref_count += 1
                m.state = ModelState.ACTIVE
        try:
            yield
        finally:
            with self._lock:
                m = self._models.get(model_id)
                if m:
                    m.ref_count = max(0, m.ref_count - 1)
                    if m.ref_count == 0:
                        m.state = ModelState.IDLE


gpu_registry = GPUModelRegistry()

__all__ = [
    "ModelRole",
    "ModelState",
    "GPUModelInfo",
    "GPUModelRegistry",
    "gpu_registry",
]
