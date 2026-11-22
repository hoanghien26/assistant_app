import asyncio
import gc
from typing import Any, Callable, Dict, List, Optional, Protocol
try:
    import torch
except ImportError:
    torch = None

from app.models.gpu.registry import gpu_registry
from app.models.gpu.vram_probe import CompositeMemoryProbe


class Unloadable(Protocol):
    async def unload(self) -> None: ...


class ModelUnloaderRegistry:
    """Registry quản lý lifecycle unloader của các model đã load."""

    def __init__(self):
        self._unloaders: Dict[str, Any] = {}

    def register(self, model_id: str, unloader: Any) -> None:
        self._unloaders[model_id] = unloader

    def unregister(self, model_id: str) -> None:
        self._unloaders.pop(model_id, None)

    def get(self, model_id: str) -> Optional[Any]:
        return self._unloaders.get(model_id)

    async def evict(self, model_id: str) -> bool:
        unloader = self._unloaders.get(model_id)
        if unloader:
            if hasattr(unloader, "unload"):
                res = unloader.unload()
                if asyncio.iscoroutine(res):
                    await res
            elif callable(unloader):
                res = unloader()
                if asyncio.iscoroutine(res):
                    await res
            self.unregister(model_id)
            return True
        return False

    # Hỗ trợ dict-like interface cho backward compatibility:
    def __getitem__(self, key: str) -> Any:
        return self._unloaders[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._unloaders[key] = value

    def __delitem__(self, key: str) -> None:
        self._unloaders.pop(key, None)

    def __contains__(self, key: str) -> bool:
        return key in self._unloaders


model_unloader_registry = ModelUnloaderRegistry()
MODEL_UNLOADERS = model_unloader_registry  # backward-compat alias


def select_eviction_targets(device: str, current_model_id: Optional[str] = None) -> List[str]:
    # Không evict chính model đang chạy
    candidates = gpu_registry.evictable_models_on_device(
        device, exclude_ids={current_model_id} if current_model_id else set()
    )
    return [m.model_id for m in candidates]


async def evict_models(model_ids: list[str]) -> None:
    """
    Evict đúng những model được chỉ định, có lock để tránh evict model vừa active.
    Caller (manager) đã chọn target từ registry.evictable_models_on_device().
    """
    for mid in model_ids:
        # Atomic check: model vẫn evictable? (tránh race với request khác)
        if not gpu_registry.try_acquire_for_evict(mid):
            continue

        try:
            await model_unloader_registry.evict(mid)
            gpu_registry.unregister(mid)
        finally:
            gc.collect()

    # Sau khi unload hết, giải phóng cache
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


async def empty_cache(device: str) -> None:
    if torch is not None and torch.cuda.is_available():
        dev = torch.device(device)
        torch.cuda.empty_cache()
    # KHÔNG synchronize ở đây nếu đang có request khác chạy — chỉ empty_cache là đủ
    await asyncio.sleep(0)


_vram_probe: Optional[CompositeMemoryProbe] = None
_recovery_manager: Optional[Any] = None


def get_recovery_manager():
    global _vram_probe, _recovery_manager
    if _recovery_manager is None:
        from app.core.recovery.model_recovery import ModelRecoveryManager
        _vram_probe = CompositeMemoryProbe()
        _recovery_manager = ModelRecoveryManager(
            max_retries=3,
            memory_probe=_vram_probe,
        )
    return _recovery_manager


class _LazyRecoveryManager:
    def __getattr__(self, name: str):
        return getattr(get_recovery_manager(), name)


recovery_manager = _LazyRecoveryManager()

__all__ = [
    "Unloadable",
    "ModelUnloaderRegistry",
    "model_unloader_registry",
    "MODEL_UNLOADERS",
    "select_eviction_targets",
    "evict_models",
    "empty_cache",
    "get_recovery_manager",
    "recovery_manager",
]
