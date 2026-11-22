# backward-compat: re-export từ app.models.gpu.evict
from app.models.gpu.evict import (
    Unloadable,
    ModelUnloaderRegistry,
    model_unloader_registry,
    MODEL_UNLOADERS,
    select_eviction_targets,
    evict_models,
    empty_cache,
    get_recovery_manager,
    recovery_manager,
)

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
