# backward-compat: re-export từ app.models.gpu.registry
from app.models.gpu.registry import (
    ModelRole,
    ModelState,
    GPUModelInfo,
    GPUModelRegistry,
    gpu_registry,
)

__all__ = [
    "ModelRole",
    "ModelState",
    "GPUModelInfo",
    "GPUModelRegistry",
    "gpu_registry",
]
