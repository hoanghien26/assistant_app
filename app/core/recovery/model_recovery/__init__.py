from app.core.recovery.model_recovery.model_errors import (
    ModelError,
    ModelLoadError,
    ModelInferenceError,
    ModelOutOfMemoryError,
    ModelOutputInvalidError,
    ModelConfigError,
    EmbeddingDimensionMismatchError,
    RerankInputInvalidError,
)


def __getattr__(name: str):
    if name in ("model_recovery_manager", "ModelRecoveryManager"):
        from app.core.recovery.model_recovery.model_recovery import (
            model_recovery_manager,
            ModelRecoveryManager,
        )
        if name == "model_recovery_manager":
            return model_recovery_manager
        return ModelRecoveryManager
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ModelError",
    "ModelLoadError",
    "ModelInferenceError",
    "ModelOutOfMemoryError",
    "ModelOutputInvalidError",
    "ModelConfigError",
    "EmbeddingDimensionMismatchError",
    "RerankInputInvalidError",
    "model_recovery_manager",
]

