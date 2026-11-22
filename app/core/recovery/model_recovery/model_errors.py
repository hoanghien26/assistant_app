from typing import Optional
from app.core.recovery.errors import AgentError, ErrorType
# --- Model Exceptions ---
class ModelError(AgentError):
    """Base class cho tất cả lỗi liên quan tới Model (LLM, Embedding, Rerank)."""
    error_type = ErrorType.MODEL_INFERENCE_FAILED


class ModelLoadError(ModelError):
    """Lỗi khi load mô hình (thiếu file safetensors, sai path, lỗi thư viện backend)."""
    error_type = ErrorType.MODEL_LOAD_FAILED
    retryable = False


class ModelInferenceError(ModelError):
    """Lỗi trong quá trình gọi inference của LLM/Embedding/Rerank."""
    error_type = ErrorType.MODEL_INFERENCE_FAILED


class ModelOutOfMemoryError(ModelError):
    """Lỗi tràn bộ nhớ VRAM/RAM khi load hoặc chạy mô hình local."""
    error_type = ErrorType.MODEL_OUT_OF_MEMORY
    retryable = True  # Có thể retry nếu giảm batch size hoặc clear cache
    def __init__(self,message: str, retry_after: Optional[float] = None,
                 oom_kind: Optional[str] = None):
        super().__init__(message)
        self.retry_after = retry_after
        self.oom_kind = oom_kind



class ModelOutputInvalidError(ModelError):
    """Lỗi định dạng đầu ra từ mô hình (ví dụ LLM trả về markdown thay vì JSON)."""
    error_type = ErrorType.MODEL_OUTPUT_INVALID


class ModelConfigError(ModelError):
    """Lỗi cấu hình khởi tạo sai."""
    error_type = ErrorType.MODEL_CONFIG_INVALID


class EmbeddingDimensionMismatchError(ModelError):
    """Lỗi số chiều vector embedding không khớp với Vector DB."""
    error_type = ErrorType.EMBEDDING_DIMENSION_MISMATCH


class RerankInputInvalidError(ModelError):
    """Lỗi định dạng input khi gọi mô hình Rerank."""
    error_type = ErrorType.RERANK_INPUT_INVALID

class ContextLengthExceededError(ModelError):
    """ Lỗi context llm quá giới hạn"""
    error_type = ErrorType.CONTEXT_LENGTH_EXCEEDED

