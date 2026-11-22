from enum import Enum
from typing import Optional


# =============================================================================
# 1. ENUMS
# =============================================================================

class ErrorType(Enum):
    """Phân loại lỗi theo ngữ nghĩa xử lý."""

    # --- Transient (retry được) ---
    TIMEOUT          = "timeout"
    CONNECTION       = "connection"
    SERVER_ERROR     = "server_error"
    RATE_LIMIT       = "rate_limit"
    SERVICE_DOWN     = "service_down"

    # --- Auth ---
    AUTH_EXPIRED     = "auth_expired"
    AUTH_INVALID     = "auth_invalid"
    PERMISSION       = "permission"
    PERMISSION_DENIED= "permission_denied"
    SCOPE_INSUFFICIENT = "scope_insufficient"

    # --- Input/Validation (permanent) ---
    INVALID_INPUT    = "invalid_input"
    TOOL_NOT_FOUND   = "tool_not_found"
    SCHEMA_MISMATCH  = "schema_mismatch"

    # --- Semantic (replan) ---
    EMPTY_RESULT     = "empty_result"
    INSUFFICIENT     = "insufficient"
    AMBIGUOUS        = "ambiguous"
    HALLUCINATION    = "hallucination"

    # --- Pipeline ---
    MAX_ITERATIONS   = "max_iterations"
    DEADLOCK         = "deadlock"

    # --- Model-specific errors (LLM, Embedding, Rerank) ---
    MODEL_LOAD_FAILED        = "model_load_failed"          # Lỗi tải trọng số, thiếu file, sai định dạng
    MODEL_INFERENCE_FAILED   = "model_inference_failed"     # Lỗi trong quá trình chạy suy luận
    MODEL_OUT_OF_MEMORY      = "model_out_of_memory"        # Tràn VRAM/RAM (OOM local)
    MODEL_OUTPUT_INVALID     = "model_output_invalid"       # Đầu ra không đúng cấu trúc (JSON lỗi, thiếu trường)
    MODEL_CONFIG_INVALID     = "model_config_invalid"       # Sai cấu hình khởi tạo (sai class, sai tham số)
    CONTEXT_LENGTH_EXCEEDED  = "context_length_exceeded"    # Vượt quá context window của mô hình
    # Embedding-specific errors
    EMBEDDING_DIMENSION_MISMATCH = "embedding_dimension_mismatch" # Lệch số chiều vector (ví dụ 768 vs 1536)
    RERANK_INPUT_INVALID         = "rerank_input_invalid"   # Lỗi định dạng input truyền vào mô hình Rerank

    # --- Fallback ---
    UNKNOWN          = "unknown"


class RecoveryAction(Enum):
    """Hành động phục hồi sau khi có lỗi."""

    RETRY            = "retry"            # retry ngay, không delay
    RETRY_BACKOFF    = "retry_backoff"    # retry sau N giây
    REFRESH_AUTH     = "refresh_auth"     # refresh token rồi retry
    FALLBACK         = "fallback"         # dùng tool/method khác
    REPLAN           = "replan"           # quay lại planning
    SKIP             = "skip"             # bỏ qua task, đi tiếp
    ASK_USER         = "ask_user"         # hỏi lại người dùng
    FAIL             = "fail"             # báo lỗi cho user
    HARD_FAIL        = "hard_fail"        # báo lỗi cho user và không retry dừng vòng lặp luôn
    # Model-specific recovery actions
    CHANGE_PARAMS    = "change_params"    # thay đổi tham số (batch_size, max_tokens, ...)
    FREE_RESOURCES   = "free_resources"   # giải phóng VRAM (evict, empty_cache) rồi retry


# =============================================================================
# 2. BASE AGENT ERROR
# =============================================================================

class AgentError(Exception):
    """Base class cho mọi lỗi trong Agent."""
    error_type: ErrorType = ErrorType.UNKNOWN
    retryable: bool = False
    user_message: str = "Đã xảy ra lỗi trong quá trình xử lý."

    def __init__(self, message: str = "", user_message: Optional[str] = None):
        super().__init__(message or self.__class__.__name__)
        if user_message:
            self.user_message = user_message

class ProcessExitError(Exception):
    """Wrapper cho subprocess exit bất thường (SIGKILL / OOM killer)."""
    def __init__(self, returncode: int, stderr: str = ""):
        self.returncode = returncode
        self.stderr = stderr
        super().__init__(f"Process exited with code {returncode}: {stderr[:200]}")
# =============================================================================
# 3. TRANSIENT ERRORS
# =============================================================================

class TransientError(AgentError):
    error_type = ErrorType.CONNECTION
    retryable = True


class TimeoutError_(TransientError):
    error_type = ErrorType.TIMEOUT


class ServerError(TransientError):
    error_type = ErrorType.SERVER_ERROR


class ServiceDownError(TransientError):
    error_type = ErrorType.SERVICE_DOWN


class RateLimitError(TransientError):
    error_type = ErrorType.RATE_LIMIT
    retryable = True

    def __init__(self, message: str = "", retry_after: int = 5):
        super().__init__(message)
        self.retry_after = retry_after


# =============================================================================
# 4. AUTH ERRORS
# =============================================================================

class AuthExpiredError(AgentError):
    error_type = ErrorType.AUTH_EXPIRED
    retryable = False


class AuthInvalidError(AgentError):
    error_type = ErrorType.AUTH_INVALID
    retryable = False


class PermissionError_(AgentError):
    error_type = ErrorType.PERMISSION
    retryable = False


# =============================================================================
# 5. INPUT & SCHEMA ERRORS
# =============================================================================

class ToolNotFoundError(AgentError):
    error_type = ErrorType.TOOL_NOT_FOUND
    retryable = False


class InvalidInputError(AgentError):
    error_type = ErrorType.INVALID_INPUT
    retryable = False


class SchemaMismatchError(AgentError):
    error_type = ErrorType.SCHEMA_MISMATCH
    retryable = False


# =============================================================================
# 6. SEMANTIC ERRORS
# =============================================================================

class SemanticError(AgentError):
    error_type = ErrorType.INSUFFICIENT
    retryable = False


class EmptyResultError(SemanticError):
    error_type = ErrorType.EMPTY_RESULT


class AmbiguousError(SemanticError):
    error_type = ErrorType.AMBIGUOUS


class HallucinationError(SemanticError):
    error_type = ErrorType.HALLUCINATION


# =============================================================================
# 7. PIPELINE ERRORS
# =============================================================================

class MaxIterationsError(AgentError):
    error_type = ErrorType.MAX_ITERATIONS
    retryable = False


class DeadlockError(AgentError):
    error_type = ErrorType.DEADLOCK
    retryable = False


class RecoveryNeeded(Exception):
    """
    Signal cho graph biết cần recovery đặc biệt.
    Được raise từ node execution khi RecoveryAction là REPLAN/ASK_USER/FAIL/SKIP.
    """

    def __init__(self, action: RecoveryAction, original: Exception):
        self.action = action
        self.original = original
        super().__init__(f"Recovery needed: {action.value} (from {type(original).__name__})")
