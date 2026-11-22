# app/tool/errors.py
from typing import List, Optional, Any
from app.orchestration.recovery import AgentError, ErrorType


class ToolSchemaError(AgentError, ValueError):
    """Lỗi validate schema của tool arguments."""
    error_type = ErrorType.INVALID_INPUT
    retryable = False

    def __init__(
        self,
        message: str,
        field: Optional[str] = None,
        expected: Optional[str] = None,
        got: Optional[str] = None,
        tool_name: Optional[str] = None,
    ):
        super().__init__(message)
        self.field = field
        self.expected = expected
        self.got = got
        self.tool_name = tool_name


class ToolAuthError(AgentError, PermissionError):
    """
    Lỗi xác thực.
    - reason="token_expired" → AUTH_EXPIRED → có thể refresh
    - reason="invalid"       → AUTH_INVALID → phải login lại
    """
    retryable = False

    def __init__(
        self,
        message: str,
        reason: str = "invalid",     # "token_expired" | "invalid" | "missing"
        status_code: int = 401,
    ):
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code
        self.error_type = (
            ErrorType.AUTH_EXPIRED if reason == "token_expired"
            else ErrorType.AUTH_INVALID
        )


class ToolPermissionError(AgentError, PermissionError):
    """
    Lỗi role không đủ. KHÔNG fix được.
    """
    error_type = ErrorType.PERMISSION_DENIED
    retryable = False

    def __init__(
        self,
        message: str,
        user_role: Optional[str] = None,
        required_role: Optional[str] = None,
    ):
        super().__init__(message)
        self.user_role = user_role
        self.required_role = required_role


class ToolScopeError(AgentError, PermissionError):
    """
    Lỗi thiếu scope. Có thể fallback hoặc xin cấp.
    """
    error_type = ErrorType.SCOPE_INSUFFICIENT
    retryable = False

    def __init__(
        self,
        message: str,
        tool_name: str,
        required_scopes: List[str],
        current_scopes: List[str],
    ):
        super().__init__(message)
        self.tool_name = tool_name
        self.required_scopes = required_scopes
        self.current_scopes = current_scopes

    @property
    def missing_scopes(self) -> List[str]:
        return [s for s in self.required_scopes if s not in self.current_scopes]


class ToolRateLimitError(AgentError, RuntimeError):
    error_type = ErrorType.RATE_LIMIT
    retryable = True

    def __init__(self, message: str = "Rate limit exceeded", retry_after: int = 5):
        super().__init__(message)
        self.retry_after = retry_after
        self.status_code = 429


class ToolExecutionError(AgentError, RuntimeError):
    """
    Lỗi khi thực thi tool (bên trong handler/MCP).
    Classifier sẽ phân loại lại dựa vào exception gốc.
    """
    error_type = ErrorType.UNKNOWN
    retryable = False

    def __init__(self, message: str, tool_name: str, original: Exception):
        super().__init__(message)
        self.tool_name = tool_name
        self.original = original