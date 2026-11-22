import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.orchestration.recovery import (
    ErrorType,
    RecoveryAction,
    AgentError,
    TransientError,
    TimeoutError_,
    ServerError,
    ServiceDownError,
    RateLimitError,
    AuthExpiredError,
    AuthInvalidError,
    PermissionError_,
    ToolNotFoundError,
    InvalidInputError,
    SchemaMismatchError,
    EmptyResultError,
    AmbiguousError,
    HallucinationError,
    MaxIterationsError,
    DeadlockError,
    RecoveryNeeded,
    ErrorClassifier,
    RetryPolicy,
    RecoveryPolicy,
    CircuitBreaker,
    RecoveryManager,
)
from app.tool.registry.models import FailureDomain, ToolDefinition
from app.tool.tool_errors import (
    ToolSchemaError,
    ToolAuthError,
    ToolPermissionError,
    ToolScopeError,
    ToolRateLimitError,
    ToolExecutionError,
)


class DummyHttpError(Exception):
    def __init__(self, status_code: int):
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}")


# =============================================================================
# 1. ERROR CLASSIFIER TESTS
# =============================================================================

def test_classifier_agent_errors():
    classifier = ErrorClassifier()

    assert classifier.classify(TimeoutError_()) == ErrorType.TIMEOUT
    assert classifier.classify(ServerError()) == ErrorType.SERVER_ERROR
    assert classifier.classify(ServiceDownError()) == ErrorType.SERVICE_DOWN
    assert classifier.classify(RateLimitError()) == ErrorType.RATE_LIMIT
    assert classifier.classify(AuthExpiredError()) == ErrorType.AUTH_EXPIRED
    assert classifier.classify(AuthInvalidError()) == ErrorType.AUTH_INVALID
    assert classifier.classify(PermissionError_()) == ErrorType.PERMISSION
    assert classifier.classify(ToolNotFoundError()) == ErrorType.TOOL_NOT_FOUND
    assert classifier.classify(InvalidInputError()) == ErrorType.INVALID_INPUT
    assert classifier.classify(SchemaMismatchError()) == ErrorType.SCHEMA_MISMATCH
    assert classifier.classify(EmptyResultError()) == ErrorType.EMPTY_RESULT
    assert classifier.classify(AmbiguousError()) == ErrorType.AMBIGUOUS
    assert classifier.classify(HallucinationError()) == ErrorType.HALLUCINATION
    assert classifier.classify(MaxIterationsError()) == ErrorType.MAX_ITERATIONS
    assert classifier.classify(DeadlockError()) == ErrorType.DEADLOCK


def test_classifier_http_statuses():
    classifier = ErrorClassifier()

    assert classifier.classify(DummyHttpError(400)) == ErrorType.INVALID_INPUT
    assert classifier.classify(DummyHttpError(401)) == ErrorType.AUTH_EXPIRED
    assert classifier.classify(DummyHttpError(403)) == ErrorType.PERMISSION
    assert classifier.classify(DummyHttpError(404)) == ErrorType.TOOL_NOT_FOUND
    assert classifier.classify(DummyHttpError(408)) == ErrorType.TIMEOUT
    assert classifier.classify(DummyHttpError(429)) == ErrorType.RATE_LIMIT
    assert classifier.classify(DummyHttpError(500)) == ErrorType.SERVER_ERROR
    assert classifier.classify(DummyHttpError(503)) == ErrorType.SERVICE_DOWN


def test_classifier_builtins_and_patterns():
    classifier = ErrorClassifier()

    assert classifier.classify(asyncio.TimeoutError()) == ErrorType.TIMEOUT
    assert classifier.classify(ConnectionError("Connection lost")) == ErrorType.CONNECTION
    assert classifier.classify(ValueError("Bad value")) == ErrorType.INVALID_INPUT
    assert classifier.classify(KeyError("missing_key")) == ErrorType.SCHEMA_MISMATCH

    # Regex patterns
    assert classifier.classify(Exception("Rate limit exceeded")) == ErrorType.RATE_LIMIT
    assert classifier.classify(Exception("Unauthorized access")) == ErrorType.AUTH_INVALID
    assert classifier.classify(Exception("Forbidden request")) == ErrorType.PERMISSION
    assert classifier.classify(Exception("Query is ambiguous")) == ErrorType.AMBIGUOUS
    assert classifier.classify(Exception("Completely weird unknown error")) == ErrorType.UNKNOWN


def test_classifier_wrapped_tool_execution_error():
    classifier = ErrorClassifier()
    inner = asyncio.TimeoutError("timeout inside tool")
    wrapped = ToolExecutionError("Failed", tool_name="notion_search", original=inner)

    assert classifier.classify(wrapped) == ErrorType.TIMEOUT


# =============================================================================
# 2. RETRY POLICY TESTS
# =============================================================================

def test_retry_policy_decisions():
    policy = RetryPolicy(max_retries=3, base_delay=1.0, jitter=False)

    # 1. Retryable error within limit
    decision = policy.decide(ErrorType.TIMEOUT, retry_count=0)
    assert decision.should_retry is True
    assert decision.delay_seconds == 1.0

    decision = policy.decide(ErrorType.TIMEOUT, retry_count=1)
    assert decision.should_retry is True
    assert decision.delay_seconds == 2.0

    # 2. Max retries reached
    decision = policy.decide(ErrorType.TIMEOUT, retry_count=3)
    assert decision.should_retry is False

    # 3. Non-retryable error
    decision = policy.decide(ErrorType.AUTH_INVALID, retry_count=0)
    assert decision.should_retry is False

    # 4. Rate limit with retry_after
    decision = policy.decide(ErrorType.RATE_LIMIT, retry_count=0, retry_after=10)
    assert decision.should_retry is True
    assert decision.delay_seconds == 10.0


# =============================================================================
# 3. RECOVERY POLICY TESTS
# =============================================================================

def test_recovery_policy_decisions():
    classifier = ErrorClassifier()
    retry_policy = RetryPolicy(max_retries=2, base_delay=0.5, jitter=False)
    recovery_policy = RecoveryPolicy(classifier=classifier, retry_policy=retry_policy)

    # Auth expired -> REFRESH_AUTH
    dec = recovery_policy.decide(AuthExpiredError("expired"), retry_count=0)
    assert dec.action == RecoveryAction.REFRESH_AUTH

    # Auth invalid -> HARD_FAIL
    dec = recovery_policy.decide(AuthInvalidError("invalid"), retry_count=0)
    assert dec.action == RecoveryAction.HARD_FAIL

    # Ambiguous -> ASK_USER
    dec = recovery_policy.decide(AmbiguousError("unclear"), retry_count=0)
    assert dec.action == RecoveryAction.ASK_USER

    # Tool not found with fallback
    dec = recovery_policy.decide(ToolNotFoundError("missing"), retry_count=0, has_fallback=True)
    assert dec.action == RecoveryAction.FALLBACK

    # Tool not found without fallback -> REPLAN
    dec = recovery_policy.decide(ToolNotFoundError("missing"), retry_count=0, has_fallback=False)
    assert dec.action == RecoveryAction.REPLAN

    # Timeout with retries available -> RETRY_BACKOFF
    dec = recovery_policy.decide(TimeoutError_("slow"), retry_count=0)
    assert dec.action == RecoveryAction.RETRY_BACKOFF


# =============================================================================
# 4. CIRCUIT BREAKER TESTS
# =============================================================================

def test_circuit_breaker_flow():
    cb = CircuitBreaker(default_local_threshold=2, default_local_recovery=1)
    tool = ToolDefinition(
        name="notion_read",
        description="test",
        source="local",
        input_schema={},
        required_scopes=[],
        failure_domain=FailureDomain.USER,
    )

    # Initially closed
    is_open, _ = cb.is_open(tool, user_id="u123", agent_name="qa")
    assert is_open is False

    # 1st failure -> still closed
    cb.record_failure(tool, user_id="u123", agent_name="qa")
    is_open, _ = cb.is_open(tool, user_id="u123", agent_name="qa")
    assert is_open is False

    # 2nd failure -> tripped open
    cb.record_failure(tool, user_id="u123", agent_name="qa")
    is_open, reason = cb.is_open(tool, user_id="u123", agent_name="qa")
    assert is_open is True
    assert "user:u123:notion_read" in reason

    # Success records reset
    cb.record_success(tool, user_id="u123", agent_name="qa")
    is_open, _ = cb.is_open(tool, user_id="u123", agent_name="qa")
    assert is_open is False


# =============================================================================
# 5. RECOVERY MANAGER TESTS
# =============================================================================

@pytest.mark.asyncio
async def test_recovery_manager_success():
    manager = RecoveryManager(agent_name="qa_test")

    async def successful_fn():
        return {"status": "ok", "data": "question_1"}

    result = await manager.execute_with_recovery(successful_fn)
    assert result["status"] == "ok"
    assert manager.stats.total_attempts == 1


@pytest.mark.asyncio
async def test_recovery_manager_retry_transient():
    manager = RecoveryManager(agent_name="qa_test", max_retries=2, base_delay=0.01)
    call_count = {"count": 0}

    async def flaky_fn():
        call_count["count"] += 1
        if call_count["count"] < 2:
            raise asyncio.TimeoutError("Timeout error")
        return "Recovered after retry"

    result = await manager.execute_with_recovery(flaky_fn)
    assert result == "Recovered after retry"
    assert call_count["count"] == 2
    assert manager.stats.total_retries == 1


@pytest.mark.asyncio
async def test_recovery_manager_auth_refresh():
    manager = RecoveryManager(agent_name="qa_test", base_delay=0.01)
    refreshed = {"done": False}

    async def auth_failed_then_ok():
        if not refreshed["done"]:
            raise AuthExpiredError("Token expired")
        return "Auth Success"

    async def refresh_token():
        refreshed["done"] = True

    result = await manager.execute_with_recovery(
        auth_failed_then_ok,
        refresh_auth_fn=refresh_token,
    )
    assert result == "Auth Success"
    assert refreshed["done"] is True


@pytest.mark.asyncio
async def test_recovery_manager_fallback():
    manager = RecoveryManager(agent_name="qa_test")

    async def primary_fn():
        raise ToolNotFoundError("Tool missing")

    async def fallback_fn():
        return "Fallback content"

    result = await manager.execute_with_recovery(
        primary_fn,
        has_fallback=True,
        fallback_fn=fallback_fn,
    )
    assert result == "Fallback content"


@pytest.mark.asyncio
async def test_recovery_manager_signal_recovery_needed():
    manager = RecoveryManager(agent_name="qa_test")

    async def ambiguous_fn():
        raise AmbiguousError("Need more info")

    with pytest.raises(RecoveryNeeded) as exc_info:
        await manager.execute_with_recovery(ambiguous_fn)

    assert exc_info.value.action == RecoveryAction.ASK_USER
