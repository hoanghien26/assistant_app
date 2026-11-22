import pytest
import time
from app.core.recovery.circuitbreaker import CircuitBreaker, CircuitKey
from app.tool.registry.models import ToolDefinition, FailureDomain
from app.models.schemas import BaseModelConfig, ModelFailureDomain
from app.knowledge.reranker.list_model import RerankerConfig


def test_circuit_breaker_tool_failure_domains():
    cb = CircuitBreaker(default_local_threshold=2, default_global_threshold=5)

    # Agent domain
    t_agent = ToolDefinition(
        name="tool_agent",
        description="test",
        source="local",
        input_schema={},
        required_scopes=[],
        failure_domain=FailureDomain.AGENT,
    )
    local_k, global_k = cb.build_keys(t_agent, user_id="u1", agent_name="qa")
    assert local_k == "agent:qa:tool_agent:u1"
    assert global_k == "global:tool_agent"

    # User domain
    t_user = ToolDefinition(
        name="tool_user",
        description="test",
        source="local",
        input_schema={},
        required_scopes=[],
        failure_domain=FailureDomain.USER,
    )
    local_k, global_k = cb.build_keys(t_user, user_id="u1", agent_name="qa")
    assert local_k == "user:u1:tool_user"
    assert global_k == "global:tool_user"

    # Tool domain
    t_tool = ToolDefinition(
        name="tool_srv",
        description="test",
        source="local",
        input_schema={},
        required_scopes=[],
        failure_domain=FailureDomain.TOOL,
    )
    local_k, global_k = cb.build_keys(t_tool, user_id="u1", agent_name="qa")
    assert local_k == "tool:tool_srv"
    assert global_k == "global:tool_srv"

    # Global domain
    t_global = ToolDefinition(
        name="tool_glob",
        description="test",
        source="local",
        input_schema={},
        required_scopes=[],
        failure_domain=FailureDomain.GLOBAL,
    )
    local_k, global_k = cb.build_keys(t_global, user_id="u1", agent_name="qa")
    assert local_k == "global:tool_glob"
    assert global_k == "global:tool_glob"


def test_circuit_breaker_model_failure_domains():
    cb = CircuitBreaker(default_local_threshold=2, default_global_threshold=5)

    # LLM Model Config
    llm = BaseModelConfig(
        model_name="gpt-4o",
        type_model="llm",
        provider="openai",
        failure_domain=ModelFailureDomain.MODEL,
    )
    local_k, global_k = cb.build_keys(llm, user_id="u1")
    assert local_k == "model:llm:gpt-4o"
    assert global_k == "global:gpt-4o"

    # Reranker Config
    reranker = RerankerConfig(
        name="reranker.vi.primary",
        provider="hf_classifier",
        model_name="AITeamVN/Vietnamese_Reranker",
        type_model="reranker",
        failure_domain=ModelFailureDomain.MODEL,
        priority=1,
    )
    local_k, global_k = cb.build_keys(reranker, user_id="u1")
    assert local_k == "model:reranker:reranker.vi.primary"
    assert global_k == "global:reranker.vi.primary"

    # Model with USER domain (e.g. user specific API quota)
    llm_user = BaseModelConfig(
        model_name="claude-3-5-sonnet",
        type_model="llm",
        provider="anthropic",
        failure_domain=ModelFailureDomain.USER,
    )
    local_k, global_k = cb.build_keys(llm_user, user_id="u123")
    assert local_k == "user:u123:claude-3-5-sonnet"
    assert global_k == "global:claude-3-5-sonnet"


def test_circuit_breaker_flow_model_and_flapping():
    cb = CircuitBreaker(
        default_local_threshold=2,
        default_local_recovery=1,
        default_global_threshold=3,
        default_global_recovery=2,
    )

    model = BaseModelConfig(
        model_name="text-embedding-3-small",
        type_model="embedding",
        provider="openai",
        failure_domain=ModelFailureDomain.MODEL,
    )

    # 1. Ban đầu closed
    is_open, _ = cb.is_open(model, user_id="u1")
    assert is_open is False

    # 2. 1 failure -> vẫn closed
    cb.record_failure(model, user_id="u1")
    is_open, _ = cb.is_open(model, user_id="u1")
    assert is_open is False

    # 3. 2nd failure -> tripped open local
    cb.record_failure(model, user_id="u1")
    is_open, reason = cb.is_open(model, user_id="u1")
    assert is_open is True
    assert "local:model:embedding:text-embedding-3-small" in reason

    # 4. Success -> reset local, giảm dần global
    cb.record_success(model, user_id="u1")
    is_open, _ = cb.is_open(model, user_id="u1")
    assert is_open is False


def test_circuit_breaker_keyword_and_positional_compatibility():
    cb = CircuitBreaker(default_local_threshold=2)

    tool = ToolDefinition(
        name="notion_read",
        description="test",
        source="local",
        input_schema={},
        required_scopes=[],
        failure_domain=FailureDomain.USER,
    )

    # Positional args (old style)
    is_open_pos, _ = cb.is_open(tool, "u1", "agent_1")
    assert is_open_pos is False

    # Keyword args (new style)
    is_open_kw, _ = cb.is_open(tool=tool, user_id="u1", agent_name="agent_1")
    assert is_open_kw is False

