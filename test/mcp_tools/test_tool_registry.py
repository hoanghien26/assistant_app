import pytest
import time
from unittest.mock import AsyncMock, MagicMock
from app.tool.registry.models import ToolDefinition
from app.tool.registry.registry import ToolRegistry, ToolDispatcher, RateLimiter
from app.tool.registry.tool import notion_search_tool, notion_read_tool, notion_connect_tool, notion_write_tool


def test_tool_registry_registration():
    reg = ToolRegistry()
    reg.register_mcp(notion_search_tool)
    reg.register_mcp(notion_read_tool)

    assert reg.get("notion_search").name == "notion_search"
    assert reg.get("notion_read").name == "notion_read"
    assert len(reg.all_tool()) == 2

    openai_tools = reg.to_openai_tools()
    assert len(openai_tools) == 2
    assert openai_tools[0]["function"]["name"] == "notion_search"
    assert "parameters" in openai_tools[0]["function"]


def test_tool_registry_not_found():
    reg = ToolRegistry()
    with pytest.raises(ValueError, match="not found in registry"):
        reg.get("non_existent_tool")


@pytest.mark.asyncio
async def test_dispatcher_schema_validation():
    reg = ToolRegistry()
    reg.register_mcp(notion_search_tool)
    dispatcher = ToolDispatcher(catalog=reg)

    # 1. Missing required field 'query'
    with pytest.raises(ValueError, match="Required field 'query' is missing"):
        dispatcher.validate_schema(notion_search_tool, {})

    # 2. Wrong type for page_size (expected int, got str)
    with pytest.raises(ValueError, match="expected integer"):
        dispatcher.validate_schema(notion_search_tool, {"query": "test", "page_size": "ten"})

    # 3. Invalid enum constraint for filter_type
    with pytest.raises(ValueError, match="expected one of"):
        dispatcher.validate_schema(notion_search_tool, {"query": "test", "filter_type": "invalid_type"})

    # 4. Valid schema
    validated = dispatcher.validate_schema(notion_search_tool, {"query": "valid query", "filter_type": "page"})
    assert validated["query"] == "valid query"


@pytest.mark.asyncio
async def test_dispatcher_scope_check():
    reg = ToolRegistry()
    reg.register_mcp(notion_write_tool)
    dispatcher = ToolDispatcher(catalog=reg)

    # User without notion:write scope
    user_with_read_only = {"user_id": "usr-1", "scopes": ["notion:read"]}
    with pytest.raises(PermissionError, match="missing scopes"):
        await dispatcher.check_scopes(user_with_read_only, notion_write_tool)

    # User with wildcard scope
    user_with_all = {"user_id": "usr-2", "scopes": ["*"]}
    assert await dispatcher.check_scopes(user_with_all, notion_write_tool) is True

    # User with exact required scope
    user_with_write = {"user_id": "usr-3", "scopes": ["notion:write"]}
    assert await dispatcher.check_scopes(user_with_write, notion_write_tool) is True


@pytest.mark.asyncio
async def test_dispatcher_rate_limiter():
    limiter = RateLimiter(max_calls=2, window_seconds=10)
    
    assert await limiter.check("user-abc") is True
    assert await limiter.check("user-abc") is True
    
    with pytest.raises(RuntimeError, match="exceeded 2 calls"):
        await limiter.check("user-abc")
