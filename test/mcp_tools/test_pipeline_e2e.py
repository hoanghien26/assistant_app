import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from app.tool.registry.registry import ToolRegistry, ToolDispatcher
from app.tool.registry.tool import register_notion_tools
from app.mcp.mcp_client import MCPClient


@pytest.mark.asyncio
async def test_e2e_notion_connect_pipeline():
    # 1. Setup registry & tools
    reg = ToolRegistry()
    register_notion_tools(reg)

    # 2. Mock MCP Server response
    mock_mcp_client = AsyncMock(spec=MCPClient)
    mock_mcp_client.call_tool.return_value = {
        "status": "connected",
        "bot_id": "bot-test-001",
        "bot_name": "AntigravityBot"
    }

    dispatcher = ToolDispatcher(catalog=reg, mcp_client=mock_mcp_client)

    mock_user = {"user_id": "usr-test", "scopes": ["notion:connect", "notion:read", "notion:write"]}

    # 3. Call tool via pipeline
    response = await dispatcher.call(
        tool_name="notion_connect",
        arguments={"api_key": "test_notion_key"},
        api_key="user_valid_api_key",
        user=mock_user,
    )

    # 4. Verify result
    assert "result" in response
    assert response["result"]["status"] == "connected"
    assert response["result"]["bot_id"] == "bot-test-001"
    mock_mcp_client.call_tool.assert_called_once_with(
        "notion_connect",
        {"api_key": "test_notion_key"}
    )


@pytest.mark.asyncio
async def test_e2e_notion_search_pipeline():
    reg = ToolRegistry()
    register_notion_tools(reg)

    mock_mcp_client = AsyncMock(spec=MCPClient)
    mock_mcp_client.call_tool.return_value = {
        "status": "success",
        "total_results": 1,
        "results": [{"id": "page-123", "title": "MCP Guide"}]
    }

    dispatcher = ToolDispatcher(catalog=reg, mcp_client=mock_mcp_client)

    mock_user = {"user_id": "usr-test", "scopes": ["notion:connect", "notion:read", "notion:write"]}

    response = await dispatcher.call(
        tool_name="notion_search",
        arguments={"query": "MCP Guide", "page_size": 5},
        api_key="valid_key",
        user=mock_user,
    )

    assert "result" in response
    assert response["result"]["total_results"] == 1
    assert response["result"]["results"][0]["title"] == "MCP Guide"


@pytest.mark.asyncio
async def test_e2e_notion_write_pipeline():
    reg = ToolRegistry()
    register_notion_tools(reg)

    mock_mcp_client = AsyncMock(spec=MCPClient)
    mock_mcp_client.call_tool.return_value = {
        "status": "success",
        "page_id": "page-new-999",
        "title": "New Doc",
        "message": "Page created successfully in Notion."
    }

    dispatcher = ToolDispatcher(catalog=reg, mcp_client=mock_mcp_client)
    mock_user = {"user_id": "usr-test", "scopes": ["notion:connect", "notion:read", "notion:write"]}

    response = await dispatcher.call(
        tool_name="notion_write",
        arguments={
            "parent_id": "parent-123",
            "title": "New Doc",
            "content": "Line 1\nLine 2"
        },
        api_key="valid_key",
        user=mock_user,
    )

    assert "result" in response
    assert response["result"]["status"] == "success"
    assert response["result"]["page_id"] == "page-new-999"


@pytest.mark.asyncio
async def test_e2e_pipeline_with_audit_log_mock():
    reg = ToolRegistry()
    register_notion_tools(reg)

    mock_mcp_client = AsyncMock(spec=MCPClient)
    mock_mcp_client.call_tool.return_value = {"status": "success", "content": "Content of doc"}

    mock_db = AsyncMock()
    mock_repo = MagicMock()
    mock_log_entry = MagicMock()
    mock_log_entry.id = "audit-log-uuid"
    mock_repo.create_audit_log = AsyncMock(return_value=mock_log_entry)
    mock_repo.update_audit_log = AsyncMock(return_value=mock_log_entry)

    dispatcher = ToolDispatcher(catalog=reg, mcp_client=mock_mcp_client)

    with patch("app.tool.registry.registry.AuditLogRepository", return_value=mock_repo):
        response = await dispatcher.call(
            tool_name="notion_read",
            arguments={"page_id": "page-123"},
            api_key="valid_api_key",
            db=mock_db,
            user={"user_id": "usr-test-123", "scopes": ["notion:read"], "role": "user"},
        )

        assert "result" in response
        assert mock_repo.create_audit_log.called
        assert mock_repo.update_audit_log.called
