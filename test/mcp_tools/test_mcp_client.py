import pytest
from unittest.mock import AsyncMock, MagicMock
from app.mcp.mcp_client import MCPClient


@pytest.mark.asyncio
async def test_mcp_client_connect_and_list_tools():
    mock_server = MagicMock()
    mock_tool = MagicMock()
    mock_tool.name = "notion_search"
    mock_tool.description = "Search Notion"
    mock_tool.parameters = {"type": "object"}
    
    mock_server.list_tools = AsyncMock(return_value=[mock_tool])

    client = MCPClient(server_or_url=mock_server)
    connected = await client.connect()
    assert connected is True
    assert client.connected is True

    tools = await client.list_tools()
    assert len(tools) == 1
    assert tools[0]["name"] == "notion_search"
    assert tools[0]["description"] == "Search Notion"


@pytest.mark.asyncio
async def test_mcp_client_call_tool_success():
    mock_server = MagicMock()
    mock_server.list_tools = AsyncMock(return_value=[])
    mock_server.call_tool = AsyncMock(return_value={"status": "connected", "bot_id": "bot-999"})

    client = MCPClient(server_or_url=mock_server)
    res = await client.call_tool("notion_connect", {"api_key": "test_token"})
    
    assert res["status"] == "connected"
    assert res["bot_id"] == "bot-999"
    mock_server.call_tool.assert_called_once_with("notion_connect", {"api_key": "test_token"})


@pytest.mark.asyncio
async def test_mcp_client_call_tool_error():
    mock_server = MagicMock()
    mock_server.list_tools = AsyncMock(return_value=[])
    mock_server.call_tool = AsyncMock(side_effect=RuntimeError("Connection dropped"))

    client = MCPClient(server_or_url=mock_server)
    res = await client.call_tool("notion_read", {"page_id": "invalid"})
    
    assert "error" in res
    assert "Connection dropped" in res["error"]


@pytest.mark.asyncio
async def test_mcp_client_context_manager():
    mock_server = MagicMock()
    mock_server.list_tools = AsyncMock(return_value=[])
    
    async with MCPClient(server_or_url=mock_server) as client:
        assert client.connected is True
    
    assert client.connected is False
