import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from app.mcp.mcp_server import (
    notion_connect,
    notion_search,
    notion_read,
    notion_write,
    _extract_page_title,
    _extract_block_text,
)


@pytest.mark.asyncio
async def test_extract_page_title():
    page_data = {
        "properties": {
            "title": {
                "type": "title",
                "title": [{"plain_text": "My Test Page"}]
            }
        }
    }
    assert _extract_page_title(page_data) == "My Test Page"

    page_empty = {"properties": {}}
    assert _extract_page_title(page_empty) == "Untitled"


@pytest.mark.asyncio
async def test_extract_block_text():
    heading_block = {
        "type": "heading_1",
        "heading_1": {"rich_text": [{"plain_text": "Heading Title"}]}
    }
    assert _extract_block_text(heading_block) == "# Heading Title"

    bullet_block = {
        "type": "bulleted_list_item",
        "bulleted_list_item": {"rich_text": [{"plain_text": "Bullet Item"}]}
    }
    assert _extract_block_text(bullet_block) == "- Bullet Item"

    todo_block = {
        "type": "to_do",
        "to_do": {"rich_text": [{"plain_text": "Task Item"}], "checked": True}
    }
    assert _extract_block_text(todo_block) == "[x] Task Item"


@pytest.mark.asyncio
async def test_notion_connect_success():
    mock_client = AsyncMock()
    mock_client.users.me.return_value = {
        "id": "bot-123",
        "name": "TestBot",
        "bot": {"workspace_name": "Test Workspace"}
    }

    with patch("app.mcp.mcp_server._get_notion_async_client", return_value=mock_client):
        res = await notion_connect(api_key="secret_test")
        assert res["status"] == "connected"
        assert res["bot_id"] == "bot-123"
        assert res["bot_name"] == "TestBot"
        assert res["workspace_name"] == "Test Workspace"


@pytest.mark.asyncio
async def test_notion_connect_failure():
    with patch("app.mcp.mcp_server._get_notion_async_client", side_effect=Exception("Auth error")):
        res = await notion_connect(api_key="invalid_token")
        assert res["status"] == "error"
        assert "Auth error" in res["message"]


@pytest.mark.asyncio
async def test_notion_search_success():
    mock_client = AsyncMock()
    mock_client.search.return_value = {
        "results": [
            {
                "object": "page",
                "id": "page-1",
                "url": "https://notion.so/page-1",
                "last_edited_time": "2026-09-26T00:00:00.000Z",
                "properties": {
                    "title": {
                        "type": "title",
                        "title": [{"plain_text": "Weekly Notes"}]
                    }
                }
            },
            {
                "object": "database",
                "id": "db-1",
                "url": "https://notion.so/db-1",
                "last_edited_time": "2026-09-26T00:00:00.000Z",
                "title": [{"plain_text": "Tasks Database"}]
            }
        ]
    }

    with patch("app.mcp.mcp_server._get_notion_async_client", return_value=mock_client):
        res = await notion_search(query="notes", page_size=5, api_key="secret_test")
        assert res["status"] == "success"
        assert res["total_results"] == 2
        assert res["results"][0]["title"] == "Weekly Notes"
        assert res["results"][1]["title"] == "Tasks Database"


@pytest.mark.asyncio
async def test_notion_read_success():
    mock_client = AsyncMock()
    mock_client.pages.retrieve.return_value = {
        "id": "page-1",
        "url": "https://notion.so/page-1",
        "properties": {
            "title": {
                "type": "title",
                "title": [{"plain_text": "Architecture Doc"}]
            }
        }
    }
    mock_client.blocks.children.list.return_value = {
        "results": [
            {
                "type": "heading_1",
                "heading_1": {"rich_text": [{"plain_text": "Architecture"}]}
            },
            {
                "type": "paragraph",
                "paragraph": {"rich_text": [{"plain_text": "This is the system design."}]}
            }
        ]
    }

    with patch("app.mcp.mcp_server._get_notion_async_client", return_value=mock_client):
        res = await notion_read(page_id="page-1", api_key="secret_test")
        assert res["status"] == "success"
        assert res["title"] == "Architecture Doc"
        assert res["blocks_count"] == 2
        assert "# Architecture" in res["content"]
        assert "This is the system design." in res["content"]


@pytest.mark.asyncio
async def test_notion_write_success():
    mock_client = AsyncMock()
    mock_client.pages.create.return_value = {
        "id": "page-new-123",
        "url": "https://notion.so/page-new-123",
        "created_time": "2026-09-26T10:00:00.000Z"
    }

    with patch("app.mcp.mcp_server._get_notion_async_client", return_value=mock_client):
        res = await notion_write(
            parent_id="parent-page-id",
            title="Meeting Summary",
            content="Action items:\n- Finish MCP server\n- Write unit tests",
            is_database=False,
            api_key="secret_test"
        )
        assert res["status"] == "success"
        assert res["page_id"] == "page-new-123"
        assert res["title"] == "Meeting Summary"
        assert mock_client.pages.create.called
