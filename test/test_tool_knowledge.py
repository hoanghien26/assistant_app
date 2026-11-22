import pytest
from app.tool.registry.registry import ToolRegistry, tool_dispatcher, KNOWLEDGE_BASE_TOOL
from app.tool.registry.tool_knowledge import (
    init_knowledge_tools,
    get_default_servers,
    get_default_tools,
    notion_search_tool,
    notion_read_tool,
    notion_write_tool,
    kb_vector_search_tool,
)
from app.tool.implementation.discovery_tool import semantic_router, discovery_tool


def test_default_servers_and_tools_definitions():
    servers = get_default_servers()
    server_names = [s.name for s in servers]
    assert "notion" in server_names
    assert "knowledge_base" in server_names

    tools = get_default_tools()
    tool_names = [t.name for t in tools]
    assert "discovery_tool" in tool_names
    assert "notion_search" in tool_names
    assert "notion_read" in tool_names
    assert "notion_write" in tool_names
    assert "kb_vector_search" in tool_names


def test_init_knowledge_tools_registration():
    custom_registry = ToolRegistry()
    init_knowledge_tools(custom_registry, sync_router=False)

    assert custom_registry.get("notion_search").name == "notion_search"
    assert custom_registry.get("notion_read").name == "notion_read"
    assert custom_registry.get("notion_write").name == "notion_write"
    assert custom_registry.get("kb_vector_search").name == "kb_vector_search"
    assert custom_registry.get("discovery_tool").name == "discovery_tool"

    # Kiểm tra không bị duplicate khi gọi init nhiều lần
    init_knowledge_tools(custom_registry, sync_router=False)
    assert len([t for t in custom_registry.all_tool() if t.name == "notion_search"]) == 1


@pytest.mark.asyncio
async def test_semantic_router_synced_with_knowledge_tools():
    # Nạp và đồng bộ router
    init_knowledge_tools(KNOWLEDGE_BASE_TOOL, sync_router=True)

    assert len(semantic_router.servers) >= 2
    server_names = [s.name for s in semantic_router.servers]
    assert "notion" in server_names
    assert "knowledge_base" in server_names

    # Test định tuyến khám phá tool Notion
    matched_notion_tools = await semantic_router.route_request(
        tool_request="search pages and notes in notion workspace",
        top_k_servers=2,
        top_k_tools=2,
    )
    assert len(matched_notion_tools) > 0
    matched_names = [t.name for t in matched_notion_tools]
    assert "notion_search" in matched_names

    # Test định tuyến khám phá tool Knowledge Base
    matched_kb_tools = await semantic_router.route_request(
        tool_request="retrieve textbook concepts and curriculum questions from internal knowledge base",
        top_k_servers=2,
        top_k_tools=2,
    )
    assert len(matched_kb_tools) > 0
    matched_kb_names = [t.name for t in matched_kb_tools]
    assert "kb_vector_search" in matched_kb_names


def test_tool_dispatcher_get_tool():
    init_knowledge_tools(KNOWLEDGE_BASE_TOOL, sync_router=False)
    tool = tool_dispatcher.get_tool("notion_search")
    assert tool.name == "notion_search"
    assert tool.source == "mcp"

