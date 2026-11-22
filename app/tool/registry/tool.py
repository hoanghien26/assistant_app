"""
Backward compatibility module for tool imports.
Re-exports tool definitions and registration from tool_knowledge.
"""

from app.tool.registry.tool_knowledge import (
    get_default_servers,
    get_default_tools,
    init_knowledge_tools,
    kb_vector_search_tool,
    notion_read_tool,
    notion_search_tool,
    notion_write_tool,
)

# Aliases for legacy test compatibility
notion_connect_tool = notion_search_tool
register_notion_tools = init_knowledge_tools

__all__ = [
    "notion_search_tool",
    "notion_read_tool",
    "notion_write_tool",
    "notion_connect_tool",
    "kb_vector_search_tool",
    "init_knowledge_tools",
    "register_notion_tools",
    "get_default_servers",
    "get_default_tools",
]

