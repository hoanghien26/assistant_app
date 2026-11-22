"""
Tool Knowledge Catalog & Server Registration Module.
Khởi tạo và đăng ký toàn bộ danh mục MCP Servers, Local Tools và đồng bộ vào SemanticRouter.
"""

import logging
from typing import List, Optional

from app.core.config import settings
from app.mcp.Sessionclient import AddressMCPServer
from app.tool.implementation.discovery_tool import discovery_tool, semantic_router
from app.tool.registry.models import FailureDomain, ServerDefinition, ToolDefinition
from app.tool.registry.registry import KNOWLEDGE_BASE_TOOL, ToolRegistry

logger = logging.getLogger(__name__)


# =============================================================================
# 1. LOCAL HANDLERS (PLACEHOLDERS / IMPLEMENTATIONS)
# =============================================================================

async def kb_vector_search_handler(query: str, top_k: int = 5, **kwargs) -> dict:
    """
    Local handler cho tìm kiếm vector trong Knowledge Base nội bộ.
    Hiện tại đóng vai trò adapter kết nối tới module Vector DB khi kích hoạt.
    """
    logger.info(f"[KB Vector Search] query='{query}' | top_k={top_k}")
    return {
        "status": "success",
        "query": query,
        "results": [
            {
                "chunk_id": f"chunk-{i}",
                "content": f"Kiến thức tham khảo liên quan tới '{query}' (mục {i+1}).",
                "score": round(0.95 - (i * 0.05), 3),
            }
            for i in range(min(top_k, 3))
        ],
    }


# =============================================================================
# 2. TOOL DEFINITIONS
# =============================================================================

notion_search_tool = ToolDefinition(
    name="notion_search",
    description="Search pages, notes, and databases in Notion workspace by query keyword.",
    source="mcp",
    mcp_tool_name="notion_search",
    mcp_server="notion",
    required_scopes=["notion:read"],
    failure_domain=FailureDomain.USER,
    input_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Từ khóa tìm kiếm tài liệu hoặc trang trong Notion workspace",
            }
        },
        "required": ["query"],
    },
)

notion_read_tool = ToolDefinition(
    name="notion_read",
    description="Read block content, properties, and markdown text by page_id from Notion workspace.",
    source="mcp",
    mcp_tool_name="notion_read",
    mcp_server="notion",
    required_scopes=["notion:read"],
    failure_domain=FailureDomain.USER,
    input_schema={
        "type": "object",
        "properties": {
            "page_id": {
                "type": "string",
                "description": "UUID hoặc ID của trang Notion cần đọc nội dung chi tiết",
            }
        },
        "required": ["page_id"],
    },
)

notion_write_tool = ToolDefinition(
    name="notion_write",
    description="Create new pages or append content blocks to a parent page in Notion workspace.",
    source="mcp",
    mcp_tool_name="notion_write",
    mcp_server="notion",
    required_scopes=["notion:write"],
    failure_domain=FailureDomain.USER,
    input_schema={
        "type": "object",
        "properties": {
            "parent_id": {
                "type": "string",
                "description": "ID của trang cha hoặc database ID chứa trang mới",
            },
            "title": {
                "type": "string",
                "description": "Tiêu đề của trang Notion cần tạo",
            },
            "content": {
                "type": "string",
                "description": "Nội dung văn bản (định dạng Markdown) được ghi vào trang",
            },
        },
        "required": ["parent_id", "title"],
    },
)

kb_vector_search_tool = ToolDefinition(
    name="kb_vector_search",
    description="Retrieve relevant textbook concepts, pedagogical lessons, and knowledge chunks from internal vector database.",
    source="local",
    handler=kb_vector_search_handler,
    required_scopes=[],
    failure_domain=FailureDomain.AGENT,
    input_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Nội dung hoặc chủ đề kiến thức cần truy xuất",
            },
            "top_k": {
                "type": "integer",
                "description": "Số lượng đoạn tri thức tối đa cần lấy (mặc định 5)",
                "default": 5,
            },
        },
        "required": ["query"],
    },
)


# =============================================================================
# 3. SERVER DEFINITIONS
# =============================================================================

def create_notion_server() -> ServerDefinition:
    return ServerDefinition(
        name="notion",
        description="Notion workspace integration server for pages, notes, and database search and creation.",
        server_type="self-host-mcp",
        required_scopes=["notion:read", "notion:write"],
        address_mcp_server=AddressMCPServer(
            name="notion",
            url=getattr(settings, "NOTION_MCP_URL", "http://localhost:8001/mcp"),
            provider="notion",
        ),
        tools=[notion_search_tool, notion_read_tool, notion_write_tool],
    )


def create_knowledge_base_server() -> ServerDefinition:
    return ServerDefinition(
        name="knowledge_base",
        description="Internal Knowledge Base vector database storage for textbooks, curriculum, and educational reference materials.",
        server_type="local",
        required_scopes=[],
        address_mcp_server=None,
        tools=[kb_vector_search_tool],
    )


def get_default_servers() -> List[ServerDefinition]:
    """Trả về danh mục toàn bộ các server MCP và Local."""
    return [
        create_notion_server(),
        create_knowledge_base_server(),
    ]


def get_default_tools() -> List[ToolDefinition]:
    """Trả về toàn bộ công cụ bao gồm tools thuộc servers và local meta-tools."""
    tools: List[ToolDefinition] = [
        discovery_tool,
        notion_search_tool,
        notion_read_tool,
        notion_write_tool,
        kb_vector_search_tool,
    ]
    return tools


# =============================================================================
# 4. REGISTRATION & INITIALIZATION ENGINE
# =============================================================================

def init_knowledge_tools(
    registry: Optional[ToolRegistry] = None,
    sync_router: bool = True,
) -> ToolRegistry:
    """
    Nạp toàn bộ Servers và Tools vào ToolRegistry và đồng bộ chỉ mục cho SemanticRouter.
    """
    target_registry = registry or KNOWLEDGE_BASE_TOOL

    servers = get_default_servers()
    for server in servers:
        target_registry.register_server(server)

    for tool in get_default_tools():
        if tool.source == "local":
            target_registry.register_local(tool)
        elif tool.source == "mcp":
            target_registry.register_mcp(tool)

    target_registry.create_knowledge_base_tool()

    if sync_router:
        try:
            semantic_router.servers = servers
            semantic_router._build_server_index()
            semantic_router._build_tool_indices()
            logger.info(
                f"[ToolKnowledge] Đã nạp thành công {len(servers)} servers và "
                f"{len(target_registry.all_tool())} tools vào Registry & SemanticRouter."
            )
        except Exception as e:
            logger.warning(f"[ToolKnowledge] Không thể build semantic index: {e}")

    return target_registry
