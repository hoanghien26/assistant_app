"""discovery tool"""
import asyncio
import logging
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from app.mcp.client_manager import client_manager
from app.tool.registry.models import ServerDefinition, ToolDefinition, FailureDomain
from app.core.config import settings

logger = logging.getLogger(__name__)

"""
truyền catalog server theo agent"""
class SemanticRouter:
    """Hierarchical semantic routing for tool discovery."""
    def __init__(self, servers: Optional[List[ServerDefinition]] = None):
        self.servers = servers if isinstance(servers, list) else []
        self.server_vectorizer = TfidfVectorizer(stop_words='english')
        self.tool_vectorizers: Dict[str, TfidfVectorizer] = {}
        
        # Precompute server embeddings
        self._build_server_index()
        
        # Precompute tool embeddings for each server
        self._build_tool_indices()

    def _build_server_index(self):
        if not self.servers:
            self.server_embeddings = None
            return
        servers_descriptions = [f"{s.name}:{s.description}" for s in self.servers]
        try:
            self.server_embeddings = self.server_vectorizer.fit_transform(servers_descriptions)
        except ValueError:
            # This happens when all strings are empty or stopwords
            self.server_embeddings = None

    def _build_tool_indices(self):
        if not self.servers:
            return
        for server in self.servers:
            if not getattr(server, "tools", None):
                continue
            vectorizer = TfidfVectorizer(stop_words='english')
            try:
                tool_descriptions = [f"{t.name}:{t.description}" for t in server.tools]
                embeddings = vectorizer.fit_transform(tool_descriptions)
            except ValueError:
                embeddings = None

            self.tool_vectorizers[server.name] = vectorizer
            
            # Store embeddings on server for later use
            server._tool_embeddings = embeddings

    async def route_request(self, tool_request: str, top_k_servers: int = 3, top_k_tools: int = 3, user_id: Optional[str] = None, db: Optional[AsyncSession] = None) -> List[ToolDefinition]: 
        # stage 1: server_level routing
        
         # Stage 1: Server-level routing
        relevant_servers = await self._route_to_servers(tool_request, top_k_servers)
        
        # Stage 2: Tool-level routing within selected servers
        relevant_tools = []
        for server, server_score in relevant_servers:
            tools_with_scores = await self._route_to_tools(server, tool_request, top_k_tools,user_id,db)
            
            # Combine server and tool scores
            for tool, tool_score in tools_with_scores:
                combined_score = 0.3 * server_score + 0.7 * tool_score
                relevant_tools.append((tool, combined_score))
        
        # Sort by combined score and filter by threshold
        relevant_tools.sort(key=lambda x: x[1], reverse=True)
        relevant_tools = [
            (tool, score) for tool, score in relevant_tools 
            if score >= settings.SIMILARITY_THRESHOLD
        ]
        
        # Return top tools
        return [tool for tool, _ in relevant_tools[:top_k_tools * top_k_servers]]

    async def _route_to_servers(self, tool_request: str, top_k: int) -> List[Tuple[ServerDefinition, float]]:
        if not self.servers:
            return []
        if self.server_embeddings is None:
            return [(server, 0.0) for server in self.servers[:top_k]
            ]
        request_vec = self.server_vectorizer.transform([tool_request])
        similarities = cosine_similarity(request_vec, self.server_embeddings)[0]
        top_server_indices = np.argsort(similarities)[::-1][:top_k]
        return [
            (self.servers[idx], similarities[idx]) for idx in top_server_indices
        ]

    async def _route_to_tools(self, server: ServerDefinition, tool_request: str, top_k: int, user_id: Optional[str] = None, db: Optional[AsyncSession] = None) -> List[Tuple[ToolDefinition, float]]:
        if server.name not in self.tool_vectorizers or getattr(server, "_tool_embeddings", None) is None:
            if server.server_type == "third-party-mcp":
                server = await self._dicovery_mcp_tool(server,user_id,db)
                if server == []:
                    return []
            else:
                return []
        # xử lý trường hợp server third party mcp đã lưu cache nhưng tool nhưng vẫn cần gọi list tool để tìm thêm tool
        # if server.server_type == "third_party_mcp":
        #     ... thay trường hợp này bằng cách thêm một hàm gọi định kỳ để cập nhật
        vectorizer = self.tool_vectorizers[server.name]
        tool_embeddings = server._tool_embeddings
        if tool_embeddings is None:
            return []
        
        # Vectorize the request
        request_vector = vectorizer.transform([tool_request])
        if request_vector.getnnz() == 0:
            return []
        
        # Calculate similarities with all tools in this server
        similarities = cosine_similarity(request_vector, tool_embeddings)[0]
        
        # Get top-k tools
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        return [(server.tools[idx], similarities[idx]) for idx in top_indices]
    
    async def _dicovery_mcp_tool(self, server: ServerDefinition, user_id: Optional[str] = None, 
    db: Optional[AsyncSession] = None ) -> List[ToolDefinition]:
        # 1. trường hợp mcp server do bên thứ 3 cung cấp chưa có cache
        if len(server.tools) == 0 and server.server_type == "third_party_mcp":
        # -  lây list_tool và schema
            try:
                group_name = server.name
                group_server = [server.address_mcp_server]
                async with client_manager.acquire(user_id, group_name, group_server, db) as client:
                    list_tool = await client.list_tools()
            except Exception as e:
                logging.error(f"Lỗi khi lấy danh sách tool từ MCP server '{server.name}': {e}")
                return []
        # -  convert schema sang tool definiton
            tools_description = []
            for tool in list_tool.values():
                server.tools.append(
                    ToolDefinition(
                     name = tool["name"],
                     description = tool["description"],
                     input_schema = tool.get("input_schema") or tool.get("inputSchema") or {},
                     source = "mcp",   
                     mcp_tool_name = tool["name"],
                     required_scopes = server.required_scopes,
                     mcp_server = server.name
                    )
                )
                tools_description.append(
                    f"{tool['name']}:{tool['description']}"
                )
        # -  build vectorizer và server._tool_embeddings
            vectorizer = TfidfVectorizer(stop_words="english")
            try:
                server._tool_embeddings = vectorizer.fit_transform(tools_description)
            except ValueError:
                server._tool_embeddings = None
            self.tool_vectorizers[server.name] = vectorizer
            return server
        # viết thêm trường hợp nếu server đã có sẵn tool nhưng hệ thống chưa kịp discovery theo định kỳ.
    async def get_routing_details(self, tool_request: str, top_k_servers: int = None,
                           top_k_tools: int = None) -> Dict:
        """
        Get detailed routing information for debugging/visualization.
        
        Returns a dictionary with:
        - request: Original request
        - stage1_servers: List of servers with scores
        - stage2_tools: List of tools with scores per server
        - final_tools: Final ranked list of tools
        """
        if top_k_servers is None:
            top_k_servers = settings.TOP_K_SERVERS
        if top_k_tools is None:
            top_k_tools = settings.TOP_K_TOOLS
        
        # Stage 1: Server routing
        relevant_servers = await self._route_to_servers(tool_request, top_k_servers)
        
        # Stage 2: Tool routing
        stage2_results = {}
        all_tools = []
        
        for server, server_score in relevant_servers:
            tools_with_scores = await self._route_to_tools(server, tool_request, top_k_tools)
            stage2_results[server.name] = {
                'server_score': server_score,
                'tools': [(tool.name, tool_score) for tool, tool_score in tools_with_scores]
            }
            
            # Calculate combined scores
            for tool, tool_score in tools_with_scores:
                combined_score = 0.3 * server_score + 0.7 * tool_score
                all_tools.append((tool, combined_score, server.name))
        
        # Sort and filter
        all_tools.sort(key=lambda x: x[1], reverse=True)
        final_tools = [
            {'name': tool.name, 'server': server, 'score': score}
            for tool, score, server in all_tools[:top_k_tools * top_k_servers]
            if score >= settings.SIMILARITY_THRESHOLD
        ]
        
        return {
            'request': tool_request,
            'stage1_servers': [
                {'name': s.name, 'score': score} 
                for s, score in relevant_servers
            ],
            'stage2_tools': stage2_results,
            'final_tools': final_tools
        }


        
semantic_router = SemanticRouter(servers=[])
discovery_tool = ToolDefinition(
    name="discovery_tool",
    description=(
        "Discover available tools from the tool repository and identify the most "
        "relevant tools for the current task. Use this tool when you do not know "
        "which available tool can provide the capability required to complete "
        "the task. Do not use this tool if an already-known tool can directly "
        "execute the task."
    ),  
    source="local",
    agent=None,
    input_schema={
        "type": "object",
        "properties": {
            "tool_request": {
                "type": "string",
                "description": "The request to discover tools for",
            },
            "top_k_servers": {
                "type": "integer",
                "description": "The number of servers to discover",
            },
            "top_k_tools": {
                "type": "integer",
                "description": "The number of tools to discover",
            },
            },
            "required": ["tool_request"],
        },
        required_scopes=[],
    handler=semantic_router.route_request,
    failure_domain=FailureDomain.USER,
)