from enum import Enum
from typing import Callable, Literal, Optional, List, Dict, Any
from pydantic import BaseModel, ConfigDict
from app.mcp.Sessionclient import AddressMCPServer

class FailureDomain(str, Enum):
    AGENT  = "agent"    # lỗi do agent-specific (params, prompt)
    USER   = "user"     # lỗi do user-specific (token, quota)
    TOOL   = "tool"     # lỗi do tool service (upstream down)
    GLOBAL = "global"   # lỗi do hạ tầng chung



class ServerDefinition(BaseModel):
    name: str 
    description: str
    required_scopes: list[str]
    address_mcp_server: AddressMCPServer | None
    tools: List[Any]
    server_type: Literal["self-host-mcp", "third-party-mcp", "local"]
    agent: Optional[List[str]] = None       # <-- quan trọng
    
class ToolDefinition(BaseModel):
    """Definition of a tool in the registry."""
    name: str
    description: str
    source: Literal["local", "mcp"]   # <-- quan trọng
    agent: Optional[List[str]] = None       # <-- quan trọng


    input_schema: dict
    
    required_scopes: list[str]
    handler: Callable | None = None   # chỉ có với local tools
    mcp_tool_name: str | None = None  # chỉ có với MCP tools
    mcp_server: str|None = None
    failure_domain: FailureDomain = FailureDomain.USER
    circuit_local_threshold: Optional[int] = None
    circuit_global_threshold: Optional[int] = None
    model_config = ConfigDict(arbitrary_types_allowed=True)



