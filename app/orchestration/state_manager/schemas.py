import operator
from typing import Annotated, List, Dict, Any, Optional, Literal
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession
from ..api.schema.user_input import UserInput
from app.tool.registry.models import ToolDefinition

 ===========================================================
#  SHCEMA TOOL
# ===========================================================


class ToolCall(BaseModel):
    name: str = Field(description="Tên tool cần gọi")
    parameters: dict = Field(default_factory=dict, description="Tham số truyền vào tool")


class ToolResult(BaseModel):
    task_id: str
    tool_name: str
    output: Any = None
    error: Optional[str] = None

# ===========================================================
#  Task payload
# ===========================================================
class ToolPayload(BaseModel):
    tool: ToolCall
    

class SubagentPayload(BaseModel):
    agent: str                       # tên subagent
    goal: str                        # mục tiêu tự do
    graph: "TaskGraph | None" = None # plan con (nếu đã sinh sẵn)
    max_depth: int = 2
    handoff_schema: dict | None = None

class LLMPayload(BaseModel):
    prompt: str
    output_schema: dict | None = None

class HumanPayload(BaseModel):
    question: str
    options: list[str] | None = None

# ===========================================================
#  SHCEMA TASK GRAPH
# ===========================================================

class TaskStatus(str, Enum):
    PENDING = "PENDING"; RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"; FAILED  = "FAILED"
    SKIPPED = "SKIPPED"; COMPENSATED = "COMPENSATED"
    BLOCKED = "BLOCKED"; CANCELLED = "CANCELLED"

class ExecutorKind(str, Enum):
    TOOL      = "tool"
    SUBAGENT  = "subagent"
    LLM       = "llm"
    HUMAN     = "human"



class TaskDetail(BaseModel):
    id: str
    kind: ExecutorKind
    deps: list[str] = []
    retries: int = 0
    timeout_s: float | None = None
    # budget_tokens: int | None = None  phát triển budget sau
    priority: int = 0

    # --- Chung cho mọi executor ---
    status: TaskStatus = TaskStatus.PENDING
    result: dict | None = None
    error: str | None = None

    compensation_task_id: str | None = None
    compensation_reason: str | None = None
    # --- Payload đa hình, discriminated bởi `kind` ---
    payload: dict

class TaskGraph(BaseModel):
    id: str
    goal: str
    schema_version: str = "1.0"
    tasks: list[TaskDetail]   # envelope chung


    

class TaskDetail(BaseModel):
    """
    Chuẩn hóa theo Chiến lược Atomic Task: 1 Task tương ứng với 1 Tool và 1 mục tiêu duy nhất.
    """
    task_id: str = Field(description="ID duy nhất của task")
    task_description: str = Field(description="Mô tả chi tiết task")
    status: Literal["pending", "running", "passed", "failed", "skipped"] = "pending"
    tool: Optional[ToolCall] = Field(default=None, description="Tool duy nhất được gọi trong task atomic")
    tools: List[ToolCall] = Field(default_factory=list, description="Danh sách tool (hỗ trợ tương thích ngược)")
    error_message: Optional[str] = None

    @model_validator(mode="after")
    def sync_atomic_tool(self) -> "TaskDetail":
        """Đồng bộ 2 chiều giữa tool (Atomic) và tools (tương thích ngược)."""
        if self.tool is not None and not self.tools:
            self.tools = [self.tool]
        elif self.tools and self.tool is None:
            self.tool = self.tools[0]
        return self

    def get_tool(self) -> Optional[ToolCall]:
        """Lấy tool mục tiêu của Atomic Task."""
        return self.tool or (self.tools[0] if self.tools else None)


