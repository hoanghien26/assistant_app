
import operator
from typing import Annotated, List, Dict, Any, Optional, Literal
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession
from ..api.schema.user_input import UserInput
from app.tool.registry.models import ToolDefinition

class QuestionAgentState(TypedDict):
    # ===== INPUT =====
    rewrite_current_input: str
    messages: Annotated[List[BaseMessage], add_messages]

    # ===== CLASSIFICATION =====
    intent: Literal["question_generation", "edit_question", "Q&A"]
    method: Literal["notion", "knowledge", "notion-knowledge"]
    source_knowledge: Optional[List[str]]
    is_taskgraph: bool

    # ===== PLANNING & EXECUTION =====
    tasks: Annotated[List[TaskDetail], operator.add]   # nối list giữa các lần planning
    pending_tasks: List[TaskDetail]

     # ===== EXECUTION (parallel-safe với reducer) =====
    tool_results: Annotated[List[ToolResult], operator.add]
    executed_task_ids: Annotated[List[str], operator.add]
    dropped_task_ids: Annotated[List[str], operator.add]

    # available tool knowledge
    available_tools: Optional[List[ToolDefinition]]
     # ===== CONTROL =====
    iteration: int
    max_iterations: int
    max_retries: int
    error_count: int

    # ===== OUTPUT =====
    is_sufficient: bool
    final_answer: str
    user_answer: Optional[str]
