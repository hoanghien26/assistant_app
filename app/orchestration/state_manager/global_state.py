import operator
from typing import Annotated, List, Dict, Any, Optional, Literal
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession
from ..api.schema.user_input import UserInput
from app.tool.registry.models import ToolDefinition




class GlobalChatbotState(TypedDict):
    # Đầu vào người dùng
    user_current_input: UserInput
    rewrite_current_input: Optional[str]
    current_intent: Optional[str]
    
    recovery_router: Optional[Any]
    # bộ nhớ lịch sử
    messages: Annotated[List[BaseMessage], add_messages]
    
    # --- QUẢN LÝ LẬP KẾ HOẠCH (Gộp plan, pass, fail, error của bạn vào đây) ---
    tasks: Dict[str, TaskDetail]
    
    # --- DỮ LIỆU TRÍCH XUẤT VÀ TIẾN ĐỘ ---
    extracted_info: Dict[str, Any]  # Ví dụ: {"product_name": "Sản phẩm A"}
    current_task_status: str        # Trạng thái tổng của toàn bộ agent
    
    # --- ĐIỀU PHỐI ĐỒ THỊ ---
    next_agent: Optional[str]       # Tên node tiếp theo sẽ chạy
    final_answer: str

# user config 
class UserConfigurable(TypedDict, total=False):
    db: Optional[AsyncSession]
    user_repo: Optional[Any]
    user_id: Optional[str]
    api_key: Optional[str]
    user: Optional[Any]


    