from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any


class QuestionAgentRequest(BaseModel):
    user_id: str = Field(default="default_user", description="ID của người dùng")
    user_input: str = Field(..., description="Câu hỏi hoặc yêu cầu sinh/sửa câu hỏi")
    api_key: Optional[str] = Field(default=None, description="API key cho authentication và tool access")
    intent: Optional[Literal["question_generation", "edit_question", "Q&A"]] = Field(
        default=None, description="Intent cụ thể (nếu bỏ trống, Agent sẽ tự classify)"
    )
    method: Optional[Literal["notion", "knowledge", "notion-knowledge"]] = Field(
        default="notion", description="Phương thức lấy nguồn kiến thức (mặc định notion)"
    )
    source_knowledge: Optional[List[str]] = Field(
        default=None, description="Danh sách tài liệu/page/nguồn context"
    )
    max_iterations: Optional[int] = Field(
        default=5, ge=1, le=10, description="Số vòng lặp tối đa của Agent pipeline"
    )


class QuestionAgentResponse(BaseModel):
    status: Literal["success", "failed", "partial"] = "success"
    intent: str = "question_generation"
    method: str = "notion"
    final_answer: str = Field(..., description="Nội dung câu trả lời hoặc câu hỏi được sinh ra")
    tasks: List[Dict[str, Any]] = Field(default_factory=list, description="Danh sách các subtasks đã lập kế hoạch và thực thi")
    error: Optional[str] = Field(default=None, description="Thông báo lỗi nếu có")
    iterations_count: int = Field(default=1, description="Số lần lặp mà Agent đã thực hiện")
