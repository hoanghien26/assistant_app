from typing import Annotated, List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from ..orchestration.state_manager import GlobalChatbotState,  UserConfigurable
from ..models.llm_factory import LLM_ROUTER
from ..api.schema.user_input import UserInput
from app.orchestration.recovery import RecoveryManager,RecoveryNeeded

class Route(BaseModel):
    step: Literal["QuestionAgent", "LanguageAgent"] = Field(
        "QuestionAgent", description="The next step in the routing process"
    )
    rewrite_input: Optional[str] = Field(None, description="Rewrite input")
    current_intent: Optional[str] = Field("question", description="Current intent: question or language")


DEFAULT_ROUTER_SYSTEM_PROMPT = """
You are a routing agent.

Determine whether the user request should be handled by:
1. QuestionAgent (for Q&A, math, quiz, question generation)
2. LanguageAgent (for any language tasks)

Rewrite the user's input when necessary. 

"""

llm_router = LLM_ROUTER.with_structured_output(Route)


class OrchestrationAgent:
    """
    Class điều phối luồng xử lý chính (Orchestration Graph).
    Quản lý việc định tuyến yêu cầu người dùng tới các Agent chuyên biệt (QuestionAgent, LanguageAgent,...).
    """

    def __init__(
        self,
        llm: Optional[Any] = None,
        system_prompt: Optional[str] = None,
        question_agent: Optional[Any] = None,
        recovery_manager: Optional[RecoveryManager] = None,
        fall_back_llm : Optional[List[Any]] = None,
    ):
        self._custom_llm = llm
        self._custom_question_agent = question_agent
        self.system_prompt = system_prompt or DEFAULT_ROUTER_SYSTEM_PROMPT
        self.recovery_manager = recovery_manager or RecoveryManager(agent_name="orchestration_agent")
        self.fall_back_llm = fall_back_llm or []
        self.graph: CompiledStateGraph = self._build_graph()

    @property
    def router_model(self):
        if self._custom_llm is not None:
            if hasattr(self._custom_llm, "with_structured_output"):
                return self._custom_llm.with_structured_output(Route)
            return self._custom_llm
        return llm_router

    def _prepare_llm_pool(self) -> List[Any]:
        """Tạo danh sách các model (kèm structured output) cho routing."""
        pool = [self.router_model]
        for m in (self.fall_back_llm or []):
            if hasattr(m, "with_structured_output"):
                pool.append(m.with_structured_output(Route))
            else:
                pool.append(m)
        return pool

    async def router_node(self, state: GlobalChatbotState) -> Dict[str, Any]:
        user_input_obj = state.get("user_current_input")
        user_input = user_input_obj.user_input if user_input_obj else ""
        
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=user_input),
        ]
        llm_pool = self._prepare_llm_pool()
        last_error = None
        for llm_index, current_llm in enumerate(llm_pool):
            retry_count = 0
            has_more_fallback = llm_index < len(llm_pool) - 1
            while retry_count <= self.recovery_manager.retry_policy.max_retries:
                try:
                    result: Route = await current_llm.ainvoke(messages)
                    intent = result.current_intent or ("question" if result.step == "QuestionAgent" else "language")
                    rewrite_input = result.rewrite_input or user_input
                    
                    return {
                        "messages": [HumanMessage(content=user_input)],
                        "current_intent": intent,
                        "rewrite_current_input": rewrite_input,
                        "current_task_status": "pending",
                    }
                except Exception as e:
                    last_error = e
                    decision = self.recovery_manager.recovery_policy.decide(
                        error=e,
                        retry_count=retry_count,
                        has_fallback=has_more_fallback,
                    )
                    if decision.action == RecoveryAction.RETRY_BACKOFF:
                        logger.warning(f"[Router LLM #{llm_index}] Retry backoff in {decision.delay_seconds:.1f}s due to {e}")
                        await asyncio.sleep(decision.delay_seconds)
                        retry_count += 1
                        self.recovery_manager.stats.total_retries += 1
                        continue
                    elif decision.action == RecoveryAction.RETRY:
                        logger.warning(f"[Router LLM #{llm_index}] Retrying immediately due to {e}")
                        retry_count += 1
                        self.recovery_manager.stats.total_retries += 1
                        continue
                    elif decision.action == RecoveryAction.FALLBACK:
                        logger.info(f"[Router LLM #{llm_index}] Switching to fallback LLM #{llm_index + 1}...")
                        break  # Thoát while để sang LLM tiếp theo trong for
                    else:  # FAIL hoặc HARD_FAIL
                        logger.error(f"[Router LLM #{llm_index}] Permanent failure: {e}")
                        break
        # Khi hết toàn bộ lượt retry của tất cả LLM trong pool
        return {
            "messages": [HumanMessage(content=user_input)],
            "current_intent": "unrecognized",
            "rewrite_current_input": user_input,
            "current_task_status": "failed",
            "final_answer": "Hệ thống tạm thời không thể phân tích được yêu cầu của bạn do sự cố kết nối mô hình. Vui lòng thử lại hoặc cung cấp thêm thông tin chi tiết.",
        }

            

    async def route_decision(self, state: GlobalChatbotState) -> str:
        intent = state.get("current_intent")
        if intent in ["question", "QuestionAgent"]:
            return "QuestionAgent"
        elif intent in ["language", "LanguageAgent"]:
            return "LanguageAgent"
        else:
            # Khi phân tích thất bại / unrecognized -> chuyển thẳng đến node final_output
            return "final_output"

    async def final_output_node(self, state: GlobalChatbotState) -> Dict[str, Any]:
        """Node thông báo kết thúc khi router không nhận diện được yêu cầu."""
        return {
            "current_task_status": "need_clarification",
            "final_answer": state.get(
                "final_answer",
                "Tôi chưa hiểu rõ yêu cầu của bạn. Bạn vui lòng mô tả chi tiết hơn nhé!",
            ),
        }

    

    async def question_agent_node(self, state: GlobalChatbotState, config: RunnableConfig) -> Dict[str, Any]:
        """
        Node xử lý cho QuestionAgent: tích hợp và kích hoạt QuestionAgent pipeline.
        """
        qa = self._custom_question_agent
        if qa is None:
            from .question_agent.question_agent import question_agent as default_qa
            qa = default_qa

        try:
            qa_result = await qa.ainvoke(state=state, config=config)
            final_ans = qa_result.get("final_answer", "")
            tasks = qa_result.get("tasks", [])
            tasks_dict = {}
            if isinstance(tasks, list):
                for t in tasks:
                    if hasattr(t, "task_id"):
                        tasks_dict[t.task_id] = t
            elif isinstance(tasks, dict):
                tasks_dict = tasks

            return {
                "next_agent": "QuestionAgent",
                "current_task_status": "completed",
                "final_answer": final_ans,
                "tasks": tasks_dict or state.get("tasks", {}),
            }
        except Exception as e:
            return {
                "next_agent": "QuestionAgent",
                "current_task_status": "failed",
                "final_answer": f"Lỗi xử lý tại QuestionAgent: {e}",
            }

    async def language_agent_node(self, state: GlobalChatbotState) -> Dict[str, Any]:
        """
        Node xử lý cho LanguageAgent.
        """
        return {
            "next_agent": "LanguageAgent",
            "current_task_status": "completed",
            "final_answer": "Processed by LanguageAgent",
        }

    def _build_graph(self) -> CompiledStateGraph:
        workflow = StateGraph(GlobalChatbotState)
        # Thêm các nodes
        workflow.add_node("router", self.router_node)
        workflow.add_node("QuestionAgent", self.question_agent_node)
        workflow.add_node("LanguageAgent", self.language_agent_node)
        workflow.add_node("final_output", self.final_output_node)
        # Cấu hình cạnh nối luồng
        workflow.add_edge(START, "router")
        workflow.add_conditional_edges(
            "router",
            self.route_decision,
            {
                "QuestionAgent": "QuestionAgent",
                "LanguageAgent": "LanguageAgent",
                "final_output": "final_output",
            },
        )
        workflow.add_edge("QuestionAgent", END)
        workflow.add_edge("LanguageAgent", END)
        workflow.add_edge("final_output", END)
        return workflow.compile()
    async def ainvoke(self, state: GlobalChatbotState, *args, **kwargs) -> Dict[str, Any]:
        return await self.graph.ainvoke(state, *args, **kwargs)
    def invoke(self, state: GlobalChatbotState, *args, **kwargs) -> Dict[str, Any]:
        return self.graph.invoke(state, *args, **kwargs)


# Khởi tạo instance mặc định
orchestration_agent = OrchestrationAgent()
