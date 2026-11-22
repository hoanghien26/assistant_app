import logging
import asyncio
from typing import Annotated, List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field, ConfigDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send, interrupt
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from app.api.schema.user_input import UserInput
from app.orchestration.state_manager import (
    GlobalChatbotState,
    QuestionAgentState,
    TaskDetail,
    ToolCall,
    ToolResult,
)
from app.tool.registry.models import ToolDefinition
from app.tool.registry.registry import KNOWLEDGE_BASE_TOOL , tool_dispatcher, ToolRegistry, ToolDispatcher
from app.tool.registry.tool_registry import discovery_tool
from app.orchestration.recovery import (
    RecoveryManager,
    RecoveryNeeded,
    recovery_manager,
    RecoveryAction,
)
from app.agent.question_agent.prompt import Intent_prompts, planning_prompts, classify_intent
from app.models.llm_factory import LLM_ROUTER, LLMFactory

logger = logging.getLogger(__name__)




class QuestionAgentContext(BaseModel):
    db: Optional[Any] = None
    user: Optional[Any] = None
    user_repo: Optional[Any] = None
    api_key: Optional[str] = None
    user_id: Optional[str] = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

class Intent(BaseModel):
    name: Literal["question_generation", "question_editting", "knowlede_qa"] = Field(description="Tên intent")
    reason: str = Field(description="Lý do chọn intent")

class QuestionIntentClassification(BaseModel):
    intents: List[Intent] = Field(description="Danh sách các intent")
    requires_clarification: bool = Field(description="Cần làm rõ thông tin từ user")
    clarification_reason: Optional[str] = Field(description="Lý do cần làm rõ thông tin")
    rewrite_query: str = Field(description="Câu hỏi được viết lại phù hợp cho planner")

class PlanningOutput(BaseModel):
    """Output của LLM Planner."""
    tasks: List[TaskDetail] = Field(default_factory=list)

# cần truyền available tool vào context tránh trường hơp userA load tool thì userB cũng load tool
class QuestionAgent:
    def __init__(
        self,
        planning_model: Optional[Any] = None,
        classify_model: Optional[Any] = None,
        recovery_manager: Optional[RecoveryManager] = None,
        model_router: Optional[Any] = None,
        fallback_llm: Optional[List[Any]] = None,
    ):
        self.model_router = model_router
        self.classify_model = classify_model or LLM_ROUTER
        self.planning_model = planning_model or LLM_ROUTER
        self.fallback_llm = fallback_llm or []
        self.recovery_manager = recovery_manager or RecoveryManager(agent_name="question_agent")
        self.available_tools: List[ToolDefinition] = [discovery_tool]
        self.graph: CompiledStateGraph = self._build_graph()

    def _prepare_classify_pool(self) -> List[Any]:
        """Tạo danh sách các model (bọc structured output) cho intent classification."""
        pool = []
        base_models = [self.classify_model]
        if self.fallback_llm:
            base_models.extend(self.fallback_llm)

        for m in base_models:
            if hasattr(m, "with_structured_output"):
                pool.append(m.with_structured_output(QuestionIntentClassification))
            else:
                pool.append(m)
        return pool

    async def _classify_intent(self, state: QuestionAgentState) -> dict:
        recent_msgs = (state.get("messages") or [])[-6:]
        history = "\n".join(f"- {getattr(m, 'type', 'user')}: {str(getattr(m, 'content', m))[:200]}" for m in recent_msgs)
        prompt = classify_prompt(state.get("rewrite_current_input", ""), history)

        llm_pool = self._prepare_classify_pool()
        cls: Optional[QuestionIntentClassification] = None
        last_error = None

        for llm_index, current_llm in enumerate(llm_pool):
            retry_count = 0
            has_more_fallback = llm_index < len(llm_pool) - 1

            while retry_count <= self.recovery_manager.retry_policy.max_retries:
                try:
                    self.recovery_manager.stats.total_attempts += 1
                    cls = await current_llm.ainvoke(prompt)
                    break  # Thành công -> thoát vòng lặp retry
                except Exception as e:
                    last_error = e
                    decision = self.recovery_manager.recovery_policy.decide(
                        error=e,
                        retry_count=retry_count,
                        has_fallback=has_more_fallback,
                    )

                    if decision.action == RecoveryAction.RETRY_BACKOFF:
                        logger.warning(
                            f"[ClassifyIntent LLM #{llm_index}] Retry backoff in {decision.delay_seconds:.1f}s due to: {e}"
                        )
                        await asyncio.sleep(decision.delay_seconds)
                        retry_count += 1
                        self.recovery_manager.stats.total_retries += 1
                        continue

                    elif decision.action == RecoveryAction.RETRY:
                        logger.warning(
                            f"[ClassifyIntent LLM #{llm_index}] Retrying immediately due to: {e}"
                        )
                        retry_count += 1
                        self.recovery_manager.stats.total_retries += 1
                        continue

                    elif decision.action == RecoveryAction.FALLBACK:
                        logger.info(
                            f"[ClassifyIntent LLM #{llm_index}] Switching to fallback LLM #{llm_index + 1}..."
                        )
                        break  # Thoát while để chuyển sang LLM tiếp theo trong pool

                    else:  # FAIL hoặc HARD_FAIL
                        logger.error(f"[ClassifyIntent LLM #{llm_index}] Permanent failure: {e}")
                        break

            if cls is not None:
                break  # Đã có kết quả -> thoát for

        if cls is not None:
            intent = cls.intent
            method = cls.method
            source_knowledge = cls.source_knowledge
            is_taskgraph = cls.is_taskgraph
        else:
            logger.warning(
                f"[ClassifyIntent] Toàn bộ LLM pool thất bại ({last_error}). Áp dụng default fallback intent."
            )
            intent = "question_generation"
            method = "notion"
            source_knowledge = None
            is_taskgraph = False

        return {
            "intent": intent,
            "method": method,
            "source_knowledge": source_knowledge,
            "is_taskgraph": is_taskgraph,
            "iteration": 0,
            "error_count": 0 if cls is not None else 1,
            "max_retries": 3,
            "max_iterations": 5,
            "is_sufficient": False,
        }

    async def _planning(self, state: QuestionAgentState) -> dict:
        recent_msgs = (state.get("messages") or [])[-6:]
        history = "\n".join(f"- {getattr(m, 'type', 'user')}: {str(getattr(m, 'content', m))[:200]}" for m in recent_msgs)
        intent_prompts = Intent_prompts
        intent_instruction = intent_prompts.get(state.get("intent", "question_generation"), "process the user's request")
        available_tools = state.get("available_tools", [])
        # Bỏ qua kết quả đã bị drop (task cũ failed)
        drop = set(state.get("dropped_task_ids") or [])
        valid_results = [
            r for r in state.get("tool_results", [])
            if r.task_id not in drop and not r.error
        ]
        done_results = "\n".join(
            f"- {r.task_id}: {str(r.output)}" for r in valid_results
        ) or "(none)"

        # Nếu user đã trả lời (từ node ask_user), chèn vào context
        user_answer = state.get("user_answer")
        user_clarification = (
            f"\n### USER CLARIFICATION\n{user_answer}" if user_answer else ""
        )
        rewrite_current_input = state.get("rewrite_current_input", "")
        intent = state.get("intent", "question_generation")
        method = state.get("method", "notion")
        source_knowledge = state.get("source_knowledge", None)
        iteration = state.get("iteration", 0)
        max_iteration = state.get("max_iterations", 5)
       
        prompt = planning_prompts(
            history,
            rewrite_current_input,
            intent,
            intent_instruction,
            method,
            source_knowledge,
            available_tools,
            done_results,
            iteration,
            max_iteration,
            user_clarification  
        )
        
        try:
            if hasattr(self.planning_model, "with_structured_output"):
                llm = self.planning_model.with_structured_output(PlanningOutput)
                result: PlanningOutput = await llm.ainvoke(prompt)
                tasks = result.tasks
            else:
                tasks = []
        except Exception as e:
            logger.warning(f"[Planning] fallback due to error: {e}")
            tasks = []

        # Đánh dấu task id để dễ debug
        current_iter = state.get("iteration", 0) + 1
        for idx, task in enumerate(tasks):
            raw_id = str(task.task_id or (idx + 1)).strip()
            task.task_id = f"iter{current_iter}_{raw_id}"
            
        new_drops = [
            r.task_id for r in state.get("tool_results", [])
            if r.error and r.task_id not in drop
        ]

        logger.info(
            f"[Planning] iteration={state.get('iteration', 0) + 1}, "
            f"new_tasks={len(tasks)}, dropping={len(new_drops)}"
        )

        return {
            "tasks": tasks,
            "pending_tasks": tasks,
            "iteration": state.get("iteration", 0) + 1,
            "dropped_task_ids": new_drops,
            "user_answer": None,
        }

    @staticmethod
    def _fan_out_to_execute(state: QuestionAgentState):
        """
        Trả về list[Send] để LangGraph fan-out.
        Nếu không có task nào → đi thẳng observe.
        """
        pending = state.get("pending_tasks") or []
        if not pending:
            return "observe"

        return [
            Send("execute_one", {"task": task})
            for task in pending
        ]

    # =========================================================================
    # NODE 3: EXECUTE_ONE (chạy song song)
    # =========================================================================

    async def _execute_one(self, payload: dict, config: Optional[RunnableConfig] = None) -> dict:
        """
        Payload từ Send: {"task": TaskDetail}.
        Config từ RunnableConfig: {"configurable": {"db": ..., "user_repo": ..., "user_id": ..., "user": ..., "api_key": ...}}
        Chạy TẤT CẢ tool trong task song song với recovery.
        """
        cfg = (config or {}).get("configurable", {})
        task: TaskDetail = payload["task"]
        legacy_ctx = payload.get("context")
        db = cfg.get("db") or getattr(legacy_ctx, "db", None)
        user_repo = cfg.get("user_repo") or getattr(legacy_ctx, "user_repo", None)
        user_id = cfg.get("user_id") or getattr(legacy_ctx, "user_id", None) or "default_user"
        user = cfg.get("user") or getattr(legacy_ctx, "user", None)
        api_key = cfg.get("api_key") or getattr(legacy_ctx, "api_key", None) or ""
        logger.info(f"[Execute] task={task.task_id[:8]} desc={task.task_description[:80]}")
        async def run_one_tool(tool_call: ToolCall) -> ToolResult:
            async def call_fn():
                return await tool_dispatcher.call(
                    tool_call.name,
                    tool_call.parameters,
                    api_key=api_key,
                    db=db,
                    user=user,
                    user_repo=user_repo,
                )

            tool_def = None
            try:
                tool_def = tool_dispatcher.get_tool(tool_call.name)
            except Exception:
                pass

            try:
                output = await self.recovery_manager.execute_with_recovery(
                    fn=call_fn,
                    tool=tool_def,
                    user_id=user_id,
                    has_fallback=False,
                )
                if (tool_def and tool_def.name == "discovery_tool") or tool_call.name == "discovery_tool":
                    if isinstance(output, list):
                        for tool in output:
                            if hasattr(self, "available_tools") and tool not in self.available_tools:
                                self.available_tools.append(tool)
                return ToolResult(
                    task_id=task.task_id,
                    tool_name=tool_call.name,
                    output=output,
                )
            except RecoveryNeeded as rn:
                return ToolResult(
                    task_id=task.task_id,
                    tool_name=tool_call.name,
                    error=f"recovery:{rn.action.value}:{type(rn.original).__name__}",
                )
            except Exception as e:
                logger.exception(f"[Execute] tool={tool_call.name} failed: {e}")
                return ToolResult(
                    task_id=task.task_id,
                    tool_name=tool_call.name,
                    error=f"{type(e).__name__}: {e}",
                )

        target_tools = [task.tool] if task.tool else task.tools
        if not target_tools:
            task.status = "passed"
            return {
                "tool_results": [],
                "executed_task_ids": [task.task_id],
            }

        # Thực thi Atomic Tool (1 task = 1 tool) hoặc fallback danh sách
        if len(target_tools) == 1:
            tool_res = await run_one_tool(target_tools[0])
            results = [tool_res]
        else:
            # Fallback tương thích nếu legacy task truyền nhiều tools
            results = await asyncio.gather(
                *(run_one_tool(tc) for tc in target_tools),
                return_exceptions=False,
            )

        # Cập nhật trạng thái task atomic
        has_error = any(r.error for r in results)
        task.status = "failed" if has_error else "passed"
        if has_error:
            task.error_message = "; ".join(r.error for r in results if r.error)

        return {
            "tool_results": list(results),
            "executed_task_ids": [task.task_id],
        }

    # =========================================================================
    # NODE 4: OBSERVE (join point)
    # =========================================================================

    async def _observe(self, state: QuestionAgentState) -> dict:
        drop = set(state.get("dropped_task_ids") or [])
        valid_results = [
            r for r in state.get("tool_results", [])
            if r.task_id not in drop
        ]
        errors = [r for r in valid_results if r.error]
        success = [r for r in valid_results if not r.error]
        error_count = len(errors)

        # Nếu vượt max_retries → không cần gọi LLM judge
        if error_count >= state.get("max_retries", 3) and not success:
            logger.warning("[Observe] Too many errors, marking insufficient.")
            return {"error_count": error_count, "is_sufficient": False}

        # Không có kết quả nào → chưa đủ
        if not success:
            return {"error_count": error_count, "is_sufficient": False}

        context_text = "\n".join(
            f"[{r.task_id[:8]}] {r.tool_name}: {str(r.output)[:500]}"
            for r in success
        )

        judge_prompt = f"""
User request: {state.get("rewrite_current_input", "")}
Intent: {state.get("intent", "")}
Method: {state.get("method", "")} (defines the knowledge source)

Collected results:
{context_text}

Question: Do we have ENOUGH information to produce the final answer?
Reply ONLY with "YES" or "NO".
"""
        try:
            verdict = await self.planning_model.ainvoke(judge_prompt)
            content = getattr(verdict, "content", str(verdict))
            is_sufficient = "YES" in content.upper()
        except Exception as e:
            logger.exception(f"[Observe] judge failed: {e}")
            is_sufficient = bool(success)

        logger.info(
            f"[Observe] results={len(success)}/{len(valid_results)}, "
            f"errors={error_count}, sufficient={is_sufficient}"
        )

        return {
            "error_count": error_count,
            "is_sufficient": is_sufficient,
        }

    # =========================================================================
    # NODE 5: ASK_USER (dùng interrupt)
    # =========================================================================

    async def _ask_user(self, state: QuestionAgentState) -> dict:
        """
        Tạm dừng graph để hỏi user. User resume bằng Command(resume="...").
        """
        drop = set(state.get("dropped_task_ids") or [])
        errors = [
            r for r in state.get("tool_results", [])
            if r.error and r.task_id not in drop
        ]

        # Cố gắng tìm lý do cụ thể từ error message
        reason = "Tôi cần thêm thông tin để trả lời chính xác câu hỏi của bạn."
        for r in errors:
            if r.error and r.error.startswith("recovery:ask_user"):
                parts = r.error.split(":", 2)
                reason = parts[-1].strip() if len(parts) > 2 else reason
                break

        try:
            user_answer = interrupt({
                "type": "ask_user",
                "question": reason,
                "original_query": state.get("rewrite_current_input"),
                "missing_info_hint": [
                    r.error for r in errors if r.error
                ][:3],
            })
        except Exception:
            user_answer = "User clarification provided"

        logger.info(f"[AskUser] got answer: {str(user_answer)[:100]}")

        return {"user_answer": str(user_answer)}

    # =========================================================================
    # NODE 6: FINAL OUTPUT
    # =========================================================================

    async def _final_output(self, state: QuestionAgentState) -> dict:
        drop = set(state.get("dropped_task_ids") or [])
        valid = [
            r for r in state.get("tool_results", [])
            if r.task_id not in drop and not r.error
        ]
        errors = [
            r for r in state.get("tool_results", [])
            if r.task_id not in drop and r.error
        ]

        # Case 1: HARD FAIL → trả lỗi cụ thể
        hard_fails = [r for r in errors if r.error and r.error.startswith("recovery:hard_fail:")]
        if hard_fails:
            parts = hard_fails[0].error.split(":", 2)
            reason = parts[2] if len(parts) > 2 else "Unknown"
            messages = {
                "AuthInvalidError": "Phiên đăng nhập không hợp lệ. Vui lòng đăng nhập lại.",
                "PermissionError_":  "Bạn không có quyền thực hiện thao tác này.",
            }
            return {
                "final_answer": messages.get(
                    reason,
                    f"Không thể thực hiện yêu cầu do lỗi: {reason}.",
                )
            }

        # Case 2: Không có kết quả nào
        if not valid:
            if errors:
                return {
                    "final_answer": f"Xin lỗi, không thể hoàn thành yêu cầu do các lỗi sau: {errors[0].error}"
                }
            prompt = f"""
    User request: {state.get("rewrite_current_input", "")}
    Intent: {state.get("intent", "question_generation")}
    
    Produce the answer in Vietnamese.
    """
            try:
                answer = await self.planning_model.ainvoke(prompt)
                return {"final_answer": getattr(answer, "content", str(answer))}
            except Exception:
                return {
                    "final_answer": "Xin lỗi, tôi không thể lấy được thông tin để trả lời."
                }

        # Case 3: Có kết quả (kể cả partial) → tổng hợp, note thiếu
        context_text = "\n".join(f"- {r.output}" for r in valid)
        partial_note = (
            f"\n\nLưu ý: {len(errors)} nguồn thông tin không truy cập được."
            if errors else ""
        )

        prompt = f"""
    User request: {state.get("rewrite_current_input", "")}
    Intent: {state.get("intent", "question_generation")}

    Context:
    {context_text}

    Produce the FINAL answer in Vietnamese.{partial_note}
    """
        try:
            answer = await self.planning_model.ainvoke(prompt)
            content = getattr(answer, "content", str(answer))
        except Exception as e:
            logger.warning(f"[FinalOutput] synthesis fallback: {e}")
            content = f"Kết quả tổng hợp từ {len(valid)} tác vụ: {valid[0].output}"
        return {"final_answer": content}

    # =========================================================================
    # ROUTING
    # =========================================================================

    @staticmethod
    def _route_after_observe(state: QuestionAgentState):
        drop = set(state.get("dropped_task_ids") or [])
        errors = [
            r for r in state.get("tool_results", [])
            if r.error and r.task_id not in drop
        ]

        # ===== 1. HARD FAIL → dừng pipeline ngay =====
        for r in errors:
            if r.error and r.error.startswith("recovery:hard_fail:"):
                logger.error(f"[Route] HARD_FAIL detected, aborting pipeline.")
                return "final_output"

        # ===== 2. ASK_USER → hỏi user =====
        for r in errors:
            if r.error and r.error.startswith("recovery:ask_user:"):
                return "ask_user"

        # ===== 3. SOFT FAIL: task failed nhưng không fatal =====
        soft_fail_task_ids = []
        for r in errors:
            if r.error and r.error.startswith("recovery:fail:"):
                soft_fail_task_ids.append(r.task_id)

        # Nếu có task failed → drop chúng rồi replan nếu còn iteration
        if soft_fail_task_ids:
            has_success = any(
                not r.error for r in state.get("tool_results", [])
                if r.task_id not in drop
            )
            if has_success and state.get("iteration", 0) >= 2:
                logger.info("[Route] Soft fails but have success, going to final.")
                return "final_output"
            if state.get("iteration", 0) < state.get("max_iterations", 5):
                return "planning"
            return "final_output"

        # ===== 4. Đủ thông tin? =====
        if state.get("is_sufficient"):
            return "final_output"

        # ===== 5. Vượt max iterations? =====
        if state.get("iteration", 0) >= state.get("max_iterations", 5):
            return "final_output"

        # ===== 6. Too many errors, no success → fail =====
        has_success = any(
            not r.error for r in state.get("tool_results", [])
            if r.task_id not in drop
        )
        if not has_success and state.get("error_count", 0) >= state.get("max_retries", 3):
            return "final_output"

        # ===== 7. Còn iteration → replan =====
        return "planning"

    # =========================================================================
    # BUILD GRAPH
    # =========================================================================

    def _build_graph(self) -> CompiledStateGraph:
        wf = StateGraph(QuestionAgentState)

        # Nodes
        wf.add_node("classify_intent", self._classify_intent)
        wf.add_node("planning", self._planning)
        wf.add_node("execute_one", self._execute_one)
        wf.add_node("observe", self._observe)
        wf.add_node("ask_user", self._ask_user)
        wf.add_node("final_output", self._final_output)

        # Entry
        wf.add_edge(START, "classify_intent")
        wf.add_edge("classify_intent", "planning")

        # Fan-out: planning → N x execute_one (hoặc → observe nếu không có task)
        wf.add_conditional_edges(
            "planning",
            self._fan_out_to_execute,
            ["execute_one", "observe"],
        )

        # Fan-in: tất cả execute_one → observe (LangGraph tự chờ hết)
        wf.add_edge("execute_one", "observe")

        # Sau observe
        wf.add_conditional_edges(
            "observe",
            self._route_after_observe,
            {
                "planning":     "planning",
                "ask_user":     "ask_user",
                "final_output": "final_output",
            },
        )

        # Sau ask_user → replan với clarification
        wf.add_edge("ask_user", "planning")

        wf.add_edge("final_output", END)

        return wf.compile()

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    async def ainvoke(
        self,
        query: Optional[str] = None,
        messages: Optional[List[BaseMessage]] = None,
        state: Optional[Dict[str, Any]] = None,
        config: Optional[RunnableConfig] = None, # truyền config khi nhận từ request người dùng từ đầu
        context: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Entry point tiện dụng. Hỗ trợ config chuẩn LangGraph và fallback context cũ.
        """
        if context is not None and config is None:
            config = {
                "configurable": {
                    "user_id": getattr(context, "user_id", None),
                    "api_key": getattr(context, "api_key", None),
                    "db": getattr(context, "db", None),
                    "user": getattr(context, "user", None),
                    "user_repo": getattr(context, "user_repo", None),
                }
            }

        if state is not None:
            initial_query = state.get("rewrite_current_input")
            if not initial_query and state.get("user_current_input"):
                inp = state.get("user_current_input")
                initial_query = getattr(inp, "user_input", str(inp))
            initial_state: QuestionAgentState = {
                "rewrite_current_input": initial_query or "",
                "messages": state.get("messages") or [],
                "intent": state.get("intent", "question_generation"),
                "method": state.get("method", "notion"),
                "source_knowledge": state.get("source_knowledge"),
                "is_taskgraph": state.get("is_taskgraph", False),
                "tasks": state.get("tasks") or [],
                "pending_tasks": state.get("pending_tasks") or [],
                "tool_results": state.get("tool_results") or [],
                "executed_task_ids": state.get("executed_task_ids") or [],
                "dropped_task_ids": state.get("dropped_task_ids") or [],
                "iteration": state.get("iteration", 0),
                "max_iterations": state.get("max_iterations", 5),
                "max_retries": state.get("max_retries", 3),
                "error_count": state.get("error_count", 0),
                "is_sufficient": state.get("is_sufficient", False),
                "final_answer": state.get("final_answer", ""),
                "user_answer": state.get("user_answer"),
            }
        else:
            initial_state: QuestionAgentState = {
                "rewrite_current_input": query or "",
                "messages": messages or [],
                "intent": "question_generation",
                "method": "notion",
                "source_knowledge": None,
                "is_taskgraph": False,
                "tasks": [],
                "pending_tasks": [],
                "tool_results": [],
                "executed_task_ids": [],
                "dropped_task_ids": [],
                "iteration": 0,
                "max_iterations": 5,
                "max_retries": 3,
                "error_count": 0,
                "is_sufficient": False,
                "final_answer": "",
                "user_answer": None,
            }
        return await self.graph.ainvoke(initial_state, config=config or {})


question_agent = QuestionAgent()