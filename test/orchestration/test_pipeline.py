"""
=============================================================================
PIPELINE CLI TEST RUNNER & PAYLOAD INSPECTOR
=============================================================================
Script hỗ trợ chạy, kiểm thử và IN TOÀN BỘ DỮ LIỆU ĐƯỢC TRUYỀN TRONG PIPELINE
(Router, Task Graph, Tool Calls/Results, Intermediate States, Final Outputs).

Các chế độ hoạt động:
1. Chạy tất cả Scenario Test tự động (In chi tiết luồng dữ liệu):
   python test/test_pipeline.py
   hoặc: python test/test_pipeline.py --mode scenario

2. Chạy tương tác (Interactive Chat):
   python test/test_pipeline.py --interactive
   hoặc: python test/test_pipeline.py -i

3. Chạy thử 1 câu truy vấn đơn lẻ:
   python test/test_pipeline.py -q "Tạo 5 câu hỏi trắc nghiệm Toán lớp 12" --live
   python test/test_pipeline.py -q "Dịch câu này sang tiếng Nhật" --agent orchestration

4. Chạy qua Pytest:
   pytest test/test_pipeline.py
=============================================================================
"""

import sys
import os
import json
import time
import asyncio
import argparse
from typing import Optional, Dict, Any, List
from unittest.mock import AsyncMock, MagicMock

# Đảm bảo import được module app từ thư mục gốc
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Thiết lập UTF-8 encoding cho Windows terminal
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import pytest
from pydantic import BaseModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from app.api.schema.user_input import UserInput
from app.agent.orchestration_agent import OrchestrationAgent, Route, orchestration_agent
from app.agent.question_agent.question_agent import (
    QuestionAgent,
    QuestionAgentContext,
    QuestionIntentClassification,
    PlanningOutput,
)
from app.orchestration.state_manager import TaskDetail, ToolCall, ToolResult, GlobalChatbotState, QuestionAgentState


# =============================================================================
# MÀU SẮC & FORMAT TERMINAL
# =============================================================================
class CLIColors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    MAGENTA = "\033[35m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    RESET = "\033[0m"


def print_banner(title: str, color: str = CLIColors.CYAN):
    width = 80
    border = "=" * width
    print(f"\n{color}{border}")
    print(f"  {title.center(width - 4)}")
    print(f"{border}{CLIColors.RESET}\n")


def print_step(step_name: str, detail: str = "", status: str = "INFO"):
    tag_color = {
        "INFO": CLIColors.BLUE,
        "SUCCESS": CLIColors.GREEN,
        "WARN": CLIColors.YELLOW,
        "ERROR": CLIColors.RED,
        "NODE": CLIColors.MAGENTA,
        "PAYLOAD": CLIColors.CYAN,
    }.get(status, CLIColors.BLUE)

    print(f" {tag_color}[{status}]{CLIColors.RESET} {CLIColors.BOLD}{step_name}{CLIColors.RESET} {detail}")


# =============================================================================
# HÀM SERIALIZE & IN TOÀN BỘ DỮ LIỆU ĐƯỢC TRUYỀN (PAYLOAD INSPECTOR)
# =============================================================================
def serialize_data(obj: Any) -> Any:
    """Chuyển đổi các object (Pydantic, LangChain messages, Dataclass) thành dict chuẩn."""
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if isinstance(obj, BaseMessage):
        return {
            "_type": obj.__class__.__name__,
            "content": obj.content,
        }
    if isinstance(obj, dict):
        return {k: serialize_data(v) for k, v in obj.items() if not k.startswith("_context")}
    if isinstance(obj, list):
        return [serialize_data(item) for item in obj]
    if isinstance(obj, (int, float, bool, str)) or obj is None:
        return obj
    return str(obj)


def print_node_transition(node_name: str, updates: Dict[str, Any]):
    """In chi tiết kết quả và trạng thái được tạo ra tại từng Node trong đồ thị."""
    print(f"\n{CLIColors.MAGENTA}┌── ⚡ [NODE EVENT: {CLIColors.BOLD}{node_name}{CLIColors.RESET}{CLIColors.MAGENTA}] ──────────────────────────────────────────{CLIColors.RESET}")
    clean_updates = serialize_data(updates)
    
    for key, val in clean_updates.items():
        if isinstance(val, (dict, list)):
            val_str = json.dumps(val, ensure_ascii=False, indent=4)
            # Indent từng dòng
            indented = "\n".join("   │   " + line for line in val_str.split("\n"))
            print(f"{CLIColors.MAGENTA}│{CLIColors.RESET}  {CLIColors.CYAN}• {key}:{CLIColors.RESET}\n{indented}")
        else:
            print(f"{CLIColors.MAGENTA}│{CLIColors.RESET}  {CLIColors.CYAN}• {key}:{CLIColors.RESET} {CLIColors.BOLD}{val}{CLIColors.RESET}")
    print(f"{CLIColors.MAGENTA}└─────────────────────────────────────────────────────────────────{CLIColors.RESET}\n")


def print_full_pipeline_snapshot(title: str, state_data: Dict[str, Any]):
    """In toàn bộ snapshot dữ liệu truyền qua pipeline dưới dạng JSON có cấu trúc rõ ràng."""
    serialized = serialize_data(state_data)
    json_str = json.dumps(serialized, ensure_ascii=False, indent=2)
    
    print(f"\n{CLIColors.CYAN}{CLIColors.BOLD}╔═══════════════════════════════════════════════════════════════════════════════════╗")
    print(f"║ 📦 {title.center(77)} ║")
    print(f"╚═══════════════════════════════════════════════════════════════════════════════════╝{CLIColors.RESET}")
    print(f"{CLIColors.YELLOW}{json_str}{CLIColors.RESET}\n")


# =============================================================================
# MOCK FACTORY CHO TEST NHANH KHI OFFLINE
# =============================================================================
def create_mock_orchestration_agent():
    """Tạo OrchestrationAgent với mock LLM thông minh hỗ trợ test logic tức thì."""
    mock_llm = MagicMock()
    mock_llm.with_structured_output = MagicMock(return_value=mock_llm)

    async def mock_router_ainvoke(messages):
        user_msg = messages[-1].content.lower() if messages else ""
        if any(w in user_msg for w in ["dịch", "translate", "tiếng anh", "ngôn ngữ", "language"]):
            return Route(
                step="LanguageAgent",
                current_intent="language",
                rewrite_input=messages[-1].content,
            )
        return Route(
            step="QuestionAgent",
            current_intent="question",
            rewrite_input=messages[-1].content,
        )

    mock_llm.ainvoke = AsyncMock(side_effect=mock_router_ainvoke)

    # Mock Question Agent bên trong
    mock_qa = MagicMock()

    async def mock_qa_ainvoke(state=None, query=None, **kwargs):
        inp = query or (state.get("rewrite_current_input") if state else "")
        return {
            "final_answer": f"✅ [Mock QuestionAgent Result] Đã tạo thành công câu hỏi theo yêu cầu: '{inp}'",
            "tasks": [
                TaskDetail(
                    task_id="task-mock-1",
                    task_description=f"Xử lý dữ liệu cho: {inp}",
                    status="passed",
                    tools=[ToolCall(name="notion_search", parameters={"query": inp})],
                )
            ],
            "current_task_status": "completed",
        }

    mock_qa.ainvoke = AsyncMock(side_effect=mock_qa_ainvoke)

    return OrchestrationAgent(llm=mock_llm, question_agent=mock_qa)


# =============================================================================
# CORE PIPELINE RUNNERS VỚI STREAMING & FULL PAYLOAD LOGGING
# =============================================================================
async def run_orchestration_pipeline(
    user_query: str,
    user_id: str = "cli_user_01",
    use_mock: bool = False,
    api_key: str = "test-api-key",
) -> Dict[str, Any]:
    """
    Chạy toàn bộ Orchestration Pipeline và IN TOÀN BỘ DỮ LIỆU ĐƯỢC TRUYỀN qua từng node.
    """
    start_time = time.time()
    print_step("INIT", f"Khởi động Orchestration Pipeline | Live LLM: {not use_mock}")
    print_step("INPUT", f"User Query: '{user_query}' | User ID: '{user_id}'")

    user_input = UserInput(user_id=user_id, user_input=user_query, api_key=api_key)

    initial_state: GlobalChatbotState = {
        "user_current_input": user_input,
        "rewrite_current_input": None,
        "current_intent": None,
        "messages": [HumanMessage(content=user_query)],
        "tasks": {},
        "extracted_info": {},
        "current_task_status": "pending",
        "next_agent": None,
        "final_answer": "",
    }

    # In payload đầu vào ban đầu
    print_full_pipeline_snapshot("PAYLOAD ĐẦU VÀO BAN ĐẦU (INITIAL STATE)", initial_state)

    agent = create_mock_orchestration_agent() if use_mock else orchestration_agent

    print_step("EXECUTE", "Bắt đầu truyền state qua các node trong StateGraph...", status="INFO")
    
    final_state = dict(initial_state)

    # Stream từng bước thực thi của LangGraph và in data truyền qua
    async for event in agent.graph.astream(initial_state, stream_mode="updates"):
        for node_name, updates in event.items():
            print_node_transition(node_name, updates)
            final_state.update(updates)

    elapsed = (time.time() - start_time) * 1000

    print_step("DECISION", f"Next Agent: {CLIColors.BOLD}{final_state.get('next_agent')}{CLIColors.RESET} | Intent: {final_state.get('current_intent')}", status="SUCCESS")
    print_step("STATUS", f"Task Status: {final_state.get('current_task_status')} | Latency: {elapsed:.2f}ms", status="SUCCESS")

    # In toàn bộ Snapshot kết quả cuối cùng được truyền ra ngoài
    print_full_pipeline_snapshot("TOÀN BỘ STATE HOÀN CHỈNH TRUYỀN QUA PIPELINE (FINAL FULL STATE)", final_state)

    print(f"\n{CLIColors.GREEN}{CLIColors.BOLD}--- KẾT QUẢ CUỐI CÙNG (FINAL ANSWER) ---{CLIColors.RESET}")
    print(f"{final_state.get('final_answer', '(Không có phản hồi nội dung)')}\n")

    return final_state


async def run_question_agent_pipeline(
    user_query: str,
    use_mock: bool = False,
) -> Dict[str, Any]:
    """
    Chạy trực tiếp QuestionAgent Pipeline và IN TOÀN BỘ DỮ LIỆU ĐƯỢC TRUYỀN (Classify, Plan, Tools, Observe, Synthesis).
    """
    start_time = time.time()
    print_step("INIT", f"Khởi động QuestionAgent Pipeline | Live LLM: {not use_mock}")
    print_step("INPUT", f"Query: '{user_query}'")

    if use_mock:
        mock_cls = QuestionIntentClassification(
            intent="question_generation",
            method="notion",
            source_knowledge=["math_doc_101"],
            is_taskgraph=False,
        )
        mock_classify_llm = MagicMock()
        mock_classify_structured = MagicMock()
        mock_classify_structured.ainvoke = AsyncMock(return_value=mock_cls)
        mock_classify_llm.with_structured_output = MagicMock(return_value=mock_classify_structured)

        mock_task = TaskDetail(
            task_id="task-1",
            task_description=f"Tìm kiếm tài liệu: {user_query}",
            status="passed",
            tools=[],
        )
        mock_plan = PlanningOutput(tasks=[mock_task])
        mock_planning_llm = MagicMock()
        mock_planning_structured = MagicMock()
        mock_planning_structured.ainvoke = AsyncMock(return_value=mock_plan)
        mock_planning_llm.with_structured_output = MagicMock(return_value=mock_planning_structured)

        async def mock_planning_ainvoke(prompt, *args, **kwargs):
            prompt_str = str(getattr(prompt, "content", prompt))
            if "Do we have ENOUGH information" in prompt_str:
                return HumanMessage(content="YES")
            return HumanMessage(content=f"✅ [Tạo đề thi thành công]\n1. Câu hỏi trắc nghiệm 1: {user_query}?\n   A. Đáp án A   B. Đáp án B   C. Đáp án C   D. Đáp án D\n2. Câu hỏi trắc nghiệm 2: Ý nghĩa của {user_query}?")

        mock_planning_llm.ainvoke = AsyncMock(side_effect=mock_planning_ainvoke)

        qa = QuestionAgent(
            classify_model=mock_classify_llm,
            planning_model=mock_planning_llm,
        )
    else:
        qa = QuestionAgent()

    context = QuestionAgentContext(user_id="cli_user", api_key="test-key")
    initial_state: QuestionAgentState = {
        "rewrite_current_input": user_query,
        "messages": [HumanMessage(content=user_query)],
        "_context": context,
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

    # In payload đầu vào của QuestionAgent
    print_full_pipeline_snapshot("QUESTION_AGENT: PAYLOAD ĐẦU VÀO BAN ĐẦU", initial_state)

    print_step("EXECUTE", "Đang chạy và stream các node trong QuestionAgent Graph...", status="INFO")

    final_state = dict(initial_state)

    # Stream từng node con trong QuestionAgent graph
    async for event in qa.graph.astream(initial_state, stream_mode="updates"):
        for node_name, updates in event.items():
            print_node_transition(f"QuestionAgent::{node_name}", updates)
            final_state.update(updates)

    elapsed = (time.time() - start_time) * 1000

    print_step("FINISH", f"Hoàn thành trong {elapsed:.2f}ms | Intent: {final_state.get('intent')} | Method: {final_state.get('method')}", status="SUCCESS")

    # In toàn bộ Snapshot QuestionAgent state
    print_full_pipeline_snapshot("QUESTION_AGENT: TOÀN BỘ STATE HOÀN CHỈNH (FINAL FULL STATE)", final_state)

    print(f"\n{CLIColors.GREEN}{CLIColors.BOLD}--- KẾT QUẢ TẠO CÂU HỎI (FINAL ANSWER) ---{CLIColors.RESET}")
    print(f"{final_state.get('final_answer', '(Trống)')}\n")

    return final_state


# =============================================================================
# SCENARIOS RUNNER CHO CLI
# =============================================================================
async def run_all_scenarios(use_mock: bool = True):
    """
    Chạy bộ kịch bản test tổng hợp để kiểm tra độ tin cậy và in dữ liệu pipeline.
    """
    print_banner("BẮT ĐẦU CHẠY BỘ SCENARIO PIPELINE TESTS")
    scenarios = [
        {
            "name": "Scenario 1: Điều phối câu hỏi môn Toán (QuestionAgent)",
            "type": "orchestration",
            "query": "Tạo 5 câu trắc nghiệm Toán giải tích chương 1",
            "expected_agent": "QuestionAgent",
        },
        {
            "name": "Scenario 2: Điều phối tác vụ dịch thuật (LanguageAgent)",
            "type": "orchestration",
            "query": "Dịch đoạn văn này sang tiếng Anh",
            "expected_agent": "LanguageAgent",
        },
        {
            "name": "Scenario 3: Chạy trực tiếp QuestionAgent tạo đề thi Notion",
            "type": "question_agent",
            "query": "Tạo bài tập tự luận Lịch Sử Việt Nam",
            "expected_agent": None,
        },
    ]

    report = []

    for idx, sc in enumerate(scenarios, 1):
        print(f"\n{CLIColors.YELLOW}{CLIColors.BOLD}▶ [{idx}/{len(scenarios)}] {sc['name']}{CLIColors.RESET}")
        start = time.time()
        try:
            if sc["type"] == "orchestration":
                res = await run_orchestration_pipeline(sc["query"], use_mock=use_mock)
                passed = res.get("next_agent") == sc["expected_agent"]
                status = "PASSED" if passed else "FAILED"
            else:
                res = await run_question_agent_pipeline(sc["query"], use_mock=use_mock)
                passed = bool(res.get("final_answer") or res.get("tasks") is not None)
                status = "PASSED" if passed else "FAILED"
            
            elapsed = (time.time() - start) * 1000
            report.append((sc["name"], status, f"{elapsed:.1f}ms"))
        except Exception as e:
            report.append((sc["name"], f"ERROR: {e}", "N/A"))

    # In bảng tổng kết
    print_banner("BẢNG TỔNG KẾT KẾT QUẢ TEST SCENARIOS", CLIColors.GREEN)
    print(f"{'Kịch bản':<50} | {'Kết quả':<10} | {'Thời gian':<10}")
    print("-" * 75)
    for name, status, duration in report:
        color = CLIColors.GREEN if status == "PASSED" else CLIColors.RED
        print(f"{name:<50} | {color}{status:<10}{CLIColors.RESET} | {duration:<10}")
    print("-" * 75)


# =============================================================================
# CHẾ ĐỘ INTERACTIVE CLI
# =============================================================================
async def run_interactive_cli(use_mock: bool = False):
    """
    Chế độ gõ trực tiếp câu hỏi trên terminal để test pipeline và in full payload liên tục.
    """
    print_banner("PIPELINE INTERACTIVE CLI TEST BENCH", CLIColors.BLUE)
    print("Hướng dẫn:")
    print(" - Nhập câu hỏi và nhấn [ENTER] để chạy pipeline.")
    print(" - Gõ 'switch' để đổi giữa OrchestrationAgent và QuestionAgent.")
    print(" - Gõ 'mock' để bật/tắt Mock Mode.")
    print(" - Gõ 'exit' hoặc 'quit' để thoát.\n")

    current_pipeline = "orchestration"

    while True:
        try:
            prompt_str = f"{CLIColors.BOLD}[{current_pipeline.upper()} | Live={not use_mock}] Nhập câu hỏi > {CLIColors.RESET}"
            user_input = input(prompt_str).strip()

            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit", "q"]:
                print(f"{CLIColors.YELLOW}Tạm biệt!{CLIColors.RESET}")
                break

            if user_input.lower() == "switch":
                current_pipeline = "question_agent" if current_pipeline == "orchestration" else "orchestration"
                print(f"{CLIColors.CYAN}Đã chuyển sang pipeline: {current_pipeline.upper()}{CLIColors.RESET}")
                continue

            if user_input.lower() == "mock":
                use_mock = not use_mock
                print(f"{CLIColors.CYAN}Live LLM Mode hiện đang: {'TẮT (Dùng Mock)' if use_mock else 'BẬT (Dùng Live LLM)'}{CLIColors.RESET}")
                continue

            print("\n" + "-" * 60)
            if current_pipeline == "orchestration":
                await run_orchestration_pipeline(user_input, use_mock=use_mock)
            else:
                await run_question_agent_pipeline(user_input, use_mock=use_mock)
            print("-" * 60 + "\n")

        except KeyboardInterrupt:
            print(f"\n{CLIColors.YELLOW}Thoát chương trình.{CLIColors.RESET}")
            break
        except Exception as e:
            print(f"{CLIColors.RED}Lỗi thực thi: {e}{CLIColors.RESET}\n")


# =============================================================================
# PYTEST TEST CASES TỰ ĐỘNG
# =============================================================================
@pytest.mark.asyncio
async def test_cli_pipeline_orchestration_mock():
    """Test case pytest tự động cho CLI Orchestration pipeline."""
    res = await run_orchestration_pipeline("Tạo câu hỏi trắc nghiệm Toán", use_mock=True)
    assert res["current_intent"] == "question"
    assert res["next_agent"] == "QuestionAgent"
    assert res["current_task_status"] == "completed"


@pytest.mark.asyncio
async def test_cli_pipeline_language_mock():
    """Test case pytest tự động cho ngôn ngữ."""
    res = await run_orchestration_pipeline("Dịch câu sau sang tiếng Anh", use_mock=True)
    assert res["current_intent"] == "language"
    assert res["next_agent"] == "LanguageAgent"


@pytest.mark.asyncio
async def test_cli_pipeline_question_agent_direct_mock():
    """Test case pytest tự động cho QuestionAgent trực tiếp."""
    res = await run_question_agent_pipeline("Tạo 10 câu hỏi Vật Lý", use_mock=True)
    assert "tasks" in res or "final_answer" in res


# =============================================================================
# ENTRY POINT
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Pipeline CLI Test Runner & Payload Inspector")
    parser.add_argument(
        "--mode",
        "-m",
        choices=["scenario", "interactive", "single"],
        default="scenario",
        help="Chế độ chạy: scenario (kịch bản mẫu), interactive (giao diện gõ lệnh chat), single (chạy 1 câu truy vấn)",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Bật chế độ Interactive CLI chat",
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default=None,
        help="Câu truy vấn khi chạy chế độ single",
    )
    parser.add_argument(
        "--agent",
        "-a",
        choices=["orchestration", "question_agent"],
        default="orchestration",
        help="Chọn agent mục tiêu (orchestration hoặc question_agent)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=True,
        help="Sử dụng mock LLM (mặc định: True)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Sử dụng LLM thật (tắt mock mode)",
    )

    args = parser.parse_args()
    use_mock = False if args.live else args.mock

    if args.interactive or args.mode == "interactive":
        asyncio.run(run_interactive_cli(use_mock=use_mock))
    elif args.query or args.mode == "single":
        query = args.query or "Tạo 5 câu hỏi trắc nghiệm Toán"
        if args.agent == "orchestration":
            asyncio.run(run_orchestration_pipeline(query, use_mock=use_mock))
        else:
            asyncio.run(run_question_agent_pipeline(query, use_mock=use_mock))
    else:
        asyncio.run(run_all_scenarios(use_mock=use_mock))


if __name__ == "__main__":
    main()
