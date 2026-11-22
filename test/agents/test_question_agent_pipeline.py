"""
Test suite for QuestionAgent pipeline and tool discovery mechanism.
Tests the reorganized QuestionAgent logic and dynamic search tool integration.
All mock data is self-contained in this test file.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from langchain_core.messages import HumanMessage, AIMessage

from app.agent.question_agent.question_agent import (
    QuestionAgent,
    QuestionAgentContext,
    QuestionIntentClassification,
    PlanningOutput,
)
from app.orchestration.state_manager import TaskDetail, ToolCall, ToolResult, QuestionAgentState
from app.orchestration.recovery import (
    RecoveryManager,
    RecoveryNeeded,
    RecoveryAction,
    AuthInvalidError,
    PermissionError_,
    RateLimitError,
)
from app.tool.registry.models import ServerDefinition, ToolDefinition, FailureDomain
from app.tool.implementation.discovery_tool import SemanticRouter, discovery_tool


# =============================================================================
# MOCK DATA & FIXTURES (CẤU TRÚC DỮ LIỆU GIẢ ĐỊNH TRONG FILE TEST)
# =============================================================================

@pytest.fixture
def mock_notion_search_tool():
    return ToolDefinition(
        name="notion_search",
        description="Search pages and databases in Notion workspace by query keyword",
        source="mcp",
        mcp_tool_name="notion_search",
        mcp_server="notion",
        required_scopes=[],
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )


@pytest.fixture
def mock_notion_read_tool():
    return ToolDefinition(
        name="notion_read",
        description="Read page blocks and content by page_id from Notion",
        source="mcp",
        mcp_tool_name="notion_read",
        mcp_server="notion",
        required_scopes=[],
        input_schema={
            "type": "object",
            "properties": {"page_id": {"type": "string"}},
            "required": ["page_id"],
        },
    )


@pytest.fixture
def mock_kb_tool():
    return ToolDefinition(
        name="kb_vector_search",
        description="Retrieve relevant academic knowledge chunks from internal vector database",
        source="local",
        required_scopes=[],
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )


@pytest.fixture
def mock_server_catalog(mock_notion_search_tool, mock_notion_read_tool, mock_kb_tool):
    """Danh mục các Server MCP và Tools giả lập phục vụ test SemanticRouter."""
    notion_server = ServerDefinition(
        name="notion",
        description="Notion workspace integration server for pages, notes, and database search",
        server_type="self-host-mcp",
        required_scopes=[],
        address_mcp_server=None,
        tools=[mock_notion_search_tool, mock_notion_read_tool],
    )
    kb_server = ServerDefinition(
        name="knowledge_base",
        description="Internal Knowledge Base vector database storage for textbooks and reference materials",
        server_type="local",
        required_scopes=[],
        address_mcp_server=None,
        tools=[mock_kb_tool],
    )
    return [notion_server, kb_server]


# =============================================================================
# 1. SEARCH TOOL & SEMANTIC ROUTER MECHANISM TESTS (CƠ CHẾ SEARCH TOOL)
# =============================================================================

@pytest.mark.asyncio
async def test_semantic_router_route_to_servers(mock_server_catalog):
    """Kiểm tra SemanticRouter phân loại server chính xác theo ngữ nghĩa yêu cầu."""
    router = SemanticRouter(servers=mock_server_catalog)
    
    # Query liên quan Notion workspace
    servers = await router._route_to_servers("search notes and documents in notion workspace", top_k=2)
    assert len(servers) > 0
    top_server, top_score = servers[0]
    assert top_server.name == "notion"
    assert top_score > 0.0


@pytest.mark.asyncio
async def test_semantic_router_route_request(mock_server_catalog, mock_notion_search_tool):
    """Kiểm tra SemanticRouter trả về đúng ToolDefinition liên quan nhất từ catalog."""
    router = SemanticRouter(servers=mock_server_catalog)
    
    with patch("app.tool.implementation.discovery_tool.settings.SIMILARITY_THRESHOLD", 0.0):
        matched_tools = await router.route_request(
            tool_request="search pages query in notion",
            top_k_servers=2,
            top_k_tools=2,
        )
        assert len(matched_tools) >= 1
        tool_names = [t.name for t in matched_tools]
        assert "notion_search" in tool_names


@pytest.mark.asyncio
async def test_semantic_router_empty_or_stopwords():
    """Kiểm tra xử lý an toàn khi router khởi tạo với danh sách rỗng hoặc toàn stopwords."""
    empty_router = SemanticRouter(servers=[])
    res = await empty_router.route_request("find something")
    assert res == []

    dummy_server = ServerDefinition(
        name="empty_server",
        description="the and is",
        server_type="local",
        required_scopes=[],
        address_mcp_server=None,
        tools=[],
    )
    stopword_router = SemanticRouter(servers=[dummy_server])
    res_stop = await stopword_router.route_request("query")
    assert res_stop == []


@pytest.mark.asyncio
async def test_discovery_tool_execution_adds_to_available_tools(mock_notion_search_tool, mock_notion_read_tool):
    """
    Kiểm tra cơ chế search tool: Khi execute_one chạy discovery_tool, các tool tìm được
    sẽ được tự động nạp động vào QuestionAgent.available_tools.
    """
    qa = QuestionAgent()
    assert len(qa.available_tools) == 1
    assert qa.available_tools[0].name == "discovery_tool"

    task = TaskDetail(
        task_id="t-discover",
        task_description="Discover Notion tools for question generation",
        tool=ToolCall(name="discovery_tool", parameters={"tool_request": "server: Notion, tool: search and read"}),
    )

    discovered_tools = [mock_notion_search_tool, mock_notion_read_tool]

    with patch("app.agent.question_agent.question_agent.tool_dispatcher.call", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = discovered_tools
        res = await qa._execute_one({"task": task, "context": QuestionAgentContext(user_id="u-discover")})

        assert len(res["tool_results"]) == 1
        assert res["tool_results"][0].output == discovered_tools
        assert task.status == "passed"

        # Kiểm tra available_tools được nạp động
        tool_names = [t.name for t in qa.available_tools]
        assert "notion_search" in tool_names
        assert "notion_read" in tool_names
        assert len(qa.available_tools) == 3


# =============================================================================
# 2. QUESTION AGENT NODE UNIT TESTS (LOGIC QUESTION AGENT)
# =============================================================================

@pytest.mark.asyncio
async def test_question_agent_classify_intent_success():
    """Kiểm tra phân loại intent chuẩn thành công."""
    mock_model = MagicMock()
    mock_model.with_structured_output = MagicMock(return_value=mock_model)
    mock_cls = QuestionIntentClassification(
        intent="question_generation",
        method="notion",
        source_knowledge=["page-100"],
        is_taskgraph=True,
    )
    mock_model.ainvoke = AsyncMock(return_value=mock_cls)

    qa = QuestionAgent(classify_model=mock_model, planning_model=mock_model)
    state: QuestionAgentState = {
        "rewrite_current_input": "Tạo 5 câu hỏi trắc nghiệm Toán",
        "messages": [HumanMessage(content="Tạo câu hỏi")],
        "_context": QuestionAgentContext(),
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

    result = await qa._classify_intent(state)
    assert result["intent"] == "question_generation"
    assert result["method"] == "notion"
    assert result["source_knowledge"] == ["page-100"]
    assert result["is_taskgraph"] is True


@pytest.mark.asyncio
async def test_question_agent_classify_intent_with_fallback_llm():
    """Kiểm tra fallback sang LLM thứ 2 khi LLM đầu tiên bị lỗi."""
    primary_llm = MagicMock()
    primary_llm.with_structured_output = MagicMock(return_value=primary_llm)
    primary_llm.ainvoke = AsyncMock(side_effect=RuntimeError("Primary model quota exceeded"))

    fallback_llm = MagicMock()
    fallback_llm.with_structured_output = MagicMock(return_value=fallback_llm)
    mock_cls = QuestionIntentClassification(
        intent="Q&A",
        method="knowledge",
        source_knowledge=["kb-doc-1"],
        is_taskgraph=False,
    )
    fallback_llm.ainvoke = AsyncMock(return_value=mock_cls)

    qa = QuestionAgent(
        classify_model=primary_llm,
        fallback_llm=[fallback_llm],
    )
    state: QuestionAgentState = {
        "rewrite_current_input": "Hỏi đáp về tài liệu",
        "messages": [],
    }

    result = await qa._classify_intent(state)
    assert result["intent"] == "Q&A"
    assert result["method"] == "knowledge"
    assert result["source_knowledge"] == ["kb-doc-1"]


@pytest.mark.asyncio
async def test_question_agent_classify_intent_all_fail_default_fallback():
    """Kiểm tra khi toàn bộ LLM pool thất bại thì trả về default fallback an toàn."""
    failing_llm = MagicMock()
    failing_llm.with_structured_output = MagicMock(return_value=failing_llm)
    failing_llm.ainvoke = AsyncMock(side_effect=RuntimeError("Total outage"))

    qa = QuestionAgent(classify_model=failing_llm)
    state: QuestionAgentState = {
        "rewrite_current_input": "Bất kỳ query nào",
        "messages": [],
    }

    result = await qa._classify_intent(state)
    assert result["intent"] == "question_generation"
    assert result["method"] == "notion"
    assert result["error_count"] == 1


@pytest.mark.asyncio
async def test_question_agent_planning():
    """Kiểm tra tạo danh sách atomic task từ planner."""
    mock_model = MagicMock()
    mock_model.with_structured_output = MagicMock(return_value=mock_model)
    task1 = TaskDetail(
        task_id="t1",
        task_description="Search Notion for geometry notes",
        status="pending",
        tool=ToolCall(name="notion_search", parameters={"query": "geometry"}),
    )
    mock_output = PlanningOutput(tasks=[task1])
    mock_model.ainvoke = AsyncMock(return_value=mock_output)

    qa = QuestionAgent(classify_model=mock_model, planning_model=mock_model)
    state: QuestionAgentState = {
        "rewrite_current_input": "Sinh câu hỏi hình học",
        "messages": [],
        "_context": QuestionAgentContext(),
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

    result = await qa._planning(state)
    assert len(result["tasks"]) == 1
    assert result["tasks"][0].task_id in ("t1", "iter1_t1")
    assert result["iteration"] == 1


@pytest.mark.asyncio
async def test_question_agent_planning_with_user_clarification():
    """Kiểm tra planner chèn user_clarification từ node ask_user vào ngữ cảnh lập kế hoạch."""
    mock_model = MagicMock()
    mock_model.with_structured_output = MagicMock(return_value=mock_model)
    mock_output = PlanningOutput(tasks=[TaskDetail(task_id="t-replan", task_description="Replan with clarification")])
    mock_model.ainvoke = AsyncMock(return_value=mock_output)

    qa = QuestionAgent(planning_model=mock_model)
    state: QuestionAgentState = {
        "rewrite_current_input": "Sinh câu hỏi",
        "user_answer": "Người dùng muốn câu hỏi lớp 12 phần tích phân",
        "iteration": 1,
        "tool_results": [],
    }

    result = await qa._planning(state)
    assert result["iteration"] == 2
    assert result["user_answer"] is None
    assert len(result["tasks"]) == 1


def test_question_agent_fan_out():
    """Kiểm tra logic fan-out: nếu pending rỗng -> observe; nếu có -> trả về list Send execute_one."""
    state_empty: QuestionAgentState = {"pending_tasks": []}
    assert QuestionAgent._fan_out_to_execute(state_empty) == "observe"

    task1 = TaskDetail(task_id="t1", task_description="Task 1", tools=[])
    task2 = TaskDetail(task_id="t2", task_description="Task 2", tools=[])
    state_tasks: QuestionAgentState = {
        "pending_tasks": [task1, task2],
        "_context": QuestionAgentContext(user_id="u1"),
    }
    sends = QuestionAgent._fan_out_to_execute(state_tasks)
    assert isinstance(sends, list)
    assert len(sends) == 2
    assert sends[0].node == "execute_one"


@pytest.mark.asyncio
async def test_question_agent_execute_one_success():
    """Kiểm tra thực thi 1 task thành công và cập nhật status passed."""
    qa = QuestionAgent()
    task = TaskDetail(
        task_id="t-1",
        task_description="Read page",
        tools=[ToolCall(name="dummy_tool", parameters={"arg": "val"})],
    )

    with patch("app.agent.question_agent.question_agent.tool_dispatcher.call", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = {"content": "Geometry Formula"}
        res = await qa._execute_one({"task": task, "context": QuestionAgentContext(user_id="u1")})

        assert len(res["tool_results"]) == 1
        assert res["tool_results"][0].output == {"content": "Geometry Formula"}
        assert res["executed_task_ids"] == ["t-1"]
        assert task.status == "passed"


@pytest.mark.asyncio
async def test_question_agent_execute_one_recovery_reporting():
    """Kiểm tra xử lý lỗi xác thực AuthInvalidError trả về thông báo lỗi dạng recovery."""
    qa = QuestionAgent()
    task = TaskDetail(
        task_id="t-fail",
        task_description="Execute restricted action",
        tools=[ToolCall(name="dummy_restricted", parameters={})],
    )

    with patch("app.agent.question_agent.question_agent.tool_dispatcher.call", new_callable=AsyncMock) as mock_call:
        mock_call.side_effect = AuthInvalidError("Invalid session")
        res = await qa._execute_one({"task": task, "context": QuestionAgentContext(user_id="u1")})

        assert len(res["tool_results"]) == 1
        assert res["tool_results"][0].error is not None
        assert "hard_fail" in res["tool_results"][0].error or "AuthInvalidError" in res["tool_results"][0].error
        assert task.status == "failed"


@pytest.mark.asyncio
async def test_question_agent_observe():
    """Kiểm tra LLM Judge đánh giá thông tin đã thu thập có đủ để trả lời hay không."""
    mock_model = MagicMock()
    mock_model.ainvoke = AsyncMock(return_value=AIMessage(content="YES, we have enough data."))

    qa = QuestionAgent(planning_model=mock_model)
    state: QuestionAgentState = {
        "rewrite_current_input": "Sinh câu hỏi",
        "intent": "question_generation",
        "method": "notion",
        "tool_results": [
            ToolResult(task_id="t1", tool_name="notion_read", output="Formula data"),
        ],
        "dropped_task_ids": [],
        "max_retries": 3,
    }

    obs = await qa._observe(state)
    assert obs["is_sufficient"] is True
    assert obs["error_count"] == 0


@pytest.mark.asyncio
async def test_question_agent_observe_not_sufficient():
    """Kiểm tra LLM Judge đánh giá thông tin chưa đủ thì trả về is_sufficient=False."""
    mock_model = MagicMock()
    mock_model.ainvoke = AsyncMock(return_value=AIMessage(content="NO, more details needed."))

    qa = QuestionAgent(planning_model=mock_model)
    state: QuestionAgentState = {
        "rewrite_current_input": "Sinh câu hỏi",
        "tool_results": [ToolResult(task_id="t1", tool_name="notion_search", output="Page ID found")],
    }

    obs = await qa._observe(state)
    assert obs["is_sufficient"] is False


@pytest.mark.asyncio
async def test_question_agent_ask_user():
    """Kiểm tra node ask_user kích hoạt interrupt để nhận thông tin từ user."""
    qa = QuestionAgent()
    state: QuestionAgentState = {
        "rewrite_current_input": "Câu hỏi mơ hồ",
        "tool_results": [
            ToolResult(task_id="t-err", tool_name="tool_x", error="recovery:ask_user:Cần chọn chương 1 hay chương 2"),
        ],
    }

    with patch("app.agent.question_agent.question_agent.interrupt", return_value="Tôi chọn chương 1") as mock_interrupt:
        res = await qa._ask_user(state)
        mock_interrupt.assert_called_once()
        assert res["user_answer"] == "Tôi chọn chương 1"


def test_question_agent_route_after_observe():
    """Kiểm tra các kịch bản định tuyến sau observe: hard_fail, ask_user, soft_fail, sufficient, replan."""
    # 1. HARD FAIL -> final_output
    state_hard: QuestionAgentState = {
        "tool_results": [ToolResult(task_id="t1", tool_name="n", error="recovery:hard_fail:AuthInvalidError")],
    }
    assert QuestionAgent._route_after_observe(state_hard) == "final_output"

    # 2. ASK USER -> ask_user
    state_ask: QuestionAgentState = {
        "tool_results": [ToolResult(task_id="t2", tool_name="n", error="recovery:ask_user:Missing info")],
    }
    assert QuestionAgent._route_after_observe(state_ask) == "ask_user"

    # 3. SUFFICIENT -> final_output
    state_suff: QuestionAgentState = {
        "is_sufficient": True,
        "tool_results": [ToolResult(task_id="t3", tool_name="n", output="ok")],
    }
    assert QuestionAgent._route_after_observe(state_suff) == "final_output"

    # 4. EXCEEDED MAX ITERATIONS -> final_output
    state_max: QuestionAgentState = {
        "iteration": 5,
        "max_iterations": 5,
        "tool_results": [ToolResult(task_id="t4", tool_name="n", output="partial")],
    }
    assert QuestionAgent._route_after_observe(state_max) == "final_output"

    # 5. SOFT FAIL VẪN CÒN ITERATION -> replan (planning)
    state_soft: QuestionAgentState = {
        "iteration": 1,
        "max_iterations": 5,
        "tool_results": [ToolResult(task_id="t5", tool_name="n", error="recovery:fail:Timeout")],
    }
    assert QuestionAgent._route_after_observe(state_soft) == "planning"


@pytest.mark.asyncio
async def test_question_agent_final_output_synthesis():
    """Kiểm tra tổng hợp kết quả cuối cùng từ các tác vụ hoàn thành."""
    mock_model = MagicMock()
    mock_model.ainvoke = AsyncMock(return_value=AIMessage(content="1. Định lý Pytago là gì?"))

    qa = QuestionAgent(planning_model=mock_model)
    state: QuestionAgentState = {
        "rewrite_current_input": "Tạo câu hỏi toán học",
        "intent": "question_generation",
        "tool_results": [
            ToolResult(task_id="t1", tool_name="notion_read", output="Toán học lớp 9"),
        ],
        "dropped_task_ids": [],
    }

    out = await qa._final_output(state)
    assert "Định lý Pytago" in out["final_answer"]


@pytest.mark.asyncio
async def test_question_agent_final_output_hard_fail_handling():
    """Kiểm tra xử lý HARD_FAIL trả về thông báo lỗi thân thiện cho user."""
    qa = QuestionAgent()
    state: QuestionAgentState = {
        "rewrite_current_input": "Tạo câu hỏi",
        "intent": "question_generation",
        "tool_results": [
            ToolResult(task_id="t-err", tool_name="notion_read", error="recovery:hard_fail:AuthInvalidError"),
        ],
        "dropped_task_ids": [],
    }

    out = await qa._final_output(state)
    assert "Phiên đăng nhập không hợp lệ" in out["final_answer"]


# =============================================================================
# 3. END-TO-END PIPELINE & DYNAMIC DISCOVERY FLOW
# =============================================================================

@pytest.mark.asyncio
async def test_question_agent_pipeline_e2e_with_discovery(mock_notion_search_tool):
    """
    Kiểm tra luồng E2E hoàn chỉnh tích hợp Search Tool Discovery:
    - Iteration 1: Planner tạo task gọi discovery_tool -> tìm thấy notion_search tool.
    - Iteration 2: Planner sử dụng notion_search đã được tìm thấy -> lấy dữ liệu -> Judge YES -> Synthesize.
    """
    mock_model = MagicMock()
    mock_model.with_structured_output = MagicMock(return_value=mock_model)

    mock_cls = QuestionIntentClassification(
        intent="question_generation",
        method="notion",
        source_knowledge=None,
        is_taskgraph=True,
    )

    # Lập kế hoạch 2 giai đoạn:
    # Lần 1: Gọi discovery_tool
    plan_iter1 = PlanningOutput(tasks=[
        TaskDetail(
            task_id="t-step-1",
            task_description="Discover Notion tools",
            tool=ToolCall(name="discovery_tool", parameters={"tool_request": "notion search tool"}),
        )
    ])
    # Lần 2: Gọi notion_search đã được tìm thấy
    plan_iter2 = PlanningOutput(tasks=[
        TaskDetail(
            task_id="t-step-2",
            task_description="Search Algebra page",
            tool=ToolCall(name="notion_search", parameters={"query": "Algebra"}),
        )
    ])

    mock_model.ainvoke = AsyncMock(side_effect=[
        mock_cls,                                                 # Node 1: Classify
        plan_iter1,                                               # Node 2: Plan 1 (Discovery)
        AIMessage(content="NO"),                                  # Node 4: Observe 1 (Chưa đủ vì mới discovery)
        plan_iter2,                                               # Node 2: Plan 2 (Notion search)
        AIMessage(content="YES"),                                 # Node 4: Observe 2 (Đã đủ)
        AIMessage(content="Câu hỏi: Giải phương trình 2x - 4 = 0"),# Node 6: Final Output
    ])

    qa = QuestionAgent(classify_model=mock_model, planning_model=mock_model)

    async def mock_dispatcher_call(name, params, **kwargs):
        if name == "discovery_tool":
            return [mock_notion_search_tool]
        elif name == "notion_search":
            return {"title": "Algebra 101", "content": "Equations"}
        return {}

    with patch("app.agent.question_agent.question_agent.tool_dispatcher.call", side_effect=mock_dispatcher_call):
        result = await qa.ainvoke(
            query="Tạo câu hỏi đại số",
            context=QuestionAgentContext(user_id="user-dynamic-01"),
        )

        assert "final_answer" in result
        assert "Giải phương trình" in result["final_answer"]
        assert len(result["tool_results"]) >= 2
        # notion_search đã được nạp vào available_tools
        assert any(t.name == "notion_search" for t in qa.available_tools)


@pytest.mark.asyncio
async def test_atomic_task_model_sync():
    """Kiểm tra đồng bộ 2 chiều giữa tool và tools trong TaskDetail theo chuẩn Atomic Task."""
    # 1. Khởi tạo bằng tool (Atomic)
    tc1 = ToolCall(name="notion_search", parameters={"query": "calculus"})
    task1 = TaskDetail(task_id="t-atomic-1", task_description="Atomic search", tool=tc1)
    assert task1.tool == tc1
    assert task1.tools == [tc1]
    assert task1.get_tool() == tc1
    assert task1.status == "pending"

    # 2. Khởi tạo bằng tools (Tương thích ngược)
    tc2 = ToolCall(name="notion_read", parameters={"page_id": "p-123"})
    task2 = TaskDetail(task_id="t-atomic-2", task_description="Legacy tools list", tools=[tc2])
    assert task2.tool == tc2
    assert task2.tools == [tc2]
    assert task2.get_tool() == tc2


@pytest.mark.asyncio
async def test_question_agent_atomic_task_execution():
    """Kiểm tra thực thi trực tiếp Atomic Task (1 Task = 1 Tool) và cập nhật trạng thái passed/failed."""
    qa = QuestionAgent()
    tc = ToolCall(name="notion_read", parameters={"page_id": "page-atomic-01"})
    task = TaskDetail(
        task_id="t-atomic-exec",
        task_description="Read calculus chapter",
        tool=tc,
    )

    with patch("app.agent.question_agent.question_agent.tool_dispatcher.call", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = {"content": "Derivatives & Integrals"}
        res = await qa._execute_one({"task": task, "context": QuestionAgentContext(user_id="u1")})

        assert len(res["tool_results"]) == 1
        assert res["tool_results"][0].output == {"content": "Derivatives & Integrals"}
        assert res["executed_task_ids"] == ["t-atomic-exec"]
        assert task.status == "passed"
        assert task.error_message is None
