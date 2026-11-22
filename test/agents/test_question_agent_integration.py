import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agent.orchestration_agent import OrchestrationAgent, Route, orchestration_agent
from app.api.schema.user_input import UserInput
from app.agent.question_agent.question_agent import QuestionAgent, QuestionAgentContext
from app.orchestration.state_manager import TaskDetail, ToolResult


@pytest.mark.asyncio
async def test_orchestration_question_agent_integration_success():
    # 1. Mock Router
    mock_router_llm = MagicMock()
    mock_router_llm.with_structured_output = MagicMock(return_value=mock_router_llm)
    mock_route = Route(
        step="QuestionAgent",
        current_intent="question",
        rewrite_input="Tạo bài trắc nghiệm 5 câu về Lịch Sử",
    )
    mock_router_llm.ainvoke = AsyncMock(return_value=mock_route)

    # 2. Mock QuestionAgent
    mock_qa = MagicMock()
    mock_qa.ainvoke = AsyncMock(return_value={
        "final_answer": "1. Khởi nghĩa Hai Bà Trưng diễn ra năm nào?",
        "tasks": [TaskDetail(task_id="task-hist-1", task_description="Search history notes")],
        "current_task_status": "completed",
    })

    # 3. Create OrchestrationAgent with integrated custom QuestionAgent
    orch = OrchestrationAgent(llm=mock_router_llm, question_agent=mock_qa)

    user_input = UserInput(
        user_id="user-orch-101",
        user_input="Tạo 5 câu hỏi Lịch Sử",
        api_key="key-123",
    )

    state = {
        "user_current_input": user_input,
        "rewrite_current_input": None,
        "current_intent": None,
        "messages": [],
        "tasks": {},
        "extracted_info": {},
        "current_task_status": "pending",
        "next_agent": None,
        "final_answer": "",
    }

    result = await orch.ainvoke(state)

    # Verify routing and result handover
    assert result["current_intent"] == "question"
    assert result["next_agent"] == "QuestionAgent"
    assert result["current_task_status"] == "completed"
    assert "Khởi nghĩa Hai Bà Trưng" in result["final_answer"]
    assert "task-hist-1" in result["tasks"]
    mock_qa.ainvoke.assert_called_once()


@pytest.mark.asyncio
async def test_orchestration_question_agent_error_handling():
    mock_router_llm = MagicMock()
    mock_router_llm.with_structured_output = MagicMock(return_value=mock_router_llm)
    mock_route = Route(
        step="QuestionAgent",
        current_intent="question",
        rewrite_input="Question causing failure",
    )
    mock_router_llm.ainvoke = AsyncMock(return_value=mock_route)

    # QuestionAgent throws error
    mock_qa = MagicMock()
    mock_qa.ainvoke = AsyncMock(side_effect=RuntimeError("Circuit breaker open"))

    orch = OrchestrationAgent(llm=mock_router_llm, question_agent=mock_qa)

    user_input = UserInput(
        user_id="user-fail-1",
        user_input="Test error",
        api_key="key-test",
    )

    state = {
        "user_current_input": user_input,
        "rewrite_current_input": None,
        "current_intent": None,
        "messages": [],
        "tasks": {},
        "extracted_info": {},
        "current_task_status": "pending",
        "next_agent": None,
        "final_answer": "",
    }

    result = await orch.ainvoke(state)

    assert result["next_agent"] == "QuestionAgent"
    assert result["current_task_status"] == "failed"
    assert "Circuit breaker open" in result["final_answer"]
