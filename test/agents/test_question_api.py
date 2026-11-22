import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from fastapi.testclient import TestClient

from app.main import app
from app.api.schema.question_schema import QuestionAgentResponse
from app.orchestration.state_manager import TaskDetail
from app.db.model.user import User


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health_check_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "assistant-app"


def test_execute_question_agent_api_success(client):
    """Kiểm tra gọi POST /api/question/execute thành công."""
    mock_result = {
        "intent": "question_generation",
        "method": "notion",
        "final_answer": "1. Nguyên hàm của hàm số f(x) = 2x là gì?",
        "tasks": [
            TaskDetail(task_id="t-math-1", task_description="Extract calculus notes"),
        ],
        "iteration": 1,
        "error_count": 0,
    }

    with patch("app.api.question_router.question_agent.ainvoke", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.return_value = mock_result

        payload = {
            "user_id": "usr-api-101",
            "user_input": "Tạo 1 câu hỏi giải tích lớp 12",
            "api_key": "secret-api-key",
            "intent": "question_generation",
            "method": "notion",
        }

        response = client.post("/api/question/execute", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "success"
        assert data["intent"] == "question_generation"
        assert data["method"] == "notion"
        assert "Nguyên hàm" in data["final_answer"]
        assert len(data["tasks"]) == 1
        assert data["tasks"][0]["task_id"] == "t-math-1"


def test_execute_question_agent_config_injection(client):
    """
    Kiểm tra cấu trúc RunnableConfig truyền vào question_agent.ainvoke:
    Phải có 'configurable' chứa db, user_repo, user_id, api_key, user.
    """
    mock_result = {
        "intent": "question_generation",
        "method": "notion",
        "final_answer": "Câu hỏi test",
        "tasks": [],
        "iteration": 1,
        "error_count": 0,
    }

    with patch("app.api.question_router.question_agent.ainvoke", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.return_value = mock_result

        payload = {
            "user_id": "usr-config-test",
            "user_input": "Sinh câu hỏi trắc nghiệm Sử",
            "api_key": "custom-key-123",
        }

        response = client.post("/api/question/execute", json=payload)
        assert response.status_code == 200

        # Kiểm tra tham số config truyền vào ainvoke
        assert mock_invoke.called
        call_kwargs = mock_invoke.call_args.kwargs
        assert "config" in call_kwargs
        config = call_kwargs["config"]

        assert "configurable" in config
        configurable = config["configurable"]
        assert configurable["user_id"] == "usr-config-test"
        assert configurable["api_key"] == "custom-key-123"
        assert "db" in configurable
        assert "user_repo" in configurable
        assert "user" in configurable

        # Kiểm tra state_input không chứa _context cũ
        state_input = call_kwargs["state"]
        assert "_context" not in state_input


def test_execute_question_agent_with_authenticated_user(client):
    """Kiểm tra khi có user từ dependency (get_optional_current_user), user được truyền vào configurable."""
    mock_result = {
        "intent": "question_generation",
        "method": "notion",
        "final_answer": "Câu hỏi test authenticated",
        "tasks": [],
        "iteration": 1,
        "error_count": 0,
    }

    mock_user = MagicMock(spec=User)
    mock_user.id = "user-auth-id"
    mock_user.Email = "tester@example.com"

    from app.api.deps import get_optional_current_user

    async def override_get_user():
        return mock_user

    app.dependency_overrides[get_optional_current_user] = override_get_user

    with patch("app.api.question_router.question_agent.ainvoke", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.return_value = mock_result
        try:
            payload = {
                "user_id": "usr-token-user",
                "user_input": "Sinh câu hỏi Vật lý",
                "api_key": "auth-key",
            }

            response = client.post("/api/question/execute", json=payload)
            assert response.status_code == 200

            call_kwargs = mock_invoke.call_args.kwargs
            configurable = call_kwargs["config"]["configurable"]
            assert configurable["user"] == mock_user
        finally:
            app.dependency_overrides.clear()


def test_orchestrate_question_request_api_success(client):
    """Kiểm tra gọi POST /api/question/orchestrate thành công và truyền config chuẩn."""
    mock_state_res = {
        "current_intent": "question",
        "next_agent": "QuestionAgent",
        "current_task_status": "completed",
        "final_answer": "Bộ 3 câu hỏi Tiếng Anh đã được sinh thành công.",
        "rewrite_current_input": "Tạo 3 câu hỏi trắc nghiệm tiếng Anh",
    }

    with patch("app.api.question_router.orchestration_agent.ainvoke", new_callable=AsyncMock) as mock_orch_invoke:
        mock_orch_invoke.return_value = mock_state_res

        payload = {
            "user_id": "usr-api-202",
            "user_input": "Tạo 3 câu hỏi tiếng Anh",
            "api_key": "api-key-test",
        }

        response = client.post("/api/question/orchestrate", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "success"
        assert data["current_intent"] == "question"
        assert data["next_agent"] == "QuestionAgent"
        assert "Tiếng Anh" in data["final_answer"]

        # Kiểm tra config được truyền vào orchestration_agent.ainvoke
        assert mock_orch_invoke.called
        call_kwargs = mock_orch_invoke.call_args.kwargs
        assert "config" in call_kwargs
        assert "configurable" in call_kwargs["config"]
        configurable = call_kwargs["config"]["configurable"]
        assert configurable["user_id"] == "usr-api-202"
        assert configurable["api_key"] == "api-key-test"
        assert "db" in configurable
        assert "user_repo" in configurable


def test_execute_question_agent_server_error_handling(client):
    """Kiểm tra xử lý lỗi khi question_agent.ainvoke ném Exception."""
    with patch("app.api.question_router.question_agent.ainvoke", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.side_effect = RuntimeError("Database connection timed out")

        payload = {
            "user_id": "usr-fail",
            "user_input": "Sinh câu hỏi lỗi",
        }

        response = client.post("/api/question/execute", json=payload)
        assert response.status_code == 500
        data = response.json()
        assert "Lỗi khi thực thi Question Agent" in data["detail"]
