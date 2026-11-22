import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from app.models.llm_factory import LLMFactory
from app.agent.orchestration_agent import orchestration_agent, OrchestrationAgent, Route
from app.api.schema.user_input import UserInput

def test_llm_factory_create():
    llm = LLMFactory.create(
        provider="google",
        model_name="gemini-2.5-flash",
        api_key="test-key"
    )
    assert llm is not None

def test_llm_factory_unsupported_provider():
    with pytest.raises(ValueError) as exc_info:
        LLMFactory.create(provider="unsupported_provider", model_name="test")
    assert "Unsupported LLM provider" in str(exc_info.value)

@pytest.mark.asyncio
async def test_orchestration_agent_class_custom_llm():
    mock_llm = MagicMock()
    mock_llm.with_structured_output = MagicMock(return_value=mock_llm)
    mock_route = Route(step="QuestionAgent", current_intent="question", rewrite_input="test custom")
    mock_llm.ainvoke = AsyncMock(return_value=mock_route)

    mock_qa = AsyncMock()
    mock_qa.ainvoke = AsyncMock(return_value={"final_answer": "test custom ans", "tasks": []})

    agent = OrchestrationAgent(llm=mock_llm, system_prompt="Custom prompt", question_agent=mock_qa)
    assert agent.system_prompt == "Custom prompt"
    assert agent.graph is not None

    user_input = UserInput(user_id="u1", user_input="test custom", api_key="k")
    initial_state = {
        "user_current_input": user_input,
        "rewrite_current_input": None,
        "current_intent": None,
        "messages": [],
        "tasks": [],
        "extracted_info": {},
        "current_task_status": "pending",
        "next_agent": None
    }

    result = await agent.ainvoke(initial_state)
    assert result["current_intent"] == "question"
    assert result["next_agent"] == "QuestionAgent"

@pytest.mark.asyncio
async def test_orchestration_agent_question_route():
    user_input = UserInput(
        user_id="user1",
        user_input="How to solve quadratic equations?",
        api_key="test-key"
    )
    initial_state = {
        "user_current_input": user_input,
        "rewrite_current_input": None,
        "current_intent": None,
        "messages": [],
        "tasks": [],
        "extracted_info": {},
        "current_task_status": "pending",
        "next_agent": None
    }

    mock_route = Route(step="QuestionAgent", current_intent="question", rewrite_input="How to solve quadratic equations?")

    with patch("app.agent.orchestration_agent.llm_router") as mock_router, \
         patch("app.agent.question_agent.question_agent.question_agent.ainvoke", new=AsyncMock(return_value={"final_answer": "42", "tasks": []})):
        mock_router.ainvoke = AsyncMock(return_value=mock_route)
        
        result_state = await orchestration_agent.ainvoke(initial_state)

        assert result_state["current_intent"] == "question"
        assert result_state["next_agent"] == "QuestionAgent"
        assert result_state["current_task_status"] == "completed"

@pytest.mark.asyncio
async def test_orchestration_agent_language_route():
    user_input = UserInput(
        user_id="user2",
        user_input="Translate 'Hello' to Vietnamese",
        api_key="test-key"
    )
    initial_state = {
        "user_current_input": user_input,
        "rewrite_current_input": None,
        "current_intent": None,
        "messages": [],
        "tasks": [],
        "extracted_info": {},
        "current_task_status": "pending",
        "next_agent": None
    }

    mock_route = Route(step="LanguageAgent", current_intent="language", rewrite_input="Translate Hello to Vietnamese")

    with patch("app.agent.orchestration_agent.llm_router") as mock_router:
        mock_router.ainvoke = AsyncMock(return_value=mock_route)
        
        result_state = await orchestration_agent.ainvoke(initial_state)

        assert result_state["current_intent"] == "language"
        assert result_state["next_agent"] == "LanguageAgent"
        assert result_state["current_task_status"] == "completed"

