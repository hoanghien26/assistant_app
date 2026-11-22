from fastapi import APIRouter, HTTPException, status, Depends
from typing import Dict, Any, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from langchain_core.runnables import RunnableConfig

from app.api.deps import get_db, get_optional_current_user
from app.db.model.user import User
from app.db.repository.user_repo import UserRepository
from app.api.schema.question_schema import QuestionAgentRequest, QuestionAgentResponse
from app.agent.question_agent.question_agent import question_agent
from app.agent.orchestration_agent import orchestration_agent
from app.api.schema.user_input import UserInput

router = APIRouter(prefix="/api/question", tags=["Question Agent"])


@router.post("/execute", response_model=QuestionAgentResponse, status_code=status.HTTP_200_OK)
async def execute_question_agent(
    request: QuestionAgentRequest,
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_current_user),
):
    """
    Endpoint trực tiếp kích hoạt pipeline của Question Agent.
    Hỗ trợ sinh câu hỏi (question generation), chỉnh sửa (edit question), và giải đáp (Q&A).
    """
    try:
        user_repo = UserRepository(db)
        user = current_user
        if user is None and request.api_key:
            from app.core.security import verify_api_key
            try:
                stored_key = verify_api_key(request.api_key)
                user = await user_repo.get_user_by_apikey(stored_key)
            except Exception:
                pass
        if user is None and request.user_id:
            try:
                user = await user_repo.get_by_id(request.user_id)
            except Exception:
                pass

        config: RunnableConfig = {
            "configurable": {
                "user_id": request.user_id,
                "api_key": request.api_key or "default-key",
                "db": db,
                "user_repo": user_repo,
                "user": user,
            }
        }

        state_input: Dict[str, Any] = {
            "rewrite_current_input": request.user_input,
            "user_current_input": UserInput(
                user_id=request.user_id,
                user_input=request.user_input,
                api_key=request.api_key or "default-key",
            ),
            "max_iterations": request.max_iterations or 5,
        }

        if request.intent:
            state_input["intent"] = request.intent
        if request.method:
            state_input["method"] = request.method
        if request.source_knowledge:
            state_input["source_knowledge"] = request.source_knowledge

        result = await question_agent.ainvoke(state=state_input, config=config)

        raw_tasks = result.get("tasks", [])
        tasks_list = []
        if isinstance(raw_tasks, list):
            for t in raw_tasks:
                if hasattr(t, "model_dump"):
                    tasks_list.append(t.model_dump())
                elif isinstance(t, dict):
                    tasks_list.append(t)
                else:
                    tasks_list.append({"task_description": str(t)})
        elif isinstance(raw_tasks, dict):
            for k, v in raw_tasks.items():
                if hasattr(v, "model_dump"):
                    tasks_list.append(v.model_dump())
                else:
                    tasks_list.append({"task_id": k, "data": str(v)})

        error_cnt = result.get("error_count", 0)
        final_answer = result.get("final_answer", "")
        req_status = "success"
        if not final_answer or "Xin lỗi" in final_answer:
            req_status = "partial" if raw_tasks else "failed"

        return QuestionAgentResponse(
            status=req_status,
            intent=result.get("intent", request.intent or "question_generation"),
            method=result.get("method", request.method or "notion"),
            final_answer=final_answer,
            tasks=tasks_list,
            iterations_count=result.get("iteration", 1),
            error=None if req_status == "success" else f"Encountered {error_cnt} issues during execution",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi thực thi Question Agent: {str(e)}",
        )


@router.post("/orchestrate", status_code=status.HTTP_200_OK)
async def orchestrate_question_request(
    request: QuestionAgentRequest,
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_current_user),
):
    """
    Endpoint kích hoạt luồng Orchestration Agent StateGraph.
    Router phân tích intent và tự động chuyển giao công việc tới QuestionAgent hoặc LanguageAgent.
    """
    try:
        user_repo = UserRepository(db)
        user = current_user
        if user is None and request.api_key:
            from app.core.security import verify_api_key
            try:
                stored_key = verify_api_key(request.api_key)
                user = await user_repo.get_user_by_apikey(stored_key)
            except Exception:
                pass
        if user is None and request.user_id:
            try:
                user = await user_repo.get_by_id(request.user_id)
            except Exception:
                pass

        config: RunnableConfig = {
            "configurable": {
                "user_id": request.user_id,
                "api_key": request.api_key or "default-key",
                "db": db,
                "user_repo": user_repo,
                "user": user,
            }
        }

        user_input_obj = UserInput(
            user_id=request.user_id,
            user_input=request.user_input,
            api_key=request.api_key or "default-key",
        )

        initial_state = {
            "user_current_input": user_input_obj,
            "rewrite_current_input": None,
            "current_intent": None,
            "messages": [],
            "tasks": {},
            "extracted_info": {},
            "current_task_status": "pending",
            "next_agent": None,
            "final_answer": "",
        }

        result = await orchestration_agent.ainvoke(initial_state, config=config)

        return {
            "status": "success",
            "current_intent": result.get("current_intent"),
            "next_agent": result.get("next_agent"),
            "current_task_status": result.get("current_task_status"),
            "final_answer": result.get("final_answer", ""),
            "rewrite_input": result.get("rewrite_current_input", request.user_input),
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi điều phối Orchestration Agent: {str(e)}",
        )
