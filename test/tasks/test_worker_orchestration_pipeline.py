import pytest
from unittest.mock import patch, AsyncMock
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.model.job import Base, JobStatus
from app.db.repository.job_repo import JobRepository
from app.worker.tasks import process_job_task
from app.agent.orchestration_agent import Route

@pytest.fixture
def db_engine():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return engine

def test_worker_orchestration_pipeline_success(db_engine):
    TestingSessionLocal = sessionmaker(bind=db_engine)
    db = TestingSessionLocal()
    repo = JobRepository(db)
    
    # 1. Create Job with orchestration payload
    job = repo.create_job(payload={
        "user_id": "usr-100",
        "user_input": "Create a 10 question math quiz",
        "api_key": "test-key"
    })
    job_id = job.id
    db.close()

    mock_route = Route(step="QuestionAgent", current_intent="question", rewrite_input="Create a 10 question math quiz")

    # 2. Run process_job_task with mocked LLM & Redis
    with patch("app.worker.tasks.SessionLocal", return_value=TestingSessionLocal()), \
         patch("app.agent.orchestration_agent.llm_router") as mock_llm, \
         patch("app.agent.question_agent.question_agent.question_agent.ainvoke", new=AsyncMock(return_value={"final_answer": "Math quiz generated", "tasks": []})), \
         patch("app.worker.tasks.redis_client.publish") as mock_redis_pub:

        mock_llm.ainvoke = AsyncMock(return_value=mock_route)
        process_job_task(job_id)

        assert mock_redis_pub.called

        # 3. Verify Job status in DB
        verify_db = TestingSessionLocal()
        verify_repo = JobRepository(verify_db)
        completed_job = verify_repo.get_job(job_id)

        assert completed_job.status == JobStatus.COMPLETED or completed_job.status == JobStatus.COMPLETED.value
        assert completed_job.result["intent"] == "question"
        assert completed_job.result["next_agent"] == "QuestionAgent"
        verify_db.close()
