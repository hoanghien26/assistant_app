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

def test_process_job_task_success(db_engine):
    TestingSessionLocal = sessionmaker(bind=db_engine)
    db = TestingSessionLocal()
    repo = JobRepository(db)
    
    job = repo.create_job(payload={"user_input": "test_input", "user_id": "u1"})
    job_id = job.id
    db.close()

    mock_final_state = {
        "current_intent": "question",
        "next_agent": "QuestionAgent",
        "current_task_status": "completed",
    }

    with patch("app.worker.tasks.SessionLocal", return_value=TestingSessionLocal()), \
         patch("app.agent.orchestration_agent.orchestration_agent.ainvoke", new=AsyncMock(return_value=mock_final_state)), \
         patch("app.worker.tasks.redis_client.publish") as mock_publish:
        
        process_job_task(job_id)

        assert mock_publish.called
        verify_db = TestingSessionLocal()
        verify_repo = JobRepository(verify_db)
        updated_job = verify_repo.get_job(job_id)
        
        assert updated_job.status == JobStatus.COMPLETED or updated_job.status == JobStatus.COMPLETED.value
        assert updated_job.result["message"] == "Job processed through Orchestration Agent"
        verify_db.close()

def test_process_job_task_failure(db_engine):
    TestingSessionLocal = sessionmaker(bind=db_engine)
    db = TestingSessionLocal()
    repo = JobRepository(db)
    
    job = repo.create_job(payload={"user_input": "fail_input"})
    job_id = job.id
    db.close()

    with patch("app.worker.tasks.SessionLocal", return_value=TestingSessionLocal()), \
         patch("app.agent.orchestration_agent.orchestration_agent.ainvoke", side_effect=Exception("Simulated orchestration error")), \
         patch("app.worker.tasks.redis_client.publish") as mock_publish:
        
        process_job_task(job_id)

        assert mock_publish.called
        verify_db = TestingSessionLocal()
        verify_repo = JobRepository(verify_db)
        updated_job = verify_repo.get_job(job_id)
        
        assert updated_job.status == JobStatus.FAILED or updated_job.status == JobStatus.FAILED.value
        assert "Simulated orchestration error" in str(updated_job.error)
        verify_db.close()
