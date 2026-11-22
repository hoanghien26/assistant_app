import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.model.job import Base, Job, JobStatus
from app.db.repository.job_repo import JobRepository

@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()

def test_create_job(db_session):
    repo = JobRepository(db_session)
    payload = {"task_type": "generate_questions", "count": 10}
    
    job = repo.create_job(payload=payload)
    
    assert job.id is not None
    assert job.status == JobStatus.PENDING
    assert job.payload == payload

def test_get_job(db_session):
    repo = JobRepository(db_session)
    created_job = repo.create_job(payload={"data": "test"})
    
    fetched_job = repo.get_job(created_job.id)
    
    assert fetched_job is not None
    assert fetched_job.id == created_job.id
    assert fetched_job.status == JobStatus.PENDING

def test_update_status_success(db_session):
    repo = JobRepository(db_session)
    job = repo.create_job(payload={"data": "processing_test"})
    
    # Update to PROCESSING
    updated_job = repo.update_status(job.id, JobStatus.PROCESSING)
    assert updated_job.status == JobStatus.PROCESSING
    
    # Update to COMPLETED with result
    result_data = {"status": "success", "output": [1, 2, 3]}
    completed_job = repo.update_status(job.id, JobStatus.COMPLETED, result=result_data)
    
    assert completed_job.status == JobStatus.COMPLETED
    assert completed_job.result == result_data

def test_update_status_failed(db_session):
    repo = JobRepository(db_session)
    job = repo.create_job(payload={"data": "fail_test"})
    
    error_msg = "Execution timeout"
    failed_job = repo.update_status(job.id, JobStatus.FAILED, error=error_msg)
    
    assert failed_job.status == JobStatus.FAILED
    assert failed_job.error == error_msg
