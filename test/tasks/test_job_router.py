import pytest
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.job_router import router
from app.db.model.job import Base, JobStatus
from app.db.session import get_db

app = FastAPI()
app.include_router(router)

@pytest.fixture
def test_db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()

@pytest.fixture
def client(test_db):
    def _override_get_db():
        yield test_db

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()

def test_create_job_endpoint(client):
    payload = {"task": "generate_questions", "topic": "Math"}
    
    with patch("app.api.job_router.process_job_task.delay") as mock_delay:
        response = client.post("/api/jobs", json={"payload": payload})
        
        assert response.status_code == 202
        data = response.json()
        assert "job_id" in data
        assert data["status"] == JobStatus.PENDING.value or data["status"] == JobStatus.PENDING
        assert data["message"] == "Job received"
        
        # Verify Celery delay task called with job_id
        mock_delay.assert_called_once_with(data["job_id"])
