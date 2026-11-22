from typing import Any, Dict, Optional, Union
from sqlalchemy.orm import Session
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.model.job import Job, JobStatus


class JobRepository:
    def __init__(self, db: Union[Session, AsyncSession]):
        self.db = db

    def create_job(self, payload: Optional[Dict[str, Any]] = None) -> Job:
        job = Job(payload=payload, status=JobStatus.PENDING)
        self.db.add(job)
        self.db.commit()
        self.db.refresh(job)
        return job

    def get_job(self, job_id: str) -> Optional[Job]:
        return self.db.get(Job, job_id)

    def update_status(
        self,
        job_id: str,
        status: JobStatus,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> Optional[Job]:
        job = self.get_job(job_id)
        if job:
            job.status = status
            if result is not None:
                job.result = result
            if error is not None:
                job.error = error
            self.db.commit()
            self.db.refresh(job)
        return job