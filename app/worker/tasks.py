import asyncio
import time
import json
import redis
import os
from app.worker.celery_app import celery_app
from app.db.database import SessionLocal
from app.db.repository.job_repo import JobRepository
from app.db.model.job import JobStatus
from app.agent.orchestration_agent import orchestration_agent
from app.api.schema.user_input import UserInput

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
redis_client = redis.Redis.from_url(REDIS_URL)

@celery_app.task(name="process_job_task")
def process_job_task(job_id: str):
    db = SessionLocal()
    repo = JobRepository(db)
    
    try:
        # 1. UPDATE Job (status='PROCESSING')
        repo.update_status(job_id, JobStatus.PROCESSING)
        
        job = repo.get_job(job_id)
        payload = job.payload if job and job.payload else {}

        # 2. Integrate with Orchestration Agent pipeline
        user_input_str = payload.get("user_input", "System health check")
        user_input_obj = UserInput(
            user_id=payload.get("user_id", "default_user"),
            user_input=user_input_str,
            api_key=payload.get("api_key", "test-key")
        )

        initial_state = {
            "user_current_input": user_input_obj,
            "rewrite_current_input": None,
            "current_intent": None,
            "messages": [],
            "tasks": [],
            "extracted_info": {},
            "current_task_status": "pending",
            "next_agent": None
        }

        # Run async orchestration graph in sync Celery task worker
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            final_state = loop.run_until_complete(orchestration_agent.ainvoke(initial_state))
        finally:
            loop.close()

        result_data = {
            "message": "Job processed through Orchestration Agent",
            "intent": final_state.get("current_intent"),
            "next_agent": final_state.get("next_agent"),
            "status": final_state.get("current_task_status")
        }
        
        # 3. UPDATE Job (status='COMPLETED', result)
        repo.update_status(job_id, JobStatus.COMPLETED, result=result_data)
        
        # 4. PUBLISH message into Redis 'job_notifications' channel
        notification = {
            "job_id": job_id,
            "status": JobStatus.COMPLETED.value,
            "result": result_data
        }
        redis_client.publish("job_notifications", json.dumps(notification))
        
    except Exception as e:
        error_msg = str(e)
        repo.update_status(job_id, JobStatus.FAILED, error=error_msg)
        
        notification = {
            "job_id": job_id,
            "status": JobStatus.FAILED.value,
            "error": error_msg
        }
        redis_client.publish("job_notifications", json.dumps(notification))
    finally:
        db.close()
