from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect, status
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel
from typing import Optional, Dict, Any

from app.db.session import get_db
from app.db.repository.job_repo import JobRepository
from app.worker.tasks import process_job_task
from app.core.websocket_manager import ws_manager

router = APIRouter(prefix="/api/jobs", tags=["Jobs"])

class CreateJobRequest(BaseModel):
    payload: Optional[Dict[str, Any]] = None

# GIAI ĐOẠN 1: GỬI YÊU CẦU
@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def create_job(request: CreateJobRequest, db: AsyncSession = Depends(get_db)):
    repo = JobRepository(db)
    # Bước 2 & 3: Tạo Job trong DB (status PENDING)
    job = repo.create_job(payload=request.payload)
    
    # Bước 4: Đẩy task vào Celery Queue
    process_job_task.delay(job.id)
    
    # Bước 5: Trả về 202 Accepted với jobId
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={"job_id": job.id, "status": job.status, "message": "Job received"}
    )

# GIAI ĐOẠN 2: KẾT NỐI WEBSOCKET
@router.websocket("/ws/{job_id}")
async def websocket_job_endpoint(websocket: WebSocket, job_id: str):
    await ws_manager.connect(job_id, websocket)
    try:
        while True:
            # Giữ kết nối mở
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(job_id)
