from typing import Dict
from fastapi import WebSocket

class ConnectionManager:
    def __init__(self):
        # Lưu kết nối theo dictionary: {job_id: WebSocket}
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, job_id: str, websocket: WebSocket):
        await websocket.accept()
        self.active_connections[job_id] = websocket

    def disconnect(self, job_id: str):
        if job_id in self.active_connections:
            del self.active_connections[job_id]

    async def send_job_notification(self, job_id: str, data: dict):
        if job_id in self.active_connections:
            websocket = self.active_connections[job_id]
            await websocket.send_json(data)

ws_manager = ConnectionManager()
