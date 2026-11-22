import asyncio
import json
import redis.asyncio as aioredis
from app.core.websocket_manager import ws_manager

async def listen_to_redis_pubsub(redis_url: str):
    """Lắng nghe channel 'job_notifications' từ Redis và bắn qua WebSocket (Bước 15 -> 16 -> 17)."""
    redis = aioredis.from_url(redis_url)
    pubsub = redis.pubsub()
    await pubsub.subscribe("job_notifications")
    
    async for message in pubsub.listen():
        if message["type"] == "message":
            data = json.loads(message["data"].decode("utf-8"))
            job_id = data.get("job_id")
            if job_id:
                # Gọi WebSocket Manager bắn tin nhắn cho Client
                await ws_manager.send_job_notification(job_id, data)
