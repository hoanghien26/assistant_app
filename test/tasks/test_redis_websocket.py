import pytest
import json
from unittest.mock import AsyncMock, patch, MagicMock
from app.core.websocket_manager import ConnectionManager
from app.core.redis_listener import listen_to_redis_pubsub

@pytest.mark.asyncio
async def test_websocket_manager():
    manager = ConnectionManager()
    mock_ws = AsyncMock()

    # Connect
    job_id = "job-123"
    await manager.connect(job_id, mock_ws)
    mock_ws.accept.assert_called_once()
    assert job_id in manager.active_connections

    # Send notification
    notification_data = {"job_id": job_id, "status": "COMPLETED", "result": {"ok": True}}
    await manager.send_job_notification(job_id, notification_data)
    mock_ws.send_json.assert_called_once_with(notification_data)

    # Disconnect
    manager.disconnect(job_id)
    assert job_id not in manager.active_connections

@pytest.mark.asyncio
async def test_redis_listener():
    message_data = json.dumps({"job_id": "job-999", "status": "COMPLETED"}).encode("utf-8")

    async def mock_listen():
        yield {"type": "message", "data": message_data}

    mock_pubsub = MagicMock()
    mock_pubsub.subscribe = AsyncMock()
    mock_pubsub.listen = mock_listen

    mock_redis = MagicMock()
    mock_redis.pubsub.return_value = mock_pubsub

    with patch("redis.asyncio.from_url", return_value=mock_redis), \
         patch("app.core.redis_listener.ws_manager.send_job_notification", new_callable=AsyncMock) as mock_send:
        
        await listen_to_redis_pubsub("redis://localhost:6379/0")
        
        mock_pubsub.subscribe.assert_called_once_with("job_notifications")
        mock_send.assert_called_once_with("job-999", {"job_id": "job-999", "status": "COMPLETED"})
