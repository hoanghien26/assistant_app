import json
import time
import logging
from typing import Any, Dict, Optional
import redis.asyncio as aioredis
from app.core.config import settings

logger = logging.getLogger(__name__)

# In-memory store fallback với expiry timestamp: {state: (data_dict, expire_timestamp)}
_in_memory_state_store: Dict[str, tuple[Dict[str, Any], float]] = {}


class OAuthStateStore:
    """
    Quản lý lưu trữ tạm thời OAuth `state` (CSRF token) cùng `user_id` và `code_verifier`.
    Mặc định sử dụng Redis (với TTL 10 phút), tự động fallback in-memory an toàn nếu không kết nối được Redis.
    """

    def __init__(self, redis_url: Optional[str] = None):
        self.redis_url = redis_url or settings.REDIS_URL
        self._redis_client: Optional[aioredis.Redis] = None

    async def _get_redis(self) -> Optional[aioredis.Redis]:
        if self._redis_client is None and self.redis_url:
            try:
                client = aioredis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.0,
                )
                # Ping check
                await client.ping()
                self._redis_client = client
            except Exception:
                self._redis_client = None
        return self._redis_client

    async def save_state(
        self,
        state: str,
        data: Dict[str, Any],
        ttl_seconds: int = 600,
    ) -> None:
        """Lưu OAuth state với TTL (mặc định 10 phút)."""
        redis = await self._get_redis()
        if redis:
            try:
                key = f"oauth_state:{state}"
                await redis.setex(key, ttl_seconds, json.dumps(data))
                return
            except Exception as e:
                logger.warning(f"Lỗi ghi Redis OAuth state, chuyển sang in-memory: {e}")

        # In-memory fallback
        expire_at = time.time() + ttl_seconds
        _in_memory_state_store[state] = (data, expire_at)
        self._cleanup_expired_in_memory()

    async def get_state(self, state: str) -> Optional[Dict[str, Any]]:
        """Lấy thông tin state mà không xóa."""
        redis = await self._get_redis()
        if redis:
            try:
                raw = await redis.get(f"oauth_state:{state}")
                if raw:
                    return json.loads(raw)
                return None
            except Exception as e:
                logger.warning(f"Lỗi đọc Redis OAuth state: {e}")

        # In-memory
        item = _in_memory_state_store.get(state)
        if not item:
            return None
        data, expire_at = item
        if time.time() > expire_at:
            _in_memory_state_store.pop(state, None)
            return None
        return data

    async def consume_state(self, state: str) -> Optional[Dict[str, Any]]:
        """
        Lấy thông tin state và XÓA NGAY LẬP TỨC để ngăn chặn tấn công Replay Attack.
        """
        redis = await self._get_redis()
        if redis:
            try:
                key = f"oauth_state:{state}"
                raw = await redis.get(key)
                if raw:
                    await redis.delete(key)
                    return json.loads(raw)
                return None
            except Exception as e:
                logger.warning(f"Lỗi consume Redis OAuth state: {e}")

        # In-memory
        item = _in_memory_state_store.pop(state, None)
        if not item:
            return None
        data, expire_at = item
        if time.time() > expire_at:
            return None
        return data

    def _cleanup_expired_in_memory(self) -> None:
        """Dọn dẹp các state đã hết hạn trong in-memory dict."""
        now = time.time()
        expired_keys = [k for k, (_, exp) in _in_memory_state_store.items() if exp < now]
        for k in expired_keys:
            _in_memory_state_store.pop(k, None)


# Singleton instance
oauth_state_store = OAuthStateStore()
