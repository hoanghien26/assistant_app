"""
app/models/concurrency.py
=========================
Module dùng chung cho tất cả model orchestrators (reranker, embedding, classifier...):
- ModelBackendType: phân loại LOCAL vs API backend
- _ModelConcurrencyManager: semaphore cho local, rate-limit cho API
- _ModelLoader: per-model lazy load lock (tránh thundering herd)
"""

import asyncio
import time
from enum import Enum
from typing import ClassVar, Dict, Optional


class ModelBackendType(str, Enum):
    """Phân loại backend để áp dụng chiến lược concurrency khác nhau."""
    LOCAL = "local"   # CrossEncoder, SentenceTransformer, FastEmbed (GPU/CPU inference)
    API = "api"       # Cohere, OpenAI, Google (remote cloud API)


class _ModelConcurrencyManager:
    """
    Quản lý đồng thời cho các backend khác nhau:
    - Local model: asyncio.Semaphore per model (tránh VRAM OOM khi nhiều request đồng thời)
    - API model: token-bucket rate limit per model (tránh 429 / burst)

    Dùng ClassVar để chia sẻ state giữa các orchestrator instances khác nhau
    (reranker, embedding, ...) — tránh semaphore duplicate cùng model_id.
    """

    # Class-level shared state (singleton pattern)
    _local_semaphores: ClassVar[Dict[str, asyncio.Semaphore]] = {}
    _local_sem_lock: ClassVar[Optional[asyncio.Lock]] = None
    _api_last_called: ClassVar[Dict[str, float]] = {}
    _api_lock: ClassVar[Optional[asyncio.Lock]] = None

    @classmethod
    def _get_sem_lock(cls) -> asyncio.Lock:
        """Lazy init lock — tránh lỗi khi tạo ở module-level trước khi event loop chạy."""
        if cls._local_sem_lock is None:
            cls._local_sem_lock = asyncio.Lock()
        return cls._local_sem_lock

    @classmethod
    def _get_api_lock(cls) -> asyncio.Lock:
        if cls._api_lock is None:
            cls._api_lock = asyncio.Lock()
        return cls._api_lock

    @classmethod
    async def acquire_local(cls, model_id: str, max_concurrent: int = 1) -> asyncio.Semaphore:
        """
        Lấy (và tạo nếu chưa có) semaphore cho local model.
        Trả về semaphore — caller dùng `async with sem:`.
        """
        async with cls._get_sem_lock():
            if model_id not in cls._local_semaphores:
                cls._local_semaphores[model_id] = asyncio.Semaphore(max_concurrent)
        return cls._local_semaphores[model_id]

    @classmethod
    async def throttle_api(cls, model_id: str, min_interval: float = 0.05) -> None:
        """
        Đảm bảo khoảng cách tối thiểu `min_interval` giây giữa các lần gọi API.
        Dùng lock để serialise việc kiểm tra + sleep.
        """
        async with cls._get_api_lock():
            now = time.monotonic()
            last = cls._api_last_called.get(model_id, 0.0)
            wait = min_interval - (now - last)
            if wait > 0:
                await asyncio.sleep(wait)
            cls._api_last_called[model_id] = time.monotonic()


class _ModelLoader:
    """
    Thread-safe lazy loader: với mỗi model_id, chỉ cho phép 1 coroutine
    thực hiện factory.create() — các coroutine khác đợi kết quả (double-check pattern).
    """

    _loading_locks: ClassVar[Dict[str, asyncio.Lock]] = {}
    _lock_map_lock: ClassVar[Optional[asyncio.Lock]] = None

    @classmethod
    def _get_lock_map_lock(cls) -> asyncio.Lock:
        if cls._lock_map_lock is None:
            cls._lock_map_lock = asyncio.Lock()
        return cls._lock_map_lock

    @classmethod
    async def get_per_model_lock(cls, model_id: str) -> asyncio.Lock:
        async with cls._get_lock_map_lock():
            if model_id not in cls._loading_locks:
                cls._loading_locks[model_id] = asyncio.Lock()
        return cls._loading_locks[model_id]


__all__ = [
    "ModelBackendType",
    "_ModelConcurrencyManager",
    "_ModelLoader",
]
