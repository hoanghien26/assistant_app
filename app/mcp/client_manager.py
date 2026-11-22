import asyncio
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator, Dict, List, Optional, Tuple, Union, Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.mcp.Sessionclient import SessionGroup, AddressMCPServer, addressMcpServer

logger = logging.getLogger(__name__)


@dataclass
class SessionEntry:
    group: SessionGroup
    ref_count: int = 0
    closing: bool = False
    last_used_at: float = field(default_factory=time.monotonic)


class ClientManager:
    """
    Quản lý pooling & lifecycle cho các SessionGroup theo từng user.
    - Đảm bảo token isolation per-user.
    - Hỗ trợ reuse session an toàn (Fast path) tránh overhead reconnect liên tục.
    - Tránh blocking lock khi gọi tool (nhả lock trước khi yield).
    - Hỗ trợ deferred close và dọn dẹp idle session.
    """

    def __init__(self, default_idle_timeout: float = 300.0):
        # key: (user_id, group_name) -> SessionEntry
        self._pool: Dict[Tuple[str, str], SessionEntry] = {}
        # key: (user_id, group_name) -> asyncio.Lock
        self._locks: Dict[Tuple[str, str], asyncio.Lock] = {}
        self._global_lock = asyncio.Lock()
        self.default_idle_timeout = default_idle_timeout

    async def _get_or_create_lock(self, key: Tuple[str, str]) -> asyncio.Lock:
        async with self._global_lock:
            lock = self._locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[key] = lock
            return lock

    @asynccontextmanager
    async def acquire(
        self,
        user_id: str,
        group_name: str,
        group_server: List[AddressMCPServer],
        db: AsyncSession,
    ) -> AsyncIterator[SessionGroup]:
        """
        Mượn (hoặc khởi tạo mới) SessionGroup cho user.
        Đảm bảo không giữ lock trong quá trình caller sử dụng session.
        """
        key = (str(user_id), group_name)
        target_entry: Optional[SessionEntry] = None

        # --- Fast path: cache hit ---
        entry = self._pool.get(key)
        if entry and not entry.closing:
            entry.ref_count += 1
            entry.last_used_at = time.monotonic()
            target_entry = entry
        else:
            # --- Slow path: Khởi tạo dưới lock bảo vệ ---
            lock = await self._get_or_create_lock(key)
            async with lock:
                # Double-check sau khi acquire lock
                entry = self._pool.get(key)
                if entry and not entry.closing:
                    entry.ref_count += 1
                    entry.last_used_at = time.monotonic()
                    target_entry = entry
                else:
                    # Tạo session mới
                    session = SessionGroup(servers=group_server)
                    try:
                        await session.connect(db=db, user_id=user_id)
                    except Exception as e:
                        logger.error(f"[ClientManager] Không thể kết nối MCP group '{group_name}' cho user '{user_id}': {e}")
                        await session.close()
                        raise e

                    new_entry = SessionEntry(group=session, ref_count=1)
                    self._pool[key] = new_entry
                    target_entry = new_entry

        # Nhả lock HOÀN TOÀN trước khi yield session để tránh deadlock / blocking concurrency
        try:
            yield target_entry.group
        finally:
            target_entry.ref_count -= 1
            target_entry.last_used_at = time.monotonic()
            await self._maybe_close(key)

    async def _maybe_close(self, key: Tuple[str, str]) -> None:
        """Đóng entry nếu đang ở trạng thái closing và không còn request nào đang dùng."""
        entry = self._pool.get(key)
        if entry and entry.closing and entry.ref_count <= 0:
            self._pool.pop(key, None)
            try:
                await entry.group.close()
            except Exception as e:
                logger.warning(f"[ClientManager] Lỗi đóng group {key}: {e}")

    async def close_group(self, user_id: str, group_name: str) -> None:
        """Đóng group của user — đóng ngay nếu rảnh, hoặc đánh dấu deferred close nếu đang bận."""
        key = (str(user_id), group_name)
        entry = self._pool.get(key)
        if not entry:
            return

        if entry.ref_count <= 0:
            self._pool.pop(key, None)
            await entry.group.close()
        else:
            entry.closing = True

    async def cleanup_idle_sessions(self, max_idle_seconds: Optional[float] = None) -> int:
        """Dọn dẹp các session không còn được sử dụng và đã quá thời gian idle timeout."""
        timeout = max_idle_seconds or self.default_idle_timeout
        now = time.monotonic()
        closed_count = 0

        for key in list(self._pool.keys()):
            entry = self._pool.get(key)
            if entry and entry.ref_count <= 0 and (now - entry.last_used_at) > timeout:
                self._pool.pop(key, None)
                try:
                    await entry.group.close()
                    closed_count += 1
                except Exception as e:
                    logger.warning(f"[ClientManager] Lỗi cleanup idle session {key}: {e}")

        return closed_count

    async def shutdown(self) -> None:
        """Đóng toàn bộ manager khi shutdown ứng dụng."""
        for key in list(self._pool.keys()):
            entry = self._pool.pop(key, None)
            if entry:
                try:
                    await entry.group.close()
                except Exception as e:
                    logger.error(f"[ClientManager] Lỗi shutdown group {key}: {e}")
        self._pool.clear()
        self._locks.clear()

    async def list_tools(
        self,
        user_id: str,
        group_name: str,
        group_server: List[AddressMCPServer],
        db: AsyncSession,
    ) -> Dict[str, Any]:
        """Trả về toàn bộ tools đã aggregate của group cho user."""
        async with self.acquire(
            user_id=user_id,
            group_name=group_name,
            group_server=group_server,
            db=db,
        ) as group:
            return await group.list_tools()

    async def call_tool(
        self,
        user_id: str,
        group_name: str,
        group_server: List[AddressMCPServer],
        db: AsyncSession,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Gọi một tool qua group cho user."""
        async with self.acquire(
            user_id=user_id,
            group_name=group_name,
            group_server=group_server,
            db=db,
        ) as group:
            return await group.call_tool(tool_name, args or {})


# Singleton ClientManager dùng chung toàn app
client_manager = ClientManager()