import asyncio
import logging
import uuid
from abc import ABC, abstractmethod
from datetime import timedelta
from typing import Optional, Dict, Any, List, Union

import httpx
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.encryption import decrypt_token
from app.db.repository.oauth_connection_repository import OAuthConnectionRepository
from mcp.client.session import ClientSession
from mcp.client.session_group import ClientSessionGroup, StreamableHttpParameters
from mcp.types import Implementation

logger = logging.getLogger(__name__)


# ============================================================
# Server Configuration Model
# ============================================================
TOOL_PREFIX = {
    "notion-mcp-server": "notion",
    "notion": "notion",
    "slack-mcp": "slack",
    "slack": "slack",
}


class addressMcpServer(BaseModel):
    """
    Cấu hình địa chỉ và thông số kết nối tới một MCP Server độc lập.
    Hỗ trợ tương thích cả chuẩn camelCase lẫn snake_case.
    """
    name: str
    url: str
    provider: Optional[str] = None  # Provider OAuth tương ứng trong DB (mặc định lấy theo name)
    headers: Optional[Dict[str, str]] = None
    timeout: Optional[Union[int, float]] = 30.0
    verify: bool = True  # True: Yêu cầu OAuth Access Token của từng user; False: chỉ dùng Gateway Secret

    def get_provider(self) -> str:
        """Lấy tên provider OAuth chuẩn hóa (ví dụ: 'notion', 'slack')."""
        if self.provider:
            return self.provider.lower()
        # Tìm trong mapping TOOL_PREFIX hoặc fallback về tên server
        return TOOL_PREFIX.get(self.name.lower(), self.name.lower())


# Alias chuẩn PEP8
AddressMCPServer = addressMcpServer


# ============================================================
# Multi-tenant Session Group Manager
# ============================================================
""" class có thể tạo nhiều group hoặc 1 server đơn như một group"""
class SessionGroup:
    """
    Quản lý tập hợp các MCP Servers (Notion, Slack, GitHub...) cho từng user session.
    Thực hiện điều phối, trích xuất & giải mã token in-memory và inject headers tự động.
    """

    def __init__(
        self,
        servers: List[addressMcpServer],
        gateway_secret: Optional[str] = None,
    ):
        self.servers = servers
        self.gateway_secret = gateway_secret or getattr(settings, "MCP_GATEWAY_SECRET", "gateway-secret")
        self._group: Optional[ClientSessionGroup] = None
        # Lưu session để quản lý hoặc disconnect sau này
        self._sessions: Dict[str, ClientSession] = {}  # key: server_name

    def _by_server(self, name: str, server_info: Implementation) -> str:
        prefix = TOOL_PREFIX.get(server_info.name, server_info.name)
        return f"{prefix}.{name}"

    async def _resolve_service_tokens(
        self,
        db: AsyncSession,
        user_id: Union[str, uuid.UUID],
    ) -> Dict[str, str]:
        """
        Lấy toàn bộ OAuth connections của user từ database:
        - Lọc các provider trùng với provider của server cần xác thực (verify=True).
        - Giải mã access_token hoàn toàn trong RAM (in-memory).
        - TUYỆT ĐỐI không ghi log token.
        - Trả về dict: { "notion": "<plain_token>", ... }
        """
        repo = OAuthConnectionRepository(db)
        connections = await repo.get_all_by_user_id(user_id)

        # Lấy danh sách provider cần token per-user
        required_providers = {s.get_provider() for s in self.servers if s.verify}
        resolved_tokens: Dict[str, str] = {}

        for conn in connections:
            provider = (conn.provider or "").lower()
            if provider in required_providers and conn.access_token_encrypted:
                try:
                    plain_token = decrypt_token(conn.access_token_encrypted)
                    resolved_tokens[provider] = plain_token
                    # Đồng thời lưu alias theo tên server nếu khác provider
                    for s in self.servers:
                        if s.get_provider() == provider:
                            resolved_tokens[s.name.lower()] = plain_token
                except Exception as e:
                    logger.error(f"[SessionGroup] Không thể giải mã token cho provider '{provider}' của user: {e}")
                    continue

        return resolved_tokens

    def _build_params(self, server: addressMcpServer, tokens: Dict[str, str]) -> StreamableHttpParameters:
        headers = dict(server.headers or {})
        headers["X-Gateway-Secret"] = self.gateway_secret

        if server.verify:
            provider_key = server.get_provider()
            token = tokens.get(provider_key) or tokens.get(server.name.lower())
            if not token:
                raise PermissionError(
                    f"Người dùng chưa kết nối tài khoản dịch vụ '{server.name}' (provider: '{provider_key}')."
                )
            headers["Authorization"] = f"Bearer {token}"
            # Gửi kèm header chuyên dụng cho provider (ví dụ: Notion-Token theo chuẩn Multi-tenant)
            if provider_key == "notion":
                headers["Notion-Token"] = token

        timeout_sec = float(server.timeout or 30.0)
        return StreamableHttpParameters(
            url=server.url,
            headers=headers,
            timeout=timedelta(seconds=timeout_sec),
        )

    async def connect(self, db: AsyncSession, user_id: Union[str, uuid.UUID]):
        """Khởi tạo ClientSessionGroup và kết nối tới toàn bộ MCP server trong danh sách."""
        tokens = await self._resolve_service_tokens(db=db, user_id=user_id)
        self._group = ClientSessionGroup(component_name_hook=self._by_server)
        await self._group.__aenter__()

        try:
            for server in self.servers:
                params = self._build_params(server, tokens)
                session = await self._group.connect_to_server(params)
                self._sessions[server.name] = session
        except Exception as e:
            logger.error(f"[SessionGroup] Lỗi trong quá trình kết nối MCP servers: {e}")
            await self.close()
            raise e

    async def disconnect_server(self, server_name: str):
        """Xóa 1 server khỏi group."""
        session = self._sessions.pop(server_name, None)
        if session and self._group:
            await self._group.disconnect_from_server(session)

    async def add_server(self, server: addressMcpServer, token: str):
        """Thêm server mới vào group đang chạy."""
        if not self._group:
            raise RuntimeError("Group chưa khởi tạo. Hãy gọi connect() trước.")
        provider_key = server.get_provider()
        tokens = {provider_key: token, server.name.lower(): token}
        params = self._build_params(server, tokens)
        session = await self._group.connect_to_server(params)
        self._sessions[server.name] = session

    async def call_tool(self, prefixed_name: str, args: Optional[Dict[str, Any]] = None):
        """Gọi tool qua group (prefixed_name đã có prefix server, ví dụ: 'notion.notion_search')."""
        if not self._group:
            raise RuntimeError("Group chưa khởi tạo. Hãy gọi connect() trước.")
        return await self._group.call_tool(prefixed_name, arguments=args or {})

    async def list_tools(self) -> Dict[str, Any]:
        """Trả về tất cả tools đã aggregate từ mọi server trong group."""
        if not self._group:
            raise RuntimeError("Group chưa khởi tạo. Gọi connect() trước.")
        return dict(self._group.tools)

    async def close(self):
        """Đóng an toàn toàn bộ sessions và group."""
        if self._group:
            try:
                await self._group.__aexit__(None, None, None)
            except Exception as e:
                logger.warning(f"[SessionGroup] Lỗi khi đóng ClientSessionGroup: {e}")
            finally:
                self._group = None
                self._sessions.clear()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()