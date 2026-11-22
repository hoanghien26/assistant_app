import asyncio
import time
import uuid
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.core.encryption import encrypt_token
from app.db.model.oauth_connection import OAuthConnection
from app.mcp.Sessionclient import SessionGroup, AddressMCPServer, TOOL_PREFIX
from app.mcp.client_manager import ClientManager, SessionEntry


@pytest.fixture
def test_user_id():
    return uuid.uuid4()


@pytest.fixture
def mock_notion_server():
    return AddressMCPServer(
        name="notion",
        url="http://127.0.0.1:8001/mcp",
        timeout=15.0,
        verify=True,
    )


@pytest.fixture
def mock_db_with_notion(test_user_id):
    """Giả lập DB Session chứa token Notion đã mã hóa."""
    mock_db = AsyncMock()
    fake_conn = OAuthConnection(
        id=uuid.uuid4(),
        user_id=test_user_id,
        provider="notion",
        access_token_encrypted=encrypt_token("secret_notion_token_12345"),
        workspace_name="Acme Corp Workspace",
    )

    with patch(
        "app.mcp.Sessionclient.OAuthConnectionRepository.get_all_by_user_id",
        new_callable=AsyncMock,
        return_value=[fake_conn],
    ):
        yield mock_db


# ============================================================
# 1. TEST SESSIONGROUP LOGIC & NOTION SERVER PARAMETERS
# ============================================================

@pytest.mark.asyncio
async def test_session_group_resolve_service_tokens_success(mock_db_with_notion, test_user_id, mock_notion_server):
    """Kiểm tra giải mã token in-memory chính xác từ DB cho user."""
    group = SessionGroup(servers=[mock_notion_server], gateway_secret="gw-secret-123")
    tokens = await group._resolve_service_tokens(mock_db_with_notion, test_user_id)

    assert "notion" in tokens
    assert tokens["notion"] == "secret_notion_token_12345"


@pytest.mark.asyncio
async def test_session_group_missing_token_raises_permission_error(test_user_id, mock_notion_server):
    """Kiểm tra báo lỗi PermissionError khi user chưa kết nối Notion."""
    mock_empty_db = AsyncMock()
    with patch(
        "app.mcp.Sessionclient.OAuthConnectionRepository.get_all_by_user_id",
        new_callable=AsyncMock,
        return_value=[],
    ):
        group = SessionGroup(servers=[mock_notion_server], gateway_secret="gw-secret-123")
        with pytest.raises(PermissionError) as exc_info:
            await group.connect(mock_empty_db, test_user_id)
        assert "Chưa kết nối" in str(exc_info.value) or "chưa kết nối tài khoản" in str(exc_info.value)


@pytest.mark.asyncio
async def test_session_group_build_params_headers(mock_notion_server):
    """Kiểm tra inject đúng X-Gateway-Secret, Authorization và Notion-Token."""
    group = SessionGroup(servers=[mock_notion_server], gateway_secret="super-gateway-secret")
    tokens = {"notion": "my-plain-notion-token"}

    params = group._build_params(mock_notion_server, tokens)

    assert params.url == "http://127.0.0.1:8001/mcp"
    assert params.headers["X-Gateway-Secret"] == "super-gateway-secret"
    assert params.headers["Authorization"] == "Bearer my-plain-notion-token"
    assert params.headers["Notion-Token"] == "my-plain-notion-token"
    assert params.timeout.total_seconds() == 15.0


def test_session_group_by_server_hook():
    """Kiểm tra hook tiền tố tool name namespace."""
    group = SessionGroup(servers=[])
    mock_impl = MagicMock()
    mock_impl.name = "notion-mcp-server"

    hooked_name = group._by_server("notion_search", mock_impl)
    assert hooked_name == "notion.notion_search"


@pytest.mark.asyncio
async def test_session_group_connect_and_call_tool(mock_db_with_notion, test_user_id, mock_notion_server):
    """Kiểm tra lifecycle connect, call_tool, list_tools và close của SessionGroup."""
    group = SessionGroup(servers=[mock_notion_server], gateway_secret="gw-secret")

    # Mock ClientSessionGroup
    mock_session = AsyncMock()
    mock_cs_group = AsyncMock()
    mock_cs_group.__aenter__.return_value = mock_cs_group
    mock_cs_group.connect_to_server.return_value = mock_session
    mock_cs_group.call_tool.return_value = {"status": "success", "results": [{"id": "page-1"}]}
    mock_cs_group.tools = {"notion.notion_search": MagicMock(name="notion_search")}

    with patch("app.mcp.Sessionclient.ClientSessionGroup", return_value=mock_cs_group):
        await group.connect(mock_db_with_notion, test_user_id)
        assert group._group is not None
        assert "notion" in group._sessions

        # List tools
        tools = await group.list_tools()
        assert "notion.notion_search" in tools

        # Call tool
        res = await group.call_tool("notion.notion_search", {"query": "doc"})
        assert res["status"] == "success"
        mock_cs_group.call_tool.assert_called_once_with("notion.notion_search", arguments={"query": "doc"})

        # Close
        await group.close()
        assert group._group is None
        assert len(group._sessions) == 0


# ============================================================
# 2. TEST CLIENT MANAGER POOLING, CONCURRENCY & ISOLATION
# ============================================================

@pytest.mark.asyncio
async def test_client_manager_acquire_and_reuse_cache(mock_db_with_notion, test_user_id, mock_notion_server):
    """Kiểm tra cơ chế Fast-path: Reuse session đã khởi tạo cho cùng user."""
    manager = ClientManager()
    user_str = str(test_user_id)

    with patch.object(SessionGroup, "connect", new_callable=AsyncMock) as mock_connect, \
         patch.object(SessionGroup, "close", new_callable=AsyncMock) as mock_close:

        # Lần 1: Khởi tạo mới (Slow path)
        async with manager.acquire(user_str, "default_group", [mock_notion_server], mock_db_with_notion) as s1:
            assert s1 is not None
            assert (user_str, "default_group") in manager._pool
            entry = manager._pool[(user_str, "default_group")]
            assert entry.ref_count == 1

        # Sau khi thoát context, ref_count giảm về 0, session vẫn được cache
        entry = manager._pool[(user_str, "default_group")]
        assert entry.ref_count == 0

        # Lần 2: Cache hit (Fast path)
        async with manager.acquire(user_str, "default_group", [mock_notion_server], mock_db_with_notion) as s2:
            assert s2 is s1  # Cùng instance session

        # Chỉ connect đúng 1 lần duy nhất
        assert mock_connect.call_count == 1


@pytest.mark.asyncio
async def test_client_manager_concurrency_no_deadlock(mock_db_with_notion, test_user_id, mock_notion_server):
    """Kiểm tra concurrency: Nhiều task gọi đồng thời không bị block/deadlock lock."""
    manager = ClientManager()
    user_str = str(test_user_id)

    with patch.object(SessionGroup, "connect", new_callable=AsyncMock), \
         patch.object(SessionGroup, "call_tool", new_callable=AsyncMock, return_value={"ok": True}):

        async def worker_task(task_id: int):
            async with manager.acquire(user_str, "default_group", [mock_notion_server], mock_db_with_notion) as session:
                # Giả lập delay xử lý
                await asyncio.sleep(0.05)
                return await session.call_tool("notion.notion_search", {"id": task_id})

        # Chạy song song 5 workers
        results = await asyncio.gather(*[worker_task(i) for i in range(5)])
        assert len(results) == 5
        assert all(r["ok"] is True for r in results)


@pytest.mark.asyncio
async def test_client_manager_deferred_close(mock_db_with_notion, test_user_id, mock_notion_server):
    """Kiểm tra deferred close: Đang có request dùng thì không đóng ngay, xong mới đóng."""
    manager = ClientManager()
    user_str = str(test_user_id)

    with patch.object(SessionGroup, "connect", new_callable=AsyncMock), \
         patch.object(SessionGroup, "close", new_callable=AsyncMock) as mock_close:

        async with manager.acquire(user_str, "default_group", [mock_notion_server], mock_db_with_notion):
            # Yêu cầu đóng group trong khi context đang giữ session
            await manager.close_group(user_str, "default_group")
            entry = manager._pool.get((user_str, "default_group"))
            assert entry is not None
            assert entry.closing is True
            assert mock_close.call_count == 0  # Chưa đóng vì ref_count > 0

        # Khi context thoát, ref_count về 0 -> tự động trigger _maybe_close
        assert (user_str, "default_group") not in manager._pool
        assert mock_close.call_count == 1


@pytest.mark.asyncio
async def test_client_manager_cleanup_idle_sessions(mock_db_with_notion, test_user_id, mock_notion_server):
    """Kiểm tra dọn dẹp các session idle quá hạn timeout."""
    manager = ClientManager(default_idle_timeout=0.1)
    user_str = str(test_user_id)

    with patch.object(SessionGroup, "connect", new_callable=AsyncMock), \
         patch.object(SessionGroup, "close", new_callable=AsyncMock) as mock_close:

        async with manager.acquire(user_str, "default_group", [mock_notion_server], mock_db_with_notion):
            pass

        # Chờ quá idle timeout
        await asyncio.sleep(0.15)
        closed_count = await manager.cleanup_idle_sessions(max_idle_seconds=0.1)

        assert closed_count == 1
        assert (user_str, "default_group") not in manager._pool
        assert mock_close.call_count == 1


# ============================================================
# 3. TEST FACADE CALLS & NOTION MCP WIRE PROTOCOL
# ============================================================

@pytest.mark.asyncio
async def test_client_manager_facade_call_tool_and_list_tools(mock_db_with_notion, test_user_id, mock_notion_server):
    """Kiểm tra gọi trực tiếp list_tools và call_tool qua ClientManager facade."""
    manager = ClientManager()
    user_str = str(test_user_id)

    mock_group = AsyncMock()
    mock_group.list_tools.return_value = {"notion.notion_search": "tool_meta"}
    mock_group.call_tool.return_value = {"status": "success", "data": "search_result"}

    with patch.object(SessionGroup, "connect", new_callable=AsyncMock), \
         patch.object(SessionGroup, "list_tools", mock_group.list_tools), \
         patch.object(SessionGroup, "call_tool", mock_group.call_tool):

        tools = await manager.list_tools(user_str, "default_group", [mock_notion_server], mock_db_with_notion)
        assert "notion.notion_search" in tools

        res = await manager.call_tool(
            user_str,
            "default_group",
            [mock_notion_server],
            mock_db_with_notion,
            tool_name="notion.notion_search",
            args={"query": "test query"},
        )
        assert res["status"] == "success"
        assert res["data"] == "search_result"


@pytest.mark.asyncio
async def test_notion_server_wire_protocol_auth_and_handshake():
    """
    Kiểm tra giả lập giao thức HTTP wire của Notion MCP Server (mcp_server/notion/src):
    - Kiểm tra 401 khi thiếu Gateway Secret
    - Kiểm tra 403 khi sai Gateway Secret
    - Kiểm tra handshake initialize thành công
    """
    import httpx

    def mock_notion_app_handler(request: httpx.Request) -> httpx.Response:
        auth_gw = request.headers.get("x-gateway-secret") or request.headers.get("authorization")
        if not auth_gw:
            return httpx.Response(401, json={"jsonrpc": "2.0", "error": {"code": 401, "message": "Missing Gateway Secret"}})
        if "supersecret-gateway" not in auth_gw:
            return httpx.Response(403, json={"jsonrpc": "2.0", "error": {"code": 403, "message": "Invalid Gateway Secret"}})

        import json
        body = json.loads(request.content)
        method = body.get("method")
        req_id = body.get("id")

        if method == "initialize":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "notion-mcp-server", "version": "1.0.0"},
                    },
                    "id": req_id,
                },
            )
        elif method == "tools/call":
            notion_token = request.headers.get("notion-token")
            if not notion_token:
                return httpx.Response(401, json={"jsonrpc": "2.0", "error": {"code": 401, "message": "Missing Notion Token"}})
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "result": {"status": "success", "bot_id": "bot-999"}, "id": req_id},
            )
        return httpx.Response(400, json={"jsonrpc": "2.0", "error": {"code": -32601, "message": "Method not found"}})

    transport = httpx.MockTransport(mock_notion_app_handler)

    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8001") as client:
        # 1. Test thiếu Gateway Secret -> 401
        r1 = await client.post("/mcp", json={"jsonrpc": "2.0", "method": "initialize", "id": 1})
        assert r1.status_code == 401

        # 2. Test sai Gateway Secret -> 403
        r2 = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "initialize", "id": 1},
            headers={"X-Gateway-Secret": "wrong-secret"},
        )
        assert r2.status_code == 403

        # 3. Test đúng Gateway Secret -> Initialize 200 OK
        r3 = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "initialize", "id": 1},
            headers={"X-Gateway-Secret": "supersecret-gateway"},
        )
        assert r3.status_code == 200
        assert r3.json()["result"]["serverInfo"]["name"] == "notion-mcp-server"

        # 4. Test tools/call với Notion-Token hợp lệ
        r4 = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "notion_connect", "arguments": {}}, "id": 2},
            headers={
                "X-Gateway-Secret": "supersecret-gateway",
                "Notion-Token": "secret_valid_user_notion_token",
            },
        )
        assert r4.status_code == 200
        assert r4.json()["result"]["status"] == "success"

