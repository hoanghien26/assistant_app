import uuid
import pytest
import pytest_asyncio
import httpx
from unittest.mock import AsyncMock, patch
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

from app.main import app
from app.db.base import Base
from app.db.session import get_db
from app.db.model.user import User
from app.db.model.oauth_connection import OAuthConnection
from app.core.security import hash_password, create_access_token
from app.core.encryption import encrypt_token, decrypt_token
from app.core.oauth_state_store import oauth_state_store


@pytest_asyncio.fixture
async def async_test_engine():
    """Tạo in-memory SQLite engine phục vụ kiểm thử bất đồng bộ."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(async_test_engine):
    """Fixture cung cấp AsyncSession riêng cho từng test."""
    session_factory = async_sessionmaker(
        bind=async_test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    async with session_factory() as session:
        yield session


@pytest_asyncio.fixture
async def client(async_test_engine):
    """HTTP Client async kết nối tới FastAPI app với database test được override."""
    session_factory = async_sessionmaker(
        bind=async_test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async def override_get_db():
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()

    app.dependency_overrides[get_db] = override_get_db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


# ==========================================
# 1. UNIT TESTS: ENCRYPTION & STATE STORE
# ==========================================

def test_fernet_encryption_roundtrip():
    """Kiểm tra mã hóa và giải mã đối xứng bằng Fernet."""
    secret = "secret_notion_access_token_12345"
    encrypted = encrypt_token(secret)
    assert encrypted != secret
    assert secret not in encrypted

    decrypted = decrypt_token(encrypted)
    assert decrypted == secret


def test_fernet_encryption_tamper_fails():
    """Dữ liệu ciphertext bị chỉnh sửa sẽ bị từ chối giải mã."""
    encrypted = encrypt_token("my_token")
    tampered = encrypted[:-4] + "AAAA"
    with pytest.raises(ValueError):
        decrypt_token(tampered)


@pytest.mark.asyncio
async def test_oauth_state_store_single_use():
    """Kiểm tra state store chỉ dùng được 1 lần (Replay Attack Prevention)."""
    state_key = "test_state_123"
    payload = {"user_id": "u-1", "code_verifier": "v-1"}
    await oauth_state_store.save_state(state_key, payload, ttl_seconds=60)

    # Lần 1: consume thành công
    consumed = await oauth_state_store.consume_state(state_key)
    assert consumed == payload

    # Lần 2: không còn (đã bị xóa)
    consumed_again = await oauth_state_store.consume_state(state_key)
    assert consumed_again is None


# ==========================================
# 2. INTEGRATION TESTS: NOTION OAUTH FLOW
# ==========================================

@pytest.mark.asyncio
async def test_connect_endpoint_unauthorized_fails(client):
    """Endpoint /auth/notion/connect yêu cầu bắt buộc đăng nhập (Phase 1 protected)."""
    res = await client.get("/auth/notion/connect")
    assert res.status_code == 401


@pytest.mark.asyncio
async def test_connect_endpoint_returns_auth_url(client, db_session):
    """User đã đăng nhập gọi /connect -> nhận authorization URL chứa client_id và state."""
    # Tạo user
    user = User(
        UserID=uuid.uuid4(),
        Email="user_connect@example.com",
        Password=hash_password("password123"),
        Role="user",
    )
    db_session.add(user)
    await db_session.commit()

    token = create_access_token({"sub": str(user.UserID), "email": user.Email})
    headers = {"Authorization": f"Bearer {token}"}

    with patch("app.core.config.settings.NOTION_OAUTH_CLIENT_ID", "test_notion_client_id"):
        res = await client.get("/auth/notion/connect", headers=headers)
        assert res.status_code == 200
        data = res.json()
        assert "authorization_url" in data
        assert "test_notion_client_id" in data["authorization_url"]
        assert "state=" in data["authorization_url"]


@pytest.mark.asyncio
async def test_callback_with_invalid_state_fails(client):
    """Callback với state giả mạo hoặc đã hết hạn -> 400 Bad Request."""
    res = await client.get("/auth/notion/callback?code=some_code&state=non_existent_state")
    assert res.status_code == 400
    assert "State không hợp lệ" in res.json()["detail"]


# ==========================================
# 3. PHASE 2 CHECKPOINTS VERIFICATION
# ==========================================

@pytest.mark.asyncio
async def test_checkpoint_1_connect_success_and_encrypted_in_db(client, db_session):
    """
    Checkpoint 1 & 3:
    - User A connect Notion -> DB có 1 row.
    - Query DB trực tiếp -> không đọc được token plaintext, chỉ có ciphertext.
    - Response KHÔNG bao giờ trả token về frontend.
    """
    user_a = User(
        UserID=uuid.uuid4(),
        Email="user_a@example.com",
        Password=hash_password("password123"),
        Role="user",
    )
    db_session.add(user_a)
    await db_session.commit()

    token_a = create_access_token({"sub": str(user_a.UserID), "email": user_a.Email})
    headers_a = {"Authorization": f"Bearer {token_a}"}

    # 1. Gọi /connect để tạo state
    with patch("app.core.config.settings.NOTION_OAUTH_CLIENT_ID", "client_id_test"):
        res_connect = await client.get("/auth/notion/connect", headers=headers_a)
        assert res_connect.status_code == 200
        auth_url = res_connect.json()["authorization_url"]

    # Trích xuất state từ URL
    import urllib.parse
    parsed = urllib.parse.urlparse(auth_url)
    params = urllib.parse.parse_qs(parsed.query)
    state = params["state"][0]

    # 2. Mock Notion token response
    mock_notion_token_response = {
        "access_token": "secret_notion_access_token_user_a_plaintext",
        "workspace_id": "workspace-1234",
        "workspace_name": "ACME Notion Workspace",
        "bot_id": "bot-5678",
    }

    with patch("app.services.auths.notion_oauth_services.NotionOAuthService._exchange_code_for_token",
               new=AsyncMock(return_value=mock_notion_token_response)):
        # 3. Gọi callback
        res_callback = await client.get(f"/auth/notion/callback?code=mock_code&state={state}")
        assert res_callback.status_code == 200
        data = res_callback.json()

        # Tiêu chí: KHÔNG TRẢ TOKEN VỀ FRONTEND
        assert "access_token" not in data
        assert "secret_notion" not in str(data)
        assert data["workspace_name"] == "ACME Notion Workspace"
        assert data["workspace_id"] == "workspace-1234"

    # 4. Kiểm tra trực tiếp Database (Checkpoint 3):
    from sqlalchemy import select
    stmt = select(OAuthConnection).where(OAuthConnection.user_id == user_a.UserID)
    result = await db_session.execute(stmt)
    conn = result.scalar_one_or_none()

    assert conn is not None
    assert conn.provider == "notion"
    assert conn.workspace_name == "ACME Notion Workspace"

    # Token được mã hóa an toàn:
    assert conn.access_token_encrypted != "secret_notion_access_token_user_a_plaintext"
    assert "secret_notion" not in conn.access_token_encrypted

    # Giải mã thử bằng helper xem có đúng plaintext ban đầu không:
    decrypted = decrypt_token(conn.access_token_encrypted)
    assert decrypted == "secret_notion_access_token_user_a_plaintext"


@pytest.mark.asyncio
async def test_checkpoint_2_upsert_reconnect_no_duplicate(client, db_session):
    """
    Checkpoint 2:
    - User A connect lại lần 2 -> vẫn 1 row, token được update, KHÔNG tạo duplicate.
    """
    user_a = User(
        UserID=uuid.uuid4(),
        Email="user_upsert@example.com",
        Password=hash_password("password123"),
        Role="user",
    )
    db_session.add(user_a)
    await db_session.commit()

    token_a = create_access_token({"sub": str(user_a.UserID), "email": user_a.Email})
    headers_a = {"Authorization": f"Bearer {token_a}"}

    with patch("app.core.config.settings.NOTION_OAUTH_CLIENT_ID", "client_id_test"):
        # Lần 1: Connect
        res1 = await client.get("/auth/notion/connect", headers=headers_a)
        import urllib.parse
        state1 = urllib.parse.parse_qs(urllib.parse.urlparse(res1.json()["authorization_url"]).query)["state"][0]

        mock_token_1 = {
            "access_token": "token_version_1",
            "workspace_id": "ws-1",
            "workspace_name": "Workspace V1",
            "bot_id": "bot-1",
        }
        with patch("app.services.oauth_services.NotionOAuthService._exchange_code_for_token",
                   new=AsyncMock(return_value=mock_token_1)):
            await client.get(f"/auth/notion/callback?code=code1&state={state1}")

        # Lần 2: Connect lại (reconnect)
        res2 = await client.get("/auth/notion/connect", headers=headers_a)
        state2 = urllib.parse.parse_qs(urllib.parse.urlparse(res2.json()["authorization_url"]).query)["state"][0]

        mock_token_2 = {
            "access_token": "token_version_2",
            "workspace_id": "ws-2",
            "workspace_name": "Workspace V2 (Updated)",
            "bot_id": "bot-2",
        }
        with patch("app.services.oauth_services.NotionOAuthService._exchange_code_for_token",
                   new=AsyncMock(return_value=mock_token_2)):
            await client.get(f"/auth/notion/callback?code=code2&state={state2}")

    # Kiểm tra DB: Phải có ĐÚNG 1 bản ghi duy nhất
    from sqlalchemy import select
    stmt = select(OAuthConnection).where(OAuthConnection.user_id == user_a.UserID)
    result = await db_session.execute(stmt)
    connections = result.scalars().all()

    assert len(connections) == 1
    conn = connections[0]
    assert conn.workspace_name == "Workspace V2 (Updated)"
    assert decrypt_token(conn.access_token_encrypted) == "token_version_2"


@pytest.mark.asyncio
async def test_checkpoint_3_disconnect_removes_token(client, db_session):
    """
    Checkpoint 4:
    - User A disconnect -> DB không còn token active.
    """
    user_a = User(
        UserID=uuid.uuid4(),
        Email="user_disconnect@example.com",
        Password=hash_password("password123"),
        Role="user",
    )
    db_session.add(user_a)
    await db_session.commit()

    # Tạo sẵn 1 connection trong DB
    conn = OAuthConnection(
        id=uuid.uuid4(),
        user_id=user_a.UserID,
        provider="notion",
        access_token_encrypted=encrypt_token("active_token"),
        workspace_name="Active WS",
    )
    db_session.add(conn)
    await db_session.commit()

    token_a = create_access_token({"sub": str(user_a.UserID), "email": user_a.Email})
    headers_a = {"Authorization": f"Bearer {token_a}"}

    # Trước khi disconnect: status trả về connected: True
    res_status = await client.get("/auth/notion/status", headers=headers_a)
    assert res_status.status_code == 200
    assert res_status.json()["connected"] is True

    # Gọi disconnect
    res_dc = await client.post("/auth/notion/disconnect", headers=headers_a)
    assert res_dc.status_code == 200
    assert res_dc.json()["status"] == "disconnected"

    # Sau khi disconnect: DB không còn row active
    from sqlalchemy import select
    stmt = select(OAuthConnection).where(OAuthConnection.user_id == user_a.UserID)
    result = await db_session.execute(stmt)
    assert result.scalar_one_or_none() is None

    # Status trả về connected: False
    res_status_after = await client.get("/auth/notion/status", headers=headers_a)
    assert res_status_after.json()["connected"] is False


@pytest.mark.asyncio
async def test_checkpoint_4_tenant_isolation(client, db_session):
    """
    Checkpoint 5:
    - User B login -> Không thấy connection của User A, không thể disconnect của User A.
    """
    user_a = User(
        UserID=uuid.uuid4(),
        Email="user_a_iso@example.com",
        Password=hash_password("password123"),
        Role="user",
    )
    user_b = User(
        UserID=uuid.uuid4(),
        Email="user_b_iso@example.com",
        Password=hash_password("password123"),
        Role="user",
    )
    db_session.add_all([user_a, user_b])
    await db_session.commit()

    # User A đã kết nối Notion
    conn_a = OAuthConnection(
        id=uuid.uuid4(),
        user_id=user_a.UserID,
        provider="notion",
        access_token_encrypted=encrypt_token("token_a"),
        workspace_name="Workspace User A",
    )
    db_session.add(conn_a)
    await db_session.commit()

    token_b = create_access_token({"sub": str(user_b.UserID), "email": user_b.Email})
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # User B kiểm tra status của mình -> connected: False, không thấy Workspace User A
    res_b = await client.get("/auth/notion/status", headers=headers_b)
    assert res_b.status_code == 200
    assert res_b.json()["connected"] is False
    assert "Workspace User A" not in str(res_b.json())

    # User B gọi disconnect -> 404 (không có connection nào của User B)
    res_dc_b = await client.post("/auth/notion/disconnect", headers=headers_b)
    assert res_dc_b.status_code == 404

    # Connection của User A trong DB vẫn nguyên vẹn
    from sqlalchemy import select
    stmt = select(OAuthConnection).where(OAuthConnection.user_id == user_a.UserID)
    result = await db_session.execute(stmt)
    assert result.scalar_one_or_none() is not None
