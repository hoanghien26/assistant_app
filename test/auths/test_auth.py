import pytest
import pytest_asyncio
import uuid
from datetime import timedelta
import httpx
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from app.main import app
from app.api.deps import get_db
from app.db.model.user import Base, User
from app.core.security import (
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token,
)


# =============================================================================
# FIXTURES (ASYNC DB & ASYNC HTTP CLIENT)
# =============================================================================

@pytest_asyncio.fixture(scope="function")
async def async_db():
    """Tạo database SQLite in-memory AsyncSession biệt lập cho mỗi test."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async_session = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with async_session() as session:
        yield session

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture(scope="function")
async def client(async_db):
    """Tạo AsyncClient với async get_db dependency override."""
    async def override_get_db():
        yield async_db

    app.dependency_overrides[get_db] = override_get_db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


# =============================================================================
# UNIT TESTS: SECURITY & CRYPTO
# =============================================================================

def test_password_hashing_and_verification():
    raw_password = "SecretPassword123!"
    hashed = hash_password(raw_password)
    
    assert hashed != raw_password
    assert hashed.startswith("$2b$") or hashed.startswith("$2a$")
    assert verify_password(raw_password, hashed) is True
    assert verify_password("WrongPassword", hashed) is False


def test_jwt_token_creation_and_decoding():
    user_id = str(uuid.uuid4())
    data = {"sub": user_id, "email": "test@example.com"}
    
    token = create_access_token(data=data, expires_delta=timedelta(minutes=15))
    assert isinstance(token, str)
    
    payload = decode_access_token(token)
    assert payload is not None
    assert payload["sub"] == user_id
    assert payload["email"] == "test@example.com"
    assert "exp" in payload


def test_jwt_token_invalid():
    assert decode_access_token("invalid.token.structure") is None
    assert decode_access_token("") is None


# =============================================================================
# PHASE 1 CHECKPOINTS: ASYNC END-TO-END ENDPOINT TESTS
# =============================================================================

@pytest.mark.asyncio
async def test_checkpoint_1_register_success(client):
    """Checkpoint 1: Gọi POST /auth/register -> nhận token hợp lệ qua Async DB."""
    payload = {
        "email": "user_reg@example.com",
        "password": "strong_password_123"
    }
    response = await client.post("/auth/register", json=payload)
    assert response.status_code == 201
    
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert "user_id" in data
    assert uuid.UUID(data["user_id"])


@pytest.mark.asyncio
async def test_register_duplicate_email_fails(client):
    """Đăng ký email đã tồn tại phải báo lỗi 400 Bad Request."""
    payload = {
        "email": "duplicate@example.com",
        "password": "password123"
    }
    res1 = await client.post("/auth/register", json=payload)
    assert res1.status_code == 201

    res2 = await client.post("/auth/register", json=payload)
    assert res2.status_code == 400
    assert "đã được sử dụng" in res2.json()["detail"]


@pytest.mark.asyncio
async def test_checkpoint_2_login_success(client):
    """Checkpoint 2: Gọi POST /auth/login -> nhận token hợp lệ."""
    register_payload = {
        "email": "login_user@example.com",
        "password": "correct_password"
    }
    await client.post("/auth/register", json=register_payload)

    login_payload = {
        "email": "login_user@example.com",
        "password": "correct_password"
    }
    response = await client.post("/auth/login", json=login_payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert "user_id" in data


@pytest.mark.asyncio
async def test_login_invalid_credentials(client):
    """Đăng nhập sai email hoặc sai mật khẩu phải trả về 401 với thông báo chung."""
    register_payload = {
        "email": "valid_user@example.com",
        "password": "correct_password"
    }
    await client.post("/auth/register", json=register_payload)

    # 1. Sai password
    res1 = await client.post("/auth/login", json={
        "email": "valid_user@example.com",
        "password": "wrong_password"
    })
    assert res1.status_code == 401
    assert "Email hoặc mật khẩu không chính xác" in res1.json()["detail"]

    # 2. Email không tồn tại
    res2 = await client.post("/auth/login", json={
        "email": "nonexistent@example.com",
        "password": "any_password"
    })
    assert res2.status_code == 401
    assert "Email hoặc mật khẩu không chính xác" in res2.json()["detail"]


@pytest.mark.asyncio
async def test_checkpoint_3_get_me_with_valid_token(client):
    """Checkpoint 3: Gọi GET /auth/me với token -> nhận đúng user info."""
    register_payload = {
        "email": "me_user@example.com",
        "password": "password12345"
    }
    reg_res = await client.post("/auth/register", json=register_payload)
    token = reg_res.json()["access_token"]
    user_id = reg_res.json()["user_id"]

    headers = {"Authorization": f"Bearer {token}"}
    response = await client.get("/auth/me", headers=headers)
    assert response.status_code == 200
    
    user_info = response.json()
    assert user_info["user_id"] == user_id
    assert user_info["email"] == "me_user@example.com"
    assert user_info["role"] == "user"
    # Đảm bảo không leak password / password_hash
    assert "password" not in user_info
    assert "password_hash" not in user_info
    assert "Password" not in user_info


@pytest.mark.asyncio
async def test_checkpoint_4_get_me_without_token_unauthorized(client):
    """Checkpoint 4: Gọi GET /auth/me không token -> 401 Unauthorized."""
    response = await client.get("/auth/me")
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_checkpoint_5_get_me_with_invalid_token_unauthorized(client):
    """Checkpoint 5: Gọi GET /auth/me với token sai -> 401 Unauthorized."""
    headers = {"Authorization": "Bearer invalid.fake.token"}
    response = await client.get("/auth/me", headers=headers)
    assert response.status_code == 401
