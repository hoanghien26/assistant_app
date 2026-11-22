import uuid
import pytest
import pytest_asyncio
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from app.main import app
from app.db.model.user import User
from app.api.deps import get_current_user
from app.db.repository.conversation.conversation_repo import ConversationRepository
from app.db.repository.conversation.message_repo import MessageRepository


@pytest_asyncio.fixture
async def user_a(db_session: AsyncSession) -> User:
    u = User(
        UserID=uuid.uuid4(),
        Email="user_a@example.com",
    )
    db_session.add(u)
    await db_session.commit()
    await db_session.refresh(u)
    return u


@pytest_asyncio.fixture
async def user_b(db_session: AsyncSession) -> User:
    u = User(
        UserID=uuid.uuid4(),
        Email="user_b@example.com",
    )
    db_session.add(u)
    await db_session.commit()
    await db_session.refresh(u)
    return u


@pytest.mark.asyncio
async def test_create_and_list_conversations(client: AsyncClient, user_a: User):
    """Kiểm tra tạo cuộc trò chuyện và phân trang cursor."""
    app.dependency_overrides[get_current_user] = lambda: user_a
    try:
        # 1. Tạo conversation 1 có first_message để test auto title
        res1 = await client.post(
            "/api/conversations",
            json={"first_message": "Hãy giải thích cho tôi về giải tích hàm số bậc 3"},
        )
        assert res1.status_code == 201
        data1 = res1.json()
        assert data1["status"] == "success"
        conv1 = data1["conversation"]
        assert "Hãy giải thích" in conv1["title"]
        assert conv1["user_id"] == str(user_a.UserID)

        # 2. Tạo conversation 2 có title cụ thể
        res2 = await client.post(
            "/api/conversations",
            json={"title": "Học từ vựng IELTS"},
        )
        assert res2.status_code == 201
        data2 = res2.json()
        conv2 = data2["conversation"]
        assert conv2["title"] == "Học từ vựng IELTS"

        # 3. Lấy danh sách với limit=1 để kiểm tra cursor pagination
        list_res = await client.get("/api/conversations?limit=1")
        assert list_res.status_code == 200
        list_data = list_res.json()
        assert len(list_data["conversations"]) == 1
        assert list_data["has_more"] is True
        assert list_data["next_cursor"] is not None
        assert "conversation_id" in list_data["next_cursor"]
        assert "updated_at" in list_data["next_cursor"]

        # 4. Lấy trang tiếp theo bằng cursor
        c_id = list_data["next_cursor"]["conversation_id"]
        c_time = list_data["next_cursor"]["updated_at"]
        page2_res = await client.get(f"/api/conversations?limit=10&cursor_conversation_id={c_id}&cursor_updated_at={c_time}")
        assert page2_res.status_code == 200
        page2_data = page2_res.json()
        assert len(page2_data["conversations"]) >= 1
    finally:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_update_and_detail_and_messages(client: AsyncClient, user_a: User):
    """Kiểm tra đổi tên tiêu đề, thêm tin nhắn, và lấy chi tiết hội thoại."""
    app.dependency_overrides[get_current_user] = lambda: user_a
    try:
        # 1. Tạo conversation
        create_res = await client.post(
            "/api/conversations",
            json={"title": "Cuộc trò chuyện ban đầu"},
        )
        conv_id = create_res.json()["conversation"]["id"]

        # 2. Đổi tên tiêu đề PATCH
        patch_res = await client.patch(
            f"/api/conversations/{conv_id}",
            json={"new_title": "Tiêu đề đã cập nhật"},
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["conversation"]["title"] == "Tiêu đề đã cập nhật"

        # 3. Thêm tin nhắn user
        msg_user_res = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={
                "role": "user",
                "content": "Chào AI!",
                "metadata_json": {"intent": "greeting"},
            },
        )
        assert msg_user_res.status_code == 201
        assert msg_user_res.json()["message"]["content"] == "Chào AI!"

        # 4. Thêm tin nhắn assistant kèm metadata tasks
        msg_ai_res = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={
                "role": "assistant",
                "content": "Chào bạn, tôi có thể giúp gì?",
                "metadata_json": {"tasks": ["t1", "t2"]},
            },
        )
        assert msg_ai_res.status_code == 201
        assert msg_ai_res.json()["message"]["role"] == "assistant"

        # 5. Lấy chi tiết conversation
        detail_res = await client.get(f"/api/conversations/{conv_id}")
        assert detail_res.status_code == 200
        detail_data = detail_res.json()
        assert detail_data["conversation"]["id"] == conv_id
        messages = detail_data["messages"]
        assert len(messages) == 2
        # Kiểm tra thứ tự thời gian: user gửi trước, assistant trả lời sau
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"
    finally:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_tenant_isolation(client: AsyncClient, user_a: User, user_b: User):
    """
    Kiểm tra chặt chẽ tính bảo mật đa người dùng (Tenant Isolation):
    User B KHÔNG THỂ truy cập, sửa, thêm tin nhắn hoặc xoá cuộc trò chuyện của User A.
    """
    # 1. User A tạo cuộc trò chuyện
    app.dependency_overrides[get_current_user] = lambda: user_a
    create_res = await client.post(
        "/api/conversations",
        json={"title": "Bí mật của User A"},
    )
    conv_a_id = create_res.json()["conversation"]["id"]

    # 2. Chuyển phiên sang User B
    app.dependency_overrides[get_current_user] = lambda: user_b

    # User B cố tình GET conversation của User A -> Phải trả về 404
    get_res = await client.get(f"/api/conversations/{conv_a_id}")
    assert get_res.status_code == 404

    # User B cố tình PATCH đổi tên -> Phải trả về 404
    patch_res = await client.patch(
        f"/api/conversations/{conv_a_id}",
        json={"new_title": "Bị hack bởi User B"},
    )
    assert patch_res.status_code == 404

    # User B cố tình gửi tin nhắn vào conversation của User A -> Phải trả về 404
    msg_res = await client.post(
        f"/api/conversations/{conv_a_id}/messages",
        json={"role": "user", "content": "Spam từ User B"},
    )
    assert msg_res.status_code == 404

    # User B cố tình xoá conversation của User A -> Phải trả về 404
    del_res = await client.delete(f"/api/conversations/{conv_a_id}")
    assert del_res.status_code == 404

    # 3. Chuyển lại User A để xác nhận dữ liệu của User A vẫn an toàn nguyên vẹn
    app.dependency_overrides[get_current_user] = lambda: user_a
    check_res = await client.get(f"/api/conversations/{conv_a_id}")
    assert check_res.status_code == 200
    assert check_res.json()["conversation"]["title"] == "Bí mật của User A"

    # 4. User A tự xoá conversation của mình -> 200
    del_ok = await client.delete(f"/api/conversations/{conv_a_id}")
    assert del_ok.status_code == 200

    # Sau khi xoá thành công, User A truy vấn lại -> 404
    assert (await client.get(f"/api/conversations/{conv_a_id}")).status_code == 404

    app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_get_recent_messages_for_agent_history(db_session: AsyncSession, user_a: User):
    """
    Kiểm tra MessageRepository.get_recent_messages:
    - Đảo ngược đúng thứ tự thời gian (cũ đến mới).
    - Chuyển đổi chuẩn xác sang HumanMessage, AIMessage, ToolMessage của LangChain.
    - ToolMessage có tool_call_id hợp lệ.
    """
    conv_repo = ConversationRepository(db_session)
    msg_repo = MessageRepository(db_session)

    conv = await conv_repo.create_conversation(user_id=user_a.UserID, title="Test History")

    # Thêm 3 tin nhắn theo thứ tự thời gian: 1. User -> 2. Assistant (gọi tool) -> 3. Tool output
    await msg_repo.add_message(conv.id, role="user", content="Tìm tài liệu giải tích")
    await msg_repo.add_message(conv.id, role="assistant", content="Tôi đang tìm kiếm tài liệu...")
    await msg_repo.add_message(
        conv.id,
        role="tool",
        content="Nội dung trang Toán 12",
        metadata_json={"tool_call_id": "call_notion_search_123"},
    )

    # Lấy recent messages để nạp vào StateGraph Agent
    agent_messages = await msg_repo.get_recent_messages(conv.id, last_k=5)

    assert len(agent_messages) == 3
    # Đúng thứ tự thời gian
    assert isinstance(agent_messages[0], HumanMessage)
    assert agent_messages[0].content == "Tìm tài liệu giải tích"

    assert isinstance(agent_messages[1], AIMessage)
    assert agent_messages[1].content == "Tôi đang tìm kiếm tài liệu..."

    assert isinstance(agent_messages[2], ToolMessage)
    assert agent_messages[2].content == "Nội dung trang Toán 12"
    assert agent_messages[2].tool_call_id == "call_notion_search_123"
