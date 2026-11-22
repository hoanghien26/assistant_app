import logging
import uuid
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.deps import (
    get_current_user,
    get_optional_current_user,
    get_conversation_repo,
    get_message_repo,
)
from app.db.model.user import User
from app.db.repository.conversation.conversation_repo import ConversationRepository
from app.db.repository.conversation.message_repo import MessageRepository
from app.api.schema.conversation_schema import (
    ConversationItem,
    MessageItem,
    CreateConversationRequest,
    CreateConversationResponse,
    UpdateTitleRequest,
    UpdateTitleResponse,
    ListConversationResponse,
    GetDetailConversationResponse,
    AddMessageRequest,
    AddMessageResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/conversations", tags=["Conversations"])


@router.get(
    "",
    response_model=ListConversationResponse,
    status_code=status.HTTP_200_OK,
    summary="Lấy danh sách các cuộc trò chuyện của user hiện tại",
)
async def list_conversations(
    limit: int = Query(30, ge=1, le=100, description="Số lượng cuộc trò chuyện mỗi trang"),
    cursor_conversation_id: Optional[str] = Query(None, description="Cursor conversation_id để phân trang"),
    cursor_updated_at: Optional[str] = Query(None, description="Cursor updated_at để phân trang"),
    current_user: User = Depends(get_current_user),
    conv_repo: ConversationRepository = Depends(get_conversation_repo),
) -> ListConversationResponse:
    """Lấy danh sách cuộc trò chuyện của user đang đăng nhập (Tenant Isolation)."""
    try:
        next_cursor = None
        if cursor_conversation_id and cursor_updated_at:
            next_cursor = {
                "conversation_id": cursor_conversation_id,
                "updated_at": cursor_updated_at,
            }

        result = await conv_repo.list_conversation_by_user(
            user_id=current_user.UserID,
            limit=limit,
            next_cursor=next_cursor,
        )

        conversations = [ConversationItem.model_validate(c) for c in result["conversations"]]

        return ListConversationResponse(
            conversations=conversations,
            next_cursor=result["next_cursor"],
            has_more=result["has_more"],
            status="success",
        )
    except Exception as e:
        logger.error(f"Failed to list conversations: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi lấy danh sách cuộc trò chuyện: {str(e)}",
        )


@router.post(
    "",
    response_model=CreateConversationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Tạo mới một cuộc trò chuyện",
)
async def create_conversation(
    request: CreateConversationRequest,
    current_user: User = Depends(get_current_user),
    conv_repo: ConversationRepository = Depends(get_conversation_repo),
) -> CreateConversationResponse:
    """Tạo mới cuộc trò chuyện gắn với user hiện tại."""
    try:
        title = request.title
        if not title and request.first_message:
            title = request.first_message[:30].strip() + ("..." if len(request.first_message) > 30 else "")

        conv = await conv_repo.create_conversation(
            user_id=current_user.UserID,
            title=title or "Cuộc trò chuyện mới",
        )

        return CreateConversationResponse(
            conversation=ConversationItem.model_validate(conv),
            status="success",
        )
    except Exception as e:
        logger.error(f"Failed to create conversation: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi tạo cuộc trò chuyện: {str(e)}",
        )


@router.get(
    "/{conversation_id}",
    response_model=GetDetailConversationResponse,
    status_code=status.HTTP_200_OK,
    summary="Lấy chi tiết cuộc trò chuyện và danh sách tin nhắn",
)
async def get_conversation_detail(
    conversation_id: str,
    limit: int = Query(50, ge=1, le=100, description="Số tin nhắn mỗi trang"),
    cursor_message_id: Optional[str] = Query(None, description="Cursor message_id để phân trang"),
    cursor_created_at: Optional[str] = Query(None, description="Cursor created_at để phân trang"),
    current_user: User = Depends(get_current_user),
    conv_repo: ConversationRepository = Depends(get_conversation_repo),
    msg_repo: MessageRepository = Depends(get_message_repo),
) -> GetDetailConversationResponse:
    """Lấy chi tiết và lịch sử tin nhắn (Bảo đảm Tenant Isolation)."""
    try:
        conv = await conv_repo.get_conversation_by_id(
            conversation_id=conversation_id,
            user_id=current_user.UserID,
        )
        if not conv:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Không tìm thấy cuộc trò chuyện: {conversation_id}",
            )

        next_cursor = None
        if cursor_message_id and cursor_created_at:
            next_cursor = {
                "message_id": cursor_message_id,
                "created_at": cursor_created_at,
            }

        msg_result = await msg_repo.list_messages_by_conversation(
            conversation_id=conversation_id,
            limit=limit,
            next_cursor=next_cursor,
        )

        messages = [MessageItem.model_validate(m) for m in msg_result["messages"]]

        return GetDetailConversationResponse(
            conversation=ConversationItem.model_validate(conv),
            messages=messages,
            next_cursor=msg_result["next_cursor"],
            has_more=msg_result["has_more"],
            status="success",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get conversation detail: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi lấy chi tiết cuộc trò chuyện: {str(e)}",
        )


@router.patch(
    "/{conversation_id}",
    response_model=UpdateTitleResponse,
    status_code=status.HTTP_200_OK,
    summary="Đổi tiêu đề cuộc trò chuyện",
)
async def update_conversation_title(
    conversation_id: str,
    request: UpdateTitleRequest,
    current_user: User = Depends(get_current_user),
    conv_repo: ConversationRepository = Depends(get_conversation_repo),
) -> UpdateTitleResponse:
    """Cập nhật tiêu đề cuộc trò chuyện (Bảo đảm Tenant Isolation)."""
    try:
        conv = await conv_repo.update_title(
            conversation_id=conversation_id,
            user_id=current_user.UserID,
            new_title=request.new_title,
        )
        if not conv:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Không tìm thấy cuộc trò chuyện: {conversation_id}",
            )

        return UpdateTitleResponse(
            conversation=ConversationItem.model_validate(conv),
            status="success",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to update conversation: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi cập nhật cuộc trò chuyện: {str(e)}",
        )


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_200_OK,
    summary="Xóa cuộc trò chuyện",
)
async def delete_conversation(
    conversation_id: str,
    current_user: User = Depends(get_current_user),
    conv_repo: ConversationRepository = Depends(get_conversation_repo),
):
    """Xóa cuộc trò chuyện và toàn bộ tin nhắn con (Bảo đảm Tenant Isolation)."""
    try:
        deleted = await conv_repo.delete_conversation(
            conversation_id=conversation_id,
            user_id=current_user.UserID,
        )
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Không tìm thấy cuộc trò chuyện: {conversation_id}",
            )

        return {
            "conversation_id": conversation_id,
            "status": "success",
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete conversation: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi xóa cuộc trò chuyện: {str(e)}",
        )


@router.post(
    "/{conversation_id}/messages",
    response_model=AddMessageResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Thêm tin nhắn vào cuộc trò chuyện",
)
async def add_message_to_conversation(
    conversation_id: str,
    request: AddMessageRequest,
    current_user: User = Depends(get_current_user),
    conv_repo: ConversationRepository = Depends(get_conversation_repo),
    msg_repo: MessageRepository = Depends(get_message_repo),
) -> AddMessageResponse:
    """Thêm tin nhắn (User input hoặc Assistant output) vào conversation sau khi kiểm tra quyền sở hữu."""
    try:
        # Xác thực cuộc trò chuyện thuộc về user hiện tại
        conv = await conv_repo.get_conversation_by_id(
            conversation_id=conversation_id,
            user_id=current_user.UserID,
        )
        if not conv:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Không tìm thấy cuộc trò chuyện: {conversation_id}",
            )

        msg = await msg_repo.add_message(
            conversation_id=conversation_id,
            role=request.role,
            content=request.content,
            metadata_json=request.metadata_json,
        )

        return AddMessageResponse(
            message=MessageItem.model_validate(msg),
            status="success",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to add message: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi thêm tin nhắn: {str(e)}",
        )