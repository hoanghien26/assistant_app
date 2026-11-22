from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, get_db
from app.db.model.user import User
from app.services.auth.notion_oauth_services import NotionOAuthService

router = APIRouter(prefix="/auth/notion", tags=["Notion OAuth"])


def get_oauth_service() -> NotionOAuthService:
    return NotionOAuthService()


@router.get(
    "/connect",
    summary="Bắt đầu kết nối tài khoản Notion (Protected)",
)
async def connect_notion(
    redirect: bool = Query(
        default=False,
        description="Nếu True, tự động chuyển hướng HTTP 307; nếu False, trả về JSON authorization_url.",
    ),
    current_user: User = Depends(get_current_user),
    service: NotionOAuthService = Depends(get_oauth_service),
):
    """
    Endpoint khởi tạo luồng OAuth cho người dùng đã đăng nhập:
    - Yêu cầu Bearer token.
    - Sinh state an toàn (chống CSRF) và lưu tạm thời 10 phút.
    - Trả về authorization URL của Notion.
    """
    try:
        auth_url = await service.get_authorization_url(user_id=str(current_user.UserID))
        if redirect:
            return RedirectResponse(url=auth_url, status_code=status.HTTP_307_TEMPORARY_REDIRECT)
        return {
            "authorization_url": auth_url,
            "message": "Vui lòng mở URL để ủy quyền truy cập Notion workspace.",
        }
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Không thể tạo authorization URL: {str(e)}",
        )


@router.get(
    "/callback",
    summary="Xử lý callback từ Notion sau khi người dùng ủy quyền",
)
async def notion_callback(
    code: Optional[str] = Query(default=None, description="Mã authorization code từ Notion"),
    state: Optional[str] = Query(default=None, description="State xác thực CSRF"),
    error: Optional[str] = Query(default=None, description="Mã lỗi từ Notion nếu người dùng từ chối"),
    db: AsyncSession = Depends(get_db),
    service: NotionOAuthService = Depends(get_oauth_service),
):
    """
    Endpoint nhận callback từ Notion:
    - Xác minh tính hợp lệ của state (CSRF & Replay Protection).
    - Trao đổi code lấy access token.
    - Mã hóa token trước khi lưu vào DB (UPSERT, không tạo duplicate).
    - TUYỆT ĐỐI KHÔNG TRẢ TOKEN VỀ FRONTEND.
    """
    if error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Người dùng đã từ chối hoặc quá trình ủy quyền Notion gặp lỗi: {error}",
        )

    if not code or not state:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Thiếu tham số code hoặc state từ Notion redirect.",
        )

    try:
        connection = await service.handle_callback(db=db, code=code, state=state)
        return {
            "status": "connected",
            "message": "Kết nối Notion workspace thành công.",
            "workspace_id": connection.provider_workspace_id,
            "workspace_name": connection.workspace_name,
            "bot_id": connection.bot_id,
        }
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi xử lý kết nối Notion: {str(e)}",
        )


@router.post(
    "/disconnect",
    summary="Ngắt kết nối Notion workspace của người dùng (Protected)",
)
async def disconnect_notion(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    service: NotionOAuthService = Depends(get_oauth_service),
):
    """
    Endpoint ngắt kết nối Notion:
    - Yêu cầu Bearer token.
    - Xóa token mã hóa và bản ghi kết nối của người dùng khỏi database.
    """
    success = await service.disconnect(db=db, user_id=str(current_user.UserID))
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy kết nối Notion nào cho tài khoản này.",
        )
    return {
        "status": "disconnected",
        "message": "Đã ngắt kết nối Notion workspace thành công.",
    }


@router.get(
    "/status",
    summary="Kiểm tra trạng thái kết nối Notion của người dùng (Protected)",
)
async def get_notion_status(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    service: NotionOAuthService = Depends(get_oauth_service),
):
    """
    Endpoint kiểm tra trạng thái kết nối Notion của người dùng hiện tại.
    TUYỆT ĐỐI KHÔNG trả token trong response.
    """
    info = await service.get_connection_info(db=db, user_id=str(current_user.UserID))
    if not info:
        return {
            "connected": False,
            "provider": "notion",
            "message": "Tài khoản chưa kết nối với Notion workspace.",
        }
    return info
