from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db, get_current_user
from app.api.schema.auth import (
    UserRegisterRequest,
    UserLoginRequest,
    TokenResponse,
    UserResponse,
)
from app.db.model.user import User
from app.db.repository.user_repo import UserRepository
from app.core.security import hash_password, verify_password, create_access_token, generate_api_key, hash_api_key

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Đăng ký tài khoản người dùng mới (Async)",
)
async def register(
    request: UserRegisterRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Đăng ký người dùng mới bất đồng bộ:
    - Kiểm tra email đã tồn tại hay chưa qua AsyncSession.
    - Băm mật khẩu an toàn với bcrypt.
    - Lưu user vào cơ sở dữ liệu và trả về JWT access token.
    """
    user_repo = UserRepository(db)
    existing_user = await user_repo.get_by_email(request.email)
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Địa chỉ email này đã được sử dụng.",
        )

    password_hash = hash_password(request.password)
    api_key = generate_api_key()
    api_key_hash = hash_api_key(api_key)
    user = await user_repo.create_user(
        email=request.email,
        password_hash=password_hash,
        role="user",
        api_key=api_key_hash,
    )

    access_token = create_access_token(data={"sub": str(user.UserID), "email": user.Email})
    
    
    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        user_id=str(user.UserID),
        api_key=api_key,
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Đăng nhập tài khoản và lấy JWT access token (Async)",
)
async def login(
    request: UserLoginRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Xác thực thông tin đăng nhập của người dùng bất đồng bộ:
    - Kiểm tra email và xác minh mật khẩu qua AsyncSession.
    - Trả về thông báo lỗi chung nếu sai email hoặc mật khẩu (ngăn chặn User Enumeration attack).
    - Trả về JWT access token nếu hợp lệ.
    """
    user_repo = UserRepository(db)
    user = await user_repo.get_by_email(request.email)

    if not user or not user.Password or not verify_password(request.password, user.Password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Email hoặc mật khẩu không chính xác.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(data={"sub": str(user.UserID), "email": user.Email})
    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        user_id=str(user.UserID),
    )


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Lấy thông tin tài khoản người dùng hiện tại",
)
async def get_me(
    current_user: User = Depends(get_current_user),
):
    """
    Endpoint bảo vệ trả về thông tin của người dùng đang đăng nhập:
    - Yêu cầu header `Authorization: Bearer <access_token>`.
    - Trả về thông tin an toàn (không bao gồm password / hash).
    """
    return UserResponse(
        user_id=str(current_user.UserID),
        email=current_user.Email,
        role=current_user.Role or "user",
        created_at=current_user.createAT,
    )
