import base64
import hashlib
import json
import logging
import secrets
import urllib.parse
from typing import Any, Dict, Optional
import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.encryption import encrypt_token
from app.core.oauth_state_store import oauth_state_store
from app.db.model.oauth_connection import OAuthConnection
from app.db.repository.oauth_connection_repository import OAuthConnectionRepository

logger = logging.getLogger(__name__)

NOTION_AUTH_URL = "https://api.notion.com/v1/oauth/authorize"
NOTION_TOKEN_URL = "https://api.notion.com/v1/oauth/token"


class NotionOAuthService:
    """
    Dịch vụ xử lý luồng Notion OAuth 2.0:
    - Tạo authorization URL kèm state và PKCE.
    - Xác thực callback và đổi code lấy access token an toàn.
    - Mã hóa token trước khi lưu vào database và upsert connection.
    - Ngắt kết nối Notion của người dùng.
    """

    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        redirect_uri: Optional[str] = None,
    ):
        self.client_id = client_id or settings.NOTION_OAUTH_CLIENT_ID
        self.client_secret = client_secret or settings.NOTION_OAUTH_CLIENT_SECRET
        self.redirect_uri = redirect_uri or settings.NOTION_OAUTH_REDIRECT_URI

    def _generate_state(self) -> str:
        """Tạo chuỗi ngẫu nhiên bảo mật cho OAuth state."""
        return secrets.token_urlsafe(32)

    def _generate_code_verifier(self) -> str:
        """Tạo code verifier ngẫu nhiên cho PKCE."""
        return secrets.token_urlsafe(48)

    def _generate_code_challenge(self, verifier: str) -> str:
        """Tính toán code_challenge bằng SHA-256 base64url encode từ verifier."""
        digest = hashlib.sha256(verifier.encode("utf-8")).digest()
        return base64.urlsafe_b64encode(digest).decode("utf-8").rstrip("=")

    async def get_authorization_url(self, user_id: str) -> str:
        """
        Khởi tạo luồng OAuth cho user:
        1. Sinh state ngẫu nhiên và PKCE verifier.
        2. Lưu state kèm user_id vào State Store (TTL 10 phút).
        3. Tạo URL chuyển hướng sang trang Notion Authorize.
        """
        if not self.client_id:
            raise ValueError("NOTION_OAUTH_CLIENT_ID chưa được cấu hình!")
        if not self.redirect_uri:
            raise ValueError("NOTION_OAUTH_REDIRECT_URI chưa được cấu hình!")

        state = self._generate_state()
        verifier = self._generate_code_verifier()
        challenge = self._generate_code_challenge(verifier)

        # Lưu state có thời hạn 10 phút (600s)
        await oauth_state_store.save_state(
            state=state,
            data={
                "user_id": str(user_id),
                "code_verifier": verifier,
                "provider": "notion",
            },
            ttl_seconds=600,
        )

        params = {
            "client_id": self.client_id,
            "response_type": "code",
            "owner": "user",
            "redirect_uri": self.redirect_uri,
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        url = f"{NOTION_AUTH_URL}?{urllib.parse.urlencode(params)}"
        return url

    async def handle_callback(
        self,
        db: AsyncSession,
        code: str,
        state: str,
    ) -> OAuthConnection:
        """
        Xử lý khi Notion redirect người dùng về callback endpoint:
        1. Xác minh state và lấy ra user_id, verifier (ngăn chặn CSRF và Replay Attack).
        2. Gửi request sang Notion token endpoint để đổi code lấy access token.
        3. Mã hóa access_token bằng Fernet trước khi ghi DB (TUYỆT ĐỐI KHÔNG LOG TOKEN).
        4. Upsert bản ghi OAuthConnection để đảm bảo không tạo duplicate.
        """
        if not code or not state:
            raise ValueError("Thiếu mã authorization code hoặc state từ callback.")

        # 1. Verify và consume state ngay lập tức
        state_data = await oauth_state_store.consume_state(state)
        if not state_data:
            raise ValueError("State không hợp lệ hoặc phiên OAuth đã hết hạn (CSRF Protection).")

        user_id = state_data.get("user_id")
        code_verifier = state_data.get("code_verifier")
        if not user_id:
            raise ValueError("Dữ liệu OAuth state không chứa user_id hợp lệ.")

        # 2. Đổi code lấy token từ Notion API
        token_payload = await self._exchange_code_for_token(code=code, verifier=code_verifier)

        raw_access_token = token_payload.get("access_token")
        if not raw_access_token:
            raise ValueError("Notion không trả về access_token hợp lệ.")

        workspace_id = token_payload.get("workspace_id")
        workspace_name = token_payload.get("workspace_name")
        workspace_icon = token_payload.get("workspace_icon")
        bot_id = token_payload.get("bot_id")

        # 3. Mã hóa token (KHÔNG LOG TOKEN)
        encrypted_token = encrypt_token(raw_access_token)

        # 4. Upsert connection vào DB
        repo = OAuthConnectionRepository(db)
        connection = await repo.upsert_connection(
            user_id=user_id,
            provider="notion",
            access_token_encrypted=encrypted_token,
            provider_workspace_id=workspace_id,
            workspace_name=workspace_name,
            workspace_icon=workspace_icon,
            bot_id=bot_id,
        )

        logger.info(f"Đã kết nối thành công Notion workspace [{workspace_name}] cho user [{user_id}].")
        return connection

    async def _exchange_code_for_token(self, code: str, verifier: Optional[str] = None) -> Dict[str, Any]:
        """Gửi request đổi code lấy access token từ Notion."""
        if not self.client_id or not self.client_secret:
            raise ValueError("NOTION_OAUTH_CLIENT_ID hoặc NOTION_OAUTH_CLIENT_SECRET chưa được cấu hình!")

        auth_str = f"{self.client_id}:{self.client_secret}"
        basic_auth = base64.b64encode(auth_str.encode("utf-8")).decode("utf-8")

        headers = {
            "Authorization": f"Basic {basic_auth}",
            "Content-Type": "application/json",
            "Notion-Version": "2022-06-28",
        }

        body = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.redirect_uri,
        }
        if verifier:
            body["code_verifier"] = verifier

        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(NOTION_TOKEN_URL, json=body, headers=headers)
            if response.status_code != 200:
                logger.error(f"Lỗi đổi token từ Notion: status={response.status_code}, error={response.text}")
                raise ValueError(f"Notion token exchange failed: {response.text}")
            return response.json()

    async def disconnect(self, db: AsyncSession, user_id: str) -> bool:
        """Ngắt kết nối Notion của người dùng và xóa token khỏi DB."""
        repo = OAuthConnectionRepository(db)
        return await repo.delete_by_user_id_and_provider(user_id=user_id, provider="notion")

    async def get_connection_info(self, db: AsyncSession, user_id: str) -> Optional[Dict[str, Any]]:
        """Lấy thông tin an toàn của connection (KHÔNG TRẢ TOKEN)."""
        repo = OAuthConnectionRepository(db)
        conn = await repo.get_by_user_id_and_provider(user_id=user_id, provider="notion")
        if not conn:
            return None
        return {
            "connected": True,
            "provider": conn.provider,
            "workspace_id": conn.provider_workspace_id,
            "workspace_name": conn.workspace_name,
            "workspace_icon": conn.workspace_icon,
            "bot_id": conn.bot_id,
            "connected_at": conn.created_at,
            "updated_at": conn.updated_at,
        }