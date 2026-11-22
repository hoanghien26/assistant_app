import logging
from cryptography.fernet import Fernet, InvalidToken
from app.core.config import settings

logger = logging.getLogger(__name__)


def _get_fernet() -> Fernet:
    """Khởi tạo Fernet instance từ cấu hình NOTION_TOKEN_ENCRYPTION_KEY."""
    key = settings.NOTION_TOKEN_ENCRYPTION_KEY
    if not key:
        raise ValueError("NOTION_TOKEN_ENCRYPTION_KEY chưa được cấu hình!")
    try:
        return Fernet(key.encode("utf-8") if isinstance(key, str) else key)
    except Exception as e:
        logger.error("Không thể khởi tạo Fernet với encryption key hiện tại.")
        raise ValueError(f"Invalid encryption key: {e}") from e


def encrypt_token(plain_token: str) -> str:
    """
    Mã hóa token đối xứng bằng thuật toán Fernet (AES-128-CBC + HMAC-SHA256).
    TUYỆT ĐỐI KHÔNG ghi log token trong quá trình mã hóa.
    """
    if not plain_token:
        raise ValueError("Token không được để trống khi mã hóa.")
    fernet = _get_fernet()
    encrypted_bytes = fernet.encrypt(plain_token.encode("utf-8"))
    return encrypted_bytes.decode("utf-8")


def decrypt_token(encrypted_token: str) -> str:
    """
    Giải mã token đã mã hóa bằng Fernet.
    TUYỆT ĐỐI KHÔNG ghi log token sau khi giải mã.
    """
    if not encrypted_token:
        raise ValueError("Encrypted token không được để trống khi giải mã.")
    fernet = _get_fernet()
    try:
        decrypted_bytes = fernet.decrypt(encrypted_token.encode("utf-8"))
        return decrypted_bytes.decode("utf-8")
    except InvalidToken:
        logger.error("Giải mã token thất bại: Khóa mã hóa không khớp hoặc dữ liệu bị sửa đổi.")
        raise ValueError("Không thể giải mã token (Invalid token / Tampered data).")
