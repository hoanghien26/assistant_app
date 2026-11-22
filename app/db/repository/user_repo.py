import uuid
import logging
from typing import Optional, Union
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db.model.user import User

logger = logging.getLogger(__name__)


class UserRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_by_id(self, user_id: Union[str, uuid.UUID]) -> Optional[User]:
        """Lấy user bất đồng bộ theo UserID (UUID hoặc string)."""
        try:
            if isinstance(user_id, str):
                try:
                    user_uuid = uuid.UUID(user_id)
                except ValueError:
                    return None
            else:
                user_uuid = user_id
            return await self.db.get(User, user_uuid)
        except Exception as e:
            logger.error(f"Error getting user by id: {e}")
            raise e

    async def get_by_email(self, email: str) -> Optional[User]:
        """Lấy user bất đồng bộ theo địa chỉ email (không phân biệt hoa thường)."""
        try:
            normalized_email = email.strip().lower()
            stmt = select(User).where(User.Email.ilike(normalized_email))
            result = await self.db.execute(stmt)
            return result.scalars().first()
        except Exception as e:
            logger.error(f"Error getting user by email: {e}")
            raise e

    async def get_user_by_apikey(self, api_key: str) -> Optional[User]:
        """Lấy user bất đồng bộ theo API Key."""
        try:
            stmt = select(User).where(User.api_key == api_key)
            result = await self.db.execute(stmt)
            return result.scalars().first()
        except Exception as e:
            logger.error(f"Error getting user by api key: {e}")
            raise e

    async def create_user(
        self,
        email: str,
        password_hash: str,
        role: str = "user",
        api_key: Optional[str] = None,
    ) -> User:
        """Tạo mới một User bất đồng bộ."""
        try:
            user = User(
                UserID=uuid.uuid4(),
                Email=email.strip().lower(),
                Password=password_hash,
                Role=role,
                api_key=api_key,
            )
            self.db.add(user)
            await self.db.commit()
            await self.db.refresh(user)
            return user
        except Exception as e:
            await self.db.rollback()
            logger.error(f"Error creating user: {e}")
            raise e

    async def upsert_user(self, user: User) -> User:
        """Thêm mới hoặc cập nhật user bất đồng bộ."""
        try:
            self.db.add(user)
            await self.db.commit()
            await self.db.refresh(user)
            return user
        except Exception as e:
            await self.db.rollback()
            logger.error(f"Error upserting user: {e}")
            raise e
