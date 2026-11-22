import logging
import uuid
from typing import Any, Dict, List, Optional, Union
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.model.auditlog import AuditLog

logger = logging.getLogger(__name__)


class AuditLogRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_audit_log(
        self,
        tool: str,
        user_id: Optional[str] = None,
        role: Optional[str] = None,
        arguments: Optional[Dict[str, Any]] = None,
        result: Optional[Any] = None,
        error: Optional[str] = None,
        status: Optional[str] = None,
    ) -> AuditLog:
        """Create and store a new audit log entry."""
        try:
            log_entry = AuditLog(
                tool=tool,
                user_id=user_id,
                role=role,
                arguments=arguments,
                result=str(result) if result is not None else None,
                error=error,
                status=status or ("success" if error is None else "failed"),
            )
            self.db.add(log_entry)
            await self.db.commit()
            await self.db.refresh(log_entry)
            return log_entry
        except Exception as e:
            await self.db.rollback()
            logger.error(f"Error creating audit log: {e}")
            raise e

    async def get_audit_log_by_id(
        self, log_id: Union[str, uuid.UUID]
    ) -> Optional[AuditLog]:
        """Fetch audit log by ID."""
        try:
            if isinstance(log_id, str):
                log_id = uuid.UUID(log_id)
            return await self.db.get(AuditLog, log_id)
        except Exception as e:
            logger.error(f"Error fetching audit log by id {log_id}: {e}")
            raise e

    async def list_audit_logs(
        self,
        user_id: Optional[str] = None,
        tool: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[AuditLog]:
        """List/query audit logs with optional filters."""
        try:
            query = select(AuditLog)
            if user_id:
                query = query.where(AuditLog.user_id == user_id)
            if tool:
                query = query.where(AuditLog.tool == tool)
            if status:
                query = query.where(AuditLog.status == status)

            query = (
                query.order_by(AuditLog.timestamp.desc())
                .offset(offset)
                .limit(limit)
            )
            result = await self.db.execute(query)
            return list(result.scalars().all())
        except Exception as e:
            logger.error(f"Error listing audit logs: {e}")
            raise e

    async def update_audit_log(
        self,
        log_id: Union[str, uuid.UUID],
        result: Optional[Any] = None,
        error: Optional[str] = None,
        status: Optional[str] = None,
    ) -> Optional[AuditLog]:
        """Update result, error, or status of an existing audit log entry."""
        try:
            log_entry = await self.get_audit_log_by_id(log_id)
            if log_entry:
                if result is not None:
                    log_entry.result = str(result)
                if error is not None:
                    log_entry.error = error
                if status is not None:
                    log_entry.status = status
                elif error is not None:
                    log_entry.status = "failed"
                elif result is not None:
                    log_entry.status = "success"

                await self.db.commit()
                await self.db.refresh(log_entry)
            return log_entry
        except Exception as e:
            await self.db.rollback()
            logger.error(f"Error updating audit log {log_id}: {e}")
            raise e

    async def delete_audit_log(
        self, log_id: Union[str, uuid.UUID]
    ) -> bool:
        """Delete an audit log entry by ID."""
        try:
            log_entry = await self.get_audit_log_by_id(log_id)
            if log_entry:
                await self.db.delete(log_entry)
                await self.db.commit()
                return True
            return False
        except Exception as e:
            await self.db.rollback()
            logger.error(f"Error deleting audit log {log_id}: {e}")
            raise e
