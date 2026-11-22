import uuid
import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock
from app.db.model.auditlog import AuditLog
from app.db.repository.audit_log_repo import AuditLogRepository


def test_audit_log_crud_mock():
    async def _run():
        mock_session = AsyncMock()
        repo = AuditLogRepository(mock_session)

        # 1. CREATE
        log = await repo.create_audit_log(
            tool="test_tool",
            user_id="usr-1",
            role="admin",
            arguments={"query": "hello"},
            result="output_text",
            status="success",
        )

        assert mock_session.add.called
        assert mock_session.commit.called
        assert mock_session.refresh.called
        assert log.tool == "test_tool"
        assert log.user_id == "usr-1"

        # 2. GET BY ID
        log_id = uuid.uuid4()
        mock_session.get.return_value = AuditLog(
            id=log_id, tool="test_tool", user_id="usr-1", status="success"
        )
        fetched = await repo.get_audit_log_by_id(log_id)
        assert fetched is not None
        assert fetched.id == log_id
        mock_session.get.assert_called_with(AuditLog, log_id)

        # 3. LIST
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [fetched]
        mock_session.execute.return_value = mock_result

        logs = await repo.list_audit_logs(user_id="usr-1")
        assert len(logs) == 1
        assert logs[0].id == log_id

        # 4. UPDATE
        updated = await repo.update_audit_log(
            log_id, result="new_result", status="success"
        )
        assert updated is not None
        assert updated.result == "new_result"

        # 5. DELETE
        deleted = await repo.delete_audit_log(log_id)
        assert deleted is True
        assert mock_session.delete.called

    asyncio.run(_run())
