"""
Tool Registry - 6-step pipeline:
1. Validate Schema
2. Check Authentication
3. Check Scopes
4. Check Rate Limit
5. Audit Log
6. Execute Tool
"""

import time
import json
import asyncio
import logging
from datetime import datetime
from typing import Any, Optional, Dict, List, Union
from sqlalchemy.ext.asyncio import AsyncSession

from .models import ToolDefinition, ServerDefinition
from app.api.schema.user_input import UserInput
from app.mcp.client_manager import client_manager
from app.mcp.Sessionclient import SessionGroup, AddressMCPServer
from app.db.repository.user_repo import UserRepository
from app.db.repository.audit_log_repo import AuditLogRepository
from app.db.model.user import User
from app.tool.tool_errors import ToolSchemaError, ToolAuthError, ToolPermissionError, ToolScopeError, ToolRateLimitError, ToolExecutionError
from app.orchestration.recovery import TransientError
from app.core.security import verify_api_key

logger = logging.getLogger(__name__)


# ============================================================
# Step 4: RATE LIMIT
# ============================================================

class RateLimiter:
    def __init__(self, max_calls: int = 20, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._buckets: Dict[str, List[float]] = {}

    async def check(self, user_id: str) -> bool:
        now = time.time()
        if user_id not in self._buckets:
            self._buckets[user_id] = []

        # Remove expired entries
        self._buckets[user_id] = [
            t for t in self._buckets[user_id]
            if now - t < self.window_seconds
        ]

        if len(self._buckets[user_id]) >= self.max_calls:
            remaining = self.window_seconds - (now - self._buckets[user_id][0])
            raise RuntimeError(
                f"[RATE LIMIT] User '{user_id}' exceeded {self.max_calls} calls "
                f"per {self.window_seconds}s. Retry in {remaining:.0f}s"
            )

        self._buckets[user_id].append(now)
        remaining = self.max_calls - len(self._buckets[user_id])
        logger.debug(f"[TOOL] Rate Limit OK - {remaining}/{self.max_calls} calls remaining for '{user_id}'")
        return True


rate_limiter = RateLimiter(max_calls=20, window_seconds=60)


# ============================================================
# TOOL REGISTRY
# ============================================================

class ToolRegistry:
    """
    Catalog holding registered Local and MCP tools.
    """
    def __init__(self):
        self._tools: List[ToolDefinition] = [] # tool toàn cục
        self._servers: List[ServerDefinition] = [] # server mcp
        self.catalog = [] # tool theo agent

    def register_server(self, server: ServerDefinition):
        for idx, s in enumerate(self._servers):
            if s.name == server.name:
                self._servers[idx] = server
                return
        self._servers.append(server)
    
    def create_knowledge_base_tool(self):
        self.catalog = [tool for tool in self._tools if tool.source == "local"]
        self.catalog.extend(self._servers)
    
    def register_local(self, tool: ToolDefinition):
        if tool.source != "local":
            raise ValueError(f"Tool '{tool.name}' has source '{tool.source}', expected 'local'")
        for idx, t in enumerate(self._tools):
            if t.name == tool.name:
                self._tools[idx] = tool
                return
        self._tools.append(tool)

    def register_mcp(self, tool: ToolDefinition):
        if tool.source != "mcp":
            raise ValueError(f"Tool '{tool.name}' has source '{tool.source}', expected 'mcp'")
        for idx, t in enumerate(self._tools):
            if t.name == tool.name:
                self._tools[idx] = tool
                return
        self._tools.append(tool)

    def get(self, name: str) -> ToolDefinition:
        for tool in self._tools:
            if tool.name == name:
                return tool
        raise ValueError(f"Tool '{name}' not found in registry.")

    def get_agent_tools(self, agent: str) -> List[ToolDefinition]:
        for tool in self._tools:
            if tool.agent == agent:
                return tool
        raise ValueError(f"Tool '{agent}' not found in registry.")

    def all_tool(self) -> List[ToolDefinition]:
        return self._tools

    def to_openai_tools(self) -> List[dict]:
        """Convert tools to OpenAI function calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": s.name,
                    "description": s.description,
                    "parameters": s.input_schema,
                },
            }
            for s in self._tools
        ]
KNOWLEDGE_BASE_TOOL = ToolRegistry()






# ============================================================
# TOOL DISPATCHER - 6-STEP PIPELINE
# ============================================================

class ToolDispatcher:
    """
    tùy theo agent sẽ được truyền một tool dipatcher khác nhau vì mỗi agent sẽ làm việc với 
    session group khác nhau. mỗi session group có session và server khác nhau
    """
    def __init__(
        self,
        knowledge_tool: ToolRegistry,
        session_group: Optional[SessionGroup] = None,
        mcp_client: Optional[Any] = None,
    ):
        self.knowledge_tool = knowledge_tool
        self.session_group = session_group or mcp_client

    def get_tool(self, name: str) -> ToolDefinition:
        return self.knowledge_tool.get(name)

    async def call(
        self,
        tool_name: str,
        arguments: dict,
        api_key: str,
        db: Optional[AsyncSession] = None,
        user_repo: Optional[UserRepository] = None,
        user: Optional[Any] = None,
    ) -> dict:
        """
        Run the 6-step pipeline:
        1. Validate Schema
        2. Check Authentication
        3. Check Scopes
        4. Check Rate Limit
        5. Audit Log (Start)
        6. Execute Tool & Update Audit Log
        """
        logger.info(f"TOOL CALL: {tool_name} | Args: {json.dumps(arguments, ensure_ascii=False)}")
        
        tool = self.knowledge_tool.get(tool_name)

        # Step 1: Validate Schema
        arguments = self.validate_schema(tool, arguments)

        # Step 2: Check Authentication
        authenticated_user = await self.check_authentication(
            api_key=api_key,
            user_repo=user_repo,
            db=db,
            user=user
        )
        user_id = self._extract_user_id(authenticated_user)

        # Step 3: Check Scopes
        await self.check_scopes(authenticated_user, tool)

        try:
        # Step 4: Check Rate Limit
            await rate_limiter.check(user_id)
        except Exception as e:
            # Wrap để đảm bảo có retry_after
            retry_after = getattr(e, "retry_after", None) or 5
            if "rate" in str(e).lower() or "429" in str(e):
                raise ToolRateLimitError(
                    message=f"[RATE_LIMIT] {e}",
                    retry_after=int(retry_after),
                ) from e
            raise 

        # Step 5: Audit Log (Create initial log entry)
        log_entry = await self.audit_log(
            user=authenticated_user,
            tool_name=tool_name,
            arguments=arguments,
            db=db
        )

        # Step 6: Execute Tool
        try:
            result = await self.execute_tool(tool, arguments, user_id=user_id, db=db)
            if log_entry and hasattr(log_entry, "id") and db is not None:
                repo = AuditLogRepository(db)
                await repo.update_audit_log(log_entry.id, result=result, status="success")
            return {"result": result}
        except AgentError:
    # Đã là lỗi có metadata → update audit rồi raise nguyên
            if log_entry and hasattr(log_entry, "id") and db is not None:
                repo = AuditLogRepository(db)
                await repo.update_audit_log(
                    log_entry.id, error=str(sys.exc_info()[1]), status="failed",
                )
            raise

        except asyncio.TimeoutError as e:
            if log_entry and db is not None:
                await AuditLogRepository(db).update_audit_log(
                    log_entry.id, error="Tool timeout", status="failed",
                )
            raise ToolExecutionError(f"Tool '{tool_name}' timed out", tool_name, e) from e

        except (ConnectionError, OSError) as e:
            if log_entry and db is not None:
                await AuditLogRepository(db).update_audit_log(
                    log_entry.id, error=str(e), status="failed",
                )
            raise ToolExecutionError(f"Tool '{tool_name}' connection error", tool_name, e) from e

        except Exception as e:
            # Fallback: wrap vào ToolExecutionError nhưng giữ exception gốc
            if log_entry and db is not None:
                await AuditLogRepository(db).update_audit_log(
                    log_entry.id, error=str(e), status="failed",
                )
            raise ToolExecutionError(
                f"Tool '{tool_name}' failed: {e}", tool_name, e,
            ) from e
    # ============================================================
    # Step 1: VALIDATE SCHEMA
    # ============================================================

    def validate_schema(self, tool: ToolDefinition, arguments: dict) -> dict:
        """Validate tool arguments against the tool's input_schema."""
        schema = tool.input_schema or {}

        # Không cần Draft202012Validator.check_schema ở đây (đã check lúc đăng ký)
        validator = Draft202012Validator(schema)
        errors = sorted(validator.iter_errors(arguments), key=lambda e: e.path)

        if errors:
            first = errors[0]
            field = ".".join(str(p) for p in first.path) or "(root)"
            raise ToolSchemaError(
                message=f"[SCHEMA] {first.message}",
                field=field,
                expected=first.validator,
                got=type(arguments.get(field)).__name__,
                tool_name=tool.name,
            )
        return arguments

    # ============================================================
    # Step 2: CHECK AUTHENTICATION
    # ============================================================

    async def check_authentication(
        self,
        api_key: str,
        user_repo: Optional[UserRepository] = None,
        db: Optional[AsyncSession] = None,
        user: Optional[Any] = None,
    ) -> Any:
        """Authenticate user by API key or existing user context."""
        if not api_key:
            raise ToolAuthError(
            message="[AUTH] API key is required.",
            reason="invalid",
        )

        # If user context was passed directly
        if user is not None:
            return user

        db_user = None
        try:
            if user_repo is not None:
                stored_api_key = verify_api_key(api_key)
                db_user = await user_repo.get_user_by_apikey(stored_api_key)
            elif db is not None:
                repo = UserRepository(db)
                db_user = await repo.get_user_by_apikey(stored_api_key)
        except Exception as e:
            # Lỗi DB khi check auth → transient, cho phép retry
            raise TransientError(f"[AUTH] DB lookup failed: {e}") from e

        if not db_user:
            raise ToolAuthError(
                message="[AUTH] API key is invalid.",
                reason="invalid",
            )

        return db_user

    # ============================================================
    # Step 3: CHECK SCOPES
    # ============================================================

    async def check_scopes(self, user: Any, tool: ToolDefinition) -> bool:
        """Check if user has required scopes for the tool."""
        if not tool.required_scopes:
            return True

        user_scopes = self._extract_user_scopes(user)
        user_scopes_set = set(user_scopes)
        tool_scopes_set = set(tool.required_scopes)

        # Allow wildcard "*"
        if "*" in user_scopes_set:
            return True

        missing = tool_scopes_set - user_scopes_set
        if missing:
            user_id = self._extract_user_id(user)
            raise ToolScopeError(
            message=(
                f"[SCOPES] User '{user_id}' missing scopes: {sorted(missing)}. "
                f"Granted: {sorted(user_scopes_set)}"
            ),
            tool_name=tool.name,
            required_scopes=list(tool_scopes_set),
            current_scopes=list(user_scopes_set),
        )
        return True

    # ============================================================
    # Step 5: AUDIT LOG
    # ============================================================

    async def audit_log(
        self,
        user: Any,
        tool_name: str,
        arguments: dict,
        result: Any = None,
        error: Optional[str] = None,
        db: Optional[AsyncSession] = None,
    ) -> Optional[Any]:
        """Record tool call in the audit log."""
        user_id = self._extract_user_id(user)
        role = getattr(user, "Role", getattr(user, "role", "user")) if not isinstance(user, dict) else user.get("role", "user")

        if db is not None:
            try:
                repo = AuditLogRepository(db)
                log_entry = await repo.create_audit_log(
                    tool=tool_name,
                    user_id=user_id,
                    role=role,
                    arguments=arguments,
                    result=result,
                    error=error,
                    status="success" if error is None else "failed",
                )
                return log_entry
            except Exception as e:
                logger.error(f"[Audit Log] DB Logging error: {e}")
                return None
        return None

    # ============================================================
    # Step 6: EXECUTE TOOL
    # ============================================================

    async def execute_tool(
        self,
        tool: ToolDefinition,
        arguments: dict,
        user_id: Optional[str] = None,
        db: Optional[AsyncSession] = None,
    ) -> Any:
        if tool.source == "local":
            return await self._run_local(tool, arguments)
        elif tool.source == "mcp":
            return await self._run_mcp(tool, arguments, user_id=user_id, db=db)
        else:
            raise ValueError(f"Unknown tool source: '{tool.source}'")

    async def _run_local(self, tool: ToolDefinition, arguments: dict) -> Any:
        if tool.handler is None:
            raise ValueError(f"Local tool '{tool.name}' has no handler defined.")
        if asyncio.iscoroutinefunction(tool.handler):
            return await tool.handler(**arguments)
        return tool.handler(**arguments)

    async def _run_mcp(
        self,
        tool: ToolDefinition,
        arguments: dict,
        user_id: Optional[str] = None,
        db: Optional[AsyncSession] = None,
    ) -> Any:
        """hàm call tool mcp
        nhận vào list server có thể là list có một server đơn hoặc [server]
        thông qua client manager để call tool.
        1. lấy danh sách addressMCpserver
        2. truyền vào client manager để call tool
        3. trả về kết quả
        Lưu ý: về lỗi và truyền cho agent biết nguyên nhân để xử lý
        """
        
        
        target_name = tool.mcp_tool_name or tool.name
        # 1. Nếu caller inject session_group cụ thể (hoặc mock)
        if self.session_group is not None:
            return await self.session_group.call_tool(
                target_name,
                arguments,
            )
        # 2. Tự động dùng client_manager nếu có user_id và db
        if user_id and db:
            server = self.knowledge_tool.get_server(tool.mcp_server)
            adress_server = [server.address_mcp_server]
            return await client_manager.call_tool(
                user_id=user_id,
                group_name=tool.mcp_server,
                group_server=adress_server,
                db=db,
                tool_name=target_name,
                args=arguments,
            )
        raise RuntimeError("SessionGroup hoặc context user_id/db chưa được khởi tạo để gọi MCP tool.")

    # ============================================================
    # Helpers
    # ============================================================

    def _extract_user_id(self, user: Any) -> str:
        if isinstance(user, dict):
            return str(user.get("user_id", user.get("UserID", "anonymous")))
        if hasattr(user, "user_id"):
            return str(user.user_id)
        if hasattr(user, "UserID"):
            return str(user.UserID)
        return "anonymous"

    def _extract_user_scopes(self, user: Any) -> List[str]:
        if isinstance(user, dict):
            return user.get("scopes", user.get("scope", []))
        if hasattr(user, "scopes"):
            return getattr(user, "scopes") or []
        if hasattr(user, "scope"):
            return getattr(user, "scope") or []
        # Default all scopes if user model does not have explicit scopes field
        return ["*"]


tool_dispatcher = ToolDispatcher(KNOWLEDGE_BASE_TOOL)