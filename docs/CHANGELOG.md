# Changelog

Tất cả các thay đổi lớn của dự án được ghi nhận tại đây theo định dạng [Keep a Changelog](https://keepachangelog.com/).

---

## [v1.10.0] - 2026-11-17 - Phase 6: RerankOrchestrtor Redesign — Multi-Concurrency & Deep Recovery Integration

### Added
- **`ModelBackendType` enum** (`app/models/reranker/orchestrator.py`): Phân loại `LOCAL` (CrossEncoder, HFSequenceClassifier) vs `API` (Cohere, cloud) để áp dụng chiến lược throttling khác nhau.
- **`_ModelConcurrencyManager`** (class-level singletons, lazy-init lock):
  - `acquire_local(model_id, max_concurrent)`: Per-model `asyncio.Semaphore` đảm bảo tối đa N request đồng thời trên local model — ngăn VRAM OOM khi nhiều request đến cùng lúc.
  - `throttle_api(model_id, min_interval)`: Token-bucket rate-limit per API model — tránh HTTP 429 khi burst.
- **`_ModelLoader`**: Per-model `asyncio.Lock` với double-check pattern — chỉ 1 coroutine gọi `RerankingFactory.create()` khi nhiều request đến cùng lúc (giải quyết thundering herd khi load model lần đầu).
- **`RerankOrchestrtor` redesign**:
  - Constructor mới: `local_max_concurrent=1`, `api_min_interval_seconds=0.05`.
  - `_get_backend_type(config)`: Static method phân loại backend dựa trên provider name.
  - `_lazy_load_service(config)`: Fast-path (registry exists) + slow-path (lock + double-check + factory create).
  - `_call_model(model_index, ...)`: Internal method chứa toàn bộ logic per-model: lazy load → semaphore/rate-limit → `fn(ctx)` nhận `RecoveryContext` → `fallback_fn(ctx)` đệ quy sang model tiếp theo → `evict_fn`/`empty_cache_fn` chỉ truyền cho local model.
  - `fn(ctx: RecoveryContext)`: Áp dụng `ctx.batch_size` (đã scale down bởi `OOMRecoveryPolicy.CHANGE_PARAMS`) vào `arerank()`.
  - `fallback_fn(ctx)`: Đệ quy `_call_model(model_index + 1, ..., initial_ctx=ctx)` — truyền nguyên RecoveryContext.
  - `evict_fn` / `empty_cache_fn`: Chỉ được truyền vào `execute_with_recovery` cho local model; API model nhận `None` (không có GPU cần free).
  - Backward-compat alias `excute = execute` được giữ nguyên.
- **`RecoveryAction` enum** (`app/core/recovery/errors.py`): Bổ sung `CHANGE_PARAMS` và `FREE_RESOURCES` — hai action đặc thù cho model recovery (đã được tham chiếu trong `model_recovery.py` nhưng thiếu trong enum).
- **`ModelRecoveryManager.execute_with_recovery`**: Thêm parameter `device: Optional[str]` — truyền vào `_maybe_pre_evict` và `_hints` để kiểm tra VRAM pressure trước khi thực thi.

### Fixed
- **`model_recovery.py` - `_maybe_pre_evict`**: Sửa bug biến `should` chưa được khởi tạo trước khi dùng; sửa gọi `self.hints()` → `self._hints()`; thêm guard `if not device: return`.
- **`model_recovery.py` - `_hints`**: Sửa `self.gpu_registry` → tham số `gpu_registry` được truyền vào.
- **`model_recovery.py` - `execute_with_recovery`**: Sửa `device` biến undefined — thêm vào signature.
- **`orchestrator.py` - `_lazy_load_service`**: Hỗ trợ kwargs là Pydantic model (`.model_dump()`), dataclass (`dataclasses.asdict()`), dict thuần, hoặc object có `__dict__`.

### Testing
- **`test/models/test_rerank_orchestrator.py`** (26 tests, 100% pass):
  - `TestCreateFallback` (6 tests): priority, cost, RRF, num_fallback limit, empty registry.
  - `TestBackendTypeClassification` (4 tests): cross_encoder/hf_sequence_classifier → LOCAL; cohere/unknown → API.
  - `TestLocalModelSemaphore` (4 tests): per-model semaphore, max_concurrent=1 serializes, max_concurrent=2 parallelizes.
  - `TestAPIThrottle` (2 tests): min_interval enforced, different models không ảnh hưởng nhau.
  - `TestModelLoader` (3 tests): different models → different locks, same model → same lock, concurrent_load_once.
  - `TestExecuteFallbackChain` (4 tests): empty models, success path, alias `excute`, fallback chain.
  - `TestRecoveryContextBatchSize` (1 test): `ctx.batch_size` được áp dụng khi OOM scale-down.
  - `TestEvictFnPassthrough` (2 tests): evict_fn truyền cho local model, None cho API model.

### Results
- **56/56 tests passed** (toàn bộ test suite: `test/models/` + `test/test_embeddings_factory.py` + `test/orchestration/test_recovery.py` + `test/test_document_repository.py` + `test/test_conversation.py`).

---

## [v1.9.0] - 2026-11-17 - Phase 5: Centralized Model Management Hub (app/models Refactoring) & Concurrency Safety

### Added
- **Centralized Model Management Hub (`app/models/`)**:
  - `app/models/__init__.py`: Facade trung tâm cung cấp lazy imports (`get_llm_factory`, `get_embedding_factory`, `get_reranker_orchestrator`, `get_gpu_registry`) và `__getattr__` cho các entry point cốt lõi.
  - `app/models/llm/`:
    - `base_provider.py`: `BaseLLMProvider` abstract contract.
    - `factory.py`: `LLMFactory`, `LLMFallbackChain` (fallback chuỗi: `gemini-2.5-flash` -> `gemini-1.5-flash` -> `grok-beta`), và lazy singleton `LLM_ROUTER` / `GEMINI_2_5_FLASH` qua proxy `_LazyLLMRouter`.
    - `providers/`: `GoogleProvider`, `XAIProvider` phân tách độc lập theo adapter pattern.
    - `router/`: Tổ chức lại `HybridRouter`, `LLMRouter`, `LLMRouterState`, `LLMRouteDecision`.
  - `app/models/embedding/`:
    - Tái cấu trúc từ `app/memory/embeddings/` sang hub trung tâm: `EmbeddingStrategy`, `EmbeddingService`, `EmbeddingFactory`, `EmbeddingRegistry`, `FastEmbedStrategy`, `SentenceTransformerStrategy`.
    - Bổ sung `EmbeddingFactory.create_safe` và `EmbeddingFactory.get_or_create` có khóa phân tầng (`_registry_lock` + `_loading_locks` per-model) ngăn chặn triệt để thundering herd và race conditions khi nhiều người dùng tải cùng lúc.
  - `app/models/reranker/`:
    - Tái cấu trúc từ `app/knowledge/reranker/`: `RerankerStrategy`, `RerankerConfig`, `RerankingService`, `RerankingFactory`, `RerankingRegistry`, `RerankOrchestrtor`, `CrossEncoderStrategy`, `HFSequenceClassifierStrategy`.
    - Chuẩn hóa tên thư mục từ `stragies/` thành `strategies/`.
  - `app/models/gpu/`:
    - Di chuyển và chuẩn hóa từ `app/utils/`: `GPUModelRegistry`, `GPUModelInfo`, `ModelRole`, `ModelState`, `MemoryInfo`, `MemoryProbe`, `CompositeMemoryProbe`, `evict_models`, `empty_cache`.
    - `ModelUnloaderRegistry`: Chuẩn hóa vòng đời quản lý unloader qua protocol `Unloadable`, hỗ trợ thu hồi VRAM tự động khi evict.
    - `GPUModelRegistry.use_model`: Async context manager quản lý `ref_count` và tự động chuyển đổi trạng thái `ACTIVE` <-> `IDLE`.
- **Testing**:
  - `test/models/test_embedding_concurrency.py`: Kiểm thử đa luồng đồng thời `get_or_create` và `create_safe` của `EmbeddingFactory`.
  - `test/models/test_gpu_registry.py`: Kiểm thử thread-safety 5 luồng ghi đồng thời, `use_model` context manager, và `try_acquire_for_evict`.
  - `test/models/test_llm_factory.py`: Kiểm thử lazy proxy `LLM_ROUTER`, `LLMFallbackChain`, và ngoại lệ unsupported provider.
  - `test/models/test_model_unloader_registry.py`: Kiểm thử vòng đời register, unregister, evict của `ModelUnloaderRegistry`.

### Changed & Backward Compatibility
- **Backward Compatibility Shims (100% Non-breaking)**:
  - `app/memory/embeddings/`: Toàn bộ `interfaces.py`, `service.py`, `factory.py`, `__init__.py` re-export đầy đủ sang `app.models.embedding`.
  - `app/knowledge/reranker/`: Toàn bộ `interfaces.py`, `service.py`, `list_model.py`, `reranking_orchestrator.py`, `factory.py`, `__init__.py` re-export đầy đủ sang `app.models.reranker`.
  - `app/utils/`: `gpu_registry.py`, `vram_probe.py`, `evict_model.py` re-export đầy đủ sang `app.models.gpu`.
  - `app/models/llm_factory.py`: Re-export sang `app.models.llm.factory`.
  - `app/models/models_router/`: Re-export sang `app.models.llm.router`.

### Fixed
- Sửa lỗi cú pháp dấu ngoặc thừa `__init__(...)):`, typo `VRAM_CONTENTIONN`, thiếu hằng số `_GIB`, `_MIB`, và thiếu danh sách compiled regex `OOM_PATTERNS` trong `app/core/recovery/model_recovery/model_oom.py`.
- Sửa lỗi typo import `recovey` -> `recovery`, thiếu các typing và đối tượng `vram_probe` trong `app/utils/evict_model.py` (chuyển sang lazy `get_recovery_manager()`).
- Sửa lỗi `TypeError` trong `re.compile(OOM_PATTERNS)` và thiếu dấu phẩy trong `app/core/recovery/error_classifier.py`.
- Sửa lỗi thiếu import `Optional` trong `app/core/recovery/model_recovery/model_errors.py`.
- Bổ sung tham số `agent_name` cho `RecoveryManager.__init__` trong `app/core/recovery/agent_recovery/agent_recovery.py`.
- Thêm bảo vệ `torch is not None` để đảm bảo hệ thống khởi động an toàn trên các môi trường thiếu GPU / PyTorch binaries.

---

## [v1.8.0] - 2026-11-11 - Phase 4.5: Document Knowledge Layer, Embeddings & Reranker Strategy Pattern & Core Recovery Modularization

### Added
- **Document & Chunk Data Models & Repositories**:
  - `app/db/model/documents/document.py` & `app/db/model/documents/chunk.py`: ORM models `Document` và `DocumentChunk` với quan hệ cascade delete-orphan, indexed `user_id`, `document_id`, và ràng buộc `uq_document_chunk_index`.
  - `app/db/repository/documents/document_repo.py`: CRUD tài liệu, eager loading `get_document_with_chunks` bằng `selectinload(Document.chunks)`, phân trang cursor, kiểm soát Multi-Tenant Isolation chặt chẽ.
  - `app/db/repository/documents/chunk_repo.py`: Tạo lẻ và tạo hàng loạt (`bulk_create_chunks`), truy xuất theo index, đếm chunk và xóa toàn bộ chunk theo document.
  - `app/api/deps.py`: Bổ sung dependency providers `get_document_repo` và `get_chunk_repo`.
  - `test/test_document_repository.py`: Bộ test tự động kiểm thử CRUD, phân trang cursor, cascade delete và bulk insert (100% passed).
- **Embeddings Strategy Pattern & Registry (`app/memory/embeddings/`)**:
  - Chuẩn hóa module embeddings thành package kiến trúc Strategy: `interfaces.py` (`EmbeddingStrategy` Protocol), `service.py` (`EmbeddingService`), `strategies/` (`FastEmbedStrategy`, `SentenceTransformerStrategy`).
  - `factory.py`: `EmbeddingFactory` và `EmbeddingRegistry` hỗ trợ đăng ký provider động, caching idempotent dựa trên tên cấu hình, phát hiện xung đột cấu hình.
  - `test/test_embeddings_factory.py`: Bộ test tự động kiểm thử encode, batch encode, caching registry và backward compatibility.
- **Reranker Architecture (`app/knowledge/reranker/`)**:
  - `interfaces.py` (`RerankerStrategy` Protocol), `service.py` (`RerankingService`), `strategies/` (`CrossEncoderStrategy`, `HFSequenceClassifierStrategy`), `factory.py` (`RerankerEntry`, `RerankingRegistry`, `RerankingFactory`).

### Changed
- **Core Recovery Modularization (`app/core/recovery/`)**:
  - Di chuyển và module hóa hệ thống phục hồi lỗi từ `app/orchestration/recovery.py` sang `app/core/recovery/`:
    - `errors.py`: Canonical exception registry tập trung (`ErrorType`, `RecoveryAction`, `AgentError`, transient, auth, input/validation, semantic, pipeline errors, và `RecoveryNeeded`).
    - `error_classifier.py`: Phân loại lỗi đa tầng (HTTP status, message regex, CUDA OOM, token context length).
    - `agent_recovery/`: `agent_recovery.py` chứa `RetryPolicy`, `RecoveryPolicy`, `CircuitBreaker` (domain-aware), `RecoveryManager`.
    - `model_recovery/`: `model_errors.py` chứa hệ thống lỗi chuyên biệt cho mô hình (`ModelError`, `ModelLoadError`, `ModelOutOfMemoryError`, `EmbeddingDimensionMismatchError`, `RerankInputInvalidError`).
    - `__init__.py`: Xuất khẩu toàn bộ 39 symbols qua Facade API.
  - `app/orchestration/recovery.py`: Giữ lại làm bridge tương thích ngược (`from app.core.recovery import *`), đảm bảo không có breaking change cho các module hiện hữu.
- **Tool Dispatcher Optimization (`app/tool/registry/registry.py`)**:
  - Tối ưu hàm `call()`: Hỗ trợ tham số `audit_repo` và lazy initialization 1 lần duy nhất, tái sử dụng cho cả Step 5 (ghi log đầu) và Step 6 (cập nhật trạng thái thành công/thất bại).
  - Tự động chuyển tiếp `db: AsyncSession` và `user_id` vào `kwargs` của local tool handler trong `_run_local()`, hỗ trợ các local tool (như `document_search`) tự động resolve repository tương ứng on-demand.

---

## [v1.7.0] - 2026-10-25 - Phase 4: Conversation & Chat History Module & LangGraph RunnableConfig Refactor

### Added
- **Conversation & Message Data Models**:
  - `app/db/model/conversation/conversation.py`: Model `Conversation` (`id`, `user_id` FK User.UserID, `title`, `summary`, `created_at`, `updated_at`, relationship `messages` cascade delete-orphan).
  - `app/db/model/conversation/message.py`: Model `Message` (`id`, `conversation_id` FK Conversation.id, `role`, `content`, `metadata_json`, `created_at`, relationship `conversation`).
  - `app/db/model/__init__.py`: Nạp toàn bộ models (`User`, `Job`, `AuditLog`, `OAuthConnection`, `Conversation`, `Message`) vào `Base.metadata`.
- **Conversation & Message Repositories (Tenant Isolation)**:
  - `app/db/repository/conversation/conversation_repo.py`: CRUD cuộc trò chuyện, phân trang cursor (`updated_at desc, id desc`), cập nhật tiêu đề, xóa cascade, đảm bảo 100% Tenant Isolation giữa các user.
  - `app/db/repository/conversation/message_repo.py`: Thêm tin nhắn, phân trang tin nhắn, hàm `get_recent_messages` tự động đảo ngược dòng thời gian (`reversed`) chuyển đổi sang danh sách LangChain `[HumanMessage, AIMessage, ToolMessage]` chuẩn xác để nạp vào StateGraph LLM context.
- **FastAPI Repository Dependency Providers**:
  - `app/api/deps.py`: Bổ sung `get_conversation_repo`, `get_message_repo`, `get_user_repo` dùng chung một `AsyncSession` (`get_db`) trong request scope, tránh mở nhiều kết nối DB lặp lại; bổ sung `get_optional_current_user`.
- **Conversation RESTful API**:
  - `app/api/schema/conversation_schema.py`: Pydantic schemas strongly-typed (`ConversationItem`, `MessageItem`, `CreateConversationRequest/Response`, `UpdateTitleRequest/Response`, `ListConversationResponse`, `GetDetailConversationResponse`, `AddMessageRequest/Response`).
  - `app/api/conversation_router.py`: Đầy đủ RESTful endpoints (`GET /api/conversations`, `POST /api/conversations`, `GET /api/conversations/{id}`, `PATCH /api/conversations/{id}`, `DELETE /api/conversations/{id}`, `POST /api/conversations/{id}/messages`), bảo vệ chặt chẽ bởi JWT `get_current_user`.
  - `app/main.py`: Đăng ký `conversation_router`.
- **Testing**:
  - `test/test_conversation.py`: 4 bài test bao phủ toàn diện tạo conversation, phân trang cursor, đổi tên, thêm tin nhắn, lấy lịch sử đúng thứ tự thời gian, và Tenant Isolation (User B không thể đọc, sửa, thêm tin nhắn, hoặc xoá của User A).
  - `test/agents/test_question_api.py`: Bổ sung các bài test kiểm tra injection `config` (db, user_repo, user_id, api_key, user) vào `question_agent.ainvoke` và `orchestration_agent.ainvoke`.

### Changed
- **LangGraph RunnableConfig Refactor (Question Agent & Orchestration)**:
  - Loại bỏ hoàn toàn `QuestionAgentContext` khỏi State, chuyển sang chuẩn `RunnableConfig` (`config={"configurable": {"user_id": ..., "api_key": ..., "db": ..., "user_repo": ..., "user": ...}}`).
  - `QuestionAgentState` trở thành Pure Data (100% serializable), loại bỏ trường `_context: Any` để sẵn sàng cho LangGraph Checkpointer / persistence.
  - Cập nhật `_execute_one` và `ainvoke` trong [question_agent.py](file:///d:/personal_project/assitant_app/app/agent/question_agent/question_agent.py) và [orchestration_agent.py](file:///d:/personal_project/assitant_app/app/agent/orchestration_agent.py) đọc từ `config.get("configurable", {})` kèm fallback tương thích ngược cho các test/caller cũ.
  - `UserInput` trong [user_input.py](file:///d:/personal_project/assitant_app/app/api/schema/user_input.py): Chuyển `conversation_id` thành `Optional[str] = None` và `api_key` có default để tương thích ngược.

### Fixed
- Sửa lỗi ngoại khóa `AuditLog.user_id` tham chiếu sai `users.UserID` thành `User.UserID` trong [auditlog.py](file:///d:/personal_project/assitant_app/app/db/model/auditlog.py).
- Sửa lỗi cú pháp `db = ` còn dở dang và hàm async `get_routing_details` trong [discovery_tool.py](file:///d:/personal_project/assitant_app/app/tool/implementation/discovery_tool.py).
- Sửa lỗi cú pháp `is not result` trong [conversation_router.py](file:///d:/personal_project/assitant_app/app/api/conversation_router.py).
- Sửa lỗi import shadowing `app` trong `test/conftest.py`.

---

## [v1.6.0] - 2026-10-18 - Phase 3: MCP Reorganization, Question Agent Rewrite & Search Tool Mechanism

### Added
- **Search Tool & Dynamic Discovery**:
  - `app/tool/implementation/discovery_tool.py`: `SemanticRouter` định tuyến phân cấp 2 tầng (Server routing + Tool routing) bằng TF-IDF vectorizer và Cosine similarity.
  - `app/tool/registry/tool_registry.py`: Xuất `discovery_tool` và `SemanticRouter` cho các agent.
  - Tự động nạp động các `ToolDefinition` vào `QuestionAgent.available_tools` khi chạy `discovery_tool`.
- **Question Agent Pipeline Rewrite**:
  - `app/agent/question_agent/question_agent.py`: Phân loại đa intent (`question_generation`, `edit_question`, `Q&A`), hỗ trợ fallback LLM pool cho intent classifier.
  - `app/agent/question_agent/prompt.py`: Prompt lập kế hoạch Bloom Taxonomy tích hợp ngữ cảnh `user_clarification` từ node `ask_user` và `available_tools`.
  - Hỗ trợ đầy đủ luồng interrupt làm rõ thông tin từ người dùng (`_ask_user`) và định tuyến phục hồi lỗi `recovery:hard_fail:` / `recovery:ask_user:`.
- **Testing**:
  - `test/agents/test_question_agent_pipeline.py`: Viết lại toàn bộ 21 bài test bao phủ SemanticRouter, Dynamic Tool Discovery, Fallback LLM, Atomic Task execution, Observe judge, và E2E pipeline (100% passed).

---

## [v1.5.0] - 2026-10-10 - Phase 2: Notion OAuth Integration & Encrypted Token Storage

### Added
- **Notion OAuth Endpoints**:
  - `GET /auth/notion/connect`: Khởi tạo luồng OAuth, sinh CSRF state và chuyển hướng sang Notion.
  - `GET /auth/notion/callback`: Tiếp nhận authorization code, xác thực CSRF state, trao đổi lấy token.
  - `POST /auth/notion/disconnect`: Hủy liên kết workspace Notion của người dùng hiện tại.
  - `GET /auth/notion/status`: Kiểm tra trạng thái liên kết và thông tin workspace Notion.
- **Security & Token Encryption**:
  - `app/core/encryption.py`: Mã hóa token Notion đối xứng có xác thực bằng Fernet (AES-128-CBC + HMAC-SHA256).
  - `app/core/oauth_state_store.py`: Quản lý CSRF state với TTL 10 phút qua Redis (kèm in-memory fallback) và cơ chế single-use (`consume_state`).
- **Database Model & Repo**:
  - `app/db/model/oauth_connection.py`: Model `OAuthConnection` ràng buộc `UniqueConstraint("user_id", "provider")`.
  - `app/db/repository/oauth_connection_repository.py`: Repo xử lý upsert connection an toàn, không sinh duplicate.
- **Testing**:
  - `test/auth/test_notion_oauth.py`: 10 bài test bao phủ toàn bộ luồng OAuth, mã hóa token và cách ly tenant.

---

## [v1.0.0] - 2026-10-03 - Phase 1: User Identity Layer

### Added
- **Authentication Endpoints**:
  - `POST /auth/register`: Đăng ký tài khoản người dùng với email & mật khẩu, trả về JWT access token.
  - `POST /auth/login`: Xác thực đăng nhập an toàn, trả về JWT access token.
  - `GET /auth/me`: Endpoint bảo vệ lấy thông tin profile của người dùng hiện tại từ Bearer token.
- **Security & Core Layer**:
  - `app/core/security.py`: Hàm băm và xác thực mật khẩu bằng `bcrypt`, hàm tạo và giải mã JWT token (`PyJWT`).
  - `app/api/deps.py`: FastAPI dependencies `get_db` và `get_current_user` trích xuất `user_id` từ header `Authorization: Bearer <token>`.
  - `app/api/schema/auth.py`: Pydantic request/response schemas (`UserRegisterRequest`, `UserLoginRequest`, `TokenResponse`, `UserResponse`).
- **Database & Repository**:
  - `app/db/repository/user_repo.py`: Mở rộng `UserRepository` với các phương thức `get_by_id`, `get_by_email`, `create_user`.
- **Testing**:
  - `test/auth/test_auth.py`: 10 bài test unit & integration bao phủ toàn bộ 5 tiêu chí Checkpoint của Phase 1.

### Security
- Mật khẩu người dùng được băm bằng `bcrypt` với muối ngẫu nhiên (salt), không lưu plaintext.
- Thông báo lỗi đăng nhập chung (`Email hoặc mật khẩu không chính xác`) chống User Enumeration attack.
- Phản hồi Pydantic schema `UserResponse` tuyệt đối không chứa trường `password` hay `password_hash`.
- Cấu hình khóa bí mật `JWT_SECRET_KEY` tập trung tại `app/core/config.py`.
