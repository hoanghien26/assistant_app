# BÁO CÁO TRẠNG THÁI DỰ ÁN (PROJECT STATUS REPORT)

**Tên dự án:** Assistant App Architecture & Worker Orchestration Framework  
**Phiên bản hiện tại:** v1.10.0  
**Môi trường hoạt động chính:** Conda (`D:\personal_project\envs\generation_question`)  
**Ngày cập nhật:** 17/11/2026  
**Trạng thái chung:** 🟢 **STABLE / RERANK ORCHESTRATOR REDESIGNED — MULTI-CONCURRENCY & DEEP RECOVERY (PHASE 6)**

---

## 1. SƠ ĐỒ KIẾN TRÚC TOÀN HỆ THỐNG (SYSTEM ARCHITECTURE MAP)

```mermaid
flowchart TD
    Client([Client App / Frontend / API Caller]) <-->|WebSocket Connection| WS_Mgr[WebSocket Manager]
    Client -->|HTTP POST /auth/register, /login, /me| AuthRouter[Auth Router (JWT / bcrypt)]
    Client -->|HTTP GET, POST, PATCH, DELETE /api/conversations| ConvRouter[Conversation Router]
    Client -->|HTTP POST /api/jobs| JobRouter[Job Router (Celery Queue)]
    Client -->|HTTP POST /api/question/execute| QRouter[Question API Router]
    Client -->|HTTP POST /api/question/orchestrate| OrchRouter[Orchestration Gateway]
    
    AuthRouter -->|AsyncSession / Password Hash| AsyncDB[(Async SQLAlchemy / PostgreSQL)]
    AuthRouter -->|Issue Bearer Token| Security[Security Core (JWT HS256)]
    
    ConvRouter & QRouter & OrchRouter & JobRouter -.->|get_current_user Deps| Security
    ConvRouter -->|ConversationRepo & MessageRepo| AsyncDB
    ConvRouter -.->|Inject Recent Messages History| OrchRouter
    
    JobRouter -->|1. Create Job PENDING| AsyncDB
    JobRouter -->|2. Dispatch Task| Celery[Celery Task Queue]
    
    Celery -->|3. Fetch & Update Status PROCESSING| AsyncDB
    Celery -->|4. Invoke Decision Graph| OrchAgent[Orchestration Agent StateGraph]
    OrchRouter --> OrchAgent
    
    OrchAgent -->|5. Structured Route| LLMFactory[LLM Factory Provider]
    LLMFactory -->|Google / XAI Provider| LLM[Generative AI Models]
    
    OrchAgent -->|6. Route Decision + RunnableConfig| QA[Question Agent StateGraph]
    QRouter --> QA
    
    subgraph QuestionAgentPipeline [Question Agent Pipeline & Dynamic Tool Discovery]
        Classify[Classify Intent & Fallback Pool] --> Plan[Planning Atomic Tasks]
        Plan --> FanOut[Fan-out Execution]
        FanOut --> Recovery[RecoveryManager & CircuitBreaker]
        Recovery --> ToolDisp[Tool Dispatcher 6-Step]
        ToolDisp --> DiscTool[Search Tool / SemanticRouter]
        DiscTool -.->|Dynamic register tools| Plan
        ToolDisp --> MCPServer[Notion MCP Server / External MCPs]
        ToolDisp --> Obs[Observe & Judge LLM]
        Obs -->|Interrupt if needed| AskUser[Ask User Node]
        Obs --> FinalAns[Final Output Synthesis]
    end
    
    QA --> QuestionAgentPipeline
    QuestionAgentPipeline -->|7. Return Final State| OrchAgent
    OrchAgent -->|8. Update Status COMPLETED| AsyncDB
    Celery -->|9. Publish Message| Redis[(Redis Pub/Sub Channel)]
    
    Redis -->|10. Listen Event| RedisListener[Redis Listener]
    RedisListener -->|11. Push Event to Client| WS_Mgr
```

---

## 2. TRẠNG THÁI TIẾN ĐỘ CÁC COMPONENT (COMPONENT PROGRESS MATRIX)

| Component | Vị trí Source Code | Trạng Thái | Mô Tả Chức Năng |
| :--- | :--- | :---: | :--- |
| **Config Management** | [config.py](file:///d:/personal_project/assitant_app/app/core/config.py) | 🟢 Complete | Quản lý biến môi trường (`GOOGLE_API_KEY`, `XAI_API_KEY`, `REDIS_URL`, `DATABASE_URL`, `JWT_SECRET_KEY`, `NOTION_OAUTH_CLIENT_ID`, `NOTION_TOKEN_ENCRYPTION_KEY`) bằng `pydantic-settings`. |
| **Security & JWT Core** | [security.py](file:///d:/personal_project/assitant_app/app/core/security.py) | 🟢 Complete | Băm & xác minh mật khẩu bằng `bcrypt`, cấp phát & giải mã `JWT` (HS256, 7 ngày TTL). |
| **Token Encryption (Fernet)** | [encryption.py](file:///d:/personal_project/assitant_app/app/core/encryption.py) | 🟢 Complete | Mã hóa đối xứng có xác thực (Authenticated Encryption AES-128-CBC + HMAC-SHA256) cho token Notion, chống giả mạo và không log token. |
| **OAuth State Store** | [oauth_state_store.py](file:///d:/personal_project/assitant_app/app/core/oauth_state_store.py) | 🟢 Complete | Quản lý OAuth CSRF state có thời hạn (TTL 10 phút) qua Redis (kèm fallback in-memory), cơ chế `consume` 1 lần chống Replay Attack. |
| **User Identity Schemas** | [auth.py](file:///d:/personal_project/a| **User Repository (Async)** | [user_repo.py](file:///d:/personal_project/assitant_app/app/db/repository/user_repo.py) | 🟢 Complete | Xử lý CRUD người dùng thuần bất đồng bộ (`create_user`, `get_by_id`, `get_by_email`, `update_user`) qua `AsyncSession`. |
| **Conversation & Message Models** | [conversation.py](file:///d:/personal_project/assitant_app/app/db/model/conversation/conversation.py) / [message.py](file:///d:/personal_project/assitant_app/app/db/model/conversation/message.py) | 🟢 Complete | Models `Conversation` và `Message` (UUID PK, ForeignKey cascade delete, indexed, metadata JSON). |
| **Conversation Repositories** | [conversation_repo.py](file:///d:/personal_project/assitant_app/app/db/repository/conversation/conversation_repo.py) / [message_repo.py](file:///d:/personal_project/assitant_app/app/db/repository/conversation/message_repo.py) | 🟢 Complete | `ConversationRepository` và `MessageRepository` hỗ trợ phân trang cursor, cách ly tenant, và chuyển đổi tin nhắn sang LangChain BaseMessage đảo ngược trật tự thời gian. |
| **Conversation Schemas & Router** | [conversation_schema.py](file:///d:/personal_project/assitant_app/app/api/schema/conversation_schema.py) / [conversation_router.py](file:///d:/personal_project/assitant_app/app/api/conversation_router.py) | 🟢 Complete | Pydantic Schemas và RESTful API (`GET`, `POST`, `PATCH`, `DELETE` conversations & messages) bảo vệ bởi JWT `get_current_user`. |
| **OAuth Connection Model & Repo** | [oauth_connection.py](file:///d:/personal_project/assitant_app/app/db/model/oauth_connection.py) / [oauth_connection_repository.py](file:///d:/personal_project/assitant_app/app/db/repository/oauth_connection_repository.py) | 🟢 Complete | Model `OAuthConnection` ràng buộc `UniqueConstraint("user_id", "provider")`, lưu token mã hóa và thông tin workspace; Repo xử lý upsert không tạo duplicate. |
| **Notion OAuth Service & Router** | [oauth_services.py](file:///d:/personal_project/assitant_app/app/services/oauth_services.py) / [notion_oauth_router.py](file:///d:/personal_project/assitant_app/app/api/notion_oauth_router.py) | 🟢 Complete | Các endpoint `/auth/notion/connect`, `/callback`, `/disconnect`, `/status`, trao đổi code lấy token, mã hóa trước khi lưu và bảo vệ tenant isolation. |
| **Async DB Session & Deps** | [session.py](file:///d:/personal_project/assitant_app/app/db/session.py) / [deps.py](file:///d:/personal_project/assitant_app/app/api/deps.py) | 🟢 Complete | Connection pool `AsyncEngine`, dependencies: `get_db`, `get_current_user`, `get_optional_current_user`, `get_conversation_repo`, `get_message_repo`, `get_user_repo` (Request-scoped, tránh reconnect lặp lại). |
| **Authentication Router** | [auth_router.py](file:///d:/personal_project/assitant_app/app/api/auth_router.py) | 🟢 Complete | Các API routes `/auth/register`, `/auth/login`, `/auth/me` phục vụ định danh người dùng. |
| **Model Management Hub** | [app/models/](file:///d:/personal_project/assitant_app/app/models/) | 🟢 Complete | Trung tâm quản lý toàn bộ mô hình: Facade API, Lazy Singleton LLM router, Concurrency-safe Embeddings, Reranker RRF & GPU VRAM lifecycle. |
| **LLM Factory & Providers** | [llm/](file:///d:/personal_project/assitant_app/app/models/llm/) | 🟢 Complete | `BaseLLMProvider`, `GoogleProvider`, `XAIProvider`, `LLMFactory`, `LLMFallbackChain`, `_LazyLLMRouter` giải quyết triệt để race-condition và singleton import-time. |
| **Embeddings Hub** | [embedding/](file:///d:/personal_project/assitant_app/app/models/embedding/) | 🟢 Complete | Strategy Pattern + Factory + Registry, `create_safe` và `get_or_create` có khóa phân tầng đa người dùng chống thundering herd. |
| **Reranker Hub** | [reranker/](file:///d:/personal_project/assitant_app/app/models/reranker/) | 🟢 Complete | `RerankingService`, `CrossEncoderStrategy`, `HFSequenceClassifierStrategy`, `RerankingFactory`, `RerankingRegistry`, `RerankOrchestrtor` tích hợp RRF và ModelRecovery. |
| **GPU & Memory Management** | [gpu/](file:///d:/personal_project/assitant_app/app/models/gpu/) | 🟢 Complete | `GPUModelRegistry` (thread-safe, `use_model` context manager), `CompositeMemoryProbe`, `ModelUnloaderRegistry`, `evict_models`. |
| **State Manager** | [state_manager.py](file:///d:/personal_project/assitant_app/app/orchestration/state_manager.py) | 🟢 Complete | Quản lý `GlobalChatbotState` và `QuestionAgentState` (Pure Data 100% serializable, loại bỏ `_context`), định nghĩa `UserConfigurable`. |
| **Recovery System (Core)** | [app/core/recovery/](file:///d:/personal_project/assitant_app/app/core/recovery/) | 🟢 Complete | Kiến trúc mô-đun hóa: `errors.py`, `error_classifier.py`, `agent_recovery/`, `model_recovery/`, bridge `orchestration/recovery.py` tương thích ngược 100%. |
| **Document & Chunk Repositories** | [documents/](file:///d:/personal_project/assitant_app/app/db/repository/documents/) | 🟢 Complete | `DocumentRepository` và `DocumentChunkRepository` có Multi-Tenant Isolation, eager loading `selectinload`, bulk create và cursor pagination. |
| **Tool Registry & Dispatcher** | [registry.py](file:///d:/personal_project/assitant_app/app/tool/registry/registry.py) / [tool_registry.py](file:///d:/personal_project/assitant_app/app/tool/registry/tool_registry.py) | 🟢 Complete | Pipeline 6 bước: Validate Schema -> Auth -> Scope Check -> Rate Limit -> Audit Log -> Execution. |
| **Search Tool (Semantic Router)** | [discovery_tool.py](file:///d:/personal_project/assitant_app/app/tool/implementation/discovery_tool.py) | 🟢 Complete | Hierarchical Semantic Routing 2 tầng (Server + Tool) qua TF-IDF & Cosine Similarity, nạp động tools vào agent. |
| **Notion MCP Server** | [notion_service.js](file:///d:/personal_project/assitant_app/mcp_server/notion/src/services/notion_service.js) | 🟢 Complete | Server độc lập chuẩn MCP cung cấp `notion_connect`, `notion_search`, `notion_read`, `notion_write`. |
| **Question Agent** | [question_agent.py](file:///d:/personal_project/assitant_app/app/agent/question_agent/question_agent.py) / [prompt.py](file:///d:/personal_project/assitant_app/app/agent/question_agent/prompt.py) | 🟢 Complete | StateGraph sinh câu hỏi đa intent, tích hợp dynamic search tool discovery, fallback LLM pool, atomic task execution, observe judge; hỗ trợ chuẩn `RunnableConfig` (`configurable`). |
| **Orchestration Agent** | [orchestration_agent.py](file:///d:/personal_project/assitant_app/app/agent/orchestration_agent.py) | 🟢 Complete | Điều phối thông minh đa luồng, tích hợp sâu với `QuestionAgent` pipeline và chuyển tiếp `config: RunnableConfig`. |
| **FastAPI Gateway & Routers** | [main.py](file:///d:/personal_project/assitant_app/app/main.py) | 🟢 Complete | Tích hợp các routers: `auth_router`, `notion_oauth_router`, `conversation_router`, `question_router`, `job_router`. |
| **Celery Worker & Tasks** | [tasks.py](file:///d:/personal_project/assitant_app/app/worker/tasks.py) | 🟢 Complete | Xử lý bất đồng bộ, kết nối Orchestration Agent và lưu trữ kết quả DB. |
| **Job Repository** | [job_repo.py](file:///d:/personal_project/assitant_app/app/db/repository/job_repo.py) | 🟢 Complete | Thao tác ghi/cập nhật trạng thái `Job` (`PENDING`, `PROCESSING`, `COMPLETED`, `FAILED`). |
| **Redis Pub/Sub & WebSocket** | [redis_listener.py](file:///d:/personal_project/assitant_app/app/core/redis_listener.py) | 🟢 Complete | Lắng nghe kênh `job_notifications` và broadcast tới WebSocket client. |

---

## 3. CHỈ SỐ CHẤT LƯỢNG VÀ KIỂM THỬ (QUALITY ASSURANCE METRICS)

- **Tổng số Test Cases**: **101+ Test Cases** (Trong đó **58 test cases active trong core suite 100% Passed**).
- **Cấu trúc thư mục Test chuẩn hóa theo Domain**:
  - `test/conftest.py`: Fixtures Async DB Engine, Session, và AsyncClient dùng chung toàn hệ thống, tự động nạp toàn bộ models vào `Base.metadata`.
  - `test/test_conversation.py`: **4 test cases (100% Passed)**
    - Tạo cuộc trò chuyện, tự động sinh tiêu đề từ câu đầu tiên.
    - Phân trang danh sách hội thoại theo cursor (`limit`, `next_cursor`, `has_more`).
    - Đổi tên tiêu đề, thêm tin nhắn `user` & `assistant`, lấy chi tiết lịch sử tin nhắn.
    - **Tenant Isolation**: User B hoàn toàn không thể xem, sửa, gửi tin nhắn hay xóa conversation của User A.
    - `get_recent_messages` tự động chuyển đổi tin nhắn trong DB sang danh sách LangChain `BaseMessage` đúng trật tự thời gian (cũ đến mới).
  - `test/auth/`: **20 test cases (100% Passed)**
    - `test_auth.py` (10 tests): Phase 1 User Identity, bcrypt hashing, JWT Bearer Token, `/register`, `/login`, `/me`, 401 checks.
    - `test_notion_oauth.py` (10 tests): Phase 2 Notion OAuth, Fernet encryption, OAuth State Store, Upsert no duplicate, Disconnect, Tenant Isolation.
  - `test/agents/`: **34 test cases (100% Passed)**
    - `test_orchestration_agent.py` (5 tests): LLM Factory, Router Class, Routes.
    - `test_question_agent_pipeline.py` (21 tests): SemanticRouter hierarchical search, Dynamic Discovery tool execution, Bloom taxonomy question generation, fallback LLM pool, atomic task execution, observe judge, ask_user interrupt, hard/soft fail routing, synthesis.
    - `test_question_agent_integration.py` (2 tests): Handover & Error handling giữa Orchestration Agent và Question Agent.
    - `test_question_api.py` (6 tests): Health check, API Execute, API Orchestrate, RunnableConfig injection (`db`, `user_repo`, `user_id`, `api_key`, `user`), JWT auth override, error handling.
  - `test/models/`: **35 test cases (100% Passed)**
    - `test_embedding_concurrency.py` (2 tests): Concurrent `get_or_create` thundering herd mitigation, `create_safe` lock.
    - `test_gpu_registry.py` (3 tests): Thread-safety với 5 workers ghi đồng thời, `use_model` context manager (`ref_count`), `try_acquire_for_evict`.
    - `test_llm_factory.py` (2 tests): Lazy singleton `LLM_ROUTER`, `LLMFallbackChain`, unsupported provider check.
    - `test_model_unloader_registry.py` (2 tests): Lifecycle register, evict, dict-like interface của `ModelUnloaderRegistry`.
    - `test_rerank_orchestrator.py` (26 tests): `_create_fallback` (priority/cost/RRF), backend type classification, local semaphore serialization & parallelism, API rate-limit, lazy load thread-safety, fallback chain, RecoveryContext batch_size, evict_fn passthrough.
  - `test/orchestration/`: **15 test cases (100% Passed)**
    - `test_recovery.py` (12 tests): ErrorClassifier, RetryPolicy, RecoveryPolicy, CircuitBreaker, RecoveryManager Facade.
    - `test_pipeline.py` (3 tests): CLI/Pipeline Orchestration, Language, Question Agent mock.
  - `test/tasks/`: **10 test cases (100% Passed)**
    - `test_job_repo.py` (4 tests), `test_job_router.py` (1 test), `test_redis_websocket.py` (2 tests), `test_worker_tasks.py` (2 tests), `test_worker_orchestration_pipeline.py` (1 test).
- **Tài liệu quyết định thiết kế**: [docs/DESIGN.md](file:///d:/personal_project/assitant_app/docs/DESIGN.md).
- **Tài liệu đặc tả kiến trúc doanh nghiệp**: [docs/system_architecture_specification.md](file:///d:/personal_project/assitant_app/docs/system_architecture_specification.md).
- **Đặc tả chi tiết Question Agent & Recovery**: [docs/question_agent_spec.md](file:///d:/personal_project/assitant_app/docs/question_agent_spec.md).
- **Kế hoạch triển khai Conversation**: [implemen_conversation.md](file:///d:/personal_project/assitant_app/implemen_conversation.md).
- **Môi trường Test chuẩn**: Conda active `D:\personal_project\envs\generation_question`.

---

## 4. QUẢN LÝ NỢ KỸ THUẬT & CÁC THÀNH PHẦN TẠM THỜI BYPASS (TECHNICAL DEBT & BYPASS NOTES)

> [!NOTE]
> 1. **Message Queue (Celery/RabbitMQ/Redis Queue)**: Tạm thời bypass đối với các thao tác sinh câu hỏi tương tác trực tiếp (`/api/question/execute`). Các worker task vẫn hoàn toàn tương thích khi cần chạy batch jobs.
> 2. **Knowledge Base (Vector DB / ChromaDB / FAISS)**: Tạm thời bypass, ưu tiên nguồn tri thức từ Notion MCP tools và synthesis context.
> 3. **Database Session Async**: Toàn bộ hệ thống (`deps.py`, `user_repo.py`, `conversation_repo.py`, `message_repo.py`, `oauth_connection_repository.py`) sử dụng thuần `AsyncSession` từ `app.db.session`. Tránh tuyệt đối sync DB calls trong các API request lifecycle.
> 4. **Bảo mật Token**: Tuyệt đối không log Notion token ở bất kỳ môi trường nào và không trả token về phía Client.
> 5. **Tenant Isolation**: Bắt buộc mọi truy vấn conversation và message phải lọc qua `user_id` xác thực từ JWT token (`current_user.UserID`).

---

## 5. LỘ TRÌNH PHÁT TRIỂN TIẾP THEO (NEXT MILESTONES ROADMAP)

### Multi-tenant Notion Agent & Conversation Integration
- [x] **PHASE 1: User Identity Layer**:
  - [x] Băm mật khẩu an toàn với bcrypt.
  - [x] Stateless JWT authentication (HS256).
  - [x] Triển khai Async Database Session (`AsyncSession`) và `UserRepository`.
  - [x] Endpoints `/auth/register`, `/auth/login`, `/auth/me`.
  - [x] Dependency `get_current_user` trích xuất `user_id` cho toàn bộ hệ thống API.
- [x] **PHASE 2: Notion OAuth Integration**:
  - [x] Thiết kế model `OAuthConnection` với ràng buộc `UniqueConstraint("user_id", "provider")`.
  - [x] Mã hóa `access_token` bằng Fernet (`cryptography.fernet`) trước khi lưu database.
  - [x] Quản lý `state` CSRF có TTL 10 phút qua Redis (kèm fallback in-memory) và cơ chế single-use.
  - [x] Endpoints: `GET /auth/notion/connect`, `GET /auth/notion/callback`, `POST /auth/notion/disconnect`, `GET /auth/notion/status`.
- [x] **PHASE 3: MCP Reorganization, Question Agent Rewrite & Search Tool**:
  - [x] Triển khai SemanticRouter định tuyến phân cấp (Server + Tool).
  - [x] Cơ chế Discovery Tool nạp động công cụ vào QuestionAgent.
  - [x] Viết lại QuestionAgent pipeline hỗ trợ đa intent, fallback LLM pool, atomic task execution, observe judge.
- [x] **PHASE 4: Conversation & Chat History Module & LangGraph RunnableConfig**:
  - [x] Thiết kế models `Conversation` và `Message` (UUID PK, ForeignKey cascade delete, indexes).
  - [x] Triển khai `ConversationRepository` và `MessageRepository` hỗ trợ phân trang cursor và bảo đảm Tenant Isolation.
  - [x] Tự động nạp lịch sử tin nhắn chuyển đổi sang `[HumanMessage, AIMessage, ToolMessage]` đảo ngược trật tự thời gian chuẩn cho LLM context.
  - [x] Chuẩn hóa FastAPI Dependencies: `get_conversation_repo`, `get_message_repo`, `get_user_repo` dùng chung 1 request session.
  - [x] Chuyển đổi `QuestionAgentContext` sang `RunnableConfig` (`configurable`), làm sạch `QuestionAgentState` thành Pure Data 100% serializable.
  - [x] Viết bộ test `test/test_conversation.py` và cập nhật `test_question_api.py`.
- [ ] **PHASE 5: Tích hợp Lịch sử Conversation vào Orchestration & Question Agent Endpoints**:
  - [ ] Nạp tự động `get_recent_messages` từ `conversation_id` vào `state["messages"]` khi gọi chat.
  - [ ] Tự động ghi lại tin nhắn người dùng và phản hồi của Agent vào bảng `Message`.
- [ ] **PHASE 6: Self-hosted Notion MCP Server & Advanced Tool Execution**:
  - [ ] Đóng gói và chạy Notion MCP Server độc lập (`@notionhq/notion-mcp-server` qua HTTP mode).
  - [ ] Dynamic token injection cho Tool Dispatcher dựa trên `user_id` của request.
  - [ ] Kiểm thử cô lập dữ liệu: 2 user khác Notion workspace không thể đọc/ghi chéo dữ liệu của nhau.
  - [ ] Rate limiting và audit logging theo từng tenant.

### Mở rộng khác
- [ ] **Kích hoạt Module Knowledge Base**: Tích hợp Vector Database (ChromaDB / Qdrant) cho phương thức `method="knowledge"` và `method="notion-knowledge"`.
- [ ] **Mở rộng LanguageAgent**: Triển khai logic dịch thuật và tối ưu ngôn ngữ tương tự QuestionAgent.
- [ ] **Frontend Web App / Dashboard**: Xây dựng UI Next.js / Vite theo dõi tiến độ Job, chat tương tác trực tiếp với QuestionAgent và quản trị Notion workspace cá nhân.

