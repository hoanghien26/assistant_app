# TÀI LIỆU ĐẶC TẢ KIẾN TRÚC & TOÀN BỘ LUỒNG HOẠT ĐỘNG HỆ THỐNG
## (ENTERPRISE SYSTEM ARCHITECTURE & WORKFLOW SPECIFICATION)

---

| **Thông tin tài liệu** | **Chi tiết** |
| :--- | :--- |
| **Dự án** | Assistant App - Multi-Agent Orchestration & Worker Framework |
| **Mã tài liệu** | `DOC-SYS-ARCH-2026-v1.9` |
| **Phiên bản** | `v1.9.0 (Enterprise Centralized Model Hub Release)` |
| **Ngày ban hành** | `17/11/2026` |
| **Trạng thái** | 🟢 **APPROVED / SYSTEM MEMORY BASELINE** |
| **Môi trường chuẩn** | Conda (`D:\personal_project\envs\generation_question`) |
| **Mục đích** | Làm cơ sở tri thức (Memory Base) cho AI Agent và tài liệu quy chuẩn cho Developers vận hành, bảo trì và mở rộng hệ thống. |

---

## MỤC LỤC
1. [TỔNG QUAN HỆ THỐNG (EXECUTIVE SUMMARY)](#1-tổng-quan-hệ-thống-executive-summary)
2. [KIẾN TRÚC TỔNG THỂ HỆ THỐNG (SYSTEM ARCHITECTURE)](#2-kiến-trúc-tổng-thể-hệ-thống-system-architecture)
3. [MÔ HÌNH DỮ LIỆU & QUẢN LÝ TRẠNG THÁI (DATA CONTRACTS & STATE MANAGEMENT)](#3-mô-hình-dữ-liệu--quản-lý-trạng-thái-data-contracts--state-management)
   - 3.1. [GlobalChatbotState](#31-globalchatbotstate-quản-lý-trạng-thái-toàn-cục)
   - 3.2. [QuestionAgentState (Pure Data State)](#32-questionagentstate-quản-lý-trạng-thái-chi-tiết-question-agent)
   - 3.3. [TaskDetail, ToolCall, ToolResult](#33-chi-tiết-tác-vụ--công-cụ-taskdetail-toolcall-toolresult)
   - 3.4. [Cơ chế RunnableConfig & Runtime Dependency Injection](#34-cơ-chế-runnableconfig--runtime-dependency-injection)
4. [ĐẶC TẢ CHI TIẾT CÁC LUỒNG HOẠT ĐỘNG (END-TO-END WORKFLOWS)](#4-đặc-tả-chi-tiết-các-luồng-hoạt-động-end-to-end-workflows)
   - 4.1. [Luồng 1: Xử lý Tương tác Trực tiếp (Synchronous Real-time API)](#41-luồng-1-xử-lý-tương-tác-trực-tiếp-synchronous-real-time-api)
   - 4.2. [Luồng 2: Xử lý Bất đồng bộ Phân tán (Asynchronous Distributed Job via Celery & Redis)](#42-luồng-2-xử-lý-bất-đồng-bộ-phân-tán-asynchronous-distributed-job-via-celery--redis)
   - 4.3. [Luồng 3: Điều phối Đa Agent (Orchestration Agent Routing)](#43-luồng-3-điều-phối-đa-agent-orchestration-agent-routing)
   - 4.4. [Luồng 4: Pipeline Chi tiết của Question Agent](#44-luồng-4-pipeline-chi-tiết-của-question-agent)
   - 4.5. [Luồng 5: Pipeline 6 Bước của Tool Dispatcher](#45-luồng-5-pipeline-6-bước-của-tool-dispatcher)
   - 4.6. [Luồng 6: Hệ thống Phân loại Lỗi & Tự Phục hồi (Enterprise Core Recovery)](#46-luồng-6-hệ-thống-phân-loại-lỗi--tự-phục-hồi-enterprise-core-recovery)
   - 4.7. [Luồng 7: Quản lý Hội thoại & Lịch sử Chat (Conversation Lifecycle)](#47-luồng-7-quản-lý-hội-thoại--lịch-sử-chat-conversation-lifecycle)
   - 4.8. [Luồng 8: Xử lý & Phân đoạn Tài liệu Tri thức (Document Ingestion & RAG Pipeline)](#48-luồng-8-xử-lý--phân-đoạn-tài-liệu-tri-thức-document-ingestion--rag-pipeline)
   - 4.9. [Luồng 9: Hệ thống Hub Quản lý Mô hình Tập trung (Centralized Model Management Hub & Concurrency Safety)](#49-luồng-9-hệ-thống-hub-quản-lý-mô-hình-tập-trung-centralized-model-management-hub--concurrency-safety)
5. [CƠ SỞ DỮ LIỆU & MÔ HÌNH THỰC THỂ (DATABASE & ENTITY RELATIONSHIP)](#5-cơ-sở-dữ-liệu--mô-hình-thực-thể-database--entity-relationship)
6. [BẢO MẬT, XÁC THỰC & PHÂN QUYỀN (SECURITY & GOVERNANCE)](#6-bảo-mật-xác-thực--phân-quyền-security--governance)
7. [HƯỚNG DẪN DÀNH CHO AGENT VÀ DEVELOPER (RUNBOOK & BEST PRACTICES)](#7-hướng-dẫn-dành-cho-agent-và-developer-runbook--best-practices)
8. [QUẢN LÝ NỢ KỸ THUẬT & LỘ TRÌNH NÂNG CẤP (ROADMAP)](#8-quản-lý-nợ-kỹ-thuật--lộ-trình-nâng-cấp-roadmap)

---

## 1. TỔNG QUAN HỆ THỐNG (EXECUTIVE SUMMARY)

Hệ thống **Assistant App Architecture & Worker Orchestration Framework** là một nền tảng dịch vụ thông minh (Agentic AI Enterprise Platform) kết hợp giữa:
- **Kiến trúc Microservice & Event-Driven**: Phục vụ API đồng bộ thời gian thực và xử lý bất đồng bộ tải nặng qua Celery Task Queue, Redis Pub/Sub, và WebSocket.
- **Mạng lưới Agentic StateGraph (LangGraph)**: Điều phối đa tác tử thông minh dựa trên intent của người dùng (`OrchestrationAgent`), kết nối tới các Agent chuyên biệt (`QuestionAgent`, `LanguageAgent`).
- **Khung sinh câu hỏi chuẩn Sư phạm (Bloom's Taxonomy)**: Tự động trích xuất, phân tích tri thức và tạo lập câu hỏi đánh giá nhận thức từ Ghi nhớ đến Sáng tạo.
- **Hệ thống Phục hồi & Phòng thủ Lỗi Cốt lõi (`app.core.recovery`)**: Kiến trúc 5 tầng phân loại lỗi tự động, retry exponential backoff có jitter, tự làm mới token, fallback công cụ, ngắt mạch theo miền lỗi (`FailureDomain`), cô lập lỗi phần cứng/mô hình (`ModelError`, OOM, Dimension Mismatch), và ngắt tạm thời (`interrupt()`) khi thiếu dữ liệu.
- **RAG & Knowledge Processing Engine**: Pipeline phân tích tài liệu chuẩn hoá (`PyMuPDF4LLMParser`), phân đoạn cấu trúc Markdown (`MarkdownChunker`), lưu trữ phân cấp (`DocumentRepository`, `DocumentChunkRepository`), và tìm kiếm vector ngữ nghĩa kết hợp Reranker.
- **Chuẩn hóa Giao tiếp MCP (Model Context Protocol)**: Kết nối an toàn giữa Agent và các kho tài nguyên bên ngoài (như Notion Workspace API).

---

## 2. KIẾN TRÚC TỔNG THỂ HỆ THỐNG (SYSTEM ARCHITECTURE)

```mermaid
flowchart TD
    subgraph ClientTier [Client & Gateway Tier]
        ClientApp([Client / Frontend / External App])
        FastAPIGateway[FastAPI Gateway : app/main.py]
        WSManager[WebSocket Manager : app/core/websocket_manager.py]
    end

    subgraph AsyncTier [Asynchronous & Event Tier]
        CeleryWorker[Celery Worker Cluster : app/worker/tasks.py]
        RedisBroker[(Redis Broker & Pub/Sub : redis_listener.py)]
    end

    subgraph StorageTier [Database & Vector Tier]
        SQLDatabase[(SQLAlchemy Database : PostgreSQL / SQLite)]
        VectorDB[(Vector Store : Qdrant / Internal Index)]
    end

    subgraph CoreFoundationTier [Core Infrastructure & Recovery Tier]
        CoreRecovery[Core Recovery Engine : app/core/recovery/]
        ErrorsRegistry[Errors & Model Errors : errors.py, model_errors.py]
        Classifier[Error Classifier : error_classifier.py]
        AgentRecovery[Agent Recovery & Circuit Breaker : agent_recovery.py]
        EmbeddingsCore[Embeddings Engine : app/memory/embeddings/]
        RerankerCore[Reranker Engine : app/knowledge/reranker/]
    end

    subgraph AgenticTier [Agentic Orchestration & Execution Tier]
        OrchGraph[Orchestration Agent StateGraph : app/agent/orchestration_agent.py]
        LLMFactoryProv[LLM Factory : app/models/llm_factory.py]
        QuestionGraph[Question Agent StateGraph : app/agent/question_agent/question_agent.py]
        ToolPipeline[Tool Dispatcher 6-Step : app/tool/registry/registry.py]
        MCPServices[MCP Notion Client & Server : app/mcp/]
    end

    %% Client Interactions
    ClientApp <-->|WebSocket /api/jobs/ws/{id}| WSManager
    ClientApp -->|POST /api/jobs| FastAPIGateway
    ClientApp -->|POST /api/question/execute| FastAPIGateway
    ClientApp -->|POST /api/question/orchestrate| FastAPIGateway
    ClientApp -->|CRUD /api/conversations/*| FastAPIGateway
    ClientApp -->|GET /auth/notion/*| FastAPIGateway

    %% FastAPI Gateway routing
    FastAPIGateway -->|Create PENDING Job| SQLDatabase
    FastAPIGateway -->|Manage Conversations & Messages| SQLDatabase
    FastAPIGateway -->|Store/Verify OAuth Connections| SQLDatabase
    FastAPIGateway -->|Push Task| CeleryWorker
    FastAPIGateway -->|Direct Sync Execution| QuestionGraph
    FastAPIGateway -->|Direct Sync Orchestration| OrchGraph

    %% Celery Task execution
    CeleryWorker -->|Update Status: PROCESSING| SQLDatabase
    CeleryWorker -->|Execute Graph| OrchGraph
    CeleryWorker -->|Update Status: COMPLETED / FAILED| SQLDatabase
    CeleryWorker -->|Publish job_notifications| RedisBroker

    %% Redis to WebSocket
    RedisBroker -->|Listen Events| WSManager
    WSManager -->|Broadcast Realtime Message| ClientApp

    %% Orchestration & Agent Connections
    OrchGraph -->|Intent Classification| LLMFactoryProv
    OrchGraph -->|Handover Workflow (RunnableConfig)| QuestionGraph

    %% Question Agent & Core Foundation
    QuestionGraph -->|Protected Tool Call| CoreRecovery
    CoreRecovery --> AgentRecovery
    AgentRecovery --> Classifier
    Classifier --> ErrorsRegistry
    AgentRecovery --> ToolPipeline
    ToolPipeline -->|Audit Log & Repo Access| SQLDatabase
    ToolPipeline -->|Invoke Local / Knowledge Search| EmbeddingsCore
    ToolPipeline -->|Re-rank Search Results| RerankerCore
    ToolPipeline -->|Invoke Tool / MCP| MCPServices
```

---

## 3. MÔ HÌNH DỮ LIỆU & QUẢN LÝ TRẠNG THÁI (DATA CONTRACTS & STATE MANAGEMENT)

### 3.1 `GlobalChatbotState` (Quản lý Trạng thái Toàn cục)
Định nghĩa tại [state_manager.py](file:///d:/personal_project/assitant_app/app/orchestration/state_manager.py):

```python
class GlobalChatbotState(TypedDict):
    user_current_input: UserInput
    rewrite_current_input: Optional[str]
    current_intent: Optional[str]
    messages: Annotated[List[BaseMessage], add_messages]
    tasks: Dict[str, TaskDetail]
    extracted_info: Dict[str, Any]
    current_task_status: str
    next_agent: Optional[str]
    final_answer: str
```

### 3.2 `QuestionAgentState` (Pure Data State - 100% Serializable)
Được chuẩn hóa loại bỏ hoàn toàn các đối tượng non-serializable (`AsyncSession`, `Repository`, `Context`). Trạng thái đồ thị là **Pure Plain-Old-Data (POD)**:

```python
class QuestionAgentState(TypedDict):
    rewrite_current_input: str
    messages: Annotated[List[BaseMessage], add_messages]
    intent: Literal["question_generation", "edit_question", "Q&A"]
    method: Literal["notion", "knowledge", "notion-knowledge"]
    source_knowledge: Optional[List[str]]
    is_taskgraph: bool
    tasks: Annotated[List[TaskDetail], operator.add]
    pending_tasks: List[TaskDetail]
    tool_results: Annotated[List[ToolResult], operator.add]
    executed_task_ids: Annotated[List[str], operator.add]
    dropped_task_ids: Annotated[List[str], operator.add]
    iteration: int
    max_iterations: int
    max_retries: int
    error_count: int
    is_sufficient: bool
    final_answer: str
    user_answer: Optional[str]
```

### 3.3 Chi tiết Tác vụ & Công cụ (`TaskDetail`, `ToolCall`, `ToolResult`)
- `TaskDetail`: `task_id`, `task_description`, `status` (`pending`, `running`, `passed`, `failed`), `tools: List[ToolCall]`, `error_message`.
- `ToolCall`: `name` (tên công cụ), `parameters` (từ điển tham số).
- `ToolResult`: `task_id`, `tool_name`, `output` (kết quả thành công), `error` (chuỗi định danh lỗi).

### 3.4 Cơ chế `RunnableConfig` & Runtime Dependency Injection
Để tách biệt triệt để **Trạng thái Dữ liệu (State)** và **Ngữ cảnh Thực thi (Runtime Dependencies)**, hệ thống áp dụng cơ chế chuẩn của LangGraph: **`RunnableConfig`**:

```python
class UserConfigurable(TypedDict, total=False):
    user_id: str
    api_key: str
    db: Optional[AsyncSession]
    user: Optional[Any]
    user_repo: Optional[Any]
    audit_repo: Optional[Any]
```

- **Quy tắc vàng**: Không bao giờ truyền hàng tá Repository cụ thể (`DocumentRepo`, `ChunkRepo`, ...) vào `RunnableConfig` vì Agent không thể đoán trước runtime LLM sẽ gọi tool nào. Chỉ cần truyền gốc tài nguyên `db: AsyncSession` và `user_id`. Các tool khi được gọi sẽ tự khởi tạo hoặc giải quyết Repo theo cơ chế **Lazy Resolution / On-demand**.

---

## 4. ĐẶC TẢ CHI TIẾT CÁC LUỒNG HOẠT ĐỘNG (END-TO-END WORKFLOWS)

### 4.1. Luồng 1: Xử lý Tương tác Trực tiếp (Synchronous Real-time API)
Áp dụng cho các request thời gian thực qua REST API:
`POST /api/question/execute` $\rightarrow$ `QuestionAgent.ainvoke` $\rightarrow$ Classify $\rightarrow$ Planning $\rightarrow$ Parallel Execution (Fan-out qua `RecoveryManager`) $\rightarrow$ Observe Judge $\rightarrow$ Final Output $\rightarrow$ Phản hồi `QuestionAgentResponse`.

### 4.2. Luồng 2: Xử lý Bất đồng bộ Phân tán (Asynchronous Distributed Job via Celery & Redis)
`POST /api/jobs` $\rightarrow$ Lưu bản ghi `Job(PENDING)` $\rightarrow$ Celery Task $\rightarrow$ Cập nhật `PROCESSING` $\rightarrow$ Thực thi `OrchestrationAgent` $\rightarrow$ Cập nhật `COMPLETED` $\rightarrow$ Publish Redis Pub/Sub `job_notifications` $\rightarrow$ WebSocket Manager broadcast về Client.

### 4.3. Luồng 3: Điều phối Đa Agent (Orchestration Agent Routing)
`router_node` dùng LLM Router phân loại câu hỏi $\rightarrow$ Route decision:
- `question` $\rightarrow$ Kích hoạt SubGraph `QuestionAgent`.
- `language` $\rightarrow$ Kích hoạt `LanguageAgent`.
Kết quả được đồng bộ hóa về `GlobalChatbotState`.

### 4.4. Luồng 4: Pipeline Chi tiết của Question Agent
1. **Node 1 (`_classify_intent`)**: Xác định `intent` (`question_generation`, `edit_question`, `Q&A`) và `method` (`notion`, `knowledge`, `notion-knowledge`).
2. **Node 2 (`_planning`)**: Lập kế hoạch theo **Bloom's Taxonomy** (Remember, Understand, Apply, Analyze, Evaluate, Create).
3. **Node 3 (`_execute_one`)**: Chạy song song độc lập từng task qua `RecoveryManager`.
4. **Node 4 (`_observe`)**: LLM Judge thẩm định tính đầy đủ thông tin (`YES`/`NO`).
5. **Node 5 (`_ask_user`)**: Dừng tạm thời đồ thị bằng `interrupt()` khi gặp `AmbiguousError` hoặc thiếu dữ liệu.
6. **Node 6 (`_final_output`)**: Tổng hợp context, định dạng câu trả lời hoàn chỉnh bằng Tiếng Việt.

---

### 4.5. Luồng 5: Pipeline 6 Bước của Tool Dispatcher

Tại [registry.py](file:///d:/personal_project/assitant_app/app/tool/registry/registry.py), mọi lời gọi công cụ đều được bảo vệ nghiêm ngặt:

```mermaid
flowchart TD
    CallReq[Tool Call Request : tool_dispatcher.call] --> Step1[Bước 1: Validate Schema<br/>- required fields, types, constraints]
    Step1 --> Step2[Bước 2: Check Authentication<br/>- api_key, user_repo, fallback]
    Step2 --> Step3[Bước 3: Check Scopes<br/>- wildcard * hoặc scope cụ thể]
    Step3 --> Step4[Bước 4: Check Rate Limit<br/>- Sliding Window Bucket: 20 calls/60s]
    Step4 --> Step5[Bước 5: Audit Log Start<br/>- Tái sử dụng audit_repo đã inject hoặc lazy init 1 lần]
    Step5 --> Step6[Bước 6: Execute Tool<br/>- Local: inject db, user_id vào handler<br/>- MCP: gọi qua ClientManager / SessionGroup]
    Step6 --> ExecCheck{Thành công?}
    ExecCheck -->|Thành công| UpdateSuccess[audit_repo.update_audit_log status=success]
    ExecCheck -->|Lỗi / Timeout / AgentError| UpdateFail[audit_repo.update_audit_log status=failed & error]
    UpdateSuccess --> ReturnRes[Trả về result]
    UpdateFail --> WrapErr[Wrap vào ToolExecutionError & Throw về Recovery]
```

#### Tối ưu hóa Kiến trúc tại Step 5 & Step 6:
- **Lazy Audit Repository Injection**: `call()` nhận `audit_repo: Optional[AuditLogRepository] = None`. Nếu chưa truyền, khởi tạo duy nhất một lần:
  ```python
  if audit_repo is None and db is not None:
      audit_repo = AuditLogRepository(db)
  ```
  Biến `audit_repo` này được tái sử dụng cho cả Step 5 và toàn bộ các nhánh `except` của Step 6, triệt tiêu hoàn toàn việc khởi tạo lại 5-6 lần object thừa.
- **Context Injection cho Local Tools**: `_run_local` tự động chuyển tiếp `db: AsyncSession` và `user_id` vào `kwargs` của handler, cho phép các local tool (như `document_search`) tự truy cập database an toàn.

---

### 4.6. Luồng 6: Hệ thống Phân loại Lỗi & Tự Phục hồi (Enterprise Core Recovery)

Module phục hồi đã được chuẩn hoá toàn diện tại **[`app/core/recovery/`](file:///d:/personal_project/assitant_app/app/core/recovery/)** với backward-compatibility bridge tại [`app/orchestration/recovery.py`](file:///d:/personal_project/assitant_app/app/orchestration/recovery.py):

```text
app/core/recovery/
├── __init__.py                 # Public Facade xuất khẩu toàn bộ 39 symbols
├── errors.py                   # Canonical Registry: ErrorType, RecoveryAction, AgentError & Exceptions
├── error_classifier.py         # ErrorClassifier phân loại lỗi theo status, pattern, model OOM
├── agent_recovery/
│   ├── __init__.py
│   └── agent_recovery.py       # RetryPolicy, RecoveryPolicy, CircuitBreaker, RecoveryManager
└── model_recovery/
    ├── __init__.py
    └── model_errors.py         # ModelError hierarchy (Inference, Load, OOM, Dimension, Rerank)
```

```mermaid
flowchart LR
    Ex[Exception Thrown] --> EC[1. ErrorClassifier]
    EC -->|Classify| EType[ErrorType : Agent / Model / System]
    EType --> RP[2. RecoveryPolicy]
    RP -->|Query Should Retry?| RetryPol[3. RetryPolicy]
    RP -->|Record Failure?| CB[4. CircuitBreaker]
    CB -->|Action Decision| RM[5. RecoveryManager Facade]
    
    RM -->|RETRY_BACKOFF| SleepRetry[Sleep Exponential Backoff -> Re-run]
    RM -->|REFRESH_AUTH| Refresh[Gọi refresh_auth_fn -> Re-run]
    RM -->|FALLBACK| CallFallback[Gọi fallback_fn]
    RM -->|REPLAN / ASK_USER / HARD_FAIL| RaiseSignal[Raise RecoveryNeeded Signal]
```

#### Ma trận Phân loại & Xử lý Lỗi Toàn diện:

| Nhóm Lỗi | `ErrorType` | Phân loại Ngoại Lệ | `RecoveryAction` Mặc Định | Cơ Chế Xử Lý |
| :--- | :--- | :--- | :---: | :--- |
| **Transient** | `TIMEOUT` | `TimeoutError_`, `asyncio.TimeoutError`, HTTP 408/504 | `RETRY_BACKOFF` | Exponential backoff (base 1.0s, multiplier 2x, jitter). |
| | `CONNECTION` | `TransientError`, `ConnectionError`, DNS issue | `RETRY_BACKOFF` | Retry tối đa `max_retries` (mặc định 3 lần). |
| | `SERVER_ERROR` | `ServerError`, HTTP 500/502 | `RETRY_BACKOFF` | Retry tự động. |
| | `RATE_LIMIT` | `RateLimitError`, `ToolRateLimitError`, HTTP 429 | `RETRY_BACKOFF` | Ưu tiên giá trị `retry_after` nếu upstream cung cấp. |
| | `SERVICE_DOWN` | `ServiceDownError`, HTTP 503 | `RETRY_BACKOFF` | Chờ dịch vụ phục hồi. |
| **Auth** | `AUTH_EXPIRED` | `AuthExpiredError`, HTTP 401 | `REFRESH_AUTH` | Kích hoạt `refresh_auth_fn()` tự động cấp lại token. |
| | `AUTH_INVALID` | `AuthInvalidError`, token hỏng | `HARD_FAIL` | Dừng đồ thị ngay, yêu cầu đăng nhập lại. |
| | `PERMISSION` | `PermissionError_`, `ToolPermissionError`, HTTP 403 | `HARD_FAIL` | Dừng đồ thị ngay, thông báo không có quyền. |
| **Validation** | `INVALID_INPUT` | `InvalidInputError`, `ToolSchemaError`, HTTP 400/422 | `REPLAN` | Báo về `planning` để LLM sửa tham số. |
| | `TOOL_NOT_FOUND` | `ToolNotFoundError`, HTTP 404 | `FALLBACK` / `REPLAN` | Gọi `fallback_fn` nếu có, ngược lại quay về `planning`. |
| | `SCHEMA_MISMATCH` | `SchemaMismatchError`, `KeyError`, `IndexError` | `REPLAN` | Tái lập kế hoạch xử lý dữ liệu. |
| **Semantic** | `EMPTY_RESULT` | `EmptyResultError` | `FALLBACK` / `REPLAN` | Thử nguồn kiến thức khác hoặc đổi câu query. |
| | `INSUFFICIENT` | `SemanticError` (Thiếu dữ liệu) | `REPLAN` | Tìm kiếm bổ sung trong vòng lặp tiếp theo. |
| | `AMBIGUOUS` | `AmbiguousError` (Yêu cầu mơ hồ) | `ASK_USER` | Dừng đồ thị qua `interrupt()` để làm rõ yêu cầu. |
| | `HALLUCINATION` | `HallucinationError` | `REPLAN` | Ép LLM sinh lại dựa sát ngữ cảnh trích xuất. |
| **Model / Hardware** | `MODEL_OUT_OF_MEMORY` | `ModelOutOfMemoryError`, CUDA OOM | `RETRY_BACKOFF` | Giải phóng cache, giảm batch size rồi thử lại. |
| | `MODEL_LOAD_FAILED` | `ModelLoadError`, thiếu weights | `HARD_FAIL` | Dừng tác vụ, cảnh báo lỗi hạ tầng mô hình. |
| | `MODEL_INFERENCE_FAILED` | `ModelInferenceError`, context limit | `REPLAN` | Rút ngắn context hoặc chia nhỏ batch. |
| | `MODEL_OUTPUT_INVALID` | `ModelOutputInvalidError`, JSON hỏng | `REPLAN` | Ép prompt sửa định dạng đầu ra. |
| | `EMBEDDING_DIMENSION_MISMATCH` | `EmbeddingDimensionMismatchError` | `HARD_FAIL` | Báo động sai lệch số chiều Vector DB. |
| | `RERANK_INPUT_INVALID` | `RerankInputInvalidError` | `FALLBACK` | Bỏ qua bước re-rank, dùng kết quả retrieval thô. |

#### Mô hình Miền lỗi của Circuit Breaker (`FailureDomain`):
- `AGENT`: Cô lập lỗi trong phạm vi Agent + User + Tool (`agent:{agent_name}:{tool_name}:{user_id}`).
- `USER`: Cô lập lỗi theo tài khoản người dùng (`user:{user_id}:{tool_name}`).
- `TOOL`: Cô lập theo từng tool cụ thể (`tool:{tool_name}`).
- `GLOBAL`: Ngắt toàn hệ thống khi lỗi hạ tầng diện rộng (`global:{tool_name}`).

---

### 4.7. Luồng 7: Quản lý Hội thoại & Lịch sử Chat (Conversation Lifecycle)
- **Multi-Tenant Isolation**: Ép buộc `user_id == current_user.UserID` trong mọi query CRUD của `ConversationRepository` và `MessageRepository`.
- **LLM Context Inversion**: Truy vấn DB lấy $N$ tin nhắn gần nhất bằng `ORDER BY created_at DESC`, sau đó đảo ngược danh sách về thứ tự gốc thời gian (`reversed`) trước khi nạp vào LangChain `[HumanMessage, AIMessage, ToolMessage]`.

---

### 4.8. Luồng 8: Xử lý & Phân đoạn Tài liệu Tri thức (Document Ingestion & RAG Pipeline)

Quản lý toàn bộ vòng đời tài liệu từ khi người dùng tải lên đến khi lập chỉ mục vector:

```mermaid
flowchart TD
    Upload([1. Upload Document: PDF / TXT / MD]) --> DocRepoCreate[2. DocumentRepository.create_document<br/>- status: pending<br/>- language: vi<br/>- user_id: current_user]
    DocRepoCreate --> ParserNode[3. PyMuPDF4LLMParser.parse<br/>- Chuyển PDF/DOCX sang Structured Markdown]
    ParserNode --> ChunkerNode[4. MarkdownChunker.split<br/>- Phân tách theo Heading, Code Fence, Table, Formula]
    ChunkerNode --> ChunkRepoSave[5. DocumentChunkRepository.bulk_create_chunks<br/>- Lưu hàng loạt Chunks trong 1 transaction<br/>- Ràng buộc: uq_document_chunk_index]
    ChunkRepoSave --> EmbedGen[6. EmbeddingService.encode_batch<br/>- Sinh Dense Vectors]
    EmbedGen --> VectorInsert[(7. Vector DB Index : Qdrant / Local)]
    VectorInsert --> DocStatusUpdate[8. DocumentRepository.update_status<br/>- status: completed]
```

- **Eager Loading**: Khi truy vấn Document kèm danh sách chunks, luôn sử dụng `options(selectinload(Document.chunks))` trong `get_document_with_chunks()` để triệt tiêu lỗi `MissingGreenlet` trong Async SQLAlchemy.
- **Cascade Deletion**: Xóa Document sẽ tự động kích hoạt cascade xóa sạch toàn bộ DocumentChunks liên quan.

---

### 4.9. Luồng 9: Hệ thống Hub Quản lý Mô hình Tập trung (Centralized Model Management Hub & Concurrency Safety)

Toàn bộ hệ thống mô hình đã được hợp nhất vào Hub kiến trúc trung tâm tại **[`app/models/`](file:///d:/personal_project/assitant_app/app/models/)**:

```text
app/models/
├── __init__.py                 # Facade xuất khẩu lazy getters: LLMFactory, EmbeddingFactory, RerankOrchestrtor, gpu_registry
├── schemas.py                  # BaseModelConfig, ModelFailureDomain (chuẩn metadata)
├── llm/                        # LLM Core & Multi-Provider Adapters
│   ├── base_provider.py        # BaseLLMProvider protocol
│   ├── factory.py              # LLMFactory, LLMFallbackChain, Lazy Singleton LLM_ROUTER
│   ├── providers/              # GoogleProvider (Gemini), XAIProvider (Grok)
│   └── router/                 # HybridRouter (Rule -> Semantic -> LLM -> Fallback), LLMRouter
├── embedding/                  # Embedding Engine & Concurrency-safe Registry
│   ├── interfaces.py           # EmbeddingStrategy Protocol
│   ├── service.py              # EmbeddingService
│   ├── factory.py              # EmbeddingFactory (create_safe, get_or_create), EmbeddingRegistry
│   └── strategies/             # FastEmbedStrategy, SentenceTransformerStrategy
├── reranker/                   # Semantic Reranking Engine & Orchestration (v1.10.0 redesigned)
│   ├── interfaces.py           # RerankerStrategy Protocol
│   ├── config.py               # RerankerConfig, list_reranking (phân nhóm vi, en, multilingual)
│   ├── service.py              # RerankingService (sync rerank & async arerank)
│   ├── orchestrator.py         # RerankingFactory, RerankingRegistry,
│   │                           # ModelBackendType (LOCAL/API),
│   │                           # _ModelConcurrencyManager (semaphore + rate-limit),
│   │                           # _ModelLoader (lazy load per-model Lock),
│   │                           # RerankOrchestrtor (RRF fusion + deep recovery)
│   └── strategies/             # CrossEncoderStrategy, HFSequenceClassifierStrategy
└── gpu/                        # VRAM Monitoring, State & Memory Lifecycle
    ├── registry.py             # GPUModelRegistry (thread-safe, use_model context manager)
    ├── vram_probe.py           # CompositeMemoryProbe (NVML -> Torch -> psutil)
    └── evict.py                # evict_models, empty_cache, ModelUnloaderRegistry (Unloadable protocol)
```

1. **Lazy Singleton & Tránh Import Crash**: `LLM_ROUTER` và `GEMINI_2_5_FLASH` sử dụng proxy `_LazyLLMRouter`, không khởi tạo client LLM ở module-level khi load code, triệt tiêu lỗi thiếu API Key hoặc crash network lúc startup.
2. **Concurrency Safety & Anti-Thundering Herd**:
   - `EmbeddingFactory.get_or_create()` áp dụng khóa phân tầng (`_registry_lock` + per-model `asyncio.Lock`), đảm bảo khi hàng chục người dùng gọi đồng thời vào một model chưa load, chỉ duy nhất 1 coroutine được load và các coroutine còn lại nhận kết quả cache an toàn.
   - `GPUModelRegistry`: Thao tác cập nhật `_models` được bảo vệ bằng `threading.Lock`. Context manager `async with gpu_registry.use_model(model_id):` tự động tăng `ref_count` và chuyển đổi trạng thái `ACTIVE` $\leftrightarrow$ `IDLE`, ngăn chặn triệt để tình trạng evict nhầm model đang xử lý request.
   - `_ModelConcurrencyManager` (v1.10.0): Per-model `asyncio.Semaphore` cho local reranker (tránh VRAM OOM khi concurrent), token-bucket rate-limit cho API reranker (tránh HTTP 429).
   - `_ModelLoader` (v1.10.0): Per-model `asyncio.Lock` với double-check pattern trong `_lazy_load_service` — chỉ 1 coroutine gọi `RerankingFactory.create()` khi nhiều request đến cùng lúc.
3. **Model Lifecycle & Eviction Protocol**: `ModelUnloaderRegistry` quản lý các đối tượng tuân thủ `Unloadable` protocol, tự động giải phóng bộ nhớ PyTorch / ONNX khi VRAM đạt ngưỡng tới hạn (`VRAM_CONTENTION`).
4. **RerankOrchestrtor Deep Recovery Integration (v1.10.0)**:
   - `fn(ctx: RecoveryContext)`: Nhận `ctx.batch_size` đã được `OOMRecoveryPolicy.CHANGE_PARAMS` scale-down, áp dụng vào `arerank()` để tránh OOM lặp lại.
   - `fallback_fn(ctx)`: Đệ quy `_call_model(model_index + 1, ..., initial_ctx=ctx)` — truyền nguyên RecoveryContext sang model tiếp theo trong chain.
   - `evict_fn` / `empty_cache_fn`: Chỉ truyền cho local model (backend=`LOCAL`); API model nhận `None` (không có GPU cần free).
   - `device` parameter: Truyền vào `execute_with_recovery` để `_maybe_pre_evict` và `_hints` kiểm tra VRAM pressure trước khi thực thi.
5. **Backward Compatibility Shims (100% Non-breaking)**: Toàn bộ đường dẫn cũ (`app/memory/embeddings/`, `app/knowledge/reranker/`, `app/utils/gpu_registry.py`, `app/utils/vram_probe.py`, `app/utils/evict_model.py`, `app/models/llm_factory.py`, `app/models/models_router/`) được duy trì thành các bridge shims re-export đầy đủ public symbols.

---

## 5. CƠ SỞ DỮ LIỆU & MÔ HÌNH THỰC THỂ (DATABASE & ENTITY RELATIONSHIP)

```mermaid
erDiagram
    USER ||--o{ JOB : "places"
    USER ||--o{ AUDIT_LOG : "executes"
    USER ||--o{ CONVERSATION : "owns"
    USER ||--o{ OAUTH_CONNECTION : "authenticates"
    USER ||--o{ DOCUMENT : "uploads"
    CONVERSATION ||--o{ MESSAGE : "contains"
    DOCUMENT ||--o{ DOCUMENT_CHUNK : "splits_into"
    
    USER {
        uuid UserID PK "UUID duy nhất"
        string Email "Email người dùng"
        string Password "Mật khẩu mã hóa"
        string Role "Vai trò: admin, user,..."
        string api_key "API Key định danh"
        timestamp createAT "Thời điểm tạo"
        timestamp updateAT "Thời điểm cập nhật"
    }

    DOCUMENT {
        uuid document_id PK "UUID tài liệu"
        uuid user_id FK "FK tham chiếu User.UserID"
        text filename "Tên tệp gốc"
        text storage_path "Đường dẫn lưu trữ tệp"
        text language "Ngôn ngữ tài liệu (mặc định vi)"
        string status "pending, processing, completed, failed"
        text embedding_model "Tên mô hình embedding đã dùng"
        text collection_name "Tên bộ sưu tập trong Vector DB"
        timestamp createAT "Thời điểm tải lên"
        timestamp updateAT "Thời điểm cập nhật cuối"
    }

    DOCUMENT_CHUNK {
        uuid chunk_id PK "UUID đoạn trích"
        uuid document_id FK "FK tham chiếu Document.document_id (Cascade)"
        int chunk_index "Chỉ số thứ tự chunk (Unique per doc)"
        text content "Nội dung văn bản phân đoạn"
        json metadata "Metadata (page, heading, tokens, format)"
        timestamp createAT "Thời điểm tạo"
    }

    CONVERSATION {
        uuid id PK "UUID cuộc trò chuyện"
        uuid user_id FK "ID người dùng sở hữu"
        string title "Tiêu đề hội thoại"
        datetime created_at "Thời điểm tạo"
        datetime updated_at "Thời điểm cập nhật cuối"
    }

    MESSAGE {
        uuid id PK "UUID tin nhắn"
        uuid conversation_id FK "ID hội thoại (Cascade Delete)"
        string role "human, ai, system, tool"
        text content "Nội dung tin nhắn"
        json message_metadata "Metadata mở rộng"
        datetime created_at "Thời điểm gửi tin"
    }

    OAUTH_CONNECTION {
        uuid id PK "UUID kết nối"
        uuid user_id FK "ID người dùng (Unique per provider)"
        string provider "Tên provider: notion"
        text access_token "Mã hóa Fernet"
        string workspace_id "Notion workspace identifier"
        string workspace_name "Tên workspace Notion"
        datetime created_at "Thời điểm kết nối"
        datetime updated_at "Thời điểm làm mới"
    }
    
    JOB {
        string id PK "UUID 36 ký tự"
        string status "PENDING, PROCESSING, COMPLETED, FAILED"
        json payload "Tham số đầu vào"
        json result "Kết quả thực thi từ Agent"
        json error "Thông báo lỗi nếu thất bại"
        datetime created_at "Thời gian tạo"
        datetime updated_at "Thời gian cập nhật"
    }
    
    AUDIT_LOG {
        uuid id PK "UUID log"
        uuid user_id FK "FK tham chiếu User.UserID"
        string role "Role của người dùng"
        string tool "Tên công cụ được gọi"
        json arguments "Tham số truyền vào tool"
        text result "Kết quả trả về"
        text error "Chi tiết lỗi nếu có"
        string status "success, failed"
        datetime timestamp "Thời điểm ghi log"
    }
```

---

## 6. BẢO MẬT, XÁC THỰC & PHÂN QUYỀN (SECURITY & GOVERNANCE)

1. **Quản trị API Key & Session**: Mọi tương tác Tool Dispatcher đều phải xác thực qua API Key hoặc JWT context. Fallback kiểm thử `usr-{api_key[:8]}` với scope `*` chỉ áp dụng trong test suite.
2. **Kiểm soát Phạm vi (Scopes)**: `notion:read`, `notion:write`, wildcard `*`.
3. **Giới hạn Tần suất (Rate Limiting)**: Sliding Window **20 calls / 60 giây / user**, ném lỗi `ToolRateLimitError` kèm `retry_after`.
4. **Nhật ký Kiểm toán (Audit Trail)**: 100% các cuộc gọi tool được ghi nhận trong bảng `AuditLog` trước và sau khi chạy.
5. **Multi-Tenant Isolation**: Ràng buộc `user_id == current_user.UserID` bắt buộc trên toàn bộ các thực thể: `Document`, `DocumentChunk`, `Conversation`, `Message`, `OAuthConnection`.
6. **Mã hóa Token tại REST**: Toàn bộ OAuth tokens được mã hóa Fernet (`AES-128-CBC` + HMAC SHA-256) trước khi lưu trữ vào DB.
7. **Phòng chống CSRF**: State tham số gắn với `user_id`, TTL 10 phút trên Redis và xóa ngay sau 1 lần kiểm tra (`consume_state`).

---

## 7. HƯỚNG DẪN DÀNH CHO AGENT VÀ DEVELOPER (RUNBOOK & BEST PRACTICES)

### 7.1. Cấu trúc Thư mục và Trách nhiệm Module

```text
assitant_app/
├── app/
│   ├── agent/                          # Các Agent StateGraph
│   │   ├── orchestration_agent.py      # Router & Điều phối chính
│   │   └── question_agent/             # Pipeline sinh câu hỏi Bloom Taxonomy
│   ├── api/                            # RESTful Routers & Schemas
│   │   ├── auth_router.py              # Đăng ký, đăng nhập JWT
│   │   ├── conversation_router.py      # CRUD hội thoại & tin nhắn
│   │   ├── deps.py                     # Dependency Injection (Session, Repos, CurrentUser)
│   │   ├── job_router.py               # Job Celery & WebSocket realtime
│   │   ├── notion_oauth_router.py      # OAuth2 Notion integration
│   │   ├── question_router.py          # Endpoint thực thi Agent
│   │   └── schema/                     # Pydantic Schemas strongly-typed
│   ├── core/                           # Hạ tầng cốt lõi
│   │   ├── config.py                   # Cấu hình môi trường pydantic-settings
│   │   ├── encryption.py               # Mã hóa Fernet cho tokens
│   │   ├── oauth_state_store.py        # Redis OAuth state store
│   │   ├── recovery/                   # Core Recovery & Circuit Breaker Engine
│   │   │   ├── errors.py               # Canonical Registry cho tất cả Exceptions
│   │   │   ├── error_classifier.py     # Bộ phân loại lỗi đa tầng
│   │   │   ├── agent_recovery/         # Retry, CircuitBreaker, RecoveryManager
│   │   │   └── model_recovery/         # ModelError hierarchy (LLM, Embed, Rerank)
│   │   └── websocket_manager.py        # Quản lý WebSocket clients
│   ├── db/                             # Cơ sở dữ liệu SQLAlchemy
│   │   ├── base.py                     # Base Declarative Meta
│   │   ├── session.py                  # AsyncSession factory & Engine pool
│   │   ├── model/                      # ORM Models (User, Job, AuditLog, Conversation, Document)
│   │   │   └── documents/              # Document & DocumentChunk models
│   │   └── repository/                 # Data Repositories
│   │       ├── conversation/           # ConversationRepo, MessageRepo
│   │       ├── documents/              # DocumentRepo, DocumentChunkRepo
│   │       └── user_repo.py, job_repo.py, audit_log_repo.py, oauth_connection_repository.py
│   ├── knowledge/                      # Xử lý tri thức RAG
│   │   ├── parser/                     # PyMuPDF4LLMParser
│   │   ├── splitter/                   # MarkdownChunker cấu trúc
│   │   ├── reranker/                   # Reranking Strategy, Service, Factory, Registry
│   │   └── vectordb/                   # Qdrant client & collection specs
│   ├── memory/                         # Vector & Embeddings (backward-compat shims)
│   │   └── embeddings/                 # Re-export shim trỏ về app.models.embedding
│   ├── models/                         # Centralized Model Management Hub
│   │   ├── __init__.py                 # Facade API re-export và lazy imports
│   │   ├── schemas.py                  # BaseModelConfig, ModelFailureDomain
│   │   ├── llm/                        # LLM Management (Factory, Providers Google/XAI, Router)
│   │   ├── embedding/                  # Embedding Management (Strategy, Service, Factory, Registry)
│   │   ├── reranker/                   # Reranker Management (Strategy, Config, Service, Orchestrator)
│   │   └── gpu/                        # GPU VRAM Registry, Probe, Eviction & Unloader Lifecycle
│   ├── orchestration/                  # Điều phối & Tương thích ngược
│   │   ├── recovery.py                 # Re-export bridge trỏ về app.core.recovery
│   │   └── state_manager.py            # GlobalChatbotState & QuestionAgentState (Pure Data)
│   ├── services/                       # Business Services (Auth, OAuth)
│   ├── tool/                           # Tool Registry & Implementation
│   │   ├── registry/                   # ToolDispatcher 6 bước, models, rate limiter
│   │   └── implementation/             # discovery_tool, document_tool, notion_tools
│   └── worker/                         # Celery app & async worker tasks
├── docs/                               # Tài liệu thiết kế chuẩn hoá
└── test/                               # Test suite Pytest tự động
```

### 7.2. Hướng dẫn Chạy Kiểm thử Chuẩn (Test Commands)

Kích hoạt môi trường:
```powershell
conda activate D:\personal_project\envs\generation_question
```

Chạy kiểm thử toàn diện các module cốt lõi:
```powershell
D:\personal_project\envs\generation_question\python.exe -m pytest test/test_embeddings_factory.py test/test_document_repository.py test/test_tool_knowledge.py test/test_conversation.py -v
```

Chạy kiểm thử riêng cho hệ thống Recovery:
```powershell
D:\personal_project\envs\generation_question\python.exe -m pytest test/orchestration/test_recovery.py -v
```

---

### 7.3. Quy tắc Bắt buộc Khi Phát triển (Developer Guidelines)

1. **State Phải Là Pure Data**: Không bao giờ đưa `db`, `session`, `repository`, hay các class instance phức tạp vào `State` của LangGraph. Mọi tài nguyên runtime bắt buộc truyền qua `config={"configurable": ...}`.
2. **Tái sử dụng Request-Scoped Session**: Luôn sử dụng FastAPI dependencies (`get_db`, `get_conversation_repo`, `get_document_repo`, ...) trong API Routers để tái sử dụng cùng 1 kết nối `AsyncSession` trong vòng đời request.
3. **Lazy Import cho Third-party Providers**: Trên hệ điều hành Windows, các thư viện phụ thuộc C-Extension (như `torch`, `fastembed`, `sentence_transformers`, `tiktoken`) có thể bị chặn hoặc làm chậm startup. Luôn đặt lệnh `import` của các Provider phụ bên trong thân hàm `__init__()` của Strategy.
4. **Tổ chức Package với `__init__.py` Làm Mặt Tiền (Facade Pattern)**:
   - Khi tách một file lớn thành các file nhỏ trong thư mục, luôn tạo `__init__.py` để re-export các class/hàm cần dùng ra ngoài.
   - Bên ngoài chỉ cần `from package import Component` mà không cần biết cấu trúc tệp bên trong.
5. **Nguyên lý On-demand Repository Resolution cho Tools**:
   - `RunnableConfig` không cần đoán trước LLM sẽ gọi tool nào để truyền sẵn hàng chục Repo.
   - Chỉ truyền gốc tài nguyên `db: AsyncSession` và `user_id` vào `RunnableConfig`. Tool khi được gọi sẽ tự tạo Repo của nó từ `db` hoặc nhận thông qua `UnitOfWork`.
6. **Tuân thủ Cơ chế Phục hồi & FailureDomain**: Khi tạo mới công cụ (Tool), luôn đăng ký kèm `FailureDomain` phù hợp (`AGENT`, `USER`, `TOOL`, `GLOBAL`) để Circuit Breaker ngắt mạch chính xác.

---

## 8. QUẢN LÝ NỢ KỸ THUẬT & LỘ TRÌNH NÂNG CẤP (ROADMAP)

### 8.1. Các Thành phần Đã Hoàn thiện Gần đây (v1.9.0)
- **Centralized Model Management Hub (`app/models/`)**: Hợp nhất toàn bộ các thành phần quản lý mô hình (LLM, Embedding, Reranker, GPU VRAM & Lifecycle) vào một Hub trung tâm với Facade API đồng nhất.
- **Concurrency & Anti-Thundering Herd**: Bảo vệ `EmbeddingFactory` bằng khóa phân tầng `asyncio.Lock` per-model (`get_or_create`, `create_safe`), bảo vệ `GPUModelRegistry` bằng `threading.Lock` và context manager `use_model`.
- **Lazy Singleton LLM Router**: Khắc phục triệt để lỗi import-time singleton của `LLM_ROUTER` bằng proxy `_LazyLLMRouter`.
- **Model Unloader Lifecycle Protocol**: Chuẩn hóa việc đăng ký, theo dõi và giải phóng mô hình GPU/RAM qua `ModelUnloaderRegistry`.
- **Full Backward Compatibility**: Duy trì 100% shims tại các vị trí cũ (`app/memory/embeddings/`, `app/knowledge/reranker/`, `app/utils/`, `app/models/llm_factory.py`, `app/models/models_router/`).
- **Thành phần v1.8.0 trước đó**: Module Document & DocumentChunk, Core Recovery Architecture Modularization (`app/core/recovery/`), Embeddings Strategy Pattern, Tool Dispatcher Optimization.

### 8.2. Lộ trình Triển khai Tiếp theo
- [ ] **PHASE 6: Tích hợp Lịch sử Conversation vào Orchestration & Question Agent**:
  - Tự động nạp lịch sử tin nhắn từ `conversation_id` vào `state["messages"]`.
  - Tự động lưu trữ đầu vào người dùng và câu trả lời sinh bởi Agent vào bảng `Message`.
- [ ] **PHASE 7: Hoàn thiện RAG Tool Execution Pipeline**:
  - Kết nối hoàn chỉnh `document_search` tool với `DocumentChunkRepository` và Qdrant Vector Store.
  - Tích hợp `RerankingService` để re-score kết quả trước khi đưa vào context của Question Agent.
- [ ] **PHASE 8: Self-hosted Notion MCP Server**:
  - Đóng gói Notion MCP Server chạy độc lập qua HTTP mode.

---

*Tài liệu được cập nhật tự động và đồng bộ với toàn bộ mã nguồn tại commit v1.9.0.*
