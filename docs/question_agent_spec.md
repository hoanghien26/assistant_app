# ĐẶC TẢ KỸ THUẬT QUESTION AGENT & RECOVERY SYSTEM (SPECIFICATION DOCUMENT)

**Phiên bản:** v1.6.0  
**Tác giả:** DeepMind / Antigravity Agent  
**Môi trường:** Conda (`D:\personal_project\envs\generation_question`)  
**Ngày cập nhật:** 18/10/2026  

---

## 1. TỔNG QUAN KIẾN TRÚC QUESTION AGENT (OVERVIEW)

`QuestionAgent` là agent chuyên trách cho các tác vụ:
1. **Sinh câu hỏi (Question Generation)**: Tạo câu hỏi đánh giá theo thang đo tư duy Bloom's Taxonomy từ nguồn tri thức (Notion / Knowledge Base).
2. **Chỉnh sửa câu hỏi (Edit Question)**: Cải tiến, điều chỉnh độ khó, định dạng hoặc ngôn ngữ theo yêu cầu người dùng.
3. **Giải đáp thắc mắc (Q&A)**: Trả lời câu hỏi dựa trên ngữ cảnh đã trích xuất.
4. **Cơ chế Search Tool & Dynamic Discovery**: Khởi chạy với duy nhất `discovery_tool`. Khi cần công cụ thao tác dữ liệu, agent phát hiện và nạp động công cụ từ MCP catalog vào `available_tools` trong quá trình chạy.

### 1.1. Sơ đồ Luồng Hoạt động StateGraph của QuestionAgent

```mermaid
flowchart TD
    START([START]) --> ClassifyNode[Node 1: _classify_intent<br/>Phân loại: intent, method, source_knowledge<br/>Hỗ trợ Fallback LLM Pool]
    ClassifyNode --> PlanningNode[Node 2: _planning<br/>Lập Atomic Task list & phát hiện tool thiếu]
    
    PlanningNode -->|fan-out pending tasks| ExecNode[Node 3: _execute_one (Parallel Execution)<br/>Nạp động tool nếu chạy discovery_tool]
    PlanningNode -->|không có task| ObserveNode[Node 4: _observe]
    
    ExecNode -->|fan-in / results| ObserveNode
    
    ObserveNode --> RouteObs{_route_after_observe}
    RouteObs -->|is_sufficient / max_iterations / hard_fail| FinalNode[Node 6: _final_output]
    RouteObs -->|recovery needed: ask_user| AskUserNode[Node 5: _ask_user<br/>interrupt làm rõ]
    RouteObs -->|needs replan / soft fail| PlanningNode
    
    AskUserNode -->|user clarification| PlanningNode
    FinalNode --> END([END])
```

### 1.2. Sơ đồ Trình tự Question Agent & Dynamic Tool Discovery (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Router Gateway
    participant QA as QuestionAgent StateGraph
    participant LLM as Planning & Classify LLM
    participant Recovery as RecoveryManager Facade
    participant ToolDisp as Tool Dispatcher 6-Step
    participant Router as SemanticRouter & discovery_tool
    participant JudgeLLM as Observe Judge LLM

    User->>QA: ainvoke(query, context, messages)
    
    %% 1. Classify
    QA->>LLM: Node _classify_intent(query, history)
    LLM-->>QA: {intent: "question_generation", method: "notion", is_taskgraph: true}

    %% 2. Planning Iteration 1 (Discovery)
    QA->>LLM: Node _planning(available_tools=[discovery_tool])
    LLM-->>QA: PlanningOutput(tasks=[TaskDetail(t1, tool=discovery_tool("server: Notion, tool: search"))])

    %% 3. Execute Discovery Tool
    QA->>Recovery: execute_with_recovery(call_fn: discovery_tool)
    Recovery->>ToolDisp: call("discovery_tool", params)
    ToolDisp->>Router: route_request("server: Notion, tool: search")
    Router-->>ToolDisp: [ToolDefinition("notion_search"), ToolDefinition("notion_read")]
    ToolDisp-->>Recovery: [ToolDefinition("notion_search"), ToolDefinition("notion_read")]
    Recovery-->>QA: ToolResult(t1, output=[notion_search, notion_read])
    Note over QA: QA tự động nạp notion_search, notion_read<br/>vào self.available_tools

    %% 4. Observe 1
    QA->>JudgeLLM: Node _observe (Mới chỉ có danh sách tool -> is_sufficient=False)
    JudgeLLM-->>QA: "NO" -> Replan

    %% 5. Planning Iteration 2 (Using Discovered Tool)
    QA->>LLM: Node _planning(available_tools=[discovery_tool, notion_search, notion_read])
    LLM-->>QA: PlanningOutput(tasks=[TaskDetail(t2, tool=notion_search(query="Đạo hàm"))])

    %% 6. Execute Discovered Tool
    QA->>Recovery: execute_with_recovery(call_fn: notion_search)
    Recovery->>ToolDisp: call("notion_search", query="Đạo hàm")
    ToolDisp-->>Recovery: {result: [page_ids]}
    Recovery-->>QA: ToolResult(t2, output=data)

    %% 7. Observe 2 & Final Output
    QA->>JudgeLLM: Node _observe (Đã có dữ liệu Notion -> is_sufficient=True)
    JudgeLLM-->>QA: "YES" -> Final Output
    QA->>LLM: Node _final_output(Synthesize context to Vietnamese questions)
    LLM-->>QA: "1. Đạo hàm của hàm số f(x)=x^2 là gì? ..."
    QA-->>User: QuestionAgentState (final_answer, tasks, tool_results)
```

### 1.3. Cơ chế Search Tool Phân Cấp (Hierarchical Semantic Discovery)
`SemanticRouter` tại [discovery_tool.py](file:///d:/personal_project/assitant_app/app/tool/implementation/discovery_tool.py) thực thi định tuyến ngữ nghĩa 2 tầng:
1. **Stage 1 (Server-level routing)**:
   - Vector hóa mô tả server (`s.name: s.description`) bằng TF-IDF.
   - Tính toán Cosine Similarity với chuỗi `tool_request` để lấy `top_k_servers`.
2. **Stage 2 (Tool-level routing)**:
   - Trong các server được chọn, tính độ tương đồng với mô tả các công cụ (`t.name: t.description`).
   - Tổng hợp điểm số trọng số: `combined_score = 0.3 * server_score + 0.7 * tool_score`.
   - Lọc bỏ các tool có điểm dưới ngưỡng cấu hình `settings.SIMILARITY_THRESHOLD`.

---

## 2. CẤU TRÚC DỮ LIỆU & STATE MANAGEMENT

### 2.1 State Graph TypedDict (`QuestionAgentState`)
Được định nghĩa tại [state_manager.py](file:///d:/personal_project/assitant_app/app/orchestration/state_manager.py):

```python
class QuestionAgentState(TypedDict):
    # INPUT
    rewrite_current_input: str
    messages: Annotated[List[BaseMessage], add_messages]
    _context: Any

    # CLASSIFICATION
    intent: Literal["question_generation", "edit_question", "Q&A"]
    method: Literal["notion", "knowledge", "notion-knowledge"]
    source_knowledge: Optional[List[str]]
    is_taskgraph: bool

    # PLANNING & EXECUTION (Parallel-safe Reducers)
    tasks: Annotated[List[TaskDetail], operator.add]
    pending_tasks: List[TaskDetail]
    tool_results: Annotated[List[ToolResult], operator.add]
    executed_task_ids: Annotated[List[str], operator.add]
    dropped_task_ids: Annotated[List[str], operator.add]

    # CONTROL
    iteration: int
    max_iterations: int
    max_retries: int
    error_count: int

    # OUTPUT
    is_sufficient: bool
    final_answer: str
    user_answer: Optional[str]
```

---

## 3. HỆ THỐNG PHÂN LOẠI LỖI VÀ TỰ PHỤC HỒI (RECOVERY SYSTEM)

Recovery System nằm tại [recovery.py](file:///d:/personal_project/assitant_app/app/orchestration/recovery.py) gồm 5 lớp bảo vệ độc lập:

### 3.1. Sơ đồ Hoạt động Phục hồi Lỗi (Activity Diagram)

```mermaid
flowchart TD
    Start([Bắt đầu thực thi fn()]) --> CBCheck{CircuitBreaker.is_open?<br/>Kiểm tra Local & Global Key}
    
    CBCheck -->|Circuit Đang Mở (OPEN)| BlockTrip[Ném TransientError: Circuit OPEN -> Không gọi tiếp]
    CBCheck -->|Circuit Đóng (CLOSED)| TryExec[Thực thi fn()]

    TryExec --> Success{fn() thành công?}
    Success -->|Thành công| RecordSuccess[CircuitBreaker.record_success<br/>Reset bộ đếm lỗi về 0]
    RecordSuccess --> ReturnData[Trả về kết quả]

    Success -->|Bắt Exception e| ClassifyErr[1. ErrorClassifier.classify(e)<br/>Xác định ErrorType]
    ClassifyErr --> RecordFailCheck{ErrorType thuộc RETRYABLE_FOR_CIRCUIT?}
    
    RecordFailCheck -->|Đúng (Timeout, Conn, 5xx, RateLimit)| RecordFail[CircuitBreaker.record_failure<br/>Tăng failure count theo Domain: AGENT, USER, TOOL, GLOBAL]
    RecordFailCheck -->|Không (Lỗi Auth, Input, Semantic)| SkipCBRate[Bỏ qua ghi nhận Circuit]

    RecordFail --> DecideAction[2. RecoveryPolicy.decide(e, retry_count, has_fallback)]
    SkipCBRate --> DecideAction

    DecideAction --> ActionBranch{RecoveryAction là gì?}

    ActionBranch -->|RETRY_BACKOFF| CalcBackoff[3. RetryPolicy.decide<br/>Tính delay: base_delay * 2^count + jitter]
    CalcBackoff --> SleepWait[asyncio.sleep(delay_seconds)]
    SleepWait --> TryExec

    ActionBranch -->|REFRESH_AUTH| RunRefresh[Gọi refresh_auth_fn()]
    RunRefresh --> TryExec

    ActionBranch -->|FALLBACK| RunFallback[Gọi fallback_fn()]
    RunFallback --> ReturnData

    ActionBranch -->|REPLAN / ASK_USER / HARD_FAIL / FAIL| SignalGraph[Ném RecoveryNeeded(action, original=e)<br/>Chuyển quyền điều khiển cho LangGraph Router]
```

### 3.2. Sơ đồ Trình tự Phục hồi Lỗi & Ngắt Mạch (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    participant Node as Question Agent (_execute_one)
    participant RM as RecoveryManager Facade
    participant CB as CircuitBreaker
    participant EC as ErrorClassifier
    participant RP as RecoveryPolicy
    participant RetryPol as RetryPolicy
    participant Target as Tool Function / Network

    Node->>RM: execute_with_recovery(fn, tool, user_id)
    
    %% 1. Check Circuit
    RM->>CB: is_open(tool, user_id, agent_name)
    CB-->>RM: (False, "") -> Circuit CLOSED (Cho phép gọi)

    %% 2. Lần gọi 1 (Thất bại do Timeout)
    RM->>Target: fn() [Lần 1]
    Target-->>RM: Quăng TimeoutError("Request timed out")
    
    RM->>EC: 1. classify(TimeoutError) -> ErrorType.TIMEOUT
    EC-->>RM: ErrorType.TIMEOUT
    RM->>CB: record_failure(tool, user_id, "question_agent")
    
    RM->>RP: 2. decide(error, retry_count=0)
    RP->>RetryPol: 3. decide(ErrorType.TIMEOUT, retry_count=0)
    RetryPol-->>RP: RetryDecision(should_retry=True, delay_seconds=1.0)
    RP-->>RM: RecoveryDecision(action=RETRY_BACKOFF, delay=1.0)

    RM->>RM: asyncio.sleep(1.0)

    %% 3. Lần gọi 2 (Thành công sau Retry)
    RM->>Target: fn() [Lần 2 - Retry]
    Target-->>RM: Kết quả thành công {"status": "ok", "data": [...]}
    
    RM->>CB: record_success(tool, user_id, "question_agent")
    RM-->>Node: Trả về kết quả thành công ToolResult(task_id, output=data)
```

### 3.3. Phân loại lỗi (`ErrorType`)
- **Transient (Retryable)**: `TIMEOUT`, `CONNECTION`, `SERVER_ERROR`, `RATE_LIMIT`, `SERVICE_DOWN`.
- **Authentication**: `AUTH_EXPIRED` (có thể refresh token), `AUTH_INVALID` (bắt buộc login lại - HARD_FAIL), `PERMISSION` / `PERMISSION_DENIED`.
- **Validation/Schema**: `INVALID_INPUT`, `TOOL_NOT_FOUND`, `SCHEMA_MISMATCH`.
- **Semantic/Knowledge**: `EMPTY_RESULT`, `INSUFFICIENT`, `AMBIGUOUS`, `HALLUCINATION`.
- **Control/Loop**: `MAX_ITERATIONS`, `DEADLOCK`.

### 3.4. Hành vi phục hồi (`RecoveryAction`)
| RecoveryAction | Ý Nghĩa | Hành Động Kỹ Thuật |
| :--- | :--- | :--- |
| `RETRY_BACKOFF` | Lỗi mạng / timeout | Chờ exponential backoff có jitter rồi gọi lại |
| `REFRESH_AUTH` | Token hết hạn | Gọi `refresh_auth_fn()` và thử lại |
| `FALLBACK` | Tool bị thiếu hoặc hỏng | Chuyển sang gọi tool thay thế `fallback_fn()` |
| `REPLAN` | Tham số sai / thiếu dữ liệu | Trả về node `planning` để LLM phân rã task khác |
| `ASK_USER` | Yêu cầu nhập nhằng / mơ hồ | Dừng graph qua `interrupt()` chờ user làm rõ |
| `HARD_FAIL` | Không có quyền / token sai | Dừng pipeline ngay lập tức, trả thông báo cụ thể |

### 3.5. Failure Domain & Circuit Breaker
Khóa mạch (Circuit Breaker) phân biệt ranh giới lỗi theo 4 Failure Domain:
1. `AGENT`: Lỗi do prompt/tham số của Agent (`agent:{agent_name}:{tool_name}:{user_id}`).
2. `USER`: Lỗi do tài khoản user/quota (`user:{user_id}:{tool_name}`).
3. `TOOL`: Lỗi do dịch vụ tool bị sập (`tool:{tool_name}`).
4. `GLOBAL`: Lỗi hạ tầng toàn hệ thống (`global:{tool_name}`).

---

## 4. QUY TRÌNH TOOL DISPATCHER (6-STEP PIPELINE)

Tại [registry.py](file:///d:/personal_project/assitant_app/app/tool/registry/registry.py), mỗi lệnh gọi tool đều tuân thủ chặt chẽ 6 bước:

### 4.1. Sơ đồ Hoạt động Tool Dispatcher (Activity Diagram)

```mermaid
flowchart TD
    CallReq[Tool Call Request] --> Step1[Bước 1: Validate Schema<br/>- Kiểm tra required fields<br/>- Kiểm tra type int/str/bool<br/>- Kiểm tra enum constraints]
    
    Step1 -->|Lỗi: ToolSchemaError| ThrowErr[Quăng Exception về Recovery]
    Step1 -->|Hợp lệ| Step2[Bước 2: Check Authentication<br/>- Kiểm tra API Key<br/>- Truy vấn DB User hoặc Fallback Dev User]

    Step2 -->|Lỗi: ToolAuthError| ThrowErr
    Step2 -->|Hợp lệ| Step3[Bước 3: Check Scopes<br/>- So khớp required_scopes<br/>- Cho phép wildcard * hoặc scope chính xác]

    Step3 -->|Lỗi: ToolScopeError| ThrowErr
    Step3 -->|Hợp lệ| Step4[Bước 4: Check Rate Limit<br/>- Sliding Window Token Bucket<br/>- Giới hạn 20 calls/60s/user]

    Step4 -->|Lỗi: ToolRateLimitError| ThrowErr
    Step4 -->|Hợp lệ| Step5[Bước 5: Audit Log Start<br/>- Ghi bản ghi AuditLog trạng thái pending/executing]

    Step5 --> Step6[Bước 6: Execute Tool<br/>- Gọi Local Handler hoặc MCP Client qua JSON-RPC]
    
    Step6 --> ExecCheck{Thực thi thành công?}
    ExecCheck -->|Thành công| UpdateAuditSuccess[Cập nhật AuditLog status=success & result]
    ExecCheck -->|Lỗi Ngoại lệ| UpdateAuditFail[Cập nhật AuditLog status=failed & error]
    
    UpdateAuditSuccess --> ReturnResult[Trả về {result: data}]
    UpdateAuditFail --> WrapErr[Wrap vào ToolExecutionError & Throw]
    WrapErr --> ThrowErr
```

### 4.2. Sơ đồ Trình tự Tool Dispatcher (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    participant Caller as RecoveryManager / Agent Executor
    participant Disp as ToolDispatcher Pipeline
    participant Rate as RateLimiter (Sliding Window)
    participant Audit as AuditLogRepository (DB)
    participant MCP as MCPClient
    participant Server as MCP Notion Server

    Caller->>Disp: call(tool_name, arguments, api_key, db, user)
    
    %% Bước 1
    Disp->>Disp: 1. validate_schema(tool, arguments)
    
    %% Bước 2 & 3
    Disp->>Disp: 2. check_authentication(api_key) & 3. check_scopes(user, tool)
    
    %% Bước 4
    Disp->>Rate: 4. check(user_id)
    Rate-->>Disp: Rate Limit OK (remaining 19/20)

    %% Bước 5
    Disp->>Audit: 5. create_audit_log(user_id, tool_name, arguments)
    Audit-->>Disp: log_entry (id="audit-uuid-1")

    %% Bước 6
    Disp->>MCP: 6. call_tool(mcp_tool_name, arguments)
    MCP->>Server: Gửi JSON-RPC Request qua Stdio/SSE
    Server-->>MCP: Phản hồi JSON {status: "success", data: [...]}
    MCP-->>Disp: result_data

    Disp->>Audit: update_audit_log(log_id, result=result_data, status="success")
    Disp-->>Caller: {"result": result_data}
```

---

## 5. ĐẶC TẢ API ENDPOINTS (FASTAPI)

### 5.1 Endpoint Thực Thi Trực Tiếp Question Agent
- **URL**: `POST /api/question/execute`
- **Mô tả**: Kích hoạt trực tiếp QuestionAgent pipeline (bỏ qua queue nếu cần phản hồi tức thì).
- **Request Body**:
```json
{
  "user_id": "user-123",
  "user_input": "Tạo 5 câu hỏi trắc nghiệm Toán lớp 12 về Đạo hàm",
  "api_key": "notion-or-system-key",
  "intent": "question_generation",
  "method": "notion",
  "max_iterations": 5
}
```
- **Response (200 OK)**:
```json
{
  "status": "success",
  "intent": "question_generation",
  "method": "notion",
  "final_answer": "Danh sách câu hỏi đạo hàm...",
  "tasks": [
    {
      "task_id": "task-01",
      "task_description": "Search Notion pages for derivative notes",
      "status": "passed"
    }
  ],
  "iterations_count": 1,
  "error": null
}
```

### 5.2 Endpoint Điều Phối Thông Minh (Orchestration Routing)
- **URL**: `POST /api/question/orchestrate`
- **Mô tả**: Gửi yêu cầu qua `OrchestrationAgent` để tự động phân tích intent, điều hướng sang `QuestionAgent` hoặc `LanguageAgent`.
- **Response (200 OK)**:
```json
{
  "status": "success",
  "current_intent": "question",
  "next_agent": "QuestionAgent",
  "current_task_status": "completed",
  "final_answer": "...",
  "rewrite_input": "Tạo 5 câu hỏi trắc nghiệm Toán lớp 12 về Đạo hàm"
}
```

---

## 6. LƯU Ý PHÁT TRIỂN & TRẠNG THÁI HIỆN TẠI
- **Message Queue**: Tạm thời bypass trong các bài test độc lập và API trực tiếp. Pipeline worker Celery vẫn duy trì tích hợp đầy đủ.
- **Knowledge Base**: Tạm thời bypass module Vector Database / ChromaDB, ưu tiên xử lý Notion MCP tools và LLM synthesis logic.
- **Môi trường chạy chuẩn**: Conda `D:\personal_project\envs\generation_question`.
