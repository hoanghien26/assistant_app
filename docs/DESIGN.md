# Design Decisions (DESIGN.md)

Tài liệu ghi nhận các quyết định thiết kế kiến trúc quan trọng cho hệ thống **Multi-tenant Agent Framework & Notion Integration**.

---

## 1. Quyết định: Cơ chế Định danh người dùng (User Identity Layer - Phase 1)

### Quyết định 1.1: Tự xây dựng module Auth gọn nhẹ thay vì dùng thư viện bên ngoài (FastAPI-Users/Authlib)

* **Context**: Hệ thống cần xác thực người dùng đăng ký, đăng nhập và truyền tải `user_id` an toàn qua các tầng Agentic và MCP tools.
* **Options đã cân nhắc**:
  1. *Dùng thư viện trọn gói (FastAPI-Users)*: Cung cấp sẵn OAuth, reset password, email verification nhưng ép buộc cấu trúc schema/ORM cố định, tăng độ phức tạp và khó tích hợp với model `User` hiện tại.
  2. *Tự xây dựng module Auth nội bộ*: Tận dụng `fastapi.security`, `PyJWT`, `bcrypt` và `UserRepository` sẵn có.
* **Chọn**: Option 2 (Tự xây dựng module Auth nội bộ).
* **Lý do**:
  - Codebase đã có sẵn mô hình `User` và `UserRepository`.
  - Giữ kiến trúc đơn giản, không mang dependency thừa, dễ dàng tùy biến cho luồng Notion OAuth ở Phase 2.
* **Trade-off chấp nhận**: Các tính năng nâng cao (quên mật khẩu, xác thực 2 lớp OTP) sẽ cần tự phát triển nếu có nhu cầu trong tương lai.

---

### Quyết định 1.2: Sử dụng JWT (Stateless Bearer Token) thay vì Session Cookie

* **Context**: Cần cơ chế lưu giữ trạng thái đăng nhập cho API endpoints và MCP client.
* **Options đã cân nhắc**:
  1. *Session-based Authentication (Cookie + Redis/DB)*: State được lưu trong DB/Redis, thu hồi tức thì nhưng đòi hỏi quản trị hạ tầng stateful và phức tạp khi phân tán microservice.
  2. *JWT (JSON Web Token - Stateless Bearer Token)*: Mang thông tin định danh `sub: user_id`, client gửi qua header `Authorization: Bearer <token>`.
* **Chọn**: Option 2 (JWT).
* **Lý do**:
  - Hệ thống là REST API phục vụ cho cả Web, Mobile App và các worker/agent nội bộ.
  - Phù hợp hoàn hảo với Phase 4 khi request `POST /chat` gửi token và dependency `get_current_user()` trích xuất `user_id` ngay lập tức mà không làm nghẽn DB.
* **Trade-off chấp nhận**: JWT khó thu hồi tức thì trước hạn sử dụng (giải quyết bằng việc thiết lập thời hạn token hợp lý và cơ chế verify chữ ký an toàn).

---

### Quyết định 1.3: Sử dụng thuật toán `bcrypt` để băm mật khẩu

* **Context**: Lưu trữ mật khẩu người dùng trong DB an toàn, chống tấn công dò mật khẩu và rò rỉ dữ liệu.
* **Options đã cân nhắc**:
  1. *SHA-256 / MD5*: Nhanh nhưng dễ bị tấn công Rainbow Table / Brute-force.
  2. *Bcrypt*: Thuật toán chuẩn công nghiệp, tự động kèm Salt ngẫu nhiên và có Work Factor chống lại GPU/ASIC attacks.
* **Chọn**: Option 2 (Bcrypt).
* **Lý do**:
  - Tuân thủ tiêu chuẩn bảo mật OWASP và tài liệu skill.
  - Được hỗ trợ mạnh mẽ bởi thư viện `bcrypt`.
* **Trade-off chấp nhận**: Chi phí tính toán CPU cao hơn các hàm băm đơn giản (đây là tính năng bảo mật mong muốn).

---

## 2. Quyết định: Notion OAuth Integration & Token Security (Phase 2)

### Quyết định 2.1: Mã hóa Token Notion bằng Fernet (`cryptography.fernet`)

* **Context**: Token truy cập Notion của người dùng (`access_token`) phải được lưu trữ trong cơ sở dữ liệu an toàn, tuân thủ nguyên tắc "Luôn encrypt, không có ngoại lệ", chống rò rỉ nếu database bị lộ hoặc dump trái phép.
* **Options đã cân nhắc**:
  1. *AWS KMS / HashiCorp Vault*: Giải pháp doanh nghiệp cao cấp nhất, phân tách khóa mã hóa độc lập với database. Tuy nhiên đòi hỏi hạ tầng Cloud bên ngoài, phức tạp và tốn kém khi chạy local/dev/on-premise.
  2. *AES-256-GCM thuần*: Chuẩn công nghiệp mã hóa authenticated, nhưng yêu cầu quản lý thủ công IV/Nonce ngẫu nhiên và Authentication Tag.
  3. *Fernet (`cryptography.fernet`)*: Xây dựng trên chuẩn **AES-128-CBC kết hợp HMAC-SHA256 authenticated symmetric encryption**. Tự động gắn kèm timestamp và chữ ký HMAC để chống giả mạo (tamper-proof).
* **Chọn**: Option 3 (Fernet).
* **Lý do**:
  - Có sẵn trong package chuẩn `cryptography`, không phụ thuộc vào hạ tầng cloud nhà cung cấp nào.
  - Mã hóa đối xứng có xác thực (Authenticated Encryption): Nếu dữ liệu ciphertext trong DB bị chỉnh sửa trái phép dù chỉ 1 bit, Fernet sẽ lập tức từ chối giải mã (`InvalidToken`).
  - Khóa bí mật `NOTION_TOKEN_ENCRYPTION_KEY` (32-byte url-safe base64 key) được nạp từ biến môi trường (`.env`), dễ dàng xoay vòng (key rotation) khi cần.
  - Tuân thủ quy tắc bảo mật: Không bao giờ log token ra console hay trả token về frontend.
* **Trade-off chấp nhận**: Nếu chuyển lên môi trường Multi-cloud Production quy mô lớn, sẽ cần bọc thêm một tầng Key Management Service (KMS) để bảo vệ khóa mã hóa gốc (Master Key).

---

### Quyết định 2.2: Quản lý OAuth State bằng Redis kết hợp In-Memory Fallback và cơ chế Single-use (Replay Attack Prevention)

* **Context**: Luồng OAuth 2.0 cần lưu tạm `state` ngẫu nhiên kèm `user_id` và `code_verifier` (PKCE) giữa 2 endpoint `/connect` và `/callback` để chống tấn công CSRF.
* **Options đã cân nhắc**:
  1. *Chỉ dùng In-Memory Dict*: Đơn giản nhưng không thể chia sẻ dữ liệu khi deploy multi-worker (Uvicorn workers) hoặc load balancer nhiều container.
  2. *Lưu vào Database Table*: Tạo thêm bảng giao dịch, phải có background worker dọn dẹp (cron job) các state hết hạn.
  3. *Redis kết hợp In-Memory Fallback*: Mặc định dùng Redis với TTL 10 phút (`SETEX`), tự động fallback sang in-memory dictionary có kiểm tra timestamp khi chạy trong môi trường test/dev độc lập không có Redis.
* **Chọn**: Option 3 (Redis + Fallback In-Memory).
* **Lý do**:
  - Dự án đã tích hợp sẵn Redis (`REDIS_URL`) phục vụ Celery và Pub/Sub.
  - TTL 10 phút tự động dọn dẹp các state mồ côi (user bấm connect nhưng không hoàn tất trên Notion).
  - Triển khai hàm `consume_state(state)`: Đọc và **xóa ngay lập tức** trong cùng một thao tác. Ngăn chặn triệt để tấn công Replay Attack (một callback code/state chỉ dùng được duy nhất 1 lần).

---

### Quyết định 2.3: Chiến lược Upsert Connection và Ràng buộc Duy nhất `(user_id, provider)`

* **Context**: Người dùng có thể bấm "Connect Notion" nhiều lần để ủy quyền lại hoặc đổi workspace. Database không được phép sinh ra các dòng duplicate cho cùng một user.
* **Options đã cân nhắc**:
  1. *Tạo dòng mới mỗi lần connect*: Gây duplicate, khó xác định token nào đang active, dễ leak dữ liệu cũ.
  2. *Upsert tại tầng Repository kết hợp Unique Constraint*: Đặt `UniqueConstraint("user_id", "provider")` trong database. Tại tầng ứng dụng, kiểm tra nếu user đã có connection với provider tương ứng thì cập nhật (`update`), nếu chưa thì thêm mới (`create`).
* **Chọn**: Option 2 (Upsert + Unique Constraint).
* **Lý do**:
  - Bảo đảm tính toàn vẹn dữ liệu ở cả 2 tầng: Application layer và Database constraint layer.
  - 1 user chỉ có tối đa 1 connection active với Notion tại một thời điểm. Khi reconnect, token mới sẽ ghi đè lên token cũ.
  - Khi disconnect, xóa bản ghi hoàn toàn hoặc thu hồi token, bảo đảm tenant isolation tuyệt đối.

---

### Quyết định 2.4: Tái cấu trúc MCP và Cơ chế Search Tool Động (Hierarchical Semantic Routing & On-Demand Discovery)

* **Context**: Khi hệ thống mở rộng, số lượng MCP tools và external servers tăng cao (Notion MCP server, Knowledge Base vector retrieval, Google Drive, v.v.). Nếu nạp tĩnh (hardcode) tất cả tools vào prompt của `QuestionAgent` ngay từ đầu sẽ gây phình prompt context, lãng phí token, tăng độ trễ và dẫn tới hiện tượng LLM hallucination khi lựa chọn công cụ.
* **Options đã cân nhắc**:
  1. *Nạp tĩnh toàn bộ tool definitions*: Khởi tạo agent với danh sách tất cả tool có sẵn trong hệ thống (`notion_search`, `notion_read`, `notion_write`, `kb_search`, ...).
  2. *LLM-driven Single-level Tool Search*: Sử dụng LLM để đọc danh sách toàn bộ server và tool description mỗi khi cần tìm kiếm.
  3. *Hierarchical Semantic Routing (2 tầng: Server -> Tool) qua TF-IDF & Cosine Similarity*: `QuestionAgent` khởi động nhẹ (lightweight) chỉ với `discovery_tool`. Khi agent cần công cụ thực hiện một tác vụ chưa biết, Planner phát sinh task gọi `discovery_tool`. `SemanticRouter` định tuyến 2 cấp độ:
     - **Cấp độ 1 (Server-level)**: Tìm Top-K Server phù hợp với `tool_request` dựa trên server description.
     - **Cấp độ 2 (Tool-level)**: Tìm Top-K Tool bên trong các server đã chọn, tính điểm kết hợp `0.3 * server_score + 0.7 * tool_score`, lọc theo `SIMILARITY_THRESHOLD`.
     - Các tool tìm được sẽ được nạp động vào `self.available_tools` của QuestionAgent để sử dụng trong các iteration tiếp theo.
* **Chọn**: Option 3 (Hierarchical Semantic Router + On-Demand Dynamic Discovery).
* **Lý do**:
  - **Decoupling tuyệt đối**: `QuestionAgent` không bị phụ thuộc tĩnh vào bất kỳ server MCP hay schema cụ thể nào. Notion MCP server được tách thành service riêng biệt (`mcp_server/notion`), giao tiếp chuẩn MCP.
  - **Tiết kiệm Token & Chi phí**: Prompt ban đầu chỉ chứa 1 tool duy nhất (`discovery_tool`). Chỉ những tool thực sự cần thiết cho tác vụ mới được phát hiện và nạp vào ngữ cảnh.
  - **Khả năng mở rộng không giới hạn**: Thêm mới một MCP server (ví dụ: Jira, Slack, Github) chỉ cần khai báo metadata vào catalog mà không cần chỉnh sửa code của QuestionAgent.


