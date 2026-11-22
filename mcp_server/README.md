# MCP Servers Architecture (Multi-Tenant & Multi-Service)

Thư mục này chứa toàn bộ các **MCP Server nội bộ (Self-hosted)** của hệ thống, tuân thủ nghiêm ngặt đặc tả tại [Multi-tenant Notion.md](../Multi-tenant%20Notion.md) (Phase 3).

---

## 1. Kiến trúc Tổ chức Multi-Server

Hệ thống được thiết kế theo cấu trúc modular, mỗi MCP Server là một microservice độc lập đóng gói qua Docker:

```
mcp_server/
├── docker-compose.mcp.yml         # Điều phối tất cả các container MCP server (Private Network)
├── README.md                      # Tài liệu kiến trúc và hướng dẫn
│
├── notion/                        # [Service 1] Notion MCP Server (dùng @notionhq/notion-mcp-server)
│   ├── Dockerfile
│   ├── package.json
│   ├── .env.example
│   └── src/
│       ├── server.js              # Entrypoint HTTP/Express Server
│       ├── middleware/auth.js     # Gateway Secret validation (401/403)
│       ├── routes/health.js       # Healthcheck endpoint (GET /health)
│       ├── routes/mcp.js          # MCP JSON-RPC router (POST /mcp, /tools/call, /tools/list)
│       └── services/notion.js     # Khởi tạo Notion Client per-request với Notion-Token
│
├── google_drive/                  # [Service 2 - Sắp tới] Google Drive MCP Server
│   └── ...
└── slack/                         # [Service 3 - Sắp tới] Slack MCP Server
    └── ...
```

---

## 2. Tiêu chuẩn Bảo mật Multi-tenant & Network Policy

1. **Network Isolation**: Các MCP Server tuyệt đối **KHÔNG expose public port ra ngoài Internet**. Chúng chỉ chạy trong private network (`mcp-internal-net`) hoặc chỉ bind localhost (`127.0.0.1`), chỉ Backend API mới có quyền gọi.
2. **Gateway Secret**: Mọi request từ backend phải gửi kèm:
   - Header: `X-Gateway-Secret: <GATEWAY_SECRET>` hoặc `Authorization: Bearer <GATEWAY_SECRET>`.
   - Không có header $\rightarrow$ `401 Unauthorized`.
   - Sai secret $\rightarrow$ `403 Forbidden`.
3. **Per-user Token Passthrough**:
   - Token Notion của từng user được backend gửi qua header `Notion-Token: <token>`.
   - MCP Server khởi tạo Notion client độc lập cho **từng request**. Tuyệt đối **không lưu cache token** và **không log header này**.

---

## 3. Khởi chạy nhanh Notion MCP Server

### Chạy trực tiếp qua Node.js (Dev Local):
```bash
cd mcp_server/notion
npm install
cp .env.example .env
npm start
```

### Chạy qua Docker Compose:
```bash
docker compose -f docker-compose.mcp.yml up -d --build
```

### Kiểm tra Checkpoint (Phase 3 Checkpoint):
```bash
# 1. Health check (phải trả về 200 OK)
curl http://127.0.0.1:8001/health

# 2. Không có Authorization (phải trả về 401)
curl -X POST http://127.0.0.1:8001/mcp

# 3. Sai secret (phải trả về 403)
curl -X POST http://127.0.0.1:8001/mcp -H "X-Gateway-Secret: wrong-secret"

# 4. Đúng secret + Notion-Token (phải trả về kết quả tools)
curl -X POST http://127.0.0.1:8001/mcp \
  -H "X-Gateway-Secret: supersecret-mcp-gateway-secret" \
  -H "Notion-Token: secret_mock_notion_token" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc": "2.0", "method": "tools/list", "id": "1"}'
```
