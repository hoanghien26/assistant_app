import express from "express";
import cors from "cors";
import helmet from "helmet";
import dotenv from "dotenv";

import healthRouter from "./routes/health.js";
import mcpRouter from "./routes/mcp.js";

dotenv.config();

const app = express();
const PORT = process.env.PORT || 8001;

// Bảo vệ bảo mật HTTP headers & Cross-Origin
app.use(helmet());
app.use(cors());
app.use(express.json({ limit: "10mb" }));

// 1. Healthcheck Route (Public nội bộ cho Docker / Kubernetes / VPC)
app.use("/", healthRouter);

// 2. MCP JSON-RPC & Tools Routes (Protected bởi Gateway Secret)
app.use("/", mcpRouter);

// 3. Fallback 404 handler
app.use((req, res) => {
  res.status(404).json({
    jsonrpc: "2.0",
    error: {
      code: 404,
      message: `Endpoint ${req.method} ${req.url} không tồn tại trên Notion MCP Server.`,
    },
  });
});

// 4. Global Error Handler
app.use((err, req, res, next) => {
  // TUYỆT ĐỐI KHÔNG LOG CÁC HEADER CHỨA TOKEN HOẶC SECRET
  console.error(`[Notion MCP Server Error] ${err.message}`);
  res.status(500).json({
    jsonrpc: "2.0",
    error: {
      code: 500,
      message: "Lỗi hệ thống nội bộ từ Notion MCP Server.",
    },
  });
});

app.listen(PORT, () => {
  console.log(`[Notion MCP Server] Đang chạy tại cổng ${PORT} (Internal mode)`);
  console.log(`[Notion MCP Server] Gateway Secret: ${process.env.GATEWAY_SECRET ? "ĐÃ CẤU HÌNH" : "DÙNG MẶC ĐỊNH"}`);
});
