import express from "express";
import { authenticateGateway } from "../middleware/auth.js";
import { NOTION_TOOLS, executeNotionTool } from "../services/notion_service.js";

const router = express.Router();

// Tất cả các route bên dưới bắt buộc phải qua Gateway Auth
router.use(authenticateGateway);

/**
 * 1. JSON-RPC 2.0 MCP Endpoint chuẩn (POST /mcp)
 * Phục vụ cho ClientSessionGroup / streamable_http_client / SessionGroup của backend
 */
router.post("/mcp", async (req, res) => {
  const { jsonrpc, method, params = {}, id } = req.body || {};

  try {
    // 1. MCP Lifecycle Handshake: initialize
    if (method === "initialize") {
      return res.status(200).json({
        jsonrpc: "2.0",
        result: {
          protocolVersion: params.protocolVersion || "2024-11-05",
          capabilities: {
            tools: {
              listChanged: false,
            },
          },
          serverInfo: {
            name: "notion-mcp-server",
            version: "1.0.0",
          },
        },
        id: id ?? null,
      });
    }

    // 2. MCP Notification: notifications/initialized (Không bắt buộc trả body, nhưng HTTP trả 200 hoặc 204)
    if (method === "notifications/initialized") {
      return res.status(200).json({
        jsonrpc: "2.0",
        result: {},
        id: id ?? null,
      });
    }

    if (method === "tools/list") {
      return res.status(200).json({
        jsonrpc: "2.0",
        result: {
          tools: NOTION_TOOLS,
        },
        id: id || null,
      });
    }

    if (method === "tools/call") {
      const { name, arguments: toolArgs } = params;
      if (!name) {
        return res.status(400).json({
          jsonrpc: "2.0",
          error: { code: -32602, message: "Thiếu trường 'name' của tool trong params." },
          id: id || null,
        });
      }

      // Token Notion được trích xuất từ header ở auth middleware
      const notionToken = req.notionToken;
      const result = await executeNotionTool(name, toolArgs, notionToken);

      return res.status(200).json({
        jsonrpc: "2.0",
        result,
        id: id || null,
      });
    }

    // Ping / Capabilities
    if (method === "ping") {
      return res.status(200).json({
        jsonrpc: "2.0",
        result: {},
        id: id || null,
      });
    }

    return res.status(400).json({
      jsonrpc: "2.0",
      error: { code: -32601, message: `Method '${method}' không được hỗ trợ.` },
      id: id || null,
    });
  } catch (error) {
    // Phân loại lỗi trả về
    const isAuthError =
      error.message?.includes("Missing Notion Token") ||
      error.status === 401 ||
      error.code === "unauthorized";

    const statusCode = isAuthError ? 401 : 500;

    return res.status(statusCode).json({
      jsonrpc: "2.0",
      error: {
        code: statusCode,
        message: error.message || "Internal MCP error",
      },
      id: id || null,
    });
  }
});

/**
 * 2. RESTful Tools Helper Endpoints (Phục vụ debug / inspect trực tiếp)
 */
router.get("/tools/list", (req, res) => {
  res.status(200).json({ tools: NOTION_TOOLS });
});

router.post("/tools/call", async (req, res) => {
  const { tool_name, arguments: toolArgs } = req.body || {};
  try {
    const result = await executeNotionTool(tool_name, toolArgs, req.notionToken);
    res.status(200).json({ status: "success", result });
  } catch (error) {
    const isAuthError = error.message?.includes("Missing Notion Token") || error.status === 401;
    res.status(isAuthError ? 401 : 500).json({
      status: "error",
      error: error.message,
    });
  }
});

export default router;
