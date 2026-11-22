/**
 * Gateway Authentication & Tenant Token Middleware
 * Kiểm tra bí mật Gateway và trích xuất Notion Token của từng user.
 */

export function authenticateGateway(req, res, next) {
  const expectedSecret = process.env.GATEWAY_SECRET || "supersecret-mcp-gateway-secret";

  // 1. Trích xuất Gateway Secret từ headers (hỗ trợ cả X-Gateway-Secret và Authorization header)
  let providedSecret = req.headers["x-gateway-secret"];

  if (!providedSecret && req.headers["authorization"]) {
    const authHeader = req.headers["authorization"];
    if (authHeader.startsWith("Bearer ")) {
      providedSecret = authHeader.substring(7).trim();
    }
  }

  // Checkpoint: Thiếu secret -> 401
  if (!providedSecret) {
    return res.status(401).json({
      jsonrpc: "2.0",
      error: {
        code: 401,
        message: "Unauthorized: Missing Gateway Secret. Backend must provide X-Gateway-Secret header.",
      },
      id: req.body?.id || null,
    });
  }

  // Checkpoint: Sai secret -> 403
  if (providedSecret !== expectedSecret) {
    return res.status(403).json({
      jsonrpc: "2.0",
      error: {
        code: 403,
        message: "Forbidden: Invalid Gateway Secret.",
      },
      id: req.body?.id || null,
    });
  }

  // 2. Trích xuất Notion Token cho request hiện tại
  // Ưu tiên header 'Notion-Token' riêng biệt
  let notionToken = req.headers["notion-token"];

  // Fallback: nếu X-Gateway-Secret đã được dùng cho gateway, thì Authorization có thể mang token Notion
  if (!notionToken && req.headers["x-gateway-secret"] && req.headers["authorization"]) {
    const authHeader = req.headers["authorization"];
    if (authHeader.startsWith("Bearer ")) {
      notionToken = authHeader.substring(7).trim();
    }
  }

  // Gán token vào request context (TUYỆT ĐỐI KHÔNG GHI LOG NỘI DUNG TOKEN)
  req.notionToken = notionToken;

  next();
}
