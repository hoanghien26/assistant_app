import express from "express";

const router = express.Router();

/**
 * Healthcheck Endpoint (Dùng cho Load Balancer / Orchestrator / Liveness probe)
 * Không yêu cầu Gateway Auth để orchestrator dễ dàng giám sát.
 */
router.get("/health", (req, res) => {
  res.status(200).json({
    status: "ok",
    service: "notion-mcp-server",
    timestamp: new Date().toISOString(),
    uptime: process.uptime(),
  });
});

export default router;
