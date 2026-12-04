# Assistant App — Multi-Tenant Agentic Learning Assistant & AI Orchestration Framework

> **Status:** Active Development (Core Backend, Agentic Orchestration, Recovery & Model Hub implemented; E2E RAG pipeline & Frontend UI in progress)

A multi-tenant backend and agentic orchestration framework built with **FastAPI**, **LangGraph**, **Celery**, **Qdrant**, and **Model Context Protocol (MCP)**. Designed for personalized study assistance—supporting **Bloom's Taxonomy question generation**, interactive question editing, and knowledge Q&A over user-uploaded documents and Notion workspaces.

---

## Architecture Overview

```mermaid
flowchart TD
    Client([Client / API Consumer]) <-->|WebSocket| WSMgr[WebSocket Manager]
    Client -->|REST /auth, /api/conversations, /api/question, /api/jobs| API[FastAPI Gateway]

    API -->|JWT Auth & Tenant Isolation| Sec[Security Core: JWT HS256 / bcrypt]
    API -->|AsyncSession| DB[(PostgreSQL / Async SQLAlchemy)]
    API -->|Enqueue Long Tasks| Celery[Celery Worker]

    API --> OrchAgent[Orchestration Agent - LangGraph]
    Celery --> OrchAgent
    Celery -->|Publish Job Events| Redis[(Redis Pub/Sub & Cache)]
    Redis --> RedisListener[Redis Listener] --> WSMgr

    OrchAgent -->|Route & Rewrite| QAgent[Question Agent - LangGraph]

    subgraph QuestionAgentPipeline [Question Agent Pipeline]
        Classify[Intent Classification] --> Plan[Atomic Task Planning]
        Plan --> Execute[Parallel Fan-Out Execution]
        Execute --> Recovery[RecoveryManager & CircuitBreaker]
        Recovery --> Dispatcher[6-Step Tool Dispatcher]
        Dispatcher --> Discovery[2-Tier Semantic Tool Discovery]
        Dispatcher --> DocSearch[Qdrant Hybrid Search + Rerank]
        Dispatcher --> MCPClient[MCP Client Manager]
        MCPClient -->|Gateway Secret + Per-User Token| NotionMCP[Self-Hosted Notion MCP Server]
        Execute --> Observe[Observe & Judge / User Interrupt]
    end

    subgraph ModelHub [Unified Model Management Hub]
        LLM[LLM Factory & Fallback Chain]
        Embed[Embedding Orchestrator - Local & API]
        Rerank[Reranker Orchestrator - RRF Fallback]
        GPU[GPUModelRegistry & VRAM Eviction]
        Concurrency[Shared Concurrency & Lazy Load Locks]
    end

    QuestionAgentPipeline --> ModelHub
```

---

## Key Engineering Highlights

### 1. Multi-Agent Orchestration (`app/agent/`, `app/orchestration/`)
- **LangGraph State Machines**:
  - `OrchestrationAgent` routes user requests across specialized agents with structured output routing and fallback LLM pools.
  - `QuestionAgent` executes an iterative **Classify → Plan → Parallel Fan-Out → Observe/Judge → Synthesize** loop supporting Bloom's taxonomy question generation, editing, and document Q&A.
- **Pure Serializable State**: Separated state schemas (`GlobalChatbotState`, `QuestionAgentState`, `TaskDetail`) with runtime dependencies (`db`, `user_id`, `user_repo`) injected cleanly via LangGraph `RunnableConfig`.

### 2. Hierarchical Resilience & Fault Recovery (`app/core/recovery/`)
- **Failure-Domain-Aware Circuit Breaker** (`circuitbreaker.py`): Isolates failures across `AGENT`, `USER`, `TOOL`, `MODEL`, and `GLOBAL` domains with gradual recovery (`OPEN` → `HALF-OPEN` → `CLOSED`), preventing one user's invalid token or quota from tripping the circuit for others.
- **Error Classification & Policies** (`error_classifier.py`, `agent_recovery/`, `model_recovery/`):
  - Maps HTTP status codes, exceptions, and regex patterns into typed `ErrorType`s (`TIMEOUT`, `RATE_LIMIT`, `MODEL_OUT_OF_MEMORY`, `AUTH_EXPIRED`, `CONTEXT_LENGTH_EXCEEDED`, etc.).
  - Supports **Exponential Backoff with Jitter**, automatic token refresh triggers, prompt replanning, and cross-model fallback.
- **GPU OOM Auto-Recovery**: Classifies OOM kind (`BATCH` vs `CONTEXT` vs `CONTENTION`), dynamically scales down batch sizes via `RecoveryContext`, evicts idle models, and clears CUDA cache before retrying or falling back.

### 3. Unified Model Hub & Concurrency Control (`app/models/`)
- **Strategy + Factory + Registry Pattern** across LLM (`Google`, `XAI`), Embedding (`SentenceTransformer`, `FastEmbed`, `Cohere`, `OpenAI`, `Google`), and Reranker (`CrossEncoder`, `HFSequenceClassifier`, `Cohere`).
- **Concurrency & Anti-Thundering Herd** (`app/models/concurrency.py`):
  - Per-model `asyncio.Lock` (double-check locking) ensures concurrent multi-user requests only load a model once.
  - Per-model `asyncio.Semaphore` guards local GPU/CPU inference against OOM bursts; monotonic throttling protects cloud API endpoints from HTTP 429 rate limits.
- **Smart Fallback Ordering**: Ranks candidate models by `priority`, `cost` (zero-cost local vs token-metered API via `ModelCostConfig`), or **Reciprocal Rank Fusion (RRF)** combining both criteria.
- **GPU Lifecycle Management** (`app/models/gpu/`): `GPUModelRegistry` tracks loaded models with `ref_count` (`use_model` async context manager), idle timeouts, max TTL, and atomic eviction locking (`try_acquire_for_evict`).

### 4. 6-Step Tool Pipeline & Semantic Discovery (`app/tool/`)
- **Tool Execution Pipeline** (`registry.py`): Every tool invocation runs through:
  1. JSON Schema validation
  2. User authentication verification
  3. Required scope authorization
  4. Rate-limiting check
  5. Database Audit Log creation/update (`AuditLogRepository`)
  6. Execution with normalized exception handling & timeout wrapping
- **2-Tier Semantic Tool Discovery** (`discovery_tool.py`): Matches agent intent against available MCP servers and tools using TF-IDF & cosine similarity (`SIMILARITY_THRESHOLD`) to dynamically inject relevant tools into agent context.

### 5. Multi-Tenant Security & Self-Hosted Notion MCP (`mcp_server/notion/`, `app/services/auth/`)
- **Authentication & Tenant Isolation**: Custom JWT (`HS256`) + `bcrypt` password hashing; strict `user_id` scoping across all database queries (`Conversation`, `Message`, `Document`, `Job`, `OAuthConnection`).
- **OAuth Token Protection**: Notion OAuth2 tokens are encrypted at rest with **Fernet** (`AES-128-CBC + HMAC-SHA256`), protected against CSRF/replay attacks via one-time Redis OAuth states, and never logged or returned to clients.
- **Isolated MCP Microservice**: Express-based Notion MCP server (`@notionhq/notion-mcp-server`) running on an internal Docker network (`mcp-internal-net`), protected by `X-Gateway-Secret` and per-request `Notion-Token` passthrough without server-side token caching.

### 6. Async Backend & Real-Time Job Execution (`app/api/`, `app/worker/`, `app/core/`)
- **Async Data Layer**: Request-scoped `AsyncSession` (SQLAlchemy + `asyncpg`) with cursor-based pagination for conversations and documents.
- **Background Processing & WebSockets**: Celery workers execute long-running orchestration pipelines, publish progress/results to Redis Pub/Sub (`job_notifications`), and broadcast real-time updates to connected clients via `WebSocketManager`.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **API & Web** | FastAPI, Pydantic v2, Uvicorn, WebSockets |
| **Agent & AI Orchestration** | LangGraph, LangChain Core |
| **Models & Inference** | Google Gemini, xAI (Grok), Cohere, OpenAI, SentenceTransformers, FastEmbed, CrossEncoder, PyTorch |
| **Vector Search & Knowledge** | Qdrant (`AsyncQdrantClient`, Dense + BM25 Sparse RRF Hybrid Search) |
| **Database & Persistence** | PostgreSQL, Async SQLAlchemy (`asyncpg`), SQLite (local/test) |
| **Async Queue & Messaging** | Celery, Redis (Broker, Pub/Sub, OAuth State Store) |
| **MCP Integration** | Node.js / Express (`@notionhq/notion-mcp-server`), Docker Compose |
| **Security** | PyJWT (`HS256`), `bcrypt`, `cryptography` (Fernet) |
| **Testing** | Pytest, `pytest-asyncio`, `httpx` |

---

## Project Structure

```text
assistant_app/
├── app/
│   ├── agent/                  # OrchestrationAgent & QuestionAgent (LangGraph graphs & prompts)
│   ├── api/                    # FastAPI routers (auth, notion OAuth, conversations, questions, jobs) & schemas
│   ├── core/                   # Settings, JWT security, Fernet encryption, Redis listener, WebSocket manager
│   │   └── recovery/           # CircuitBreaker, ErrorClassifier, AgentRecoveryManager, ModelRecoveryManager
│   ├── db/                     # Async SQLAlchemy engine, ORM models, & multi-tenant repositories
│   ├── knowledge/              # Qdrant hybrid vector DB client, reranker wrappers & retrieval schemas
│   ├── mcp/                    # Multi-tenant MCP client manager & HTTP streamable session client
│   ├── models/                 # LLM, Embedding, Reranker orchestrators/factories/configs, GPU registry & concurrency
│   ├── orchestration/          # Serializable LangGraph states & recovery compatibility bridge
│   ├── services/               # Notion OAuth services
│   ├── tool/                   # 6-step ToolDispatcher, Semantic Discovery Tool, Qdrant Document Search Tool
│   └── worker/                 # Celery app & async orchestration background tasks
├── mcp_server/
│   ├── docker-compose.mcp.yml  # Isolated bridge network for internal MCP microservices
│   └── notion/                 # Self-hosted Notion MCP Server (Node.js/Express)
├── docs/                       # Architecture specs, design decisions (DESIGN.md), refactor plans & changelog
├── test/                       # Unit & integration test suites (agents, auths, core, mcp_tools, models, tasks)
├── .env.example                # Environment variables template
└── README.md
```

---

## API Overview

| Prefix | Router | Key Endpoints |
| :--- | :--- | :--- |
| `/health` | `app/main.py` | `GET /health` |
| `/auth` | `auth_router.py` | `POST /register`, `POST /login`, `GET /me` |
| `/auth/notion` | `notion_oauth_router.py` | `GET /connect`, `GET /callback`, `POST /disconnect`, `GET /status` |
| `/api/conversations` | `conversation_router.py` | `GET ""`, `POST ""`, `GET /{id}`, `PATCH /{id}`, `DELETE /{id}`, `POST /{id}/messages` |
| `/api/question` | `question_router.py` | `POST /execute`, `POST /orchestrate` |
| `/api/jobs` | `job_router.py` | `POST ""` (enqueue Celery job, returns `202 Accepted`) |

---

## Getting Started

### Prerequisites
- Python 3.12+
- PostgreSQL & Redis
- Qdrant (for document hybrid vector search)
- Node.js 18+ or Docker (for the self-hosted Notion MCP server)

### 1. Environment Configuration
Copy the example environment file and configure your keys and service URLs:

```bash
cp .env.example .env
```

Key variables in `.env` (see [app/core/config.py](app/core/config.py) for full settings):
- `DATABASE_URL`, `REDIS_URL`
- `JWT_SECRET_KEY`, `NOTION_TOKEN_ENCRYPTION_KEY`, `MCP_GATEWAY_SECRET`
- `GOOGLE_API_KEY`, `GEMINI_API_KEY`, `XAI_API_KEY`
- `NOTION_OAUTH_CLIENT_ID`, `NOTION_OAUTH_CLIENT_SECRET`, `NOTION_MCP_URL`

### 2. Start the Notion MCP Server (Optional / For Notion Tools)
```bash
cd mcp_server
docker compose -f docker-compose.mcp.yml up -d --build
```
*(Or run locally via Node.js inside `mcp_server/notion/` with `npm install && npm start`.)*

### 3. Run the FastAPI Server & Celery Worker
```bash
# Start FastAPI server
uvicorn app.main:app --reload --port 8000

# Start Celery worker (in a separate terminal)
celery -A app.worker.celery_app worker --loglevel=info
```

### 4. Run Tests
```bash
pytest test/ -v
```

---

## Current Status & Roadmap

### Implemented
- [x] JWT authentication, `bcrypt` password hashing, and multi-tenant user isolation
- [x] Encrypted Notion OAuth2 integration & self-hosted Notion MCP microservice
- [x] Conversation & message persistence with cursor pagination
- [x] `OrchestrationAgent` & `QuestionAgent` LangGraph pipelines
- [x] Hierarchical `CircuitBreaker`, `ErrorClassifier`, `AgentRecoveryManager`, and `ModelRecoveryManager`
- [x] Unified LLM, Embedding, and Reranker orchestrators with concurrency control, GPU VRAM registry, and RRF fallback
- [x] 6-step `ToolDispatcher` with audit logging & 2-tier semantic tool discovery
- [x] Celery worker + Redis Pub/Sub + WebSocket notification pipeline

### In Progress / Planned
- [ ] End-to-end document ingestion pipeline (chunking → Qdrant indexing → `search_document_in_qdrant` tool wiring)
- [ ] Root dependency lockfile (`requirements.txt` / `pyproject.toml`) & full-stack `docker-compose.yml`
- [ ] Frontend web client with real-time WebSocket updates & conversation sync

---

## Documentation

Further architectural details and design trade-offs are available in `docs/`:
- [System Architecture Specification](docs/system_architecture_specification.md)
- [Design Decisions (`DESIGN.md`)](docs/DESIGN.md)
- [Question Agent & Recovery Spec](docs/question_agent_spec.md)
- [Model Management Refactor Plan](docs/model_management_refactor_plan.md)
- [Changelog](docs/CHANGELOG.md)
