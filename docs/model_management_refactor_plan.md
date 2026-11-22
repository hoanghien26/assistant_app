# Kế hoạch Tái cơ cấu Quản lý Model — `app/models`

> **Phiên bản**: 1.0.0 — 2026-11-16  
> **Mức ưu tiên**: Thay đổi ít nhất, hiệu quả cao nhất (backward-compat bắt buộc)  
> **Trạng thái**: Chờ implement

---

## 1. Bối cảnh & Vấn đề hiện tại

### 1.1 Cấu trúc hiện tại (trước khi refactor)

```
app/
├── models/
│   ├── schemas.py              # BaseModelConfig, ModelFailureDomain
│   ├── shemas.py               # backward-compat alias (typo cũ)
│   ├── llm_factory.py          # BaseLLMProvider, LLMFactory, LLM_ROUTER (singleton)
│   └── models_router/
│       ├── model_router.py     # HybridRouter (Rule→Semantic→LLM→Fallback)
│       ├── llm_router.py       # LLMRouter (LangGraph node)
│       └── schema.py           # LLMRouteDecision
│
├── knowledge/
│   └── reranker/               # ← cần di chuyển vào app/models/
│       ├── reranking_orchestrator.py
│       ├── factory.py          # backward-compat alias
│       ├── list_model.py       # RerankerConfig, list_reranking
│       ├── service.py
│       ├── interfaces.py
│       └── stragies/           # typo: nên là strategies
│           ├── cross_encoder.py
│           └── hf_sequence_classifier.py
│
├── memory/
│   └── embeddings/             # ← cần di chuyển vào app/models/
│       ├── factory.py          # EmbeddingFactory, EmbeddingRegistry
│       ├── interfaces.py       # EmbeddingStrategy (Protocol)
│       ├── service.py          # EmbeddingService
│       ├── __init__.py
│       └── strategies/
│           ├── fastembed.py
│           └── sentence_transformer.py
│
├── utils/                      # ← GPU management cần di chuyển vào app/models/gpu/
│   ├── gpu_registry.py         # GPUModelRegistry, GPUModelInfo, ModelRole, ModelState
│   ├── vram_probe.py           # CompositeMemoryProbe, MemoryProbe (Protocol)
│   └── evict_model.py          # evict_models(), MODEL_UNLOADERS dict
│
└── core/recovery/model_recovery/
    ├── model_recovery.py       # ModelRecoveryManager (đầy đủ nhất)
    └── model_oom.py            # OOMInspector, OOMSignalExtractor, OOMKind
```

### 1.2 Vấn đề logic & hiệu năng

#### ❶ Phân tán quản lý model (vấn đề thiết kế)

| Thành phần | Vị trí hiện tại | Vị trí lý tưởng |
|---|---|---|
| LLM factory/provider | `app/models/` | ✅ Đúng chỗ |
| Embedding factory/registry | `app/memory/embeddings/` | `app/models/embedding/` |
| Reranker factory/registry | `app/knowledge/reranker/` | `app/models/reranker/` |
| GPU registry/state | `app/utils/` | `app/models/gpu/` |
| OOM inspector | `app/core/recovery/model_recovery/` | Giữ nguyên (recovery logic) |

#### ❷ Điểm nghẽn hiệu năng (multi-user)

**A. Singleton LLM không thread-safe**
```python
# llm_factory.py — L111-116 — NGUY HIỂM
LLM_ROUTER = LLMFactory.create(...)   # singleton tại import time
GEMINI_2_5_FLASH = LLM_ROUTER
```
- Singleton tạo tại import-time → nhiều user dùng chung 1 instance LangChain
- LangChain `ChatModel` thường stateless (safe), nhưng nếu có trạng thái (memory, callbacks) thì race condition
- **Rủi ro thực sự**: nếu một request override temperature/kwargs → ảnh hưởng request khác

**B. EmbeddingRegistry không có async lock**
```python
# factory.py — EmbeddingFactory.create()
if embedding_registry.exists(name):  # check
    ...
strategy = strategy_class(...)       # create — có thể gọi nhiều lần đồng thời!
embedding_registry.register(name, entry)  # register
```
- Nếu 2 request cùng `create()` model chưa có trong registry → 2 instance cùng được tạo
- Instance thứ 2 raise `ValueError("already registered")` → crash request
- SentenceTransformer load model nặng (~500ms-2s): thundering herd nếu nhiều user request cùng lúc

**C. GPUModelRegistry không có lock**
```python
# gpu_registry.py — GPUModelRegistry
# _models: Dict[str, GPUModelInfo] — plain dict, không lock
def try_acquire_for_evict(self, model_id: str) -> bool:
    m.state = ModelState.UNLOADING   # không atomic trong Python asyncio
    return True
```
- `asyncio.Lock` chưa được dùng
- Nếu 2 coroutine cùng evict → double-evict (crash `unregister`)
- `update_state()` không atomic với `ref_count` (read-modify-write)

**D. MODEL_UNLOADERS dict thiếu lifecycle**
```python
# evict_model.py — L48
MODEL_UNLOADERS: dict[str, callable] = {}   # global dict, không có cleanup
```
- Không có cơ chế tự động register unloader khi load model
- Không có cơ chế tự unregister khi evict xong
- Caller phải tự quản lý → dễ memory leak

**E. HybridRouter không có fallback khi embedding/model lỗi**
```python
# model_router.py — _semantic_route
except Exception:
    logger.exception(...)
    return None   # → chuyển sang layer tiếp theo (OK)
```
- Semantic route exception được handle tốt
- Nhưng `_build_semantic_index()` không có retry → nếu embedding model lỗi lúc startup → router không có semantic index → toàn bộ queries rơi vào LLM route (tốn kém)

**F. evict_model.py có bug import**
```python
# evict_model.py — L4
from app.core.recovey.model_recovery import ModelRecoveryManager  # typo: "recovey"
```
- Typo `recovey` → `recovery` → `ImportError` lúc runtime

**G. model_oom.py có bug syntax**
```python
# model_oom.py — L134
def __init__(self, memory_probe: Optional[MemoryProbe] = None)):  # dấu ) thừa
...
# L165
return OOMKind.VRAM_CONTENTIONN  # typo double N
```

---

## 2. Kiến trúc mục tiêu

### 2.1 Cấu trúc thư mục mới

```
app/
├── models/                                 ← Hub quản lý tất cả models
│   ├── __init__.py
│   ├── schemas.py                          # BaseModelConfig, ModelFailureDomain (KHÔNG ĐỔI)
│   ├── shemas.py                           # backward-compat alias (KHÔNG ĐỔI)
│   │
│   ├── llm/                                # LLM management (refactor từ llm_factory.py)
│   │   ├── __init__.py
│   │   ├── factory.py                      # BaseLLMProvider, LLMFactory (move từ llm_factory.py)
│   │   ├── providers/
│   │   │   ├── __init__.py
│   │   │   ├── google.py                   # GoogleProvider
│   │   │   └── xai.py                      # XAIProvider
│   │   └── router/                         # (move từ models_router/)
│   │       ├── __init__.py
│   │       ├── hybrid_router.py            # HybridRouter
│   │       ├── llm_router.py               # LLMRouter (LangGraph)
│   │       └── schemas.py                  # LLMRouteDecision
│   │
│   ├── embedding/                          # (move từ memory/embeddings/)
│   │   ├── __init__.py
│   │   ├── factory.py                      # EmbeddingFactory, EmbeddingRegistry
│   │   ├── interfaces.py                   # EmbeddingStrategy Protocol
│   │   ├── service.py                      # EmbeddingService
│   │   └── strategies/
│   │       ├── __init__.py
│   │       ├── fastembed.py
│   │       └── sentence_transformer.py
│   │
│   ├── reranker/                           # (move từ knowledge/reranker/)
│   │   ├── __init__.py
│   │   ├── orchestrator.py                 # RerankingFactory, Registry, Orchestrator
│   │   ├── config.py                       # RerankerConfig, list_reranking
│   │   ├── service.py                      # RerankingService
│   │   ├── interfaces.py                   # RerankerStrategy ABC
│   │   └── strategies/                     # (fix typo từ stragies)
│   │       ├── __init__.py
│   │       ├── cross_encoder.py
│   │       └── hf_sequence_classifier.py
│   │
│   └── gpu/                                # (move từ utils/)
│       ├── __init__.py
│       ├── registry.py                     # GPUModelRegistry, GPUModelInfo, ModelRole, ModelState
│       ├── vram_probe.py                   # CompositeMemoryProbe, MemoryProbe
│       └── evict.py                        # evict_models(), MODEL_UNLOADERS
│
├── memory/
│   └── embeddings/                         # ← GIỮ NGUYÊN (backward-compat shim)
│       ├── __init__.py                     # re-export từ app.models.embedding
│       ├── factory.py                      # re-export
│       ├── interfaces.py                   # re-export
│       ├── service.py                      # re-export
│       └── strategies/ → re-export
│
├── knowledge/
│   └── reranker/                           # ← GIỮ NGUYÊN (backward-compat shim)
│       ├── __init__.py                     # re-export từ app.models.reranker
│       ├── reranking_orchestrator.py       # re-export
│       ├── factory.py                      # re-export
│       └── ...
│
└── utils/
    ├── gpu_registry.py                     # re-export từ app.models.gpu.registry
    ├── vram_probe.py                       # re-export từ app.models.gpu.vram_probe
    └── evict_model.py                      # re-export từ app.models.gpu.evict
```

### 2.2 Luồng dữ liệu sau refactor

```
Request (user_id)
      │
      ▼
 ModelOrchestrator (app/models/__init__.py)
      │
      ├─► LLM Pool          ─► app/models/llm/factory.py
      │       └── HybridRouter ─► Rule → Semantic → LLM → Fallback
      │
      ├─► Embedding Pool    ─► app/models/embedding/factory.py
      │       └── EmbeddingRegistry (async-safe, với asyncio.Lock)
      │
      ├─► Reranker Pool     ─► app/models/reranker/orchestrator.py
      │       └── RerankingRegistry + RRF fallback
      │
      └─► GPU Manager       ─► app/models/gpu/registry.py
              ├── GPUModelRegistry (nguồn sự thật về VRAM)
              ├── VRAMProbe (NVML → Torch → psutil)
              └── Evict Policy (priority + LRU)
```

---

## 3. Cơ chế Fallback cho từng loại Model

### 3.1 LLM Fallback (ưu tiên cao)

```
Yêu cầu LLM
      │
      ├─[1] Primary model (HybridRouter quyết định)
      │       └── Nếu lỗi (timeout/rate-limit/OOM):
      │
      ├─[2] ModelRecoveryManager.execute_with_recovery()
      │       ├── RETRY_BACKOFF (timeout, connection, rate-limit)
      │       ├── CHANGE_PARAMS (OOM → giảm batch, truncate context)
      │       └── FALLBACK → chuyển xuống [3]
      │
      ├─[3] Fallback provider (theo thứ tự cost):
      │       google/gemini-flash → xai/grok → openai/gpt-4o-mini
      │       (cấu hình trong LLMFactory._fallback_chain)
      │
      └─[4] Emergency: gemini-1.5-flash (always available, cheap)
```

**Config cần thêm**:
```python
# app/models/llm/factory.py
class LLMFallbackChain:
    chain: list[tuple[str, str]] = [
        ("google", "gemini-2.5-flash"),    # primary
        ("google", "gemini-1.5-flash"),    # cheap fallback
        ("xai",    "grok-beta"),            # alternative
    ]
```

### 3.2 Embedding Fallback (quan trọng cho routing)

```
Yêu cầu Embedding
      │
      ├─[1] Primary embedding model (đã load, từ EmbeddingRegistry)
      │       └── Nếu lỗi:
      │
      ├─[2] Dimension-compatible fallback:
      │       cùng dimension → safe (Qdrant collection không đổi)
      │       khác dimension → KHÔNG fallback sang model mới → phải dùng [3]
      │
      ├─[3] Degraded mode:
      │       - BM25 (lexical only, không cần embedding)
      │       - Trả empty embedding [0.0 * dim] nếu query routing
      │
      └─[4] Fail-fast: raise ModelInferenceError
              (tốt hơn trả embedding sai → kết quả retrieval sai)
```

**Rule cần enforce**:
> ⚠️ Embedding model fallback **PHẢI** cùng `embedding_size`. Nếu không, Qdrant collection sẽ reject vector → data corruption.

### 3.3 Reranker Fallback (đã implement RRF)

```
Yêu cầu Rerank [docs]
      │
      ├─[1] Primary reranker (CrossEncoder / HFClassifier)
      │       └── Nếu lỗi:
      │
      ├─[2] Fallback reranker (theo RRF từ list_reranking())
      │       Chọn model: sort by RRF(priority, cost)
      │       └── Nếu tất cả rerankers lỗi:
      │
      └─[3] No-rerank passthrough:
              trả docs theo thứ tự retrieval gốc (retrieval score)
              (tệ hơn nhưng không fail)
```

---

## 4. Kế hoạch Implement (thứ tự an toàn)

> **Nguyên tắc**: Mỗi bước phải pass test trước khi sang bước tiếp theo.  
> **Mỗi bước**: Copy → backward-compat shim → test → (xóa sau sprint sau).

---

### PHASE 1 — Sửa Bug Hiện Tại (ưu tiên cao, không cần refactor)

**Mục tiêu**: Fix các bug sẽ gây crash ở production, không cần tái cơ cấu.

#### Task 1.1 — Fix `evict_model.py` (typo import + thiếu import)

**File**: `app/utils/evict_model.py`

```python
# HIỆN TẠI (line 4) — sai:
from app.core.recovey.model_recovery import ModelRecoveryManager  # typo "recovey"

# SỬA THÀNH:
from app.core.recovery.model_recovery import ModelRecoveryManager

# THÊM missing imports ở đầu file:
from typing import List
from app.utils.vram_probe import CompositeMemoryProbe   # vram_probe thiếu import
```

**Vấn đề bổ sung**:
- `vram_probe` được dùng ở L53 nhưng chưa được import/khởi tạo
- `recovery_manager` tạo ở module-level (L51-54) → tạo lúc import, có thể fail nếu deps chưa sẵn sàng → nên lazy-init

**Fix**:
```python
# Thêm vào cuối file, thay thế lines 51-54:
_vram_probe: Optional[CompositeMemoryProbe] = None
_recovery_manager: Optional[ModelRecoveryManager] = None

def get_recovery_manager() -> ModelRecoveryManager:
    global _vram_probe, _recovery_manager
    if _recovery_manager is None:
        _vram_probe = CompositeMemoryProbe()
        _recovery_manager = ModelRecoveryManager(
            max_retries=3,
            vram_probe=_vram_probe,
        )
    return _recovery_manager
```

#### Task 1.2 — Fix `model_oom.py` (syntax errors)

**File**: `app/core/recovery/model_recovery/model_oom.py`

| Dòng | Lỗi | Fix |
|------|-----|-----|
| L134 | `))`  thừa dấu đóng ngoặc | Xóa 1 dấu `)` |
| L165 | `VRAM_CONTENTIONN` (typo 2 chữ N) | Sửa thành `VRAM_CONTENTION` |
| L4 | Thiếu `from enum import Enum` | Thêm import |
| L1 | Thiếu `from typing import Optional, Tuple, Any` | Thêm imports |
| Toàn file | Thiếu `import re` | Thêm import |
| Toàn file | Thiếu `_GIB`, `_MIB` constants | Thêm `_GIB = 1024**3; _MIB = 1024**2` |
| Toàn file | Thiếu `OOM_PATTERNS` | Thêm list các regex patterns |
| Toàn file | Thiếu `from dataclasses import dataclass` | Thêm import |
| Toàn file | `MemoryProbe`, `CompositeMemoryProbe` chưa được import | Import từ `vram_probe.py` |

#### Task 1.3 — Thêm asyncio.Lock cho EmbeddingRegistry

**File**: `app/memory/embeddings/factory.py`

```python
import asyncio

class EmbeddingRegistry:
    def __init__(self):
        self._registry: dict[str, EmbeddingEntry] = {}
        self._lock = asyncio.Lock()   # THÊM

class EmbeddingFactory:
    @classmethod
    async def create_safe(cls, name, provider, model_name, **kwargs) -> EmbeddingService:
        """Thread-safe version dùng cho multi-user."""
        async with embedding_registry._lock:
            if embedding_registry.exists(name):
                return embedding_registry.get_service(name)
            # ... rest of create logic
```

> **Lưu ý**: `create()` sync vẫn giữ nguyên cho backward-compat. Thêm `create_safe()` async mới.

#### Task 1.4 — Thêm asyncio.Lock cho GPUModelRegistry

**File**: `app/utils/gpu_registry.py`

```python
import asyncio
import threading

class GPUModelRegistry:
    def __init__(self):
        self._models: Dict[str, GPUModelInfo] = {}
        self._lock = threading.Lock()  # dùng threading.Lock vì có thể gọi từ sync code

    def try_acquire_for_evict(self, model_id: str) -> bool:
        with self._lock:   # THÊM lock
            m = self._models.get(model_id)
            if not m or not m.evictable:
                return False
            m.state = ModelState.UNLOADING
            return True

    def update_state(self, model_id: str, state: ModelState,
                     ref_count: Optional[int] = None) -> None:
        with self._lock:   # THÊM lock
            if m := self._models.get(model_id):
                m.state = state
                if ref_count is not None:
                    m.ref_count = ref_count
                if state in (ModelState.ACTIVE, ModelState.IDLE):
                    m.last_used_at = time.time()
```

---

### PHASE 2 — Di chuyển vào `app/models/` (tái cơ cấu chính)

**Mục tiêu**: Tập trung quản lý model, backward-compat hoàn toàn.

#### Task 2.1 — Tạo `app/models/gpu/`

**Bước**:
1. Tạo folder `app/models/gpu/`
2. Copy (không xóa) `gpu_registry.py` → `app/models/gpu/registry.py`
3. Copy `vram_probe.py` → `app/models/gpu/vram_probe.py`
4. Copy `evict_model.py` (đã fix) → `app/models/gpu/evict.py`
5. Tạo `app/models/gpu/__init__.py`:
   ```python
   from app.models.gpu.registry import GPUModelRegistry, GPUModelInfo, ModelRole, ModelState, gpu_registry
   from app.models.gpu.vram_probe import CompositeMemoryProbe, MemoryProbe, MemoryInfo
   from app.models.gpu.evict import evict_models, MODEL_UNLOADERS, get_recovery_manager
   __all__ = [...]
   ```
6. Tạo backward-compat shim tại `app/utils/gpu_registry.py`:
   ```python
   # backward-compat: re-export từ app.models.gpu
   from app.models.gpu.registry import *
   from app.models.gpu.registry import __all__
   ```
7. Tạo backward-compat shim tại `app/utils/vram_probe.py` và `app/utils/evict_model.py`

**Files cần tạo/sửa**:
- `app/models/gpu/__init__.py` (TẠO MỚI)
- `app/models/gpu/registry.py` (COPY + THÊM lock)
- `app/models/gpu/vram_probe.py` (COPY)
- `app/models/gpu/evict.py` (COPY + FIX bugs)
- `app/utils/gpu_registry.py` (SỬA → shim)
- `app/utils/vram_probe.py` (SỬA → shim)
- `app/utils/evict_model.py` (SỬA → shim)

#### Task 2.2 — Tạo `app/models/embedding/`

**Bước**:
1. Tạo folder `app/models/embedding/` và `app/models/embedding/strategies/`
2. Copy toàn bộ `app/memory/embeddings/` → `app/models/embedding/`
   - `factory.py` → `app/models/embedding/factory.py` (thêm `create_safe()`)
   - `interfaces.py` → `app/models/embedding/interfaces.py`
   - `service.py` → `app/models/embedding/service.py`
   - `strategies/*.py` → `app/models/embedding/strategies/`
3. Tạo `app/models/embedding/__init__.py`
4. Tạo backward-compat shim tại `app/memory/embeddings/__init__.py`:
   ```python
   # backward-compat: tất cả import đều re-export từ app.models.embedding
   from app.models.embedding import *
   from app.models.embedding.factory import EmbeddingFactory, EmbeddingRegistry, embedding_registry, EmbeddingEntry
   from app.models.embedding.service import EmbeddingService
   from app.models.embedding.interfaces import EmbeddingStrategy
   ```
5. Sửa `app/memory/embeddings/factory.py` → shim re-export
6. Sửa `app/memory/embeddings/service.py` → shim re-export
7. Sửa `app/memory/embeddings/interfaces.py` → shim re-export

#### Task 2.3 — Tạo `app/models/reranker/`

**Bước**:
1. Tạo folder `app/models/reranker/` và `app/models/reranker/strategies/`
2. Copy:
   - `reranking_orchestrator.py` → `app/models/reranker/orchestrator.py`
   - `list_model.py` → `app/models/reranker/config.py`
   - `service.py` → `app/models/reranker/service.py`
   - `interfaces.py` → `app/models/reranker/interfaces.py`
   - `stragies/*.py` → `app/models/reranker/strategies/` (fix typo)
3. Update imports trong `orchestrator.py` để trỏ đúng vào `app.models.reranker.*`
4. Tạo `app/models/reranker/__init__.py`
5. Tạo backward-compat shims tại `app/knowledge/reranker/`:
   ```python
   # app/knowledge/reranker/reranking_orchestrator.py → shim
   from app.models.reranker.orchestrator import *
   ```

#### Task 2.4 — Tái cơ cấu `app/models/llm/`

**Bước**:
1. Tạo folder `app/models/llm/` và `app/models/llm/providers/`
2. Tách `llm_factory.py`:
   - Provider classes → `app/models/llm/providers/google.py`, `xai.py`
   - `LLMFactory` → `app/models/llm/factory.py`
   - Singleton `LLM_ROUTER` → lazy init (xem mục 4.3)
3. Di chuyển `models_router/` → `app/models/llm/router/`
4. Tạo backward-compat tại `app/models/llm_factory.py`:
   ```python
   from app.models.llm.factory import LLMFactory, BaseLLMProvider
   from app.models.llm.factory import LLM_ROUTER, GEMINI_2_5_FLASH
   ```

#### Task 2.5 — Fix Singleton LLM_ROUTER

**File**: `app/models/llm/factory.py` (mới)

```python
# THAY VÌ:
LLM_ROUTER = LLMFactory.create(...)    # module-level, tạo tại import

# DÙNG lazy singleton:
_llm_router = None

def get_llm_router() -> BaseChatModel:
    global _llm_router
    if _llm_router is None:
        _llm_router = LLMFactory.create(
            provider="google",
            model_name="gemini-2.5-flash",
            api_key=settings.GOOGLE_API_KEY or settings.GEMINI_API_KEY,
        )
    return _llm_router

# backward-compat property (lazy):
class _LazyLLMRouter:
    def __getattr__(self, name):
        return getattr(get_llm_router(), name)

LLM_ROUTER = _LazyLLMRouter()      # proxy object, không tạo ChatModel ngay
GEMINI_2_5_FLASH = LLM_ROUTER
```

---

### PHASE 3 — Thêm Concurrency Safety (nâng cao)

**Mục tiêu**: Hệ thống safe cho multi-user concurrent requests.

#### Task 3.1 — Model Loading Semaphore

**Problem**: Nhiều user cùng request 1 embedding/reranker model chưa load → thundering herd.

**Solution**: Dùng `asyncio.Event` hoặc `asyncio.Lock` per model_name:

```python
# app/models/embedding/factory.py
class EmbeddingFactory:
    _loading_locks: dict[str, asyncio.Lock] = {}
    _registry_lock = asyncio.Lock()

    @classmethod
    async def get_or_create(cls, name: str, provider: str, model_name: str, **kwargs) -> EmbeddingService:
        # Phase 1: check nếu đã có (không lock)
        if embedding_registry.exists(name):
            return embedding_registry.get_service(name)

        # Phase 2: lấy/tạo per-model lock
        async with cls._registry_lock:
            if name not in cls._loading_locks:
                cls._loading_locks[name] = asyncio.Lock()
            model_lock = cls._loading_locks[name]

        # Phase 3: load với per-model lock (chỉ 1 request được load)
        async with model_lock:
            # Double-check sau khi có lock
            if embedding_registry.exists(name):
                return embedding_registry.get_service(name)
            # ... load model
```

#### Task 3.2 — Ref-count cho GPU models

**Problem**: Eviction race khi model đang được dùng.

**Solution**: Context manager tăng/giảm `ref_count`:

```python
# app/models/gpu/registry.py
from contextlib import asynccontextmanager

class GPUModelRegistry:
    @asynccontextmanager
    async def use_model(self, model_id: str):
        """Context manager tăng ref_count khi dùng, giảm khi xong."""
        with self._lock:
            m = self._models.get(model_id)
            if m:
                m.ref_count += 1
                m.state = ModelState.ACTIVE
        try:
            yield
        finally:
            with self._lock:
                m = self._models.get(model_id)
                if m:
                    m.ref_count = max(0, m.ref_count - 1)
                    if m.ref_count == 0:
                        m.state = ModelState.IDLE

# Dùng trong inference:
async with gpu_registry.use_model("cross-encoder-ms-marco"):
    scores = await reranker.rerank(query, docs)
```

#### Task 3.3 — MODEL_UNLOADERS lifecycle tự động

**Problem**: `MODEL_UNLOADERS` phải được đăng ký thủ công → dễ quên.

**Solution**: Interface `Unloadable` + auto-register trong factory:

```python
# app/models/gpu/evict.py
class Unloadable(Protocol):
    async def unload(self) -> None: ...

class ModelUnloaderRegistry:
    _unloaders: dict[str, Unloadable] = {}

    def register(self, model_id: str, unloader: Unloadable) -> None:
        self._unloaders[model_id] = unloader

    def unregister(self, model_id: str) -> None:
        self._unloaders.pop(model_id, None)

    async def evict(self, model_id: str) -> bool:
        unloader = self._unloaders.get(model_id)
        if unloader:
            await unloader.unload()
        self.unregister(model_id)
        return unloader is not None

model_unloader_registry = ModelUnloaderRegistry()
MODEL_UNLOADERS = model_unloader_registry  # backward-compat alias
```

---

### PHASE 4 — Thêm `app/models/__init__.py` Facade

**Mục tiêu**: Một điểm truy cập duy nhất cho tất cả model management.

```python
# app/models/__init__.py
"""
Central model management hub.
Import từ đây để truy cập tất cả models.
"""
from app.models.schemas import BaseModelConfig, ModelFailureDomain

# Lazy imports để tránh circular và tránh load heavy deps ngay
def get_llm_factory():
    from app.models.llm.factory import LLMFactory
    return LLMFactory

def get_embedding_factory():
    from app.models.embedding.factory import EmbeddingFactory
    return EmbeddingFactory

def get_reranker_orchestrator():
    from app.models.reranker.orchestrator import RerankOrchestrtor
    return RerankOrchestrtor

def get_gpu_registry():
    from app.models.gpu.registry import gpu_registry
    return gpu_registry

__all__ = [
    "BaseModelConfig", "ModelFailureDomain",
    "get_llm_factory", "get_embedding_factory",
    "get_reranker_orchestrator", "get_gpu_registry",
]
```

---

## 5. Danh sách File cần tạo/sửa/xóa

### 5.1 Files cần TẠO MỚI

| File | Nội dung | Phase |
|------|----------|-------|
| `app/models/__init__.py` | Facade, lazy imports | 4 |
| `app/models/gpu/__init__.py` | Re-export từ gpu/ | 2 |
| `app/models/gpu/registry.py` | GPUModelRegistry (+ lock) | 2 |
| `app/models/gpu/vram_probe.py` | CompositeMemoryProbe | 2 |
| `app/models/gpu/evict.py` | evict_models + ModelUnloaderRegistry | 2+3 |
| `app/models/embedding/__init__.py` | Re-export | 2 |
| `app/models/embedding/factory.py` | EmbeddingFactory + get_or_create | 2+3 |
| `app/models/embedding/interfaces.py` | EmbeddingStrategy Protocol | 2 |
| `app/models/embedding/service.py` | EmbeddingService | 2 |
| `app/models/embedding/strategies/__init__.py` | Re-export | 2 |
| `app/models/embedding/strategies/fastembed.py` | FastEmbedStrategy | 2 |
| `app/models/embedding/strategies/sentence_transformer.py` | SentenceTransformerStrategy | 2 |
| `app/models/reranker/__init__.py` | Re-export | 2 |
| `app/models/reranker/orchestrator.py` | Orchestrator + Factory + Registry | 2 |
| `app/models/reranker/config.py` | RerankerConfig, list_reranking | 2 |
| `app/models/reranker/service.py` | RerankingService | 2 |
| `app/models/reranker/interfaces.py` | RerankerStrategy ABC | 2 |
| `app/models/reranker/strategies/__init__.py` | Re-export | 2 |
| `app/models/reranker/strategies/cross_encoder.py` | CrossEncoderStrategy | 2 |
| `app/models/reranker/strategies/hf_sequence_classifier.py` | HFSequenceClassifierStrategy | 2 |
| `app/models/llm/__init__.py` | Re-export | 2 |
| `app/models/llm/factory.py` | LLMFactory + lazy singleton | 2 |
| `app/models/llm/providers/__init__.py` | Re-export | 2 |
| `app/models/llm/providers/google.py` | GoogleProvider | 2 |
| `app/models/llm/providers/xai.py` | XAIProvider | 2 |
| `app/models/llm/router/__init__.py` | Re-export | 2 |
| `app/models/llm/router/hybrid_router.py` | HybridRouter | 2 |
| `app/models/llm/router/llm_router.py` | LLMRouter | 2 |
| `app/models/llm/router/schemas.py` | LLMRouteDecision | 2 |

### 5.2 Files cần SỬA

| File | Thay đổi | Phase |
|------|----------|-------|
| `app/utils/evict_model.py` | Fix typo import + lazy init | 1 |
| `app/core/recovery/model_recovery/model_oom.py` | Fix syntax errors + missing imports | 1 |
| `app/memory/embeddings/factory.py` | Thêm asyncio.Lock | 1 |
| `app/utils/gpu_registry.py` | Thêm threading.Lock | 1 |
| `app/memory/embeddings/__init__.py` | Chuyển thành shim → `app.models.embedding` | 2 |
| `app/memory/embeddings/factory.py` | Chuyển thành shim | 2 |
| `app/memory/embeddings/service.py` | Chuyển thành shim | 2 |
| `app/memory/embeddings/interfaces.py` | Chuyển thành shim | 2 |
| `app/knowledge/reranker/reranking_orchestrator.py` | Chuyển thành shim | 2 |
| `app/knowledge/reranker/factory.py` | Chuyển thành shim | 2 |
| `app/knowledge/reranker/list_model.py` | Chuyển thành shim | 2 |
| `app/knowledge/reranker/service.py` | Chuyển thành shim | 2 |
| `app/models/llm_factory.py` | Chuyển thành shim → `app.models.llm` | 2 |
| `app/utils/gpu_registry.py` | Chuyển thành shim → `app.models.gpu` | 2 |
| `app/utils/vram_probe.py` | Chuyển thành shim → `app.models.gpu` | 2 |
| `app/utils/evict_model.py` | Chuyển thành shim → `app.models.gpu` | 2 |

### 5.3 Files KHÔNG xóa (giữ làm shim)

> Tất cả files ở vị trí cũ được giữ lại làm backward-compat shim, không xóa.  
> Chỉ xóa sau khi toàn bộ codebase đã được update import.

---

## 6. Bugs cần Fix ngay (Phase 1 — Không cần refactor)

### 6.1 Danh sách bug quan trọng nhất

| Priority | File | Bug | Impact |
|----------|------|-----|--------|
| 🔴 P0 | `evict_model.py:4` | Typo `recovey` → `recovery` trong import | `ImportError` lúc runtime |
| 🔴 P0 | `model_oom.py:134` | Dấu `)` thừa trong `__init__` | `SyntaxError` → module không load được |
| 🔴 P0 | `model_oom.py:165` | `VRAM_CONTENTIONN` typo | `AttributeError` lúc runtime |
| 🔴 P0 | `model_oom.py` | Thiếu `import re`, `_GIB`, `_MIB`, `OOM_PATTERNS` | `NameError` |
| 🔴 P0 | `evict_model.py:51-54` | `recovery_manager` tạo ở module-level với `vram_probe` chưa import | `NameError` |
| 🟡 P1 | `gpu_registry.py` | Không có lock → race condition khi evict | Data corruption |
| 🟡 P1 | `embeddings/factory.py` | Không có lock → double-load model | ValueError hoặc thundering herd |
| 🟡 P1 | `llm_factory.py:111` | Singleton tạo tại import-time → fail khi API key chưa set | Startup crash |
| 🟢 P2 | `knowledge/reranker/stragies/` | Typo folder name `stragies` | Confusing, sẽ gây lỗi nếu rename |

---

## 7. Test Plan

### 7.1 Tests cần chạy sau mỗi Phase

```bash
# Từ d:\personal_project\assitant_app
# Dùng BypassSandbox: true vì async pytest trên Windows

python -m pytest test/ -v --tb=short

# Specific test files:
python -m pytest test/core/test_circuitbreaker.py -v
python -m pytest test/core/test_recovery.py -v
python -m pytest test/models/ -v         # (cần tạo)
python -m pytest test/knowledge/ -v
```

### 7.2 Test mới cần viết

| Test file | Nội dung |
|-----------|----------|
| `test/models/test_embedding_concurrency.py` | Test async lock trong EmbeddingFactory |
| `test/models/test_gpu_registry.py` | Test thread-safety GPUModelRegistry |
| `test/models/test_llm_factory.py` | Test lazy singleton LLM_ROUTER |
| `test/models/test_model_unloader_registry.py` | Test ModelUnloaderRegistry lifecycle |

---

## 8. Thứ tự thực hiện cho Agent

```
PHASE 1 (Fix bugs — ưu tiên nhất):
  [x] Task 1.1: Fix evict_model.py imports
  [x] Task 1.2: Fix model_oom.py syntax errors
  [x] Task 1.3: Thêm asyncio.Lock cho EmbeddingRegistry
  [x] Task 1.4: Thêm threading.Lock cho GPUModelRegistry
  → Chạy test, verify pass

PHASE 2 (Restructure):
  [x] Task 2.1: Tạo app/models/gpu/
  [x] Task 2.2: Tạo app/models/embedding/
  [x] Task 2.3: Tạo app/models/reranker/
  [x] Task 2.4: Tái cơ cấu app/models/llm/
  [x] Task 2.5: Fix Singleton LLM_ROUTER
  → Tạo tất cả shim files
  → Chạy test, verify backward-compat

PHASE 3 (Concurrency):
  [x] Task 3.1: Model Loading Semaphore
  [x] Task 3.2: Ref-count context manager
  [x] Task 3.3: ModelUnloaderRegistry
  → Viết concurrency tests
  → Chạy tests

PHASE 4 (Facade):
  [x] Task 4.1: app/models/__init__.py facade
  → Chạy toàn bộ test suite
  → Verify không có import error
```

---

## 9. Quy ước Code

- **Tất cả model loading đều async**: Dùng `async def get_or_create()` cho factories
- **Lazy singleton**: Không tạo heavy objects ở module-level
- **Backward-compat**: Mọi file cũ phải re-export toàn bộ public API
- **Lock strategy**: 
  - `asyncio.Lock` cho code async (embedding/reranker inference)
  - `threading.Lock` cho code sync (GPU registry state updates)
- **Circular import**: Dùng lazy import bên trong function/`__getattr__` nếu cần

---

*Tài liệu này được tạo bởi agent phân tích. Agent thực hiện hãy follow thứ tự Phase 1 → 2 → 3 → 4, chạy test sau mỗi Phase trước khi tiếp tục.*
