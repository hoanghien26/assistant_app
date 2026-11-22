# ===================================================================
# Detecting OOM Error
# ===================================================================
from dataclasses import dataclass
from enum import Enum
import re
from typing import Any, List, Optional, Tuple

from app.utils.vram_probe import CompositeMemoryProbe, MemoryInfo, MemoryProbe

_GIB = 1024 ** 3
_MIB = 1024 ** 2

OOM_PATTERNS = [
    # PyTorch CUDA (chuẩn)
    re.compile(r"CUDA out of memory\. Tried to allocate ([\d.]+)\s*(GiB|MiB|GB|MB)", re.I),
    # PyTorch CUDA (fragmentation)
    re.compile(r"CUDA out of memory\. Of the allocated memory", re.I),
    # PyTorch CPU
    re.compile(r"DefaultCPUAllocator: can't allocate memory: you tried to allocate (\d+) bytes", re.I),
    # PyTorch MPS
    re.compile(r"MPS backend out of memory", re.I),
    # cuBLAS / cuDNN
    re.compile(r"CUBLAS_STATUS_ALLOC_FAILED", re.I),
    re.compile(r"CUDNN_STATUS_ALLOC_FAILED", re.I),
    re.compile(r"cudaErrorMemoryAllocation", re.I),
    # vLLM
    re.compile(r"No available memory for the cache blocks", re.I),
    re.compile(r"larger than the maximum number of tokens that can be stored in KV cache", re.I),
    # ONNX Runtime
    re.compile(r"cudaErrorMemoryAllocation.*out of memory", re.I),
    # llama.cpp / GGUF
    re.compile(r"unable to allocate (?:CUDA\d+|Vulkan) buffer", re.I),
    re.compile(r"failed to allocate [\d.]+ (?:MB|GB) of pinned memory", re.I),
    # TensorFlow
    re.compile(r"OOM when allocating tensor with shape\[[\d,]+\]", re.I),
    re.compile(r"ResourceExhaustedError.*OOM", re.I),
    # JAX / XLA
    re.compile(r"RESOURCE_EXHAUSTED.*(?:Out of memory|out of memory)", re.I),
    # Generic
    re.compile(r"\bout[\s_-]*of[\s_-]*memory\b", re.I),
    re.compile(r"\bOOM\b(?!Killed)", re.I),
]


class OOMKind(str, Enum):
    BATCH = "batch"
    CONTEXT = "context"
    VRAM_CONTENTION = "vram_contention"
    FRAGMENTATION = "fragmentation"
    MODEL_TOO_LARGE = "model_too_large"
    UNKNOWN = "unknown"


@dataclass
class OOMSignals:
    is_oom: bool = False
    source: str = "unknown"
    requested_bytes: Optional[int] = None
    free_bytes: Optional[int] = None
    allocated_bytes: Optional[int] = None
    reserved_bytes: Optional[int] = None
    total_bytes: Optional[int] = None
    tensor_shape: Optional[Tuple[int, ...]] = None
    error_code: Optional[str] = None
    fragmentation_hint: bool = False
    raw_message: str = ""


def _to_bytes(num: str, unit: str) -> Optional[int]:
    try:
        v = float(num)
    except ValueError:
        return None
    u = unit.lower()
    return int(v * {"gib": _GIB, "mib": _MIB,
                    "gb": 1_000_000_000, "mb": 1_000_000}.get(u, 0)) or None


class OOMSignalExtractor:
    _REQ = re.compile(r"tried to allocate\s+([\d.]+)\s*(GiB|MiB|GB|MB)", re.I)
    _FREE = re.compile(r"([\d.]+)\s*(GiB|MiB|GB|MB)\s*free", re.I)
    _ALLOC = re.compile(r"([\d.]+)\s*(GiB|MiB|GB|MB)\s*already allocated", re.I)
    _RESERVED = re.compile(r"([\d.]+)\s*(GiB|MiB|GB|MB)\s*reserved in total", re.I)
    _TOTAL = re.compile(r"([\d.]+)\s*(GiB|MiB|GB|MB)\s*total capacity", re.I)
    _TF_SHAPE = re.compile(r"tensor with shape\[([\d,\s]+)\]", re.I)
    _CPU_BYTES = re.compile(r"tried to allocate (\d+) bytes", re.I)
    _ENOMEM = re.compile(r"error code:\s*12\b", re.I)

    def extract(self, error: Exception) -> OOMSignals:
        return self.extract_from_text(str(error), type_name=type(error).__name__)

    def extract_from_text(self, message: str, type_name: str = "") -> OOMSignals:
        sig = OOMSignals(raw_message=message[:2000])
        low = message.lower()
        combined = f"{type_name} {message}"
        clow = combined.lower()

        # Source detection
        if "outofmemoryerror" in clow or "cuda out of memory" in low:
            sig.source = "pytorch_cuda"
        elif "defaultcpuallocator" in low or "can't allocate memory" in low:
            sig.source = "pytorch_cpu"
        elif "mps backend" in low:
            sig.source = "pytorch_mps"
        elif "cublas_status_alloc_failed" in low or "cudnn_status" in low:
            sig.source = "cuda_lib"
        elif "kv cache" in low or "no available memory for the cache" in low:
            sig.source = "vllm"
        elif "onnxruntime" in clow:
            sig.source = "onnxruntime"
        elif "ggml" in low or "pinned memory" in low or "unable to allocate cuda" in low:
            sig.source = "llama_cpp"
        elif "resourceexhaustederror" in clow or "oom when allocating" in low:
            sig.source = "tensorflow"
        elif "xlaruntimeerror" in clow or "resource_exhausted" in low:
            sig.source = "jax"

        # is_oom?
        sig.is_oom = any(p.search(combined) for p in OOM_PATTERNS)
        if not sig.is_oom:
            return sig

        # Parse số
        if m := self._REQ.search(message):
            sig.requested_bytes = _to_bytes(m.group(1), m.group(2))
        if m := self._FREE.search(message):
            sig.free_bytes = _to_bytes(m.group(1), m.group(2))
        if m := self._ALLOC.search(message):
            sig.allocated_bytes = _to_bytes(m.group(1), m.group(2))
        if m := self._RESERVED.search(message):
            sig.reserved_bytes = _to_bytes(m.group(1), m.group(2))
        if m := self._TOTAL.search(message):
            sig.total_bytes = _to_bytes(m.group(1), m.group(2))
        if not sig.requested_bytes and (m := self._CPU_BYTES.search(message)):
            try:
                sig.requested_bytes = int(m.group(1))
            except ValueError:
                pass
        if m := self._TF_SHAPE.search(message):
            try:
                sig.tensor_shape = tuple(int(x.strip()) for x in m.group(1).split(",") if x.strip())
            except ValueError:
                pass

        # Error codes
        if "cublas_status_alloc_failed" in low:
            sig.error_code = "CUBLAS_STATUS_ALLOC_FAILED"
        elif "cudnn_status_alloc_failed" in low:
            sig.error_code = "CUDNN_STATUS_ALLOC_FAILED"
        elif "cudaerrormemoryallocation" in low:
            sig.error_code = "cudaErrorMemoryAllocation"
        elif self._ENOMEM.search(message):
            sig.error_code = "12"

        if "reserved but unallocated" in low or "expandable_segments" in low:
            sig.fragmentation_hint = True
        return sig


@dataclass
class RuntimeHints:
    device: Optional[str] = None
    vram_total_bytes: Optional[int] = None
    vram_used_bytes: Optional[int] = None
    vram_evictable_bytes: Optional[int] = None   # VRAM có thể giải phóng
    loaded_processes_on_device: int = 1          # đếm process/replica, không phải model_id
    during_model_load: bool = False
    model_vram_footprint_bytes: Optional[int] = None


class OOMInspector:
    CONTENTION_RATIO = 0.85
    EVICT_ENOUGH_RATIO = 0.9

    def __init__(self, memory_probe: Optional[MemoryProbe] = None):
        self.memory_probe = memory_probe or CompositeMemoryProbe()

    def inspect(self, sig: OOMSignals, model: Any = None,
                hints: Optional[RuntimeHints] = None) -> OOMKind:
        hints = hints or RuntimeHints()
        device = hints.device
        low = sig.raw_message.lower()

        # 1) requested > total → model không vừa
        mem: Optional[MemoryInfo] = None
        if device and self.memory_probe:
            mem = self.memory_probe.probe(device)

        total_bytes = mem.total_bytes if mem else hints.vram_total_bytes
        used_bytes  = mem.used_bytes  if mem else hints.vram_used_bytes

        # 1) Model quá lớn
        if sig.requested_bytes and total_bytes:
            if sig.requested_bytes > total_bytes:
                return OOMKind.MODEL_TOO_LARGE

        # 2) Contention: dùng used_ratio + evictable
        if used_bytes and total_bytes:
            used_ratio = used_bytes / total_bytes
            if used_ratio >= self.CONTENTION_RATIO:
                evictable = hints.vram_evictable_bytes or 0
                if sig.requested_bytes:
                    if evictable >= sig.requested_bytes * self.EVICT_ENOUGH_RATIO:
                        return OOMKind.VRAM_CONTENTION
                    return OOMKind.MODEL_TOO_LARGE
                return OOMKind.VRAM_CONTENTION

        # 3) Fragmentation
        if sig.fragmentation_hint:
            return OOMKind.FRAGMENTATION

        # 4) Message
        if any(k in low for k in ("kv cache", "sequence length", "context length",
                                   "context window", "max_model_len", "max seq len")):
            return OOMKind.CONTEXT
        if any(k in low for k in ("batch", "activation", "pinned memory")):
            return OOMKind.BATCH

        # 5) TF shape
        if sig.tensor_shape and sig.tensor_shape[0] >= 16:
            return OOMKind.BATCH

        # 6) Load-time
        if hints.during_model_load:
            return OOMKind.VRAM_CONTENTION

        # 7) Heuristic requested/total
        if sig.requested_bytes and sig.total_bytes:
            if sig.requested_bytes / sig.total_bytes < 0.15:
                return OOMKind.BATCH

        return OOMKind.UNKNOWN
