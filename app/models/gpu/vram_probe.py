from dataclasses import dataclass
from typing import Optional, Protocol
import logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MemoryInfo:
    used_bytes: int
    total_bytes: int
    available_bytes: int          # = total - used (hoặc free từ backend nếu có)
    source: str                   # "nvml" | "torch" | "psutil" | "mps"


class MemoryProbe(Protocol):
    """Một probe duy nhất cho mọi loại device. Trả None nếu không hỗ trợ."""
    def probe(self, device: str) -> Optional[MemoryInfo]: ...


class _NVMLProbe:
    def __init__(self):
        import pynvml
        pynvml.nvmlInit()
        self._nvml = pynvml

    def probe(self, device: str) -> Optional[MemoryInfo]:
        if not device.startswith("cuda"):
            return None
        try:
            idx = int(device.split(":")[1]) if ":" in device else 0
            h = self._nvml.nvmlDeviceGetHandleByIndex(idx)
            info = self._nvml.nvmlDeviceGetMemoryInfo(h)
            return MemoryInfo(
                used_bytes=info.used,
                total_bytes=info.total,
                available_bytes=info.free,
                source="nvml",
            )
        except Exception:
            logger.debug("nvml probe failed", exc_info=True)
            return None


class _TorchProbe:
    def probe(self, device: str) -> Optional[MemoryInfo]:
        if not (device.startswith("cuda") or device.startswith("mps")):
            return None
        try:
            import torch
            if not torch.cuda.is_available() and device.startswith("cuda"):
                return None
            used = torch.cuda.memory_reserved(device)
            total = torch.cuda.get_device_properties(device).total_memory
            return MemoryInfo(
                used_bytes=used,
                total_bytes=total,
                available_bytes=total - used,
                source="torch",
            )
        except Exception:
            logger.debug("torch probe failed", exc_info=True)
            return None


class _CPUProbe:
    def probe(self, device: str) -> Optional[MemoryInfo]:
        if device != "cpu":
            return None
        try:
            import psutil
            vm = psutil.virtual_memory()
            used = vm.total - vm.available     # đúng cho OOM prediction
            return MemoryInfo(
                used_bytes=used,
                total_bytes=vm.total,
                available_bytes=vm.available,
                source="psutil",
            )
        except Exception:
            logger.debug("psutil probe failed", exc_info=True)
            return None


class CompositeMemoryProbe:
    """
    Route theo device prefix. Ưu tiên NVML (ground truth toàn device),
    fallback torch (chỉ context của process này), fallback CPU.
    """
    def __init__(self):
        self._nvml = self._try(_NVMLProbe)
        self._torch = _TorchProbe()
        self._cpu = _CPUProbe()

    def _try(self, cls):
        try:
            return cls()
        except Exception:
            return None

    def probe(self, device: str) -> Optional[MemoryInfo]:
        if device.startswith("cuda"):
            if self._nvml:
                if info := self._nvml.probe(device):
                    return info
            return self._torch.probe(device)
        if device == "cpu":
            return self._cpu.probe(device)
        if device.startswith("mps"):
            return self._torch.probe(device)
        return None
