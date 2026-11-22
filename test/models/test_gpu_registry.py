import asyncio
import threading
import pytest
from app.models.gpu import (
    GPUModelRegistry,
    GPUModelInfo,
    ModelRole,
    ModelState,
)


def test_gpu_registry_thread_safety():
    registry = GPUModelRegistry()

    def worker(worker_id: int):
        for i in range(50):
            model_id = f"worker_{worker_id}_model_{i}"
            info = GPUModelInfo(
                model_id=model_id,
                role=ModelRole.LLM,
                device="cuda:0",
                vram_bytes=1024 * 1024,
                state=ModelState.IDLE,
                priority=1,
            )
            registry.register(info)
            registry.update_state(model_id, ModelState.ACTIVE, ref_count=1)
            registry.update_state(model_id, ModelState.IDLE, ref_count=0)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Tổng số model phải là 250
    assert len(registry.on_device("cuda:0")) == 250


@pytest.mark.asyncio
async def test_gpu_registry_use_model_context_manager():
    registry = GPUModelRegistry()
    info = GPUModelInfo(
        model_id="test_model_cm",
        role=ModelRole.RERANK,
        device="cuda:0",
        vram_bytes=2048,
        state=ModelState.IDLE,
    )
    registry.register(info)

    assert registry._models["test_model_cm"].ref_count == 0
    assert registry._models["test_model_cm"].state == ModelState.IDLE

    async with registry.use_model("test_model_cm"):
        assert registry._models["test_model_cm"].ref_count == 1
        assert registry._models["test_model_cm"].state == ModelState.ACTIVE

    assert registry._models["test_model_cm"].ref_count == 0
    assert registry._models["test_model_cm"].state == ModelState.IDLE


def test_try_acquire_for_evict():
    registry = GPUModelRegistry()
    info = GPUModelInfo(
        model_id="test_evict_model",
        role=ModelRole.EMBEDDING,
        device="cuda:0",
        vram_bytes=4096,
        state=ModelState.IDLE,
    )
    registry.register(info)

    # Lần 1: Thành công
    assert registry.try_acquire_for_evict("test_evict_model") is True
    assert registry._models["test_evict_model"].state == ModelState.UNLOADING

    # Lần 2: Thất bại vì đã UNLOADING (không còn evictable)
    assert registry.try_acquire_for_evict("test_evict_model") is False
