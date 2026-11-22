import asyncio
import pytest
from app.models.gpu.evict import (
    ModelUnloaderRegistry,
    model_unloader_registry,
    MODEL_UNLOADERS,
)


class MockUnloadable:
    def __init__(self):
        self.unloaded = False

    async def unload(self):
        self.unloaded = True


@pytest.mark.asyncio
async def test_model_unloader_registry_lifecycle():
    registry = ModelUnloaderRegistry()
    mock_model = MockUnloadable()

    # 1. Register
    registry.register("model_1", mock_model)
    assert "model_1" in registry
    assert registry.get("model_1") is mock_model

    # 2. Evict
    res = await registry.evict("model_1")
    assert res is True
    assert mock_model.unloaded is True
    assert "model_1" not in registry

    # 3. Evict model không tồn tại -> False
    res2 = await registry.evict("non_existent_model")
    assert res2 is False


def test_dict_like_access():
    registry = ModelUnloaderRegistry()
    dummy = object()
    registry["key1"] = dummy
    assert registry["key1"] is dummy
    assert "key1" in registry
    del registry["key1"]
    assert "key1" not in registry
