import pytest
from app.models.llm import (
    LLMFactory,
    LLMFallbackChain,
    get_llm_router,
    LLM_ROUTER,
    GEMINI_2_5_FLASH,
)


def test_lazy_singleton_llm_router():
    # LLM_ROUTER là lazy proxy
    assert LLM_ROUTER is not None
    assert GEMINI_2_5_FLASH is LLM_ROUTER

    # Kiểm tra LLMFallbackChain
    assert len(LLMFallbackChain.chain) >= 2
    assert LLMFallbackChain.chain[0] == ("google", "gemini-2.5-flash")


def test_unsupported_provider():
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        LLMFactory.create(
            provider="unknown_provider_xyz",
            model_name="fake-model",
        )
