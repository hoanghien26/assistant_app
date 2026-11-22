from typing import Callable, Optional
from langchain_core.language_models.chat_models import BaseChatModel
from app.core.config import settings
from app.models.llm.base_provider import BaseLLMProvider
from app.models.llm.providers.google import GoogleProvider
from app.models.llm.providers.xai import XAIProvider


class LLMFallbackChain:
    """Cấu hình chuỗi fallback cho LLM providers theo mức chi phí và độ sẵn sàng."""
    chain: list[tuple[str, str]] = [
        ("google", "gemini-2.5-flash"),    # primary
        ("google", "gemini-1.5-flash"),    # cheap fallback
        ("xai",    "grok-beta"),            # alternative
    ]


class LLMFactory:

    _registry: dict[str, type[BaseLLMProvider]] = {
        "google": GoogleProvider,
        "xai": XAIProvider,
    }

    @classmethod
    def register_provider(
        cls,
        provider_name: str,
        provider_class: type[BaseLLMProvider],
    ) -> None:
        cls._registry[provider_name.lower()] = provider_class

    @classmethod
    def create(
        cls,
        provider: str,
        model_name: str,
        api_key: str | None = None,
        temperature: float = 0.7,
        **kwargs,
    ) -> BaseChatModel:
        provider_key = provider.lower()
        provider_class = cls._registry.get(provider_key)

        if provider_class is None:
            raise ValueError(
                f"Unsupported LLM provider: {provider}. "
                f"Available providers: {list(cls._registry.keys())}"
            )

        provider_instance = provider_class()

        return provider_instance.create(
            model_name=model_name,
            api_key=api_key,
            temperature=temperature,
            **kwargs,
        )


# ============================================================
# Lazy Singleton cho LLM_ROUTER (Tránh lỗi khởi tạo lúc import)
# ============================================================

_llm_router: Optional[BaseChatModel] = None


def get_llm_router() -> BaseChatModel:
    global _llm_router
    if _llm_router is None:
        api_key = settings.GOOGLE_API_KEY or settings.GEMINI_API_KEY or "fake-api-key-for-test"
        _llm_router = LLMFactory.create(
            provider="google",
            model_name="gemini-2.5-flash",
            api_key=api_key,
        )
    return _llm_router


class _LazyLLMRouter:
    """Proxy object trì hoãn việc khởi tạo ChatModel cho tới lần đầu tiên được gọi."""

    def __getattr__(self, name: str):
        return getattr(get_llm_router(), name)

    def with_structured_output(self, *args, **kwargs):
        return get_llm_router().with_structured_output(*args, **kwargs)

    async def ainvoke(self, *args, **kwargs):
        return await get_llm_router().ainvoke(*args, **kwargs)

    def invoke(self, *args, **kwargs):
        return get_llm_router().invoke(*args, **kwargs)


LLM_ROUTER = _LazyLLMRouter()
GEMINI_2_5_FLASH = LLM_ROUTER

__all__ = [
    "BaseLLMProvider",
    "GoogleProvider",
    "XAIProvider",
    "LLMFactory",
    "LLMFallbackChain",
    "get_llm_router",
    "LLM_ROUTER",
    "GEMINI_2_5_FLASH",
]
