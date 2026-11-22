"""
app/models/embedding/factory.py
=================================
Registry + Factory cho EmbeddingService.

EmbeddingRegistry:
  - Lưu trữ các EmbeddingEntry đã load (instance cache).
  - Cung cấp CRUD cơ bản: register, get, exists, get_service.
  - get_config() tra cứu config từ list_embedding (optional).

EmbeddingFactory:
  - Khởi tạo EmbeddingService theo provider (lazy-import strategy).
  - Hỗ trợ: sentence_transformer, fastembed.
  - API providers (cohere, openai, google) được xử lý qua EmbeddingOrchestrator.
"""

import asyncio
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

from app.models.embedding.interfaces import EmbeddingStrategy
from app.models.embedding.service import EmbeddingService


@dataclass
class EmbeddingEntry:
    """Metadata và instance service đã được khởi tạo của một mô hình embedding."""

    provider: str
    model_name: str
    config: Dict[str, Any]
    service: EmbeddingService


class EmbeddingRegistry:
    """Registry quản lý các instance EmbeddingService đã khởi tạo (tránh tạo trùng lặp)."""

    def __init__(self, list_embedding_data: Optional[Dict] = None):
        self._registry: Dict[str, EmbeddingEntry] = {}
        self.list_embedding_data = list_embedding_data or {}
        self._lock: Optional[asyncio.Lock] = None

    @property
    def lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def register(self, name: str, entry: EmbeddingEntry) -> None:
        if name in self._registry:
            raise ValueError(f"Embedding '{name}' already registered")
        self._registry[name] = entry

    def get(self, name: str) -> EmbeddingEntry:
        try:
            return self._registry[name]
        except KeyError:
            raise ValueError(f"Embedding '{name}' not registered") from None

    def exists(self, name: str) -> bool:
        return name in self._registry

    def get_service(self, name: str) -> EmbeddingService:
        """Lấy trực tiếp EmbeddingService từ entry trong registry."""
        return self.get(name).service

    def get_config(
        self,
        model_name: str,
        language: Optional[Literal["vi", "en", "multilingual"]] = None,
    ):
        """
        Lấy EmbeddingConfig của model_name từ list_embedding_data.
        Nếu language không None, tìm trong bucket đó; ngược lại tìm toàn bộ.
        """
        if not self.list_embedding_data:
            raise ValueError("list_embedding_data is not initialized")

        if language is not None:
            bucket = self.list_embedding_data.get(language, [])
            for item in bucket:
                if item.name == model_name:
                    return item
        else:
            for bucket in self.list_embedding_data.values():
                for item in bucket:
                    if item.name == model_name:
                        return item

        raise ValueError(f"Embedding model '{model_name}' not found")

    def __getitem__(self, name: str) -> EmbeddingService:
        """Hỗ trợ truy cập nhanh dạng registry['name'] trả về EmbeddingService."""
        return self.get_service(name)

    def __contains__(self, name: str) -> bool:
        return self.exists(name)

    def list_all(self) -> List[str]:
        return list(self._registry.keys())


# Singleton registry — instance cache (không phải config list)
embedding_registry = EmbeddingRegistry()


class EmbeddingFactory:
    """Factory khởi tạo và quản lý lifecycle cho các EmbeddingService theo Strategy Pattern."""

    _registry: Dict[str, type] = {}
    _loading_locks: Dict[str, asyncio.Lock] = {}
    _registry_lock: Optional[asyncio.Lock] = None

    @classmethod
    def _get_registry_lock(cls) -> asyncio.Lock:
        if cls._registry_lock is None:
            cls._registry_lock = asyncio.Lock()
        return cls._registry_lock

    @classmethod
    def create(
        cls,
        name: str,
        provider: str,
        model_name: str,
        **kwargs: Any,
    ) -> EmbeddingService:
        provider_key = provider.lower()

        # Lazy-load strategy class
        strategy_class = cls._registry.get(provider_key)
        if strategy_class is None:
            if provider_key == "sentence_transformer":
                from app.models.embedding.strategies.sentence_transformer import SentenceTransformerStrategy
                strategy_class = SentenceTransformerStrategy
                cls._registry[provider_key] = SentenceTransformerStrategy
            elif provider_key == "fastembed":
                from app.models.embedding.strategies.fastembed import FastEmbedStrategy
                strategy_class = FastEmbedStrategy
                cls._registry[provider_key] = FastEmbedStrategy
            elif provider_key == "cohere":
                from app.models.embedding.strategies.cohere import CohereEmbeddingStrategy
                strategy_class = CohereEmbeddingStrategy
                cls._registry[provider_key] = CohereEmbeddingStrategy
            elif provider_key == "openai":
                from app.models.embedding.strategies.openai import OpenAIEmbeddingStrategy
                strategy_class = OpenAIEmbeddingStrategy
                cls._registry[provider_key] = OpenAIEmbeddingStrategy
            elif provider_key == "google":
                from app.models.embedding.strategies.google import GoogleEmbeddingStrategy
                strategy_class = GoogleEmbeddingStrategy
                cls._registry[provider_key] = GoogleEmbeddingStrategy
            else:
                raise ValueError(
                    f"Unsupported embedding provider: {provider}. "
                    f"Available providers: {list(cls._registry)}"
                )

        config = dict(kwargs)

        # 1. Kiểm tra instance đã tồn tại trong registry
        if embedding_registry.exists(name):
            entry = embedding_registry.get(name)

            # Cùng provider, model và config → trả về instance hiện có
            if (
                entry.provider == provider_key
                and entry.model_name == model_name
                and entry.config == config
            ):
                return entry.service

            raise ValueError(
                f"Embedding '{name}' already exists with a different configuration."
            )

        # 2. Khởi tạo Strategy tương ứng
        strategy = strategy_class(model_name=model_name, **kwargs)

        # 3. Khởi tạo Service bọc ngoài Strategy
        service = EmbeddingService(strategy=strategy)

        # 4. Lưu vào Registry
        entry = EmbeddingEntry(
            provider=provider_key,
            model_name=model_name,
            config=config,
            service=service,
        )
        embedding_registry.register(name, entry)

        return service

    @classmethod
    async def create_safe(
        cls,
        name: str,
        provider: str,
        model_name: str,
        **kwargs: Any,
    ) -> EmbeddingService:
        """Thread-safe version dùng cho multi-user."""
        async with embedding_registry.lock:
            return cls.create(name=name, provider=provider, model_name=model_name, **kwargs)

    @classmethod
    async def get_or_create(
        cls,
        name: str,
        provider: str,
        model_name: str,
        **kwargs: Any,
    ) -> EmbeddingService:
        """Load model có lock tránh thundering herd khi nhiều request đồng thời."""
        if embedding_registry.exists(name):
            entry = embedding_registry.get(name)
            if (
                entry.provider == provider.lower()
                and entry.model_name == model_name
                and entry.config == dict(kwargs)
            ):
                return entry.service

        async with cls._get_registry_lock():
            if name not in cls._loading_locks:
                cls._loading_locks[name] = asyncio.Lock()
            model_lock = cls._loading_locks[name]

        async with model_lock:
            return cls.create(name=name, provider=provider, model_name=model_name, **kwargs)

    @classmethod
    def register_provider(cls, provider_name: str, provider_class: type) -> None:
        """Đăng ký thêm một provider/strategy mới vào Factory."""
        key = provider_name.lower()
        if key in cls._registry:
            raise ValueError(f"Provider '{key}' already registered")
        cls._registry[key] = provider_class


__all__ = [
    "EmbeddingEntry",
    "EmbeddingRegistry",
    "embedding_registry",
    "EmbeddingFactory",
]
