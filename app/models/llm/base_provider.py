from abc import ABC, abstractmethod
from langchain_core.language_models.chat_models import BaseChatModel


class BaseLLMProvider(ABC):
    """
    Factory/Provider abstraction.

    Nhiệm vụ:
    - Khởi tạo ChatModel tương ứng với provider.
    - Không xử lý business logic.
    """

    @abstractmethod
    def create(
        self,
        model_name: str,
        api_key: str | None = None,
        temperature: float = 0.7,
        **kwargs,
    ) -> BaseChatModel:
        pass
