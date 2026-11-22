from langchain_core.language_models.chat_models import BaseChatModel
from app.models.llm.base_provider import BaseLLMProvider


class XAIProvider(BaseLLMProvider):

    def create(
        self,
        model_name: str,
        api_key: str | None = None,
        temperature: float = 0.7,
        **kwargs,
    ) -> BaseChatModel:
        try:
            from langchain_xai import ChatXAI
            return ChatXAI(
                model=model_name,
                xai_api_key=api_key,
                temperature=temperature,
                **kwargs,
            )
        except ImportError as e:
            raise ImportError(f"Could not import ChatXAI or its dependencies: {e}") from e
