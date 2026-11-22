from langchain_core.language_models.chat_models import BaseChatModel
from app.models.llm.base_provider import BaseLLMProvider


class GoogleProvider(BaseLLMProvider):

    def create(
        self,
        model_name: str,
        api_key: str | None = None,
        temperature: float = 0.7,
        **kwargs,
    ) -> BaseChatModel:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
            **kwargs,
        )
