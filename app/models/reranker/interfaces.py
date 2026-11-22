from typing import Protocol, Sequence

from app.knowledge.schemas import RetrivedDocument


class RerankerStrategy(Protocol):

    async def score(
        self,
        query: str,
        documents: Sequence[RetrivedDocument],
    ) -> list[float]:
        ...

    async def unload(self) -> None:
        ...
