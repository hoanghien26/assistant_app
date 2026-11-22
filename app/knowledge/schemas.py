from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class RetrivedDocument:
    id: str
    text: str
    user_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # Score từ retriever ban đầu
    retrieval_score: float | None = None


@dataclass(frozen=True)
class RankedDocument:
    document: RetrivedDocument

    # Score từ reranker
    rerank_score: float