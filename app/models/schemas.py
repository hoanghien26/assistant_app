from enum import Enum
from typing import Literal, Tuple, Optional
from pydantic import BaseModel, ConfigDict
from app.tool.registry.models import FailureDomain
from decimal import Decimal


class ModelFailureDomain(str, Enum):
    MODEL = "model"
    USER = "user"
    GLOBAL = "global"

class ModelCostConfig(BaseModel):
    currency: str = "USD"

    # Chi phí theo request
    cost_per_call: Optional[Decimal] = None

    # Chi phí theo token
    input_cost_per_1m_tokens: Optional[Decimal] = None
    output_cost_per_1m_tokens: Optional[Decimal] = None

    # Chi phí theo số lượng documents
    cost_per_1k_documents: Optional[Decimal] = None

    # Chi phí tài nguyên local
    cost_per_second: Optional[Decimal] = None
class BaseModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str # tên trong hệ thống dùng khi lưu vào registry và db
    type_model: Literal[
        "llm",
        "embedding",
        "reranker",
    ]
    failure_domain: Optional[ModelFailureDomain] = ModelFailureDomain.MODEL

    languages: Optional[Tuple[str, ...]] = None
    cost_tier: Optional[Literal[
        "low",
        "medium",
        "high",
    ]] = None
     # Chi phí ước tính cho một lần gọi
    cost: Optional[ModelCostConfig]= None
    circuit_local_threshold: int = 2
    circuit_global_threshold: int = 10

