import pytest
from app.knowledge.reranker.reranking_orchestrator import RerankOrchestrtor, RerankingRegistry
from app.knowledge.reranker.list_model import RerankerConfig, LocalRerankerKwargs
from app.models.schemas import ModelFailureDomain


@pytest.fixture
def sample_orchestrator():
    m_a = RerankerConfig(
        name="model_A",
        provider="cross_encoder",
        model_name="m_a",
        type_model="reranker",
        failure_domain=ModelFailureDomain.MODEL,
        languages=("vi",),
        priority=1,
        cost_tier="high",
        cost=None,
        kwargs=LocalRerankerKwargs(kind="local"),
    )
    m_b = RerankerConfig(
        name="model_B",
        provider="cross_encoder",
        model_name="m_b",
        type_model="reranker",
        failure_domain=ModelFailureDomain.MODEL,
        languages=("vi",),
        priority=2,
        cost_tier="low",
        cost=None,
        kwargs=LocalRerankerKwargs(kind="local"),
    )
    m_c = RerankerConfig(
        name="model_C",
        provider="cross_encoder",
        model_name="m_c",
        type_model="reranker",
        failure_domain=ModelFailureDomain.MODEL,
        languages=("vi",),
        priority=3,
        cost_tier="medium",
        cost=None,
        kwargs=LocalRerankerKwargs(kind="local"),
    )
    registry = RerankingRegistry(list_reranking_data={"vi": [m_a, m_b, m_c]})
    return RerankOrchestrtor(registry)


def test_create_fallback_by_priority(sample_orchestrator):
    models = sample_orchestrator._create_fallback(language="vi", criterion="priority")
    names = [m.name for m in models]
    assert names == ["model_A", "model_B", "model_C"]


def test_create_fallback_by_cost(sample_orchestrator):
    models = sample_orchestrator._create_fallback(language="vi", criterion="cost")
    names = [m.name for m in models]
    assert names == ["model_B", "model_C", "model_A"]


def test_create_fallback_by_rank_fusion(sample_orchestrator):
    # Khi dùng ["cost", "priority"], RRF kết hợp điểm:
    # model_B: rank_cost=1, rank_priority=2 -> điểm cao nhất
    # model_A: rank_priority=1, rank_cost=3 -> điểm thứ 2
    # model_C: rank_cost=2, rank_priority=3 -> điểm thứ 3
    models = sample_orchestrator._create_fallback(
        language="vi", criterion=["cost", "priority"], num_fallback=2
    )
    names = [m.name for m in models]
    assert names == ["model_B", "model_A"]
    assert len(models) == 2


def test_create_fallback_default_is_priority(sample_orchestrator):
    models = sample_orchestrator._create_fallback(language="vi", criterion=None)
    names = [m.name for m in models]
    assert names == ["model_A", "model_B", "model_C"]

