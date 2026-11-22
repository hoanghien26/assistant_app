import logging
from typing import Any, Optional

from app.models.llm.router.llm_router import LLMRouter
from app.models.llm.router.schemas import LLMRouteDecision

logger = logging.getLogger(__name__)


class HybridRouter:

    COLLECTION_NAME = "llm_router"
    SYSTEM_USER_ID = "system"

    def __init__(
        self,
        name: str,
        rules: dict[str, str | None],
        semantic_routes: dict,
        fallback_llm: str,
        vector_db,
        embedding_model,
        llm_router: LLMRouter,
        semantic_threshold: float = 0.8,
    ):
        self.name = name
        self.rules = rules
        self.semantic_routes = semantic_routes
        self.fallback_llm = fallback_llm
        self.vector_db = vector_db
        self.embedding_model = embedding_model
        self.llm_router = llm_router
        self.semantic_threshold = semantic_threshold
        self.initialized = False

    # ============================================================
    # Initialization
    # ============================================================

    async def initialize(self):
        """
        Build semantic index.
        This should normally be called once during application startup.
        """
        if self.initialized:
            return

        logger.info("Initializing router: %s", self.name)
        await self._build_semantic_index()
        self.initialized = True
        logger.info("Router initialized: %s", self.name)

    async def _build_semantic_index(self):
        """
        Embed semantic examples and store them in Qdrant.
        """
        if not self.semantic_routes:
            logger.info("No semantic routes for router: %s", self.name)
            return

        logger.info("Building semantic index: %s", self.name)

        for intent, config in self.semantic_routes.items():
            examples = config.get("examples", [])
            if not examples:
                continue

            try:
                embeddings = await self.embedding_model.encode_batch(examples)
            except Exception as e:
                logger.warning("Failed to build semantic index for intent %s: %s", intent, e)
                continue

            points = []
            for embedding, text in zip(embeddings, examples):
                points.append(
                    {
                        "embedding": embedding,
                        "text": text,
                        "user_id": self.SYSTEM_USER_ID,
                        "metadata": {
                            "router": self.name,
                            "intent": intent,
                        },
                    }
                )

            if hasattr(self.vector_db, "upsert"):
                res = self.vector_db.upsert(self.COLLECTION_NAME, points)
                if hasattr(res, "__await__"):
                    await res

            logger.debug(
                "Indexed semantic intent=%s examples=%d router=%s",
                intent,
                len(examples),
                self.name,
            )

    # ============================================================
    # Public Routing API
    # ============================================================

    async def route(
        self,
        tasks: list[str],
        input_text: str,
    ) -> dict[str, str]:
        if not tasks:
            return {}

        logger.info("Routing %d tasks with router=%s", len(tasks), self.name)
        results: dict[str, str] = {}

        # Layer 1 + Layer 2
        unresolved_tasks = []

        for task in tasks:
            # Layer 1
            llm = self._rule_route(task)
            if llm is not None:
                results[task] = llm
                logger.debug("Rule route | task=%s | llm=%s", task, llm)
                continue

            # Layer 2
            semantic_result = await self._semantic_route(
                task=task,
                input_text=input_text,
            )

            if semantic_result is not None:
                results[task] = semantic_result
                logger.debug("Semantic route | task=%s | llm=%s", task, semantic_result)
                continue

            unresolved_tasks.append(task)

        # Layer 3
        if unresolved_tasks:
            decisions = await self._llm_route(
                tasks=unresolved_tasks,
                input_text=input_text,
            )

            self._apply_llm_decisions(
                results=results,
                decisions=decisions,
                unresolved_tasks=unresolved_tasks,
            )

        # Layer 4
        self._apply_fallback(
            results=results,
            tasks=tasks,
        )

        return results

    # ============================================================
    # Layer 1
    # ============================================================

    def _rule_route(self, task: str) -> str | None:
        if task not in self.rules:
            return None
        return self.rules[task]

    # ============================================================
    # Layer 2
    # ============================================================

    async def _semantic_route(
        self,
        task: str,
        input_text: str,
    ) -> str | None:
        if not self.semantic_routes or not self.embedding_model or not self.vector_db:
            return None

        query = f"Task: {task}\nInput: {input_text}"

        try:
            embedding = await self.embedding_model.encode(query)

            search_fn = getattr(self.vector_db, "search", None)
            if search_fn is None:
                return None

            res = search_fn(
                self.COLLECTION_NAME,
                embedding,
                top_k=1,
                user_id=self.SYSTEM_USER_ID,
                extra_filters={"router": self.name},
            )
            if hasattr(res, "__await__"):
                results = await res
            else:
                results = res

            if not results:
                return None

            result = results[0]
            score = result.get("score", 0.0)

            if score < self.semantic_threshold:
                logger.debug(
                    "Semantic match rejected | router=%s | task=%s | score=%.4f",
                    self.name,
                    task,
                    score,
                )
                return None

            intent = result["metadata"]["intent"]
            config = self.semantic_routes.get(intent)

            if not config:
                return None

            llm = config.get("llm")
            logger.debug(
                "Semantic match accepted | router=%s | task=%s | intent=%s | score=%.4f | llm=%s",
                self.name,
                task,
                intent,
                score,
                llm,
            )
            return llm

        except Exception:
            logger.exception(
                "Semantic routing failed | router=%s | task=%s",
                self.name,
                task,
            )
            return None

    # ============================================================
    # Layer 3
    # ============================================================

    async def _llm_route(
        self,
        tasks: list[str],
        input_text: str,
    ) -> list[LLMRouteDecision]:
        if not tasks or not self.llm_router:
            return []

        available_routes = self._build_available_routes()

        if hasattr(self.llm_router, "ainvoke"):
            return await self.llm_router.ainvoke(
                tasks=tasks,
                input_text=input_text,
                available_routes=available_routes,
            )
        elif hasattr(self.llm_router, "route"):
            return await self.llm_router.route(
                tasks=tasks,
                input_text=input_text,
                available_routes=available_routes,
            )
        return []

    # ============================================================
    # Apply Layer 3 results
    # ============================================================

    def _apply_llm_decisions(
        self,
        results: dict[str, str],
        decisions: list[LLMRouteDecision],
        unresolved_tasks: list[str],
    ):
        valid_models = self._get_available_models()
        unresolved_set = set(unresolved_tasks)

        for decision in decisions:
            task = decision.task
            llm = decision.llm_name

            if task not in unresolved_set:
                logger.warning("LLM Router returned unexpected task: %s", task)
                continue

            if llm not in valid_models:
                logger.warning(
                    "LLM Router returned invalid model: %s for task=%s",
                    llm,
                    task,
                )
                continue

            results[task] = llm
            logger.info(
                "LLM route | task=%s | llm=%s | reason=%s",
                task,
                llm,
                decision.reason,
            )

    # ============================================================
    # Layer 4
    # ============================================================

    def _apply_fallback(
        self,
        results: dict[str, str],
        tasks: list[str],
    ):
        for task in tasks:
            if task in results:
                continue

            results[task] = self.fallback_llm
            logger.warning(
                "Fallback route | task=%s | llm=%s",
                task,
                self.fallback_llm,
            )

    # ============================================================
    # Configuration helpers
    # ============================================================

    def _build_available_routes(self) -> str:
        routes = []

        for task, llm in self.rules.items():
            if llm is None:
                continue
            routes.append(f"- {task} -> {llm}")

        for intent, config in self.semantic_routes.items():
            llm = config.get("llm")
            if llm is None:
                continue
            routes.append(f"- {intent} -> {llm}")

        routes = sorted(set(routes))
        return "\n".join(routes)

    def _get_available_models(self) -> set[str]:
        models = set()

        for llm in self.rules.values():
            if llm is not None:
                models.add(llm)

        for config in self.semantic_routes.values():
            llm = config.get("llm")
            if llm is not None:
                models.add(llm)

        if self.fallback_llm:
            models.add(self.fallback_llm)

        return models


__all__ = [
    "HybridRouter",
]
