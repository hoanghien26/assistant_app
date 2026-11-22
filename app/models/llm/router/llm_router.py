import logging
from typing import Sequence

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict

from app.models.llm.router.schemas import LLMRouteDecision

logger = logging.getLogger(__name__)


class LLMRouterState(TypedDict):
    tasks: list[str]
    input_text: str
    available_routes: str
    decisions: list[LLMRouteDecision]


class LLMRouter:

    def __init__(self, llm_model):
        self.llm_model = llm_model
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(LLMRouterState)

        builder.add_node(
            "select_models",
            self._select_models
        )

        builder.set_entry_point("select_models")
        builder.add_edge("select_models", END)

        return builder.compile()

    async def _select_models(
        self,
        state: LLMRouterState,
    ):
        structured_llm = self.llm_model.with_structured_output(
            LLMRouteDecision
        )

        system_prompt = (
            "You are a router that selects the most suitable LLM "
            "for each given task based on the available routes."
        )

        decisions = []

        for task in state["tasks"]:
            prompt = (
                f"Task: {task}\n"
                f"Input: {state['input_text']}\n"
                f"Available routes:\n{state['available_routes']}"
            )

            decision = await structured_llm.ainvoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=prompt),
                ]
            )

            decisions.append(decision)

        return {"decisions": decisions}

    async def ainvoke(
        self,
        tasks: list[str],
        input_text: str,
        available_routes: str,
    ) -> list[LLMRouteDecision]:
        initial_state: LLMRouterState = {
            "tasks": tasks,
            "input_text": input_text,
            "available_routes": available_routes,
            "decisions": [],
        }

        result = await self.graph.ainvoke(initial_state)

        return result["decisions"]


__all__ = [
    "LLMRouterState",
    "LLMRouter",
]
