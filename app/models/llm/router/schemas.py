from pydantic import BaseModel, Field


class LLMRouteDecision(BaseModel):
    """
    Decision produced by the LLM Router for one task.
    """

    task: str = Field(
        ...,
        description="The original task name."
    )

    llm_name: str = Field(
        ...,
        description="The selected LLM name."
    )

    reason: str = Field(
        ...,
        description="Short explanation for the routing decision."
    )
