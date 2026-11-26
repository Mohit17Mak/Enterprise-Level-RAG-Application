from typing import Any, Literal, TypedDict


class AgentState(TypedDict, total=False):
    query: str
    intent: Literal["conversational", "technical"]
    retrieved_chunks: list[dict[str, Any]]
    reranked_chunks: list[dict[str, Any]]
    history: list[dict[str, str]]
    answer: str
