from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from app.agents.nodes import planner_node, responder_node, retriever_node
from app.agents.state import AgentState


def _route_by_intent(state: AgentState) -> str:
    if state.get("intent") == "conversational":
        return "responder"
    return "retriever"


def build_rag_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("responder", responder_node)

    workflow.set_entry_point("planner")
    workflow.add_conditional_edges(
        "planner",
        _route_by_intent,
        {
            "conversational": "responder",
            "responder": "responder",
            "retriever": "retriever",
        },
    )
    workflow.add_edge("retriever", "responder")
    workflow.add_edge("responder", END)

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


rag_graph = build_rag_graph()
