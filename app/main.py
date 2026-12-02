import sys
import uuid
from typing import Any
import logfire
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Prevent broken/blocked pandas DLLs (e.g. Windows App Control) from causing
# noisy internal Logfire errors during json_schema.type_to_schema() introspection.
try:
    import pandas  # noqa: F401
except Exception:
    sys.modules["pandas"] = None  # type: ignore[assignment]

from app.agents.graph import rag_graph
from app.config import settings
from app.services.guardrails import check_input_rails, check_output_rails

logfire.configure(send_to_logfire="if-token-present")

app = FastAPI(
    title="Enterprise Agentic RAG API",
    description="Scalable Agentic RAG with LangGraph, Qdrant, FlashRank, NeMo Security Rails & Logfire",
    version="1.0.0",
)

try:
    logfire.instrument_fastapi(app)
except Exception:
    pass


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8000)
    thread_id: str | None = Field(default=None, description="Session thread ID for conversation state")


class QueryResponse(BaseModel):
    thread_id: str
    intent: str
    answer: str
    sources: list[dict[str, Any]] = []
    blocked: bool = False


@app.get("/")
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Enterprise Agentic RAG API",
        "collection": settings.QDRANT_COLLECTION,
    }


@app.get("/graph")
def get_workflow_graph():
    mermaid = rag_graph.get_graph().draw_mermaid()
    return {"mermaid": mermaid}


@app.post("/query", response_model=QueryResponse)
def execute_query(request: QueryRequest):
    thread_id = request.thread_id or str(uuid.uuid4())

    rail = check_input_rails(request.query)
    if not rail.allowed:
        return QueryResponse(
            thread_id=thread_id,
            intent="blocked",
            answer=rail.reason or "Request blocked by security guardrails.",
            sources=[],
            blocked=True,
        )

    try:
        config = {"configurable": {"thread_id": thread_id}}
        result = rag_graph.invoke({"query": rail.sanitized_text}, config=config)

        safe_answer = check_output_rails(result.get("answer", ""))
        sources = [
            {
                "filename": c.get("metadata", {}).get("filename"),
                "chunk_index": c.get("metadata", {}).get("chunk_index"),
                "score": round(float(c.get("rerank_score", c.get("score", 0.0))), 4),
                "preview": c.get("text", "")[:240],
            }
            for c in result.get("reranked_chunks", [])
        ]

        return QueryResponse(
            thread_id=thread_id,
            intent=result.get("intent", "technical"),
            answer=safe_answer,
            sources=sources,
            blocked=False,
        )
    except Exception as e:
        logfire.error(f"RAG execution error: {e}")
        raise HTTPException(status_code=500, detail=f"Query execution failed: {e}")
