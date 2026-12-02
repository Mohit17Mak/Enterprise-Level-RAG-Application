from typing import Any
import logfire
from langchain_core.messages import HumanMessage, SystemMessage
from qdrant_client import QdrantClient

from app.agents.state import AgentState
from app.config import settings
from app.services.retrieval.embeddings import embed_query
from app.services.retrieval.rerank import rerank_documents


def _extract_text(content: Any) -> str:
    """Normalize LLM message content (plain str or structured content-block list) to text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def _get_llm():
    """
    Route through Portkey LLM Gateway when PORTKEY_API_KEY is configured,
    otherwise fall back to Groq (Llama 3.3) with secondary key failover, then Gemini.
    """
    candidates = []

    if settings.PORTKEY_API_KEY and settings.GROQ_API_KEY:
        try:
            from langchain_openai import ChatOpenAI
            from portkey_ai import PORTKEY_GATEWAY_URL, createHeaders

            headers = createHeaders(api_key=settings.PORTKEY_API_KEY, provider="groq")
            candidates.append(
                ChatOpenAI(
                    model=settings.GROQ_MODEL,
                    api_key=settings.GROQ_API_KEY,
                    base_url=PORTKEY_GATEWAY_URL,
                    default_headers=headers,
                    temperature=0.2,
                )
            )
        except Exception as e:
            logfire.warning(f"Portkey gateway init skipped ({e}); using direct provider.")

    if settings.GROQ_API_KEY:
        from langchain_groq import ChatGroq

        candidates.append(
            ChatGroq(
                model=settings.GROQ_MODEL,
                api_key=settings.GROQ_API_KEY,
                temperature=0.2,
            )
        )

    if settings.GROQ_FALLBACK_API_KEY:
        from langchain_groq import ChatGroq

        candidates.append(
            ChatGroq(
                model=settings.GROQ_MODEL,
                api_key=settings.GROQ_FALLBACK_API_KEY,
                temperature=0.2,
            )
        )

    if settings.GEMINI_API_KEY:
        from langchain_google_genai import ChatGoogleGenerativeAI

        candidates.append(
            ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                google_api_key=settings.GEMINI_API_KEY,
                temperature=0.2,
            )
        )

    if not candidates:
        raise RuntimeError("No LLM API key configured (set GROQ_API_KEY or GEMINI_API_KEY in .env).")

    primary, fallbacks = candidates[0], candidates[1:]
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def planner_node(state: AgentState) -> AgentState:
    """Classify user query into 'conversational' vs 'technical' to optimize retrieval."""
    query = state["query"]
    with logfire.span("LangGraph Planner Node", query=query):
        greetings = {"hi", "hello", "hey", "thanks", "thank you", "good morning", "good evening", "who are you"}
        cleaned = query.lower().strip(" ?!.")
        if cleaned in greetings or len(cleaned.split()) <= 2 and cleaned in greetings:
            return {"intent": "conversational"}

        try:
            llm = _get_llm()
            resp = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "Classify the user message into exactly one word: "
                            "'conversational' (for greetings, chitchat, meta questions) or "
                            "'technical' (for domain, engineering, documentation, or factual queries)."
                        )
                    ),
                    HumanMessage(content=query),
                ]
            )
            label = _extract_text(resp.content).lower()
            intent = "conversational" if "conversational" in label else "technical"
        except Exception as e:
            logfire.warning(f"Planner classification fallback to technical ({e}).")
            intent = "technical"

        return {"intent": intent}


def retriever_node(state: AgentState) -> AgentState:
    """Embed technical query, retrieve top-15 from Qdrant, and rerank to top-5 with FlashRank."""
    query = state["query"]
    with logfire.span("LangGraph Retriever Node", query=query):
        try:
            query_vec = embed_query(query)
            client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)
            search_res = client.query_points(
                collection_name=settings.QDRANT_COLLECTION,
                query=query_vec,
                limit=settings.TOP_K_RETRIEVAL,
            )
            points = getattr(search_res, "points", search_res)
            candidates = [
                {
                    "text": p.payload.get("text", ""),
                    "score": float(getattr(p, "score", 0.0)),
                    "metadata": {
                        "filename": p.payload.get("filename", "unknown"),
                        "chunk_index": p.payload.get("chunk_index", 0),
                        "source_type": p.payload.get("source_type", "true"),
                    },
                }
                for p in points
                if getattr(p, "payload", None)
            ]
        except Exception as e:
            logfire.error(f"Qdrant retrieval failed: {e}")
            candidates = []

        reranked = rerank_documents(query, candidates, top_k=settings.TOP_K_RERANK)
        return {
            "retrieved_chunks": candidates,
            "reranked_chunks": reranked,
        }


def responder_node(state: AgentState) -> AgentState:
    """Synthesize grounded answer from reranked context or handle conversational turn."""
    query = state["query"]
    intent = state.get("intent", "technical")
    chunks = state.get("reranked_chunks", [])

    with logfire.span("LangGraph Responder Node", intent=intent, chunk_count=len(chunks)):
        llm = _get_llm()

        if intent == "conversational":
            sys_prompt = (
                "You are an enterprise technical AI assistant. Respond politely and concisely, "
                "and let the user know you can answer questions about the indexed technical documentation."
            )
            user_prompt = query
        else:
            if chunks:
                context_block = "\n\n---\n\n".join(
                    f"[Source: {c['metadata'].get('filename')} | Score: {c.get('rerank_score', c.get('score', 0.0)):.3f}]\n{c['text']}"
                    for c in chunks
                )
            else:
                context_block = "No matching documentation chunks were retrieved from the vector store."

            sys_prompt = (
                "You are a high-accuracy Enterprise RAG Assistant. Answer strictly using the provided "
                "context chunks. Cite source filenames in brackets when referencing facts. If the context "
                "does not contain enough information, state that clearly instead of guessing."
            )
            user_prompt = f"Context:\n{context_block}\n\nQuestion: {query}"

        resp = llm.invoke(
            [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        return {"answer": _extract_text(resp.content)}
