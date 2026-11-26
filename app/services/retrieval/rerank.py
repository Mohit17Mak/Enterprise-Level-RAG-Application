from typing import Any
import logfire

_ranker = None


def _get_ranker():
    global _ranker
    if _ranker is None:
        from flashrank import Ranker
        _ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
    return _ranker


def rerank_documents(query: str, candidates: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
    """
    Re-score retrieved Qdrant candidates with FlashRank cross-encoder
    and return the top_k most semantically relevant chunks.
    """
    if not candidates:
        return []

    with logfire.span("FlashRank Cross-Encoder Reranking", candidate_count=len(candidates), top_k=top_k):
        try:
            from flashrank import RerankRequest

            ranker = _get_ranker()
            passages = [
                {
                    "id": idx,
                    "text": item.get("text", ""),
                    "meta": item.get("metadata", {}),
                }
                for idx, item in enumerate(candidates)
            ]
            request = RerankRequest(query=query, passages=passages)
            ranked = ranker.rerank(request)

            results: list[dict[str, Any]] = []
            for r in ranked[:top_k]:
                orig = candidates[r["id"]]
                results.append(
                    {
                        **orig,
                        "rerank_score": float(r.get("score", 0.0)),
                    }
                )
            return results
        except Exception as e:
            logfire.warning(f"FlashRank reranking unavailable ({e}); returning vector-score top-{top_k}.")
            return candidates[:top_k]
