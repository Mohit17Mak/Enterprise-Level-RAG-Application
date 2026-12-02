import os
import time
import logfire
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import settings

BATCH_SIZE = 50
_GEMINI_DIM = 3072   # gemini-embedding-2-preview / gemini-embedding-001 dimension
FALLBACK_DIM = 768   # all-mpnet-base-v2 dimension

_active_model = None
_model_type: str | None = None  # "gemini" or "fallback"


def _probe_gemini():
    """Try one embed call to verify Gemini is reachable. Returns model or None."""
    if not settings.GEMINI_API_KEY:
        return None
    try:
        model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-2-preview",
            google_api_key=settings.GEMINI_API_KEY,
        )
        model.embed_query("probe")
        logfire.info("Gemini embeddings ready (gemini-embedding-2-preview, 3072-dim).")
        return model
    except Exception as e:
        logfire.warning(f"Gemini probe failed: {e}. Will use sentence-transformers fallback.")
        return None


def _load_fallback():
    from sentence_transformers import SentenceTransformer
    logfire.info("Loading sentence-transformers fallback (all-mpnet-base-v2, 768-dim).")
    return SentenceTransformer("all-mpnet-base-v2")


def _init():
    global _active_model, _model_type

    if _active_model is not None:
        return

    if os.getenv("EMBEDDING_PROVIDER", "").lower() == "local":
        _active_model = _load_fallback()
        _model_type = "fallback"
        return

    gemini = _probe_gemini()
    if gemini:
        _active_model = gemini
        _model_type = "gemini"
    else:
        _active_model = _load_fallback()
        _model_type = "fallback"


def get_embeddings_dim() -> int:
    """Return the vector dimension of the active model."""
    _init()
    return _GEMINI_DIM if _model_type == "gemini" else FALLBACK_DIM


def embed_batch(batch: list[str]) -> list[list[float]]:
    """Embed a batch of texts with exponential backoff on rate limits."""
    _init()
    if _model_type == "gemini":
        for attempt in range(5):
            try:
                return _active_model.embed_documents(batch)
            except Exception as e:
                err = str(e).lower()
                is_rate_limit = any(x in err for x in ("429", "rate", "quota", "resource_exhausted"))
                if is_rate_limit and attempt < 4:
                    wait = 5 * (2 ** attempt)
                    logfire.warning(
                        f"Gemini rate limit hit — retrying in {wait}s (attempt {attempt + 1}/5)."
                    )
                    time.sleep(wait)
                else:
                    logfire.error(f"Gemini embedding failed: {e}")
                    raise
        raise RuntimeError("Gemini rate limit persisted after 5 attempts.")
    else:
        return _active_model.encode(batch, show_progress_bar=False).tolist()


def embed_query(query: str) -> list[float]:
    """Embed a single user query with automatic retry / fallback."""
    _init()
    if not query or not query.strip():
        raise ValueError("Query text cannot be empty.")

    if _model_type == "gemini":
        for attempt in range(4):
            try:
                return _active_model.embed_query(query)
            except Exception as e:
                err = str(e).lower()
                is_rate_limit = any(x in err for x in ("429", "rate", "quota", "resource_exhausted"))
                if is_rate_limit and attempt < 3:
                    time.sleep(2 ** attempt)
                else:
                    logfire.warning(f"Gemini query embed failed ({e}); switching to local fallback.")
                    break
        fallback = _load_fallback()
        return fallback.encode([query], show_progress_bar=False)[0].tolist()

    return _active_model.encode([query], show_progress_bar=False)[0].tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of document chunks in batches."""
    _init()
    if not texts:
        return []

    all_vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        all_vectors.extend(embed_batch(batch))
    return all_vectors
