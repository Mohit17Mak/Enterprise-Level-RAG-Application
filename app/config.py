import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
    QDRANT_URL: str | None = os.getenv("QDRANT_URL") or os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY: str | None = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION: str = os.getenv("QDRANT_COLLECTION", "enterprise_rag")

    GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    GROQ_FALLBACK_API_KEY: str | None = os.getenv("GROQ_FALLBACK_API_KEY")

    PORTKEY_API_KEY: str | None = os.getenv("PORTKEY_API_KEY")
    LOGFIRE_TOKEN: str | None = os.getenv("LOGFIRE_TOKEN")

    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "15"))
    TOP_K_RERANK: int = int(os.getenv("TOP_K_RERANK", "5"))


settings = Settings()
