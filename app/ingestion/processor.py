import argparse
import os
import sys
import uuid
from pathlib import Path
import logfire
from qdrant_client import QdrantClient, models

try:
    import pandas  # noqa: F401
except Exception:
    sys.modules["pandas"] = None  # type: ignore[assignment]

logfire.configure(send_to_logfire="if-token-present")

from app.config import settings
from app.ingestion.chunking.splitter import chunk_text
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.office import parse_office
from app.ingestion.loaders.text import parse_text
from app.services.retrieval.embeddings import embed_texts, get_embeddings_dim

SUPPORTED_EXTENSIONS = {
    ".pdf": parse_pdf,
    ".html": parse_html,
    ".htm": parse_html,
    ".docx": parse_office,
    ".pptx": parse_office,
    ".txt": parse_text,
    ".md": parse_text,
}


def ensure_collection(client: QdrantClient, collection_name: str, vector_dim: int) -> None:
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_dim,
                distance=models.Distance.COSINE,
            ),
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="source_type",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        logfire.info(f"Created Qdrant collection '{collection_name}' ({vector_dim}-dim, Cosine).")


def ingest_directory(data_dir: str, source_type: str = "true") -> int:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)
    vector_dim = get_embeddings_dim()
    ensure_collection(client, settings.QDRANT_COLLECTION, vector_dim)

    total_chunks = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        parser = SUPPORTED_EXTENSIONS.get(ext)
        if parser is None:
            continue

        with logfire.span("Ingesting file", file=str(path), source_type=source_type):
            raw_text = parser(str(path))
            chunks = chunk_text(raw_text)
            if not chunks:
                continue

            vectors = embed_texts(chunks)
            points = [
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec,
                    payload={
                        "text": chunk,
                        "filename": path.name,
                        "filepath": str(path),
                        "chunk_index": idx,
                        "source_type": source_type,
                    },
                )
                for idx, (chunk, vec) in enumerate(zip(chunks, vectors))
            ]
            client.upsert(collection_name=settings.QDRANT_COLLECTION, points=points)
            total_chunks += len(points)
            logfire.info(f"Upserted {len(points)} chunks from {path.name}.")

    return total_chunks


def main():
    parser = argparse.ArgumentParser(description="Universal RAG Document Ingestion CLI")
    parser.add_argument("--data-dir", required=True, help="Directory containing source documents")
    parser.add_argument("--source-type", default="true", choices=["true", "noisy"], help="Dataset label")
    args = parser.parse_args()

    count = ingest_directory(args.data_dir, args.source_type)
    print(f"Ingestion complete: {count} total chunks indexed into '{settings.QDRANT_COLLECTION}'.")


if __name__ == "__main__":
    main()
