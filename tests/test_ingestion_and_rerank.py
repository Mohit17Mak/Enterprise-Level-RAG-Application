from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.ingestion.chunking.splitter import chunk_text
from app.ingestion.processor import ingest_directory
from app.services.retrieval.rerank import rerank_documents


def test_chunk_text_splits_long_content():
    text = ("Kubernetes orchestrates containers across clusters.\n\n" * 40).strip()
    chunks = chunk_text(text)
    assert len(chunks) >= 2
    assert all(isinstance(c, str) and len(c) > 0 for c in chunks)


def test_rerank_documents_empty_returns_empty():
    assert rerank_documents("test query", [], top_k=5) == []


def test_rerank_documents_fallback_when_flashrank_unavailable():
    candidates = [
        {"text": f"doc {i}", "score": 0.9 - i * 0.1, "metadata": {"filename": f"f{i}.txt"}}
        for i in range(6)
    ]
    with patch("app.services.retrieval.rerank._get_ranker", side_effect=RuntimeError("no model")):
        res = rerank_documents("query", candidates, top_k=3)
    assert len(res) == 3
    assert res[0]["text"] == "doc 0"


def test_ingest_directory_missing_path_raises():
    with pytest.raises(FileNotFoundError):
        ingest_directory("non_existent_dir_12345")


@patch("app.ingestion.processor.embed_texts", return_value=[[0.1, 0.2, 0.3]])
@patch("app.ingestion.processor.get_embeddings_dim", return_value=3)
@patch("app.ingestion.processor.QdrantClient")
def test_ingest_directory_upserts_supported_files(
    mock_qdrant_cls, _mock_dim, _mock_embed, tmp_path: Path
):
    doc = tmp_path / "sample.md"
    doc.write_text("# Title\n\nKubernetes manages containerized workloads.", encoding="utf-8")
    ignored = tmp_path / "image.png"
    ignored.write_bytes(b"\x89PNG")

    mock_client = MagicMock()
    mock_client.collection_exists.return_value = False
    mock_qdrant_cls.return_value = mock_client

    total = ingest_directory(str(tmp_path), source_type="true")
    assert total == 1
    mock_client.create_collection.assert_called_once()
    mock_client.create_payload_index.assert_called_once()
    mock_client.upsert.assert_called_once()
