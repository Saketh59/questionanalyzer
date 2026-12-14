import io
import json
import os
import zipfile
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.embeddings import Embeddings

import app as flask_app
import langchain_analyzer
from llm_provider import MissingAPIKeyError, get_embeddings_model


class _DeterministicEmbeddings(Embeddings):
    """Lightweight deterministic embeddings for offline FAISS integration testing."""

    def __init__(self, dim: int = 8):
        self.dim = dim

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        vec = [0.0] * self.dim
        for idx, ch in enumerate((text or "").encode("utf-8")):
            vec[idx % self.dim] += float((ch % 31) + 1)
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]


def _build_minimal_docx(text: str) -> io.BytesIO:
    buf = io.BytesIO()
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body>"
        "</w:document>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml)
    buf.seek(0)
    return buf


def test_cloud_gemini_embedding_initialization_and_missing_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

    with pytest.raises(MissingAPIKeyError):
        get_embeddings_model()

    monkeypatch.setenv("GEMINI_API_KEY", "test-cloud-embed-key-123456")
    mock_embed_cls = MagicMock(return_value=MagicMock(model="gemini-embedding-001"))
    with patch("langchain_google_genai.GoogleGenerativeAIEmbeddings", mock_embed_cls):
        emb = get_embeddings_model()

    assert emb is not None
    mock_embed_cls.assert_called_once_with(
        model="gemini-embedding-001",
        google_api_key="test-cloud-embed-key-123456",
    )


def test_faiss_index_metadata_and_mismatch_rebuild(monkeypatch, tmp_path):
    index_dir = tmp_path / "cloud_faiss"
    monkeypatch.setenv("FAISS_INDEX_DIR", str(index_dir))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-faiss-key-123456")
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

    emb_dim_8 = _DeterministicEmbeddings(dim=8)
    with patch("langchain_analyzer.get_embeddings_model", return_value=emb_dim_8):
        res = langchain_analyzer.index_document_text(
            "Normalization eliminates update anomalies in relational schemas.",
            "dbms_lecture.txt",
        )
        assert res["status"] == "success"
        assert res["chunks_indexed"] >= 1
        assert res["filename"] == "dbms_lecture.txt"

        meta_file = index_dir / "index_meta.json"
        assert meta_file.exists()
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        assert meta["embedding_provider"] == "gemini"
        assert meta["embedding_model"] == "gemini-embedding-001"
        assert meta["dimension"] == 8

        # Retrieve indexed document
        store = langchain_analyzer.get_vector_store()
        hits = store.similarity_search("normalization anomalies", k=2)
        assert any("Normalization" in d.page_content for d in hits)

    # Now switch embedding model with a different dimension: must NOT load incompatible index!
    langchain_analyzer.reset_llm_cache()
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-v2-test")
    emb_dim_12 = _DeterministicEmbeddings(dim=12)
    with patch("langchain_analyzer.get_embeddings_model", return_value=emb_dim_12):
        rebuilt_store = langchain_analyzer.get_vector_store()
        assert rebuilt_store.index.d == 12
        new_meta = json.loads((index_dir / "index_meta.json").read_text(encoding="utf-8"))
        assert new_meta["embedding_model"] == "gemini-embedding-v2-test"
        assert new_meta["dimension"] == 12


def test_health_endpoint_and_app_startup(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-health-key-123456")

    client = flask_app.app.test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["database"] == "ok"
    assert data["llm_provider"] == "gemini"
    assert data["embedding_provider"] == "gemini"
    assert "test-health-key" not in str(data)


def test_docx_processing_and_upload_security_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("FAISS_INDEX_DIR", str(tmp_path / "sec_faiss"))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-upload-sec-key-123456")

    client = flask_app.app.test_client()

    # 1. Reject unsupported file extension
    bad_resp = client.post(
        "/api/rag/upload",
        data={"file": (io.BytesIO(b"#!/bin/sh"), "../../evil.sh")},
        content_type="multipart/form-data",
    )
    assert bad_resp.status_code == 400
    assert "Unsupported file type" in bad_resp.get_json()["error"]

    # 2. Valid DOCX with path traversal prefix gets sanitized cleanly and indexed
    docx_stream = _build_minimal_docx("Explain ACID properties in database transactions.")
    with patch("langchain_analyzer.get_embeddings_model", return_value=_DeterministicEmbeddings(dim=8)):
        ok_resp = client.post(
            "/api/rag/upload",
            data={"file": (docx_stream, "../../notes/dbms_unit1.docx")},
            content_type="multipart/form-data",
        )
    assert ok_resp.status_code == 200
    payload = ok_resp.get_json()
    assert payload["status"] == "success"
    assert payload["filename"] == "dbms_unit1.docx"
    assert ".." not in payload["filename"]


def test_pdf_extraction_and_upload_route(monkeypatch, tmp_path):
    minimal_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 49 >> stream\n"
        b"BT /F1 12 Tf 72 720 Td (What is B-Tree indexing?) Tj ET\n"
        b"endstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000241 00000 n \n"
        b"0000000340 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\n"
        b"startxref\n410\n%%EOF\n"
    )
    extracted = flask_app._extract_text_from_pdf(io.BytesIO(minimal_pdf))
    assert "B-Tree indexing" in extracted

    monkeypatch.setenv("FAISS_INDEX_DIR", str(tmp_path / "pdf_faiss"))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-pdf-upload-key-123456")

    client = flask_app.app.test_client()
    with patch("langchain_analyzer.get_embeddings_model", return_value=_DeterministicEmbeddings(dim=8)):
        resp = client.post(
            "/api/rag/upload",
            data={"file": (io.BytesIO(minimal_pdf), "sample_paper.pdf")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200
    assert resp.get_json()["filename"] == "sample_paper.pdf"


def test_frontend_pages_and_static_assets_load():
    client = flask_app.app.test_client()

    for path in (
        "/",
        "/home",
        "/login",
        "/dashboard/agent",
        "/dashboard/compare",
        "/static/css/styles.css",
        "/static/js/agent.js",
        "/static/js/rag.js",
        "/static/js/app.js",
        "/static/img/logo.svg",
        "/static/data/topics.json",
    ):
        resp = client.get(path)
        assert resp.status_code == 200, f"Expected 200 for {path}, got {resp.status_code}"
