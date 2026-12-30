import io

import pytest

from app import tasks
from app.config import settings
from app.models import Document
from app.tasks import chunk_text, extract_text, normalize_text
from conftest import TestingSessionLocal


@pytest.fixture(autouse=True)
def _stub_worker(monkeypatch):
    """Never touch Redis in tests: pretend the Celery enqueue succeeded."""
    monkeypatch.setattr(
        tasks.process_document, "delay", lambda document_id: None
    )


def _upload(client, auth_headers, filename, content):
    return client.post(
        "/documents/upload",
        files={"file": (filename, io.BytesIO(content))},
        headers=auth_headers,
    )


def _mark_document(document_id, **fields):
    db = TestingSessionLocal()
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        for key, value in fields.items():
            setattr(document, key, value)
        db.commit()
    finally:
        db.close()


def test_extract_text_txt(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello\n\n\n\nworld   \n", encoding="utf-8")
    assert extract_text(path) == "hello\n\nworld"


def test_extract_text_docx(tmp_path):
    from docx import Document as DocxDocument

    path = tmp_path / "report.docx"
    doc = DocxDocument()
    doc.add_paragraph("Quarterly summary")
    doc.add_paragraph("Revenue grew in Q3.")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Region"
    table.rows[0].cells[1].text = "Sales"
    doc.save(str(path))

    text = extract_text(path)
    assert "Quarterly summary" in text
    assert "Revenue grew in Q3." in text
    assert "Region | Sales" in text
    assert text.index("Quarterly summary") < text.index("Region | Sales")


def test_extract_text_pdf_without_text_raises(tmp_path):
    from pypdf import PdfWriter

    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with path.open("wb") as f:
        writer.write(f)

    with pytest.raises(ValueError, match="No text could be extracted"):
        extract_text(path)


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_normalize_text_collapses_blank_lines():
    assert normalize_text("a\n\n\n\nb") == "a\n\nb"


def test_upload_docx_accepted(client, auth_headers, tmp_path):
    from docx import Document as DocxDocument

    path = tmp_path / "memo.docx"
    doc = DocxDocument()
    doc.add_paragraph("A short memo for the archive.")
    doc.save(str(path))

    response = _upload(
        client, auth_headers, "memo.docx", path.read_bytes()
    )
    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "memo.docx"
    assert body["status"] == "pending"
    assert body["attempts"] == 0


def test_upload_too_large_rejected(client, auth_headers, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_size_mb", 0)
    response = _upload(client, auth_headers, "big.txt", b"x" * 1024)
    assert response.status_code == 413
    assert "too large" in response.json()["detail"].lower()


def test_upload_unsupported_type_still_rejected(client, auth_headers):
    response = _upload(client, auth_headers, "run.exe", b"MZ")
    assert response.status_code == 400


def test_reprocess_failed_document(client, auth_headers):
    upload = _upload(client, auth_headers, "notes.txt", b"some notes here")
    assert upload.status_code == 201
    document_id = upload.json()["id"]
    _mark_document(
        document_id, status="failed", error_message="boom", attempts=3
    )

    response = client.post(
        f"/documents/{document_id}/reprocess", headers=auth_headers
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "pending"
    assert body["error_message"] is None
    assert body["attempts"] == 3  # history kept; the worker bumps it


def test_reprocess_done_document_conflict(client, auth_headers):
    upload = _upload(client, auth_headers, "notes.txt", b"some notes here")
    document_id = upload.json()["id"]
    _mark_document(document_id, status="done")

    response = client.post(
        f"/documents/{document_id}/reprocess", headers=auth_headers
    )
    assert response.status_code == 409


def test_reprocess_other_users_document_not_found(client, auth_headers):
    upload = _upload(client, auth_headers, "notes.txt", b"some notes here")
    document_id = upload.json()["id"]

    other = client.post(
        "/auth/register",
        json={
            "username": "other-user",
            "email": "other@example.com",
            "password": "secret123",
        },
    )
    assert other.status_code == 201
    login = client.post(
        "/auth/login",
        data={"username": "other-user", "password": "secret123"},
    )
    other_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    response = client.post(
        f"/documents/{document_id}/reprocess", headers=other_headers
    )
    assert response.status_code == 404


def test_reprocess_requires_auth(client):
    response = client.post("/documents/1/reprocess")
    assert response.status_code == 401
