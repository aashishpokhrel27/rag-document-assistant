import logging
from pathlib import Path

from celery import Celery

from .config import settings
from .db import SessionLocal
from .models import Chunk, Document

logger = logging.getLogger(__name__)

celery_app = Celery("rag", broker=settings.redis_url, backend=settings.redis_url)
celery_app.conf.update(task_track_started=True)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into word-window chunks with overlap."""
    words = text.split()
    if not words:
        return []
    chunks, start = [], 0
    step = max(1, chunk_size - overlap)
    while start < len(words):
        chunks.append(" ".join(words[start : start + chunk_size]))
        start += step
    return chunks


def extract_text(path: Path) -> str:
    """Extract plain text from a stored upload (.txt/.md as text, .pdf via pypdf)."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


@celery_app.task(name="rag.process_document")
def process_document(document_id: int) -> dict:
    """Chunk an uploaded document, embed the chunks, and store them."""
    db = SessionLocal()
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        if document is None:
            return {"document_id": document_id, "status": "not-found"}

        document.status = "processing"
        db.commit()

        text = extract_text(Path(document.stored_path))
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("No text could be extracted from the document")

        from .embeddings import embed_texts

        embeddings = embed_texts(chunks)
        for index, (content, embedding) in enumerate(zip(chunks, embeddings)):
            db.add(
                Chunk(
                    document_id=document.id,
                    chunk_index=index,
                    content=content,
                    embedding=embedding,
                )
            )
        document.status = "done"
        db.commit()
        return {"document_id": document.id, "status": "done", "chunks": len(chunks)}
    except Exception as exc:
        logger.exception("Failed to process document %s", document_id)
        db.rollback()
        document = db.query(Document).filter(Document.id == document_id).first()
        if document is not None:
            document.status = "failed"
            document.error_message = str(exc)
            db.commit()
        raise
    finally:
        db.close()
