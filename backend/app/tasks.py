import logging
import re
from pathlib import Path

from celery import Celery

from .config import settings
from .db import SessionLocal
from .models import Chunk, Document

logger = logging.getLogger(__name__)

celery_app = Celery("rag", broker=settings.redis_url, backend=settings.redis_url)
celery_app.conf.update(task_track_started=True)

# A failed processing attempt is retried this many times (with exponential
# backoff) before the document is marked failed for good. Transient causes
# such as a briefly unavailable embedding model or database should not
# permanently fail an upload.
MAX_PROCESSING_RETRIES = 3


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


def normalize_text(text: str) -> str:
    """Collapse runs of blank lines and strip trailing space per line."""
    lines = [line.rstrip() for line in text.splitlines()]
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return collapsed.strip()


def _extract_pdf(path: Path) -> str:
    """Extract text from a PDF, page by page.

    Uses layout mode so multi-column pages keep a readable reading order,
    and tries an empty password on encrypted PDFs (many "secured" PDFs
    open with one). Raises ValueError when no page yields any text, which
    usually means a scanned, image-only PDF with no text layer.
    """
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError(
                "PDF is encrypted and could not be opened without a password"
            ) from exc
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text(extraction_mode="layout") or "")
        except Exception:
            # A page with no content stream (e.g. a blank page) has nothing
            # to extract; treat it as empty rather than failing the file.
            logger.warning("Could not extract text from a PDF page", exc_info=True)
            pages.append("")
    text = normalize_text("\n\n".join(pages))
    if not text:
        raise ValueError(
            "No text could be extracted from this PDF. It may be a scanned "
            "or image-only PDF; OCR is not supported yet."
        )
    return text


def _extract_docx(path: Path) -> str:
    """Extract text from a .docx, in document order (paragraphs and tables)."""
    from docx import Document as DocxDocument
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = DocxDocument(str(path))
    parts = []
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            text = Paragraph(child, document).text
            if text.strip():
                parts.append(text)
        elif child.tag == qn("w:tbl"):
            for row in Table(child, document).rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
    return normalize_text("\n".join(parts))


def extract_text(path: Path) -> str:
    """Extract plain text from a stored upload (.txt/.md/.pdf/.docx)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix == ".docx":
        return _extract_docx(path)
    if suffix in {".txt", ".md"}:
        return normalize_text(path.read_text(encoding="utf-8", errors="ignore"))
    raise ValueError(f"Unsupported file type for extraction: {suffix or '(none)'}")


@celery_app.task(
    name="rag.process_document",
    bind=True,
    max_retries=MAX_PROCESSING_RETRIES,
    default_retry_delay=60,
    retry_backoff=True,
    retry_backoff_max=600,
)
def process_document(self, document_id: int) -> dict:
    """Chunk an uploaded document, embed the chunks, and store them."""
    db = SessionLocal()
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        if document is None:
            return {"document_id": document_id, "status": "not-found"}

        document.status = "processing"
        document.attempts = (document.attempts or 0) + 1
        document.error_message = None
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
        if document is None:
            raise
        if self.request.retries < self.max_retries:
            # Transient failure: leave the document pending so the retry
            # picks it up, and record what went wrong this time.
            document.status = "pending"
            document.error_message = (
                f"Attempt {self.request.retries + 1} failed: {exc}. Retrying."
            )
            db.commit()
            raise self.retry(exc=exc)
        document.status = "failed"
        document.error_message = (
            f"Failed after {self.request.retries + 1} attempt(s): {exc}"
        )
        db.commit()
        raise
    finally:
        db.close()
