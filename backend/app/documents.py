import logging
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .auth import get_current_user
from .config import settings
from .db import get_db
from .models import Chunk, Document, User

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

# Read the upload in 1 MB chunks so a huge file is rejected partway through
# instead of being buffered fully into memory or disk first.
_COPY_CHUNK_SIZE = 1024 * 1024

# Only these statuses may be reprocessed. A document that is currently
# processing must not be enqueued twice, and a finished one has nothing to
# fix (upload it again if the content changed).
REPROCESSABLE_STATUSES = {"failed", "pending"}


class DocumentOut(BaseModel):
    id: int
    filename: str
    status: str
    attempts: int = 0
    error_message: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


def _enqueue_processing(document_id: int) -> None:
    """Hand chunking + embedding to the Celery worker.

    If the broker is unreachable the upload still succeeds; the document
    stays "pending" and can be reprocessed later instead of failing the
    request.
    """
    try:
        from .tasks import process_document

        process_document.delay(document_id)
    except Exception:
        logger.warning(
            "Could not enqueue processing for document %s; leaving it pending",
            document_id,
            exc_info=True,
        )


def _save_upload(file: UploadFile, suffix: str) -> Path:
    """Stream an upload to disk, rejecting it once it exceeds the size limit.

    Returns the stored path. Raises 413 (and removes any partial file) when
    the upload is too large.
    """
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / f"{uuid.uuid4().hex}{suffix}"
    limit = settings.max_upload_size_bytes
    written = 0
    try:
        with stored_path.open("wb") as out:
            while True:
                chunk = file.file.read(_COPY_CHUNK_SIZE)
                if not chunk:
                    break
                written += len(chunk)
                if written > limit:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large: limit is "
                        f"{settings.max_upload_size_mb} MB.",
                    )
                out.write(chunk)
    except HTTPException:
        stored_path.unlink(missing_ok=True)
        raise
    except Exception:
        stored_path.unlink(missing_ok=True)
        raise
    return stored_path


def _get_owned_document(
    document_id: int, current_user: User, db: Session
) -> Document:
    document = (
        db.query(Document)
        .filter(Document.id == document_id, Document.owner_id == current_user.id)
        .first()
    )
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@router.post("/upload", response_model=DocumentOut, status_code=201)
def upload_document(
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix or '(none)'}. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )
    # Fast reject when the client declares a too-large body up front; the
    # streamed copy below is the real enforcement for lying clients. The
    # 1 MB slack covers the multipart framing around the file itself.
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > settings.max_upload_size_bytes + 1024 * 1024:
                raise HTTPException(
                    status_code=413,
                    detail=f"File too large: limit is "
                    f"{settings.max_upload_size_mb} MB.",
                )
        except ValueError:
            pass
    stored_path = _save_upload(file, suffix)

    document = Document(
        owner_id=current_user.id,
        filename=file.filename,
        stored_path=str(stored_path),
        content_type=file.content_type,
        status="pending",
    )
    db.add(document)
    db.commit()
    db.refresh(document)

    _enqueue_processing(document.id)
    return document


@router.post("/{document_id}/reprocess", response_model=DocumentOut)
def reprocess_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Retry processing a failed (or never-started) document.

    Clears any chunks from a previous attempt, resets the status to
    "pending", and re-enqueues the worker task.
    """
    document = _get_owned_document(document_id, current_user, db)
    if document.status not in REPROCESSABLE_STATUSES:
        raise HTTPException(
            status_code=409,
            detail=f"Document is {document.status}; only failed or pending "
            "documents can be reprocessed.",
        )
    db.query(Chunk).filter(Chunk.document_id == document.id).delete()
    document.status = "pending"
    document.error_message = None
    db.commit()
    db.refresh(document)

    _enqueue_processing(document.id)
    return document


@router.get("", response_model=list[DocumentOut])
def list_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return (
        db.query(Document)
        .filter(Document.owner_id == current_user.id)
        .order_by(Document.created_at.desc())
        .all()
    )


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return _get_owned_document(document_id, current_user, db)
