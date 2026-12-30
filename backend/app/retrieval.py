from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .auth import get_current_user
from .db import get_db
from .embeddings import embed_query
from .models import Chunk, Document, User

router = APIRouter(tags=["retrieval"])


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class RetrievedChunk(BaseModel):
    document_id: int
    filename: str
    chunk_index: int
    content: str
    score: float


class QueryResponse(BaseModel):
    query: str
    results: list[RetrievedChunk]


def search_chunks(
    db: Session, owner_id: int, query_embedding: list[float], top_k: int = 5
) -> list[dict]:
    """Real pgvector similarity search over the user's own chunks.

    Cosine distance is computed in Postgres; score is 1 - distance, so 1.0
    is an exact match and lower is less similar.
    """
    rows = (
        db.query(
            Chunk,
            Document,
            Chunk.embedding.cosine_distance(query_embedding).label("distance"),
        )
        .join(Document, Chunk.document_id == Document.id)
        .filter(Document.owner_id == owner_id)
        .order_by("distance")
        .limit(top_k)
        .all()
    )
    return [
        {
            "document_id": chunk.document_id,
            "filename": document.filename,
            "chunk_index": chunk.chunk_index,
            "content": chunk.content,
            "score": 1.0 - float(distance),
        }
        for chunk, document, distance in rows
    ]


@router.post("/query", response_model=QueryResponse)
def query_documents(
    payload: QueryRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query_embedding = embed_query(payload.query)
    top_k = max(1, min(payload.top_k, 20))
    results = search_chunks(db, current_user.id, query_embedding, top_k=top_k)
    return QueryResponse(query=payload.query, results=results)
