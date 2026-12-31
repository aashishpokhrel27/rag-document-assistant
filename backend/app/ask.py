"""POST /ask: grounded answers via the LangChain retrieval chain (Day 4).

The question is answered by the local Ollama model from chunks retrieved
out of the user's own documents -- the same pgvector search as POST /query,
wrapped in a LangChain chain (see app.langchain_retrieval). No answer is
ever generated without retrieved context.

Ollama is optional for the rest of the app: if it is not reachable, /ask
answers 503 with instructions instead of failing the request with a
connection error. Start it with ``docker compose --profile ollama up -d``
and pull a model (``ollama pull llama3.2``) before asking.
"""

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from .auth import get_current_user
from .config import settings
from .langchain_retrieval import PgVectorRetriever, answer_question, build_qa_chain
from .models import User
from .retrieval import RetrievedChunk

router = APIRouter(tags=["generation"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = 5


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[RetrievedChunk]


@router.post("/ask", response_model=AskResponse)
def ask_question(
    payload: AskRequest,
    current_user: User = Depends(get_current_user),
):
    top_k = max(1, min(payload.top_k, 20))
    retriever = PgVectorRetriever(owner_id=current_user.id, top_k=top_k)
    chain = build_qa_chain(retriever)
    try:
        result = answer_question(chain, retriever, payload.question)
    except (httpx.HTTPError, ConnectionError, OSError) as exc:
        # The Ollama client raises httpx errors when the local model
        # server is down; surface that as "generation unavailable" rather
        # than a 500.
        raise HTTPException(
            status_code=503,
            detail=(
                f"Ollama is not reachable at {settings.ollama_host}. Start it "
                "with `docker compose --profile ollama up -d` and pull a "
                "model, e.g. `ollama pull llama3.2`."
            ),
        ) from exc
    return AskResponse(
        question=payload.question,
        answer=result["answer"],
        sources=result["sources"],
    )
