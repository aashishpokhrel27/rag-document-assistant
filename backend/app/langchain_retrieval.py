"""LangChain retrieval orchestration (Day 4).

An alternative retrieval layer built on LangChain, sitting on top of the
same pgvector store and the same local sentence-transformers embeddings as
``POST /query`` -- no second index, no hosted models, no API keys.

Pieces:

* :class:`PgVectorRetriever` -- a LangChain ``BaseRetriever`` that wraps the
  app's own :func:`app.retrieval.search_chunks`, so LangChain chains see
  exactly the same per-user chunks the REST API returns.
* :func:`build_qa_chain` -- an LCEL retrieval chain (retrieve -> grounded
  prompt -> local Ollama chat model -> string answer).
* :func:`answer_question` -- one call that runs the chain and returns the
  answer together with the source chunks it was grounded in.

LangChain was chosen over LlamaIndex for this layer: the app already owns
its retrieval (raw pgvector + SQLAlchemy) and its embeddings, and LangChain's
LCEL wraps those pieces without asking for a second index or store
abstraction. LlamaIndex would want its own index over the same documents.

Only ``langchain_core`` is imported at module level. ``langchain_ollama``
is imported lazily inside :func:`get_default_llm`: importing it builds a
default Ollama client, which reads proxy environment variables at import
time and can fail in sandboxed environments with unusual ``NO_PROXY``
values -- and the app should import fine without a local LLM around.
"""

from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document as LangChainDocument
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from pydantic import ConfigDict, PrivateAttr
from sqlalchemy.orm import Session

from .config import settings
from .db import SessionLocal
from .embeddings import embed_query
from .retrieval import RetrievedChunk, search_chunks

# The model only answers from the chunks it is given, and cites them by
# filename so the answer can be checked against the source document.
QA_SYSTEM_PROMPT = (
    "You answer questions using only the context below, which is a set of "
    "chunks from the user's own documents. Each chunk is labelled with its "
    "source filename in square brackets, like [report.pdf].\n\n"
    "Rules:\n"
    "- Ground every claim in the context. Do not use outside knowledge.\n"
    "- Cite the source filename for each claim, e.g. [report.pdf].\n"
    "- If the context does not contain the answer, say so plainly instead "
    "of guessing.\n"
    "- Keep the answer short and direct."
)

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", QA_SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


class PgVectorRetriever(BaseRetriever):
    """LangChain retriever backed by the app's pgvector search.

    Same store, same embeddings, same per-user scoping as ``POST /query``:
    only chunks of documents owned by ``owner_id`` are returned, most
    similar first. ``session_factory``, ``search_fn`` and ``embed_fn`` are
    injectable so tests can run without Postgres or the embedding model.
    """

    owner_id: int
    top_k: int = 5

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Callables are set in __init__, not as PrivateAttr defaults: pydantic
    # binds a function used as a PrivateAttr default as a method on access,
    # so `self._embed_fn(query)` would call embed_query(self, query).
    _session_factory: Callable[[], Session] | None = PrivateAttr(default=None)
    _search_fn: Callable[..., list[dict]] | None = PrivateAttr(default=None)
    _embed_fn: Callable[[str], list[float]] | None = PrivateAttr(default=None)

    def __init__(
        self,
        owner_id: int,
        top_k: int = 5,
        *,
        session_factory: Callable[[], Session] | None = None,
        search_fn: Callable[..., list[dict]] | None = None,
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        super().__init__(owner_id=owner_id, top_k=top_k)
        self._session_factory = session_factory or SessionLocal
        self._search_fn = search_fn or search_chunks
        self._embed_fn = embed_fn or embed_query

    def _get_relevant_documents(
        self, query: str, *, run_manager: Any = None
    ) -> list[LangChainDocument]:
        embedding = self._embed_fn(query)
        db = self._session_factory()
        try:
            rows = self._search_fn(db, self.owner_id, embedding, self.top_k)
        finally:
            db.close()
        return [
            LangChainDocument(
                page_content=row["content"],
                metadata={
                    "document_id": row["document_id"],
                    "filename": row["filename"],
                    "chunk_index": row["chunk_index"],
                    "score": row["score"],
                },
            )
            for row in rows
        ]


def _format_documents(documents: list[LangChainDocument]) -> str:
    """Render retrieved chunks as labelled context for the prompt."""
    return "\n\n".join(
        f"[{doc.metadata.get('filename', 'unknown')}] {doc.page_content}"
        for doc in documents
    )


def get_default_llm():
    """The local Ollama chat model from settings.

    Imported lazily (see the module docstring): importing
    ``langchain_ollama`` builds a default Ollama client at import time.
    Constructing the model does not connect -- the first ``invoke`` does.
    """
    from langchain_ollama import ChatOllama

    return ChatOllama(
        base_url=settings.ollama_host,
        model=settings.ollama_model,
        temperature=0,
    )


def build_qa_chain(retriever: BaseRetriever, llm=None):
    """LCEL retrieval chain: retrieve -> grounded prompt -> LLM -> text.

    ``llm`` defaults to the local Ollama model; pass any LangChain chat
    model (or a test double) to override it.
    """
    if llm is None:
        llm = get_default_llm()
    return (
        {
            "context": retriever | RunnableLambda(_format_documents),
            "question": RunnablePassthrough(),
        }
        | QA_PROMPT
        | llm
        | StrOutputParser()
    )


def answer_question(chain, retriever: BaseRetriever, question: str) -> dict:
    """Run the chain and return the answer with its source chunks.

    The chain retrieves its own context for the answer; the sources are
    fetched with a second, identical retrieval call so the caller can show
    exactly which chunks grounded the answer.
    """
    answer = chain.invoke(question)
    documents = retriever.invoke(question)
    sources = [
        RetrievedChunk(
            document_id=doc.metadata["document_id"],
            filename=doc.metadata["filename"],
            chunk_index=doc.metadata["chunk_index"],
            content=doc.page_content,
            score=float(doc.metadata.get("score", 0.0)),
        )
        for doc in documents
    ]
    return {"answer": answer, "sources": sources}
