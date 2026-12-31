"""Tests for the LangChain retrieval layer (Day 4).

The retriever and chain are tested with injected fakes -- no Postgres, no
embedding model download, and no Ollama server. The one place a real
LangChain-Ollama object is built (get_default_llm) only constructs it;
connecting happens on first invoke, which these tests never do.
"""

import httpx
import pytest
from langchain_core.documents import Document as LangChainDocument
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

import app.ask as ask_module
from app.config import settings
from app.langchain_retrieval import (
    PgVectorRetriever,
    answer_question,
    build_qa_chain,
    get_default_llm,
)

CANNED_ROWS = [
    {
        "document_id": 1,
        "filename": "report.pdf",
        "chunk_index": 0,
        "content": "Revenue grew 12% in Q3.",
        "score": 0.91,
    },
    {
        "document_id": 1,
        "filename": "report.pdf",
        "chunk_index": 1,
        "content": "Costs fell 3% in Q3.",
        "score": 0.82,
    },
]

CANNED_DOCS = [
    LangChainDocument(
        page_content=row["content"],
        metadata={
            "document_id": row["document_id"],
            "filename": row["filename"],
            "chunk_index": row["chunk_index"],
            "score": row["score"],
        },
    )
    for row in CANNED_ROWS
]


class FakeSession:
    """Stands in for a SQLAlchemy session; records whether it was closed."""

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def make_retriever(**overrides):
    """A retriever wired to fakes, recording what it was called with."""
    seen = {}

    def fake_search(db, owner_id, embedding, top_k=5):
        seen.update(db=db, owner_id=owner_id, dim=len(embedding), top_k=top_k)
        return CANNED_ROWS

    session = FakeSession()
    retriever = PgVectorRetriever(
        owner_id=overrides.get("owner_id", 7),
        top_k=overrides.get("top_k", 5),
        session_factory=lambda: session,
        search_fn=fake_search,
        embed_fn=lambda text: [0.1] * settings.embedding_dim,
    )
    return retriever, seen, session


def test_retriever_maps_rows_to_langchain_documents():
    retriever, seen, session = make_retriever()
    docs = retriever.invoke("How did revenue do?")
    assert len(docs) == 2
    assert docs[0].page_content == "Revenue grew 12% in Q3."
    assert docs[0].metadata == {
        "document_id": 1,
        "filename": "report.pdf",
        "chunk_index": 0,
        "score": 0.91,
    }
    assert docs[1].metadata["chunk_index"] == 1


def test_retriever_scopes_search_to_owner_and_top_k():
    retriever, seen, _ = make_retriever(owner_id=42, top_k=3)
    retriever.invoke("anything")
    assert seen["owner_id"] == 42
    assert seen["top_k"] == 3
    assert seen["dim"] == settings.embedding_dim


def test_retriever_closes_its_session():
    retriever, _, session = make_retriever()
    retriever.invoke("anything")
    assert session.closed is True


def test_retriever_returns_empty_list_when_nothing_matches():
    retriever, _, _ = make_retriever()
    retriever._search_fn = lambda db, owner_id, embedding, top_k: []
    assert retriever.invoke("nothing matches this") == []


def test_chain_answers_from_retrieved_context():
    retriever, _, _ = make_retriever()
    chain = build_qa_chain(retriever, llm=FakeListChatModel(responses=["It grew 12%."]))
    assert chain.invoke("How did revenue do?") == "It grew 12%."


def test_chain_prompt_contains_context_and_question():
    retriever, _, _ = make_retriever()
    seen = {}

    def capture(prompt_value):
        seen["prompt"] = prompt_value.to_string()
        return "canned answer"

    chain = build_qa_chain(retriever, llm=RunnableLambda(capture))
    assert chain.invoke("How did revenue do?") == "canned answer"
    assert "Revenue grew 12% in Q3." in seen["prompt"]
    assert "[report.pdf]" in seen["prompt"]
    assert "How did revenue do?" in seen["prompt"]


def test_answer_question_returns_answer_and_sources():
    retriever, _, _ = make_retriever()
    chain = build_qa_chain(retriever, llm=FakeListChatModel(responses=["It grew 12%."]))
    result = answer_question(chain, retriever, "How did revenue do?")
    assert result["answer"] == "It grew 12%."
    assert len(result["sources"]) == 2
    assert result["sources"][0].filename == "report.pdf"
    assert result["sources"][0].content == "Revenue grew 12% in Q3."
    assert result["sources"][0].score == pytest.approx(0.91)


def test_default_llm_is_local_ollama(monkeypatch):
    # Importing langchain_ollama builds a default Ollama client, which
    # reads proxy env vars at import time; the test sandbox's NO_PROXY
    # breaks httpx URL parsing, so sanitise the proxy env for this test.
    # (The app itself imports langchain_ollama lazily for the same reason.)
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1")
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    llm = get_default_llm()
    assert llm.model == settings.ollama_model
    assert settings.ollama_host in llm.base_url


class FakeRetriever:
    """Stands in for PgVectorRetriever at the /ask endpoint boundary."""

    instances = []

    def __init__(self, owner_id, top_k=5):
        self.owner_id = owner_id
        self.top_k = top_k
        FakeRetriever.instances.append(self)

    def invoke(self, question):
        return CANNED_DOCS


@pytest.fixture
def fake_ask(monkeypatch):
    monkeypatch.setattr(ask_module, "PgVectorRetriever", FakeRetriever)
    monkeypatch.setattr(
        ask_module,
        "build_qa_chain",
        lambda retriever: RunnableLambda(lambda q: "Revenue grew 12%."),
    )
    FakeRetriever.instances.clear()
    return FakeRetriever


def test_ask_returns_answer_and_sources(client, auth_headers, fake_ask):
    response = client.post(
        "/ask", json={"question": "How did revenue do?"}, headers=auth_headers
    )
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "How did revenue do?"
    assert body["answer"] == "Revenue grew 12%."
    assert len(body["sources"]) == 2
    assert body["sources"][0]["filename"] == "report.pdf"
    assert body["sources"][0]["content"] == "Revenue grew 12% in Q3."
    assert body["sources"][0]["score"] == pytest.approx(0.91)


def test_ask_scopes_retriever_to_current_user(
    client, auth_headers, registered_user, fake_ask
):
    me = client.get("/auth/me", headers=auth_headers).json()
    assert me["id"] == registered_user["id"]
    client.post("/ask", json={"question": "hi"}, headers=auth_headers)
    assert len(fake_ask.instances) == 1
    assert fake_ask.instances[0].owner_id == registered_user["id"]


def test_ask_clamps_top_k(client, auth_headers, fake_ask):
    client.post(
        "/ask", json={"question": "hi", "top_k": 99}, headers=auth_headers
    )
    assert fake_ask.instances[0].top_k == 20


def test_ask_requires_auth(client, fake_ask):
    assert client.post("/ask", json={"question": "hi"}).status_code == 401


def test_ask_rejects_empty_question(client, auth_headers, fake_ask):
    response = client.post("/ask", json={"question": ""}, headers=auth_headers)
    assert response.status_code == 422


def test_ask_is_503_when_ollama_is_down(client, auth_headers, monkeypatch):
    monkeypatch.setattr(ask_module, "PgVectorRetriever", FakeRetriever)

    def failing_chain(retriever):
        def _raise(question):
            raise httpx.ConnectError("boom")

        return RunnableLambda(_raise)

    monkeypatch.setattr(ask_module, "build_qa_chain", failing_chain)
    response = client.post(
        "/ask", json={"question": "hi"}, headers=auth_headers
    )
    assert response.status_code == 503
    assert "Ollama" in response.json()["detail"]
