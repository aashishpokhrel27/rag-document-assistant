import asyncio
import json

import pytest

from app import auth, mcp_server
from app.config import settings
from app.models import Chunk, Document, User
from conftest import TestingSessionLocal


def _make_user(username: str) -> User:
    db = TestingSessionLocal()
    try:
        user = User(
            username=username,
            email=f"{username}@example.com",
            hashed_password=auth.hash_password("secret123"),
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user
    finally:
        db.close()


def _make_document(owner_id: int, filename: str, status: str = "done") -> Document:
    db = TestingSessionLocal()
    try:
        document = Document(
            owner_id=owner_id,
            filename=filename,
            stored_path=f"/tmp/{filename}",
            status=status,
        )
        db.add(document)
        db.commit()
        db.refresh(document)
        return document
    finally:
        db.close()


def _make_chunks(document_id: int, texts: list[str]) -> None:
    db = TestingSessionLocal()
    try:
        for index, text in enumerate(texts):
            db.add(
                Chunk(
                    document_id=document_id,
                    chunk_index=index,
                    content=text,
                    embedding=[0.0] * settings.embedding_dim,
                )
            )
        db.commit()
    finally:
        db.close()


def _token_for(username: str, expires_minutes: int | None = None) -> str:
    return auth.create_access_token(
        {"sub": username}, expires_minutes=expires_minutes
    )


@pytest.fixture(autouse=True)
def _use_test_sessions(monkeypatch):
    """Tools open their own session: point them at the test database.

    The app's SessionLocal binds to a separate in-memory SQLite engine in
    tests, which has no tables; the test session factory shares the one
    conftest creates the tables on.
    """
    monkeypatch.setattr(mcp_server, "session_factory", TestingSessionLocal)


def _db():
    return TestingSessionLocal()


# --- token resolution -------------------------------------------------------


def test_resolve_mcp_user_valid():
    user = _make_user("mcp-user-valid")
    db = _db()
    try:
        resolved = mcp_server.resolve_mcp_user(db, _token_for(user.username))
    finally:
        db.close()
    assert resolved.id == user.id


def test_resolve_mcp_user_missing_token():
    db = _db()
    try:
        with pytest.raises(mcp_server.MCPAuthError, match="No MCP token"):
            mcp_server.resolve_mcp_user(db, None)
        with pytest.raises(mcp_server.MCPAuthError, match="No MCP token"):
            mcp_server.resolve_mcp_user(db, "")
    finally:
        db.close()


def test_resolve_mcp_user_bad_token():
    db = _db()
    try:
        with pytest.raises(mcp_server.MCPAuthError, match="invalid or expired"):
            mcp_server.resolve_mcp_user(db, "not-a-jwt")
    finally:
        db.close()


def test_resolve_mcp_user_expired_token():
    user = _make_user("mcp-user-expired")
    db = _db()
    try:
        with pytest.raises(mcp_server.MCPAuthError, match="invalid or expired"):
            mcp_server.resolve_mcp_user(
                db, _token_for(user.username, expires_minutes=-1)
            )
    finally:
        db.close()


def test_resolve_mcp_user_unknown_user():
    db = _db()
    try:
        with pytest.raises(mcp_server.MCPAuthError, match="unknown user"):
            mcp_server.resolve_mcp_user(db, _token_for("ghost-user"))
    finally:
        db.close()


# --- pure tool helpers ------------------------------------------------------


def test_list_documents_scoped_to_user():
    alice = _make_user("mcp-alice")
    bob = _make_user("mcp-bob")
    _make_document(alice.id, "alice-notes.txt")
    _make_document(alice.id, "alice-report.pdf", status="failed")
    _make_document(bob.id, "bob-secret.txt")

    db = _db()
    try:
        listed = mcp_server.tool_list_documents(db, alice)
    finally:
        db.close()
    assert {item["filename"] for item in listed} == {
        "alice-notes.txt",
        "alice-report.pdf",
    }
    assert listed[0]["status"] in {"done", "failed"}


def test_get_document_chunks_in_order():
    user = _make_user("mcp-chunks-user")
    document = _make_document(user.id, "guide.txt")
    _make_chunks(document.id, ["first", "second", "third"])

    db = _db()
    try:
        result = mcp_server.tool_get_document_chunks(db, user, document.id)
    finally:
        db.close()
    assert result["filename"] == "guide.txt"
    assert [c["content"] for c in result["chunks"]] == ["first", "second", "third"]
    assert [c["chunk_index"] for c in result["chunks"]] == [0, 1, 2]


def test_get_document_chunks_limit_clamped():
    user = _make_user("mcp-limit-user")
    document = _make_document(user.id, "long.txt")
    _make_chunks(document.id, [f"chunk {i}" for i in range(5)])

    db = _db()
    try:
        result = mcp_server.tool_get_document_chunks(db, user, document.id, limit=2)
    finally:
        db.close()
    assert len(result["chunks"]) == 2


def test_get_document_chunks_other_users_document_hidden():
    alice = _make_user("mcp-hidden-alice")
    bob = _make_user("mcp-hidden-bob")
    document = _make_document(alice.id, "alice-only.txt")

    db = _db()
    try:
        with pytest.raises(ValueError, match="not found"):
            mcp_server.tool_get_document_chunks(db, bob, document.id)
        with pytest.raises(ValueError, match="not found"):
            mcp_server.tool_get_document_chunks(db, alice, document.id + 9999)
    finally:
        db.close()


def test_search_documents_scoped_and_clamped(monkeypatch):
    user = _make_user("mcp-search-user")
    seen: dict = {}

    def fake_search_chunks(db, owner_id, query_embedding, top_k=5):
        seen.update(owner_id=owner_id, top_k=top_k, dim=len(query_embedding))
        return [{"document_id": 1, "score": 0.9}]

    monkeypatch.setattr(mcp_server, "search_chunks", fake_search_chunks)
    monkeypatch.setattr(
        mcp_server, "embed_query", lambda text: [0.1] * settings.embedding_dim
    )

    db = _db()
    try:
        results = mcp_server.tool_search_documents(db, user, "hello", top_k=100)
    finally:
        db.close()
    assert results == [{"document_id": 1, "score": 0.9}]
    assert seen["owner_id"] == user.id
    assert seen["top_k"] == mcp_server.MAX_TOP_K  # clamped from 100
    assert seen["dim"] == settings.embedding_dim


# --- server registration and in-process calls -------------------------------


def test_server_registers_three_tools():
    server = mcp_server.build_server()
    tools = asyncio.run(server.list_tools())
    assert {tool.name for tool in tools} == {
        "search_documents",
        "list_documents",
        "get_document_chunks",
    }
    search = next(tool for tool in tools if tool.name == "search_documents")
    # The injected Context must not leak into the tool schema clients see.
    properties = search.input_schema.get("properties", {})
    assert "ctx" not in properties
    assert set(properties) == {"query", "top_k"}


def _call_tool_payloads(server, name, arguments):
    """Call a tool in-process; return each content block parsed as JSON.

    The SDK turns a list return value into one text block per item, so a
    list result comes back as several blocks, not one JSON array.
    """
    result = asyncio.run(server.call_tool(name, arguments))
    assert result.content, "tool returned no content"
    return [json.loads(block.text) for block in result.content]


def test_call_tool_list_documents_with_env_token(monkeypatch):
    user = _make_user("mcp-call-user")
    _make_document(user.id, "call-notes.txt")
    monkeypatch.setattr(settings, "mcp_token", _token_for(user.username))

    server = mcp_server.build_server()
    payload = _call_tool_payloads(server, "list_documents", {})
    assert {item["filename"] for item in payload} == {"call-notes.txt"}


def test_call_tool_without_token_returns_error(monkeypatch):
    monkeypatch.setattr(settings, "mcp_token", "")
    server = mcp_server.build_server()
    payload = _call_tool_payloads(server, "list_documents", {})
    assert "error" in payload[0]
    assert "No MCP token" in payload[0]["error"]


def test_call_tool_get_document_chunks_missing_document(monkeypatch):
    user = _make_user("mcp-call-missing")
    monkeypatch.setattr(settings, "mcp_token", _token_for(user.username))
    server = mcp_server.build_server()
    payload = _call_tool_payloads(
        server, "get_document_chunks", {"document_id": 424242}
    )
    assert len(payload) == 1
    assert "not found" in payload[0]["error"]
