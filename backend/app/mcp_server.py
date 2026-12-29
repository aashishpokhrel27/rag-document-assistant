"""MCP server for the RAG document assistant.

Exposes the assistant's retrieval over the Model Context Protocol so an
MCP client (Claude Desktop, the MCP Inspector, or any agentic host) can
search the user's own documents and read their chunks without going
through the REST API. No generation happens here: the server only exposes
retrieval, reusing the same pgvector search the ``/query`` endpoint uses.

Transports
----------
* stdio (default): ``python -m app.mcp_server`` — for local clients such as
  Claude Desktop, which spawn the server as a subprocess.
* streamable HTTP: ``python -m app.mcp_server --transport streamable-http``
  — served on ``MCP_PORT`` (default 8001); the compose ``mcp`` service runs
  this behind the ``mcp`` profile.

Auth
----
Every tool call runs as one user, resolved from a JWT:

1. an ``Authorization: Bearer <token>`` header on the HTTP request, when
   the client sends one (streamable-HTTP transport only), or
2. the ``MCP_TOKEN`` environment variable otherwise (stdio mode and the
   compose service).

The token is a normal login JWT (see ``app.auth.create_access_token``);
mint a long-lived one with ``python -m app.mcp_server --make-token``. A
missing, expired, or invalid token makes every tool fail with a clear
error instead of silently searching another user's documents.
"""

import argparse
import getpass
import sys

from jose import JWTError, jwt
from mcp.server.mcpserver import Context, MCPServer
from sqlalchemy.orm import Session

from . import auth
from .config import settings
from .db import SessionLocal
from .embeddings import embed_query
from .models import Chunk, Document, User
from .retrieval import search_chunks

SERVER_NAME = "rag-document-assistant"

# The MCP client never needs more than this many chunks in one call.
MAX_TOP_K = 20
MAX_CHUNKS_PER_DOCUMENT = 50

# Session factory for tool calls. Tests point this at their own session
# factory (the app's engine is a separate in-memory SQLite database in
# tests); production uses the app's SessionLocal.
session_factory = SessionLocal


class MCPAuthError(Exception):
    """Raised when no usable identity could be resolved for a tool call."""


def resolve_mcp_user(db: Session, token: str | None) -> User:
    """Resolve the acting user from a login JWT.

    Raises MCPAuthError when the token is missing, expired, invalid, or
    belongs to a user that no longer exists.
    """
    if not token:
        raise MCPAuthError(
            "No MCP token configured: set MCP_TOKEN, pass "
            "--make-token to mint one, or send an Authorization header."
        )
    try:
        payload = jwt.decode(
            token, settings.jwt_secret, algorithms=[settings.jwt_algorithm]
        )
        username: str | None = payload.get("sub")
    except JWTError:
        raise MCPAuthError(
            "MCP token is invalid or expired; mint a fresh one with "
            "`python -m app.mcp_server --make-token`."
        ) from None
    if username is None:
        raise MCPAuthError("MCP token has no user identity (missing 'sub').")
    user = auth.get_user_by_username(db, username)
    if user is None:
        raise MCPAuthError(f"MCP token belongs to unknown user {username!r}.")
    return user


def _bearer_token(ctx: Context | None) -> str | None:
    """Bearer token from the HTTP request headers, if this call has any.

    Returns None when there is no request context (stdio transport, or an
    in-process call), so the caller falls back to the MCP_TOKEN env token.
    """
    if ctx is None:
        return None
    try:
        headers = ctx.headers
    except (AttributeError, ValueError):
        # No request context attached (e.g. in-process call_tool), or a
        # request object without headers (stdio transport).
        return None
    if not headers:
        return None
    value = headers.get("authorization") or headers.get("Authorization")
    if value and value.lower().startswith("bearer "):
        return value[7:].strip()
    return None


def get_current_mcp_user(db: Session, ctx: Context | None) -> User:
    """Acting user for one tool call: request header first, env token next."""
    return resolve_mcp_user(db, _bearer_token(ctx) or settings.mcp_token)


def tool_search_documents(
    db: Session, user: User, query: str, top_k: int = 5
) -> list[dict]:
    """Semantic search over the user's own chunks (pgvector, as in /query)."""
    query_embedding = embed_query(query)
    clamped_top_k = max(1, min(top_k, MAX_TOP_K))
    return search_chunks(db, user.id, query_embedding, top_k=clamped_top_k)


def tool_list_documents(db: Session, user: User) -> list[dict]:
    """The user's documents with their processing status."""
    documents = (
        db.query(Document)
        .filter(Document.owner_id == user.id)
        .order_by(Document.created_at.desc())
        .all()
    )
    return [
        {
            "id": document.id,
            "filename": document.filename,
            "status": document.status,
            "attempts": document.attempts,
            "error_message": document.error_message,
            "created_at": document.created_at.isoformat(),
        }
        for document in documents
    ]


def tool_get_document_chunks(
    db: Session, user: User, document_id: int, limit: int = 10
) -> dict:
    """A document's metadata plus its chunks in order, for reading it whole."""
    document = (
        db.query(Document)
        .filter(Document.id == document_id, Document.owner_id == user.id)
        .first()
    )
    if document is None:
        raise ValueError(f"Document {document_id} not found.")
    clamped_limit = max(1, min(limit, MAX_CHUNKS_PER_DOCUMENT))
    chunks = (
        db.query(Chunk)
        .filter(Chunk.document_id == document.id)
        .order_by(Chunk.chunk_index)
        .limit(clamped_limit)
        .all()
    )
    return {
        "id": document.id,
        "filename": document.filename,
        "status": document.status,
        "chunks": [
            {"chunk_index": chunk.chunk_index, "content": chunk.content}
            for chunk in chunks
        ],
    }


def build_server() -> MCPServer:
    """Build the MCP server with the retrieval tools registered.

    Each tool takes the request ``Context`` (injected by the SDK, never
    part of the tool schema) so HTTP clients can authenticate per request
    with an ``Authorization`` header; stdio clients authenticate with the
    ``MCP_TOKEN`` environment variable instead.
    """
    server = MCPServer(
        name=SERVER_NAME,
        instructions=(
            "Search and read the user's own documents. Use search_documents "
            "to find passages relevant to a question, list_documents to see "
            "what is available, and get_document_chunks to read a whole "
            "document. Only the authenticated user's documents are visible."
        ),
    )

    @server.tool(
        description=(
            "Semantic search over the user's uploaded documents. Returns "
            "the most similar chunks with the source document, chunk index, "
            "and a similarity score (1.0 is an exact match)."
        )
    )
    def search_documents(
        query: str, top_k: int = 5, ctx: Context | None = None
    ) -> list[dict]:
        db = session_factory()
        try:
            user = get_current_mcp_user(db, ctx)
            return tool_search_documents(db, user, query, top_k=top_k)
        except MCPAuthError as exc:
            return [{"error": str(exc)}]
        finally:
            db.close()

    @server.tool(
        description=(
            "List the user's uploaded documents with their processing "
            "status (pending, processing, done, or failed)."
        )
    )
    def list_documents(ctx: Context | None = None) -> list[dict]:
        db = session_factory()
        try:
            user = get_current_mcp_user(db, ctx)
            return tool_list_documents(db, user)
        except MCPAuthError as exc:
            return [{"error": str(exc)}]
        finally:
            db.close()

    @server.tool(
        description=(
            "Read one of the user's documents: its metadata plus its "
            "chunks in order. Use this after search_documents to read a "
            "whole document instead of isolated passages."
        )
    )
    def get_document_chunks(
        document_id: int, limit: int = 10, ctx: Context | None = None
    ) -> dict:
        db = session_factory()
        try:
            user = get_current_mcp_user(db, ctx)
            return tool_get_document_chunks(
                db, user, document_id=document_id, limit=limit
            )
        except MCPAuthError as exc:
            return {"error": str(exc)}
        except ValueError as exc:
            return {"error": str(exc)}
        finally:
            db.close()

    return server


def _make_token() -> str:
    """Mint a long-lived JWT for the MCP server (30 days)."""
    username = input("Username: ").strip()
    password = getpass.getpass("Password: ")
    db = session_factory()
    try:
        user = auth.get_user_by_username(db, username)
        if user is None or not auth.verify_password(password, user.hashed_password):
            print("Invalid username or password.", file=sys.stderr)
            raise SystemExit(1)
        token = auth.create_access_token(
            {"sub": user.username}, expires_minutes=30 * 24 * 60
        )
    finally:
        db.close()
    return token


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="MCP server for the RAG document assistant."
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="Transport to serve on (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default=settings.mcp_host,
        help="Host for the streamable-HTTP transport.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=settings.mcp_port,
        help="Port for the streamable-HTTP transport.",
    )
    parser.add_argument(
        "--make-token",
        action="store_true",
        help="Mint a 30-day JWT for MCP_TOKEN and print it, then exit.",
    )
    args = parser.parse_args(argv)

    if args.make_token:
        print(_make_token())
        return

    server = build_server()
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport="streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
