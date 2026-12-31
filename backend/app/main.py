import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import ask, auth, documents, retrieval
from .config import settings
from .db import init_db

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        init_db()
    except Exception:
        # The backend container depends on a healthy db in Compose, so this
        # normally succeeds. Log and keep serving /health rather than
        # crashing if the database is briefly unavailable.
        logger.warning("Database initialisation failed", exc_info=True)
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name}


@app.get("/")
def root():
    return {"service": settings.app_name, "docs": "/docs"}


app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(retrieval.router)
app.include_router(ask.router)
