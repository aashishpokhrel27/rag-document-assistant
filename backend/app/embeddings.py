"""Local embeddings via sentence-transformers.

The model is loaded lazily on first use so importing this module (and the
FastAPI app) stays fast. The first embedding call downloads the model
(~90 MB for all-MiniLM-L6-v2) into the Hugging Face cache.
"""

from .config import settings

_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(settings.embedding_model)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts. Returns one 384-dim vector per text."""
    model = get_model()
    embeddings = model.encode(texts, normalize_embeddings=True)
    return [list(map(float, vec)) for vec in embeddings]


def embed_query(text: str) -> list[float]:
    """Embed a single search query."""
    return embed_texts([text])[0]
