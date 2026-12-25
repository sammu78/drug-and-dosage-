"""Phase 8: Embedding provider using HuggingFace SentenceTransformers with deterministic offline fallback."""
from functools import lru_cache
import logging
from typing import List
import numpy as np
from langchain_core.embeddings import Embeddings
from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import settings

logger = logging.getLogger(__name__)


class TfidfDenseEmbeddings(Embeddings):
    """Deterministic fallback embeddings when local SentenceTransformer weights are unavailable offline."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.vectorizer = TfidfVectorizer(max_features=dim, ngram_range=(1, 2))
        self._fitted = False

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        mat = self.vectorizer.fit_transform(texts).toarray()
        self._fitted = True
        return self._pad_and_normalize(mat)

    def embed_query(self, text: str) -> List[float]:
        if not self._fitted:
            return [0.0] * self.dim
        mat = self.vectorizer.transform([text]).toarray()
        return self._pad_and_normalize(mat)[0]

    def _pad_and_normalize(self, mat: np.ndarray) -> List[List[float]]:
        out = np.zeros((mat.shape[0], self.dim), dtype=np.float32)
        cols = min(mat.shape[1], self.dim)
        out[:, :cols] = mat[:, :cols]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms = np.where(norms < 1e-9, 1.0, norms)
        return (out / norms).tolist()


@lru_cache(maxsize=1)
def get_embedding_model() -> Embeddings:
    """Load configured SentenceTransformer embeddings via LangChain, or fall back cleanly."""
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:
        logger.warning("Falling back to local TF-IDF dense embeddings (%s)", exc)
        return TfidfDenseEmbeddings()
