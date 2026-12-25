"""Phase 8: FAISS vector store builder and loader."""
from functools import lru_cache
from typing import Tuple
from langchain_community.vectorstores import FAISS

from app.config import settings
from app.rag.document_loader import load_approved_documents
from app.rag.embeddings import get_embedding_model


def build_vector_store() -> Tuple[FAISS, int]:
    """Chunk approved documents, generate embeddings, and save FAISS index to disk."""
    chunks = load_approved_documents()
    if not chunks:
        raise ValueError("No approved documents found to index in FAISS.")
    embeddings = get_embedding_model()
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(settings.VECTOR_STORE_DIR))
    return store, len(chunks)


@lru_cache(maxsize=1)
def load_vector_store() -> FAISS:
    """Load persisted FAISS index or build it if missing."""
    index_file = settings.VECTOR_STORE_DIR / "index.faiss"
    if not index_file.exists():
        store, _ = build_vector_store()
        return store
    embeddings = get_embedding_model()
    try:
        return FAISS.load_local(
            str(settings.VECTOR_STORE_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except Exception:
        store, _ = build_vector_store()
        return store
