"""Phase 8: Hybrid BM25 + FAISS similarity retrieval with source provenance."""
from functools import lru_cache
import re
from typing import Any, Dict, List, Tuple
import numpy as np
from rank_bm25 import BM25Okapi

from app.rag.document_loader import load_approved_documents
from app.rag.vector_store import load_vector_store


def _tokenize(text: str) -> List[str]:
    return [t for t in re.split(r"\W+", text.lower()) if len(t) >= 2]


@lru_cache(maxsize=1)
def _load_bm25_corpus() -> Tuple[BM25Okapi, List[Any]]:
    chunks = load_approved_documents()
    tokenized = [_tokenize(c.page_content) for c in chunks]
    return BM25Okapi(tokenized), chunks


def retrieve_relevant_context(query: str, top_k: int = 4, alpha: float = 0.5) -> List[Dict[str, Any]]:
    """Hybrid BM25 lexical + FAISS dense retrieval (S = (1-alpha)*BM25 + alpha*Dense)."""
    store = load_vector_store()
    bm25, chunks = _load_bm25_corpus()

    # 1. Dense FAISS similarity scores mapped by (source, excerpt)
    dense_results = store.similarity_search_with_score(query, k=min(12, len(chunks)))
    dense_map: Dict[Tuple[str, str], float] = {}
    for doc, distance in dense_results:
        key = (doc.metadata.get("source", "unknown"), doc.page_content.strip())
        dense_map[key] = float(1.0 / (1.0 + max(0.0, float(distance))))

    # 2. Lexical BM25 scores across all chunks
    q_tokens = _tokenize(query)
    bm25_raw = np.asarray(bm25.get_scores(q_tokens), dtype=float)
    bm25_max = float(np.max(bm25_raw)) if len(bm25_raw) > 0 else 1.0
    bm25_norm = bm25_raw / max(bm25_max, 1e-9)

    combined: List[Dict[str, Any]] = []
    for idx, doc in enumerate(chunks):
        excerpt = doc.page_content.strip()
        src = doc.metadata.get("source", "unknown")
        key = (src, excerpt)
        s_dense = dense_map.get(key, 0.0)
        s_lex = float(bm25_norm[idx])
        hybrid_score = (1.0 - alpha) * s_lex + alpha * s_dense
        combined.append(
            {
                "source": src,
                "category": doc.metadata.get("category", "research_doc"),
                "score": round(hybrid_score, 4),
                "bm25_score": round(s_lex, 4),
                "dense_score": round(s_dense, 4),
                "excerpt": excerpt,
            }
        )

    combined.sort(key=lambda x: x["score"], reverse=True)
    return combined[:top_k]
