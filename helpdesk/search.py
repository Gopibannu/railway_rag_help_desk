import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from helpdesk.ingest import load_ingested_chunks

_STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or", "for", "of",
    "to", "in", "on", "with", "what", "when", "how", "does", "do", "can", "i",
}


def _tokenize(text: str) -> list:
    tokens = re.findall(r"[a-z0-9\u0900-\u097F]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def _bm25_rank(question: str, chunks: list, top_n: int = 10) -> list:
    """Computes BM25 lexical ranking over ingested chunks for exact circular/term matching."""
    q_tokens = _tokenize(question)
    if not q_tokens or not chunks:
        return []

    tokenized_docs = [_tokenize(f"{c.get('doc', '')} {c.get('text', '')}") for c in chunks]
    n_docs = len(tokenized_docs)
    avgdl = sum(len(d) for d in tokenized_docs) / max(1, n_docs)

    df = Counter()
    for doc in tokenized_docs:
        for t in set(doc):
            df[t] += 1

    idf = {
        term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        for term, freq in df.items()
    }

    k1, b = 1.5, 0.75
    scored = []
    for idx, doc in enumerate(tokenized_docs):
        if not doc:
            continue
        tf = Counter(doc)
        doc_len = len(doc)
        score = 0.0
        for term in q_tokens:
            if term not in tf:
                continue
            freq = tf[term]
            score += idf.get(term, 0.0) * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (doc_len / avgdl)))
        if score > 0:
            scored.append((score, chunks[idx]))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:top_n]]


def _chunk_key(chunk: dict) -> tuple:
    return (
        os.path.basename(str(chunk.get("doc") or chunk.get("source") or "")).lower(),
        chunk.get("page"),
        chunk.get("text", "")[:120],
    )


def search(question: str, k: int = 3) -> list:
    """
    Hybrid search combining ChromaDB dense vector similarity and BM25 lexical ranking
    via Reciprocal Rank Fusion (RRF), with automatic fallback to BM25-only if ChromaDB is unavailable.
    """
    dense_candidates = []
    try:
        from rhd_ingestion.chroma_store import search_chroma
        chroma_res = search_chroma(question, k=max(10, k * 3))
        if chroma_res and "documents" in chroma_res and chroma_res["documents"] and chroma_res["documents"][0]:
            docs = chroma_res["documents"][0]
            metas = chroma_res["metadatas"][0] if "metadatas" in chroma_res and chroma_res["metadatas"] else [{}] * len(docs)
            for text, meta in zip(docs, metas):
                dense_candidates.append({
                    "doc": meta.get("source", "railway_policy"),
                    "source": meta.get("source", "railway_policy"),
                    "page": meta.get("page"),
                    "text": text,
                })
    except Exception:
        pass

    chunks = load_ingested_chunks()
    bm25_candidates = _bm25_rank(question, chunks, top_n=max(10, k * 3))

    if not dense_candidates:
        return bm25_candidates[:k]
    if not bm25_candidates:
        return dense_candidates[:k]

    # Reciprocal Rank Fusion (RRF, k=60)
    rrf_scores = Counter()
    chunk_by_key = {}
    for rank, c in enumerate(dense_candidates, start=1):
        key = _chunk_key(c)
        chunk_by_key[key] = c
        rrf_scores[key] += 1.0 / (60.0 + rank)

    for rank, c in enumerate(bm25_candidates, start=1):
        key = _chunk_key(c)
        if key not in chunk_by_key:
            chunk_by_key[key] = c
        rrf_scores[key] += 1.0 / (60.0 + rank)

    return [chunk_by_key[key] for key, _ in rrf_scores.most_common(k)]
