"""Dense embeddings with an on-disk cache. Two backends:

- local  (default): fastembed + BAAI/bge-small-en-v1.5, runs on CPU, no API key. Used in CI.
- openai: text-embedding-3-small (same model the n8n + pgvector deployment uses). Needs OPENAI_API_KEY.

python -m copilot.embed                      # build cache for EMBED_BACKEND (default local)
EMBED_BACKEND=openai python -m copilot.embed

load_retriever() returns a hybrid Retriever when a cache for the backend exists, else BM25-only.
"""
from __future__ import annotations

import json
import os
import urllib.request

from copilot.retrieval import ROOT, Retriever, load_corpus

CACHE = ROOT / "data" / "embeddings"
MODELS = {"local": "BAAI/bge-small-en-v1.5", "openai": "text-embedding-3-small"}
QUERY_PREFIX = {"local": "Represent this sentence for searching relevant passages: ", "openai": ""}


def backend() -> str:
    return os.environ.get("EMBED_BACKEND", "local")


def _cache_name(b: str) -> str:
    return MODELS[b].replace("/", "__")


_local_model = None


def _embed(texts: list[str], b: str) -> list:
    if b == "openai":
        req = urllib.request.Request(
            "https://api.openai.com/v1/embeddings",
            data=json.dumps({"model": MODELS[b], "input": texts}).encode(),
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            return [d["embedding"] for d in json.load(r)["data"]]
    global _local_model
    if _local_model is None:
        from fastembed import TextEmbedding
        _local_model = TextEmbedding(MODELS[b])
    return list(_local_model.embed(texts))


def _normalise(m):
    import numpy as np
    m = np.asarray(m, dtype="float32")
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


def build_cache(b: str | None = None) -> None:
    import numpy as np
    b = b or backend()
    docs = load_corpus()
    vecs = []
    for i in range(0, len(docs), 64):
        vecs += _embed([(d.title + "\n" + d.text)[:4000] for d in docs[i:i + 64]], b)
        print(f"[{b}] embedded {min(i + 64, len(docs))}/{len(docs)}")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / f"{_cache_name(b)}.npy", _normalise(vecs))
    (CACHE / f"{_cache_name(b)}.ids.json").write_text(json.dumps([d.id for d in docs]))


def load_retriever(b: str | None = None) -> Retriever:
    b = b or backend()
    docs = load_corpus()
    path = CACHE / f"{_cache_name(b)}.npy"
    if not path.exists() or (b == "openai" and not os.environ.get("OPENAI_API_KEY")):
        return Retriever(docs)
    import numpy as np
    if json.loads((CACHE / f"{_cache_name(b)}.ids.json").read_text()) != [d.id for d in docs]:
        return Retriever(docs)  # stale cache: corpus changed

    def embed_query(q: str):
        return _normalise(_embed([QUERY_PREFIX[b] + q], b))[0]

    return Retriever(docs, np.load(path), embed_query, _reranker())


RERANK_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-base")
_ce = None


def _reranker():
    """Local cross-encoder (fastembed). The n8n deployment uses Cohere Rerank for the same step."""
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
    except ImportError:
        return None

    def rerank(query: str, texts: list[str]) -> list[float]:
        global _ce
        if _ce is None:
            _ce = TextCrossEncoder(RERANK_MODEL)
        return list(_ce.rerank(query, texts))

    return rerank


if __name__ == "__main__":
    build_cache()
