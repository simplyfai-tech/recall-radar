"""Dense embeddings and reranking, with an on-disk embedding cache. Two backends each:

Embeddings (EMBED_BACKEND)
- local      (default): fastembed + BAAI/bge-small-en-v1.5 on CPU, no API key. Used in CI.
- openrouter: openai/text-embedding-3-small through OpenRouter, the model the n8n + pgvector
              deployment uses. Needs OPENROUTER_API_KEY.
Reranking (RERANK_BACKEND)
- local      (default): fastembed cross-encoder (BAAI/bge-reranker-base).
- openrouter: cohere/rerank-5-fast through OpenRouter, as in the n8n search tool.

python -m copilot.embed                          # build the embedding cache for EMBED_BACKEND
EMBED_BACKEND=openrouter RERANK_BACKEND=openrouter python -m evals.run_eval   # eval the production models

load_retriever() returns a hybrid Retriever when a cache for the backend exists, else BM25-only.
"""
from __future__ import annotations

import json
import os
import urllib.request

from copilot.retrieval import ROOT, Retriever, load_corpus

CACHE = ROOT / "data" / "embeddings"
MODELS = {"local": "BAAI/bge-small-en-v1.5", "openrouter": "openai/text-embedding-3-small"}
QUERY_PREFIX = {"local": "Represent this sentence for searching relevant passages: ", "openrouter": ""}
OPENROUTER = "https://openrouter.ai/api/v1"


def backend() -> str:
    return os.environ.get("EMBED_BACKEND", "local")


# Observability: OpenRouter Broadcast forwards `session_id`, `user` and `trace` to Langfuse (or any connected tool).
# set_trace() is called by the eval (one session per eval run, one trace per question) and by build_cache.
TRACE: dict = {}


def set_trace(session_id: str | None = None, **trace) -> None:
    TRACE.clear()
    if session_id:
        TRACE.update(session_id=session_id, user="portfolio-evals", trace={"environment": "eval", **trace})


def _openrouter(endpoint: str, body: dict) -> dict:
    if TRACE:
        body = {**body, **TRACE, "trace": {**TRACE["trace"], "generation_name": endpoint, "model": body.get("model")}}
    req = urllib.request.Request(
        f"{OPENROUTER}/{endpoint}",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def _cache_name(b: str) -> str:
    return MODELS[b].replace("/", "__")


_local_model = None


def _embed(texts: list[str], b: str) -> list:
    if b == "openrouter":
        data = _openrouter("embeddings", {"model": MODELS[b], "input": texts})["data"]
        return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]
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
    if b == "openrouter":
        import time
        sid = f"copilot-ingest-{time.strftime('%Y%m%d-%H%M%S')}"
        set_trace(sid, trace_id=sid, trace_name="copilot ingest: embed corpus")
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
    if not path.exists() or (b == "openrouter" and not os.environ.get("OPENROUTER_API_KEY")):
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
    """Cross-encoder reranker: local fastembed by default, or cohere/rerank-5-fast via OpenRouter."""
    if os.environ.get("RERANK_BACKEND") == "openrouter" and os.environ.get("OPENROUTER_API_KEY"):
        def rerank_remote(query: str, texts: list[str]) -> list[float]:
            res = _openrouter("rerank", {"model": "cohere/rerank-5-fast", "query": query, "documents": texts})
            scores = [0.0] * len(texts)
            for r in res["results"]:
                scores[r["index"]] = r["relevance_score"]
            return scores
        return rerank_remote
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
