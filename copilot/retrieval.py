"""Hybrid retrieval over the recall corpus: BM25 + dense vectors, fused with Reciprocal Rank Fusion.

Pure Python + numpy. Dense retrieval is optional: it switches on when an embeddings cache exists
(see embed.py). Without it, search() is BM25-only, which is what CI runs.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_FILES = ["data/corpus/nhtsa_recalls.jsonl", "data/corpus/fda_software_recalls.jsonl"]

STOP = set("""a an and are as at be been by can could did do does for from had has have if in into is it its
may might not of on or that the their them then there these they this to was were when which while will with
within without would""".split())


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())
    out = []
    for t in toks:
        if t in STOP or len(t) < 2:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]  # light plural folding
        out.append(t)
    return out


@dataclass
class Doc:
    id: str
    domain: str
    title: str
    text: str
    source_url: str
    metadata: dict = field(default_factory=dict)


def load_corpus(root: Path = ROOT) -> list[Doc]:
    docs = []
    for f in CORPUS_FILES:
        with open(root / f) as fh:
            docs += [Doc(**json.loads(line)) for line in fh]
    return docs


class BM25:
    def __init__(self, docs: list[Doc], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d.title + " " + d.text)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(t for c in self.tf for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out.append(s)
        return out


def passes(doc: Doc, filters: dict) -> bool:
    if not filters:
        return True
    if filters.get("domain") and doc.domain != filters["domain"]:
        return False
    if filters.get("year") and int(filters["year"]) not in doc.metadata.get("years", []):
        return False
    if filters.get("vehicle"):
        v = filters["vehicle"].lower()
        if not any(v in x.lower() for x in doc.metadata.get("vehicles", [])):
            return False
    return True


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


class Retriever:
    MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")

    def __init__(self, docs: list[Doc] | None = None, embeddings=None, embed_query=None, rerank=None):
        self.docs = docs or load_corpus()
        self.bm25 = BM25(self.docs)
        self.emb = embeddings          # numpy array [n_docs, dim], L2-normalised, or None
        self.embed_query = embed_query  # callable(str) -> numpy vector, or None
        self.rerank = rerank            # callable(query, [texts]) -> [scores], or None

    @property
    def mode(self) -> str:
        if self.emb is None or not self.embed_query:
            return "bm25"
        return "hybrid_rerank" if self.rerank else "hybrid"

    def search(self, query: str, filters: dict | None = None, k: int = 5, depth: int = 50,
               mode: str | None = None, rerank_pool: int = 20) -> list[dict]:
        mode = mode or self.mode
        allowed = [i for i, d in enumerate(self.docs) if passes(d, filters or {})]
        rankings = []
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            s = self.bm25.scores(query)
            rankings.append([i for i in sorted(allowed, key=lambda i: -s[i]) if s[i] > 0][:depth])
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            import numpy as np
            qv = self.embed_query(query)
            sims = self.emb[allowed] @ qv
            order = np.argsort(-sims)[:depth]
            rankings.append([allowed[j] for j in order])
        if mode == "hybrid_rerank":
            # candidates: top of each ranking (not of the fused list), so a strong dense hit
            # is never crowded out by confident-but-wrong keyword matches
            pool = list(dict.fromkeys(i for r in rankings for i in r[:rerank_pool]))
            ce = self.rerank(query, [self.docs[i].title + "\n" + self.docs[i].text for i in pool])
            fused = {i: float(s) for i, s in zip(pool, ce)}
        elif len(rankings) > 1:
            fused = rrf(rankings)
        else:
            fused = {i: 1.0 / (r + 1) for r, i in enumerate(rankings[0])}
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        return [{"id": self.docs[i].id, "domain": self.docs[i].domain, "title": self.docs[i].title,
                 "score": round(fused[i], 5), "source_url": self.docs[i].source_url,
                 "text": self.docs[i].text} for i in top]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Search the recall corpus")
    ap.add_argument("query")
    ap.add_argument("--domain", choices=["automotive", "medical_device"])
    ap.add_argument("--year", type=int)
    ap.add_argument("--vehicle")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    from copilot.embed import load_retriever
    r = load_retriever()
    flt = {k: v for k, v in {"domain": a.domain, "year": a.year, "vehicle": a.vehicle}.items() if v}
    print(f"mode={r.mode}")
    for hit in r.search(a.query, flt, a.k):
        print(f"{hit['score']:.4f}  {hit['id']:<22} {hit['title'][:90]}")
