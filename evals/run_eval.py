"""Retrieval eval on the golden set.

python -m evals.run_eval                 # current mode (hybrid if embeddings cache + key, else BM25)
python -m evals.run_eval --mode bm25     # force a mode
python -m evals.run_eval --gate          # exit 1 if below evals/thresholds.json (used in CI)

Metrics on answerable questions: hit@1, hit@5, MRR@10, recall@5 (share of all relevant records found in top 5).
No-answer questions are reported with their top score, for calibrating an answer-level "not found" threshold.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from copilot.embed import load_retriever, set_trace

HERE = Path(__file__).parent


def evaluate(mode: str | None = None) -> dict:
    retriever = load_retriever()
    mode = mode or retriever.mode
    golden = [json.loads(line) for line in open(HERE / "golden_set.jsonl")]
    rows, h1, h5, mrr, rec5 = [], 0, 0, 0.0, 0.0
    answerable = [g for g in golden if g["relevant_ids"]]
    session = f"copilot-eval-{mode}-{time.strftime('%Y%m%d-%H%M%S')}"
    for g in golden:
        set_trace(session, trace_id=f"{session}-{g['id']}", trace_name=f"copilot eval {mode} {g['id']}",
                  question_type=g["type"])
        hits = retriever.search(g["question"], g["filters"], k=10, mode=mode)
        ids = [h["id"] for h in hits]
        rel = set(g["relevant_ids"])
        first = next((i for i, x in enumerate(ids) if x in rel), None)
        row = {"id": g["id"], "type": g["type"], "top": ids[:3], "first_relevant_rank": None if first is None else first + 1}
        if rel:
            h1 += first == 0
            h5 += first is not None and first < 5
            mrr += 0 if first is None else 1 / (first + 1)
            rec5 += len(rel & set(ids[:5])) / min(len(rel), 5)
        else:
            row["top_score"] = hits[0]["score"] if hits else 0
        rows.append(row)
    set_trace(None)
    n = len(answerable)
    by_type = {}
    for t in sorted({g["type"] for g in answerable}):
        rs = [r for r in rows if r["type"] == t]
        by_type[t] = {
            "n": len(rs),
            "hit@5": round(sum((r["first_relevant_rank"] or 99) <= 5 for r in rs) / len(rs), 3),
            "mrr@10": round(sum(1 / r["first_relevant_rank"] for r in rs if r["first_relevant_rank"]) / len(rs), 3),
        }
    return {
        "mode": mode,
        "by_type": by_type,
        "n_answerable": n,
        "hit@1": round(h1 / n, 3),
        "hit@5": round(h5 / n, 3),
        "mrr@10": round(mrr / n, 3),
        "recall@5": round(rec5 / n, 3),
        "misses": [r["id"] for r in rows if r["type"] != "no_answer" and (r["first_relevant_rank"] or 99) > 5],
        "rows": rows,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bm25", "dense", "hybrid", "hybrid_rerank"])
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args()
    res = evaluate(a.mode)
    out = HERE / "results" / f"{res['mode']}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    for r in res["rows"]:
        print(f"  {r['id']} {r['type']:<10} first_relevant_rank={r['first_relevant_rank']}  top={r['top']}")
    if a.gate:
        th = json.loads((HERE / "thresholds.json").read_text())[res["mode"]]
        bad = {m: (res[m], v) for m, v in th.items() if res[m] < v}
        if bad:
            raise SystemExit(f"EVAL GATE FAILED ({res['mode']}): {bad}")
        print(f"EVAL GATE PASSED ({res['mode']})")
