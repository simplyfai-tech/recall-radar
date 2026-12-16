"""Load the corpus + local embeddings into Postgres and check hybrid_search() against the golden set.

Used to test sql/schema.sql end to end without any API key:
  docker run -d --name fkc-pg -e POSTGRES_PASSWORD=pg -p 55432:5432 pgvector/pgvector:pg16
  psql postgresql://postgres:pg@localhost:55432/postgres -v dim=384 -f sql/schema.sql
  .venv/bin/python sql/load_local.py postgresql://postgres:pg@localhost:55432/postgres
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from copilot.embed import CACHE, QUERY_PREFIX, _embed, _normalise  # noqa: E402
from copilot.retrieval import load_corpus  # noqa: E402

DSN = sys.argv[1]


def psql(sql: str) -> str:
    return subprocess.run(["psql", DSN, "-At", "-v", "ON_ERROR_STOP=1"], input=sql,
                          capture_output=True, text=True, check=True).stdout


def lit(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


docs = load_corpus()
emb = np.load(CACHE / "BAAI__bge-small-en-v1.5.npy")
rows = []
for d, v in zip(docs, emb):
    vec = "[" + ",".join(f"{x:.6f}" for x in v) + "]"
    years = "{" + ",".join(str(y) for y in d.metadata.get("years", [])) + "}"
    rows.append(f"({lit(d.id)},{lit(d.domain)},{lit(d.title)},{lit(d.text)},{lit(d.source_url)},"
                f"{lit(json.dumps(d.metadata))}::jsonb,{lit(years)}::int[],{lit(vec)}::vector)")
for i in range(0, len(rows), 200):
    psql("INSERT INTO recall_docs (id,domain,title,body,source_url,metadata,years,embedding) VALUES "
         + ",".join(rows[i:i + 200]) + " ON CONFLICT (id) DO NOTHING")
print("rows:", psql("SELECT count(*) FROM recall_docs").strip())

golden = [json.loads(line) for line in open(ROOT / "evals" / "golden_set.jsonl")]
hit5 = n = 0
for g in golden:
    if not g["relevant_ids"]:
        continue
    qv = _normalise(_embed([QUERY_PREFIX["local"] + g["question"]], "local"))[0]
    vec = "[" + ",".join(f"{x:.6f}" for x in qv) + "]"
    dom = lit(g["filters"]["domain"]) if g["filters"].get("domain") else "NULL"
    ids = psql(f"SELECT id FROM hybrid_search({lit(g['question'])}, {lit(vec)}::vector, {dom}, NULL, 5)").split()
    n += 1
    hit5 += bool(set(ids) & set(g["relevant_ids"]))
print(f"SQL hybrid_search hit@5 = {hit5}/{n} = {hit5 / n:.3f} (RRF pool, before reranking)")
