# Recall Radar

**Ask 1,632 real safety recalls (cars and medical devices) a question in plain words, and get an answer with its sources.**

Built with Python · Postgres + pgvector · n8n · OpenRouter (Claude, embeddings, Cohere Rerank) · fastembed · Langfuse · GitHub Actions

![eval](https://github.com/simplyfai-tech/recall-radar/actions/workflows/eval.yml/badge.svg)

---

## In plain English

Governments publish thousands of safety recall notices: cars (NHTSA) and medical devices that failed because of software (FDA). They are public, but hard to search unless you already know the exact words. Recall Radar lets you ask in normal language and answers only from those notices, naming each one it used.

**Think of it like** a librarian who only answers from the books on the shelf, tells you which book and page, and says "not on the shelf" instead of guessing.

**What happens when you ask**
1. Your question is matched two ways: by keywords, and by meaning (so "fogged-up front glass" still finds "defroster").
2. A second model re-checks the best candidates and puts the most relevant first.
3. In the deployed version, Claude writes the answer and cites the recall ID behind every claim.

**Try it** (no API key; the first run downloads two small open-source models):

```bash
git clone https://github.com/simplyfai-tech/recall-radar && cd recall-radar
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m copilot.retrieval "software update turned off the windshield defroster"
```

**What we measured:** on 32 test questions with known answers, the right recall is in the top 5 for 94% of them (production models). The surprise: mixing keyword and meaning search *without* the re-check scored worse than meaning search alone.

**Words we use**
- **RAG:** retrieval-augmented generation. Find the relevant documents first, then let the AI answer only from them.
- **Reranker:** the second model that re-orders the top results.
- **Golden set:** test questions whose right answers are known in advance.

**For engineers:** A RAG copilot over 1,632 real safety recalls (US vehicles and software-caused medical-device failures) that cites every claim, says "not found" instead of guessing, and turns failure modes into test scenarios. Every retrieval design decision is backed by a golden eval set that runs in CI.

## Why

Good validation engineers read field failures before writing tests: what broke in the field is what the test plan missed. That knowledge sits in thousands of recall notices that nobody reads end to end. This copilot makes it searchable in plain language across two safety-critical domains:

- **Automotive:** 370 NHTSA recall campaigns for 20 popular US models, 2020 to 2024 (ADAS, brakes, airbags, EV batteries, over-the-air software).
- **Medical devices:** 1,262 FDA device recalls since 2018 whose root cause is software (design, change control, deployment).

Both sources are US-government public domain, pulled straight from the official APIs (`data/fetch.py`).

## What it does

- **Ask:** *"Which recalls happened because a software update disabled a safety function?"* You get a direct answer, then the supporting records, each cited as `[NHTSA-23V783000]` with its source link.
- **Filter:** by domain (automotive / medical device) and year.
- **Refuse:** if nothing relevant clears the reranker's relevance floor, the tool returns `NO_RELEVANT_RECORDS` and the agent says so.
- **Turn failures into tests:** ask how to catch a failure mode, and you get 2 to 4 test scenarios (precondition → stimulus → expected result) derived from the cited recalls, labelled as suggestions.

## Retrieval results (golden set, 32 answerable questions)

| Mode | hit@1 | hit@5 | MRR@10 | recall@5 | Easy paraphrase hit@5 | **Hard paraphrase hit@5** |
|---|---|---|---|---|---|---|
| BM25 (keywords) | 0.56 | 0.69 | 0.61 | 0.63 | 1.00 | 0.17 |
| Dense (bge-small) | 0.47 | 0.78 | 0.59 | 0.66 | 0.94 | 0.58 |
| Hybrid (RRF) | 0.53 | 0.75 | 0.63 | 0.67 | 1.00 | 0.33 |
| **Hybrid + cross-encoder rerank (bge)** | **0.72** | **0.88** | **0.79** | **0.82** | **1.00** | **0.67** |

**Production models** (the ones the n8n copilot calls, via OpenRouter):

| Mode | hit@1 | hit@5 | MRR@10 | recall@5 | Easy paraphrase hit@5 | **Hard paraphrase hit@5** |
|---|---|---|---|---|---|---|
| Dense (text-embedding-3-small) | 0.66 | 0.88 | 0.76 | 0.81 | 0.94 | 0.83 |
| Hybrid (RRF) | 0.59 | 0.81 | 0.69 | 0.77 | 1.00 | 0.50 |
| **Hybrid + Cohere Rerank 5 Fast** | **0.91** | **0.94** | **0.92** | **0.93** | **1.00** | **0.83** |

The first table uses local CPU models (what CI runs, no key); the second uses the production models. Reproduce: `python -m evals.run_eval --mode hybrid_rerank`; production models as in [Run it](#run-it). Per-question results: [`evals/results/`](evals/results/).

### What the eval taught me

1. **The first golden set was too easy.** My paraphrases reused the recalls' own words and BM25 scored 100%. A golden set the baseline aces can't measure improvement, so I added 12 *hard paraphrases* that describe the failure the way a user would ("hydraulic fluid used for stopping", "fogged-up front glass"). BM25 dropped to 17% on them: that gap is the real problem RAG has to solve.
2. **Plain hybrid search made things worse.** Fusing BM25 with dense retrieval (RRF) scored *below* dense alone on hard questions (33% vs 58%), because confident-but-wrong keyword matches crowded out good semantic matches. The intuitive "hybrid is always better" didn't hold here.
3. **The reranker is what makes hybrid work.** Taking the top 20 from *each* retriever separately (not from the fused list) and reranking with a cross-encoder lifted hard-question hit@5 to 67% and hit@1 from 0.56 to 0.72. Of two rerankers tested, bge-reranker-base beat ms-marco-MiniLM-L-12 (0.88 vs 0.81 hit@5).
4. **The same pattern holds on the production models.** Hybrid without reranking again scored below dense alone on hard questions (50% vs 83%), and the reranker again recovered it: 0.94 hit@5 and 0.91 hit@1 overall. The lesson transferred across model families, which is the point of keeping the golden set fixed.
5. **Known limit (4 of 32 local, 2 of 32 production):** questions whose wording shares almost no concepts with the record: "creep through a four-way junction" for a rolling stop (local models), "hospital breathing machine might quit" for a ventilator recall (both). The golden set keeps them in, so any change to retrieval is measured against them.

## Architecture

```mermaid
flowchart TB
  U(["Engineer asks a question"]) --> AG["Claude agent<br/>cite-or-refuse rules · test-scenario mode"]
  AG -->|search_recalls tool| E["Embed query<br/>text-embedding-3-small"]
  E --> H["hybrid_search() in Postgres<br/>full text + pgvector · RRF · top 20"]
  DB[("recall_docs<br/>1,632 NHTSA + FDA recalls")] --> H
  ING["n8n ingest<br/>NHTSA + openFDA JSONL"] --> DB
  H --> RR["Cohere Rerank v3.5 · top 5"]
  RR --> F{"relevance<br/>floor"}
  F -->|pass| CIT["Cited records + source links"]
  F -->|fail| NR["NO_RELEVANT_RECORDS → not found"]
  CIT --> A2(["Answer with citations"])
  NR --> A2
  GS[("Golden set · 35 questions")] --> EV["Python eval: BM25 / dense / hybrid / rerank<br/>CI gate on every push"]
```

All model calls (Claude, embeddings, rerank) go through **one OpenRouter key**.

Two implementations of the same design:

| | Python (`copilot/`) | n8n + Postgres (`n8n/`, `sql/`) |
|---|---|---|
| Purpose | Offline eval and CI, no API keys | Deployed copilot |
| API keys | none | **one OpenRouter key** (LLM, embeddings, rerank) + Postgres |
| Keyword | BM25 | Postgres full text (`ts_rank_cd`) |
| Dense | bge-small-en-v1.5 (local) | `openai/text-embedding-3-small` via OpenRouter |
| Fusion | RRF | RRF inside `hybrid_search()` SQL function |
| Rerank | bge-reranker-base (local) | `cohere/rerank-5-fast` via OpenRouter |

The SQL path was tested end to end against pgvector in Docker with the local embeddings. `hybrid_search()` puts a relevant record in the top-20 rerank pool for **30 of 32** golden questions. The n8n Code nodes are tested against that same database (`tests/n8n_code_integration.js`), including a SQL-injection attempt through the query, domain and year inputs.

## Golden set

[`evals/golden_set.jsonl`](evals/golden_set.jsonl): 35 questions, each with the full list of relevant record ids. Ids were found by distinctive phrases, then checked by hand, so multi-product recalls count every matching record.

| Type | n | What it tests |
|---|---|---|
| `paraphrase` | 17 | Natural rewording of a specific recall |
| `hard_paraphrase` | 12 | Same recalls, deliberately different vocabulary |
| `lookup` / `filtered` | 3 | Exact terms; domain filter |
| `no_answer` | 3 | Nothing relevant exists: used to calibrate the "not found" threshold |

## Observability (Langfuse)

Every model call goes through OpenRouter. With [OpenRouter Broadcast](https://openrouter.ai/docs/guides/features/broadcast) connected to [Langfuse](https://langfuse.com), calls are traced with no tracing SDK in the code: each request carries `session_id`, `user` and a `trace` object, and OpenRouter forwards them. Traces hold full prompts and outputs; everything sent here is public or fictional data.

| Langfuse | Here |
|---|---|
| Session | one eval run, `copilot-eval-<mode>-<timestamp>`, or one corpus ingest, `copilot-ingest-<timestamp>` |
| Trace | one golden question, e.g. `copilot eval hybrid_rerank H06` (metadata: question type) |
| Generation | the calls that answer it: `embeddings` for the query, `rerank` for the candidate pool |

The two production misses (H06, H12) can be opened as single traces to see what the reranker put first. The n8n chat agent uses the same OpenRouter key, so its Claude calls appear in Langfuse too. Implementation: `set_trace()` in [`copilot/embed.py`](copilot/embed.py), with a unit test.

## Run it

**Offline eval (no keys):**
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover tests
.venv/bin/python -m evals.run_eval --mode hybrid_rerank --gate
.venv/bin/python -m copilot.retrieval "software update turned off the windshield defroster"
```
```
mode=hybrid_rerank
5.1389  NHTSA-23V783000        NHTSA recall 23V783000: Visibility:Defroster/Defogger/Hvac System
0.7206  NHTSA-24V111000        NHTSA recall 24V111000: Visibility:Defroster/Defogger/Hvac System
...
```

**Deployed copilot (n8n):**
1. Postgres with pgvector (Neon, Supabase or self-hosted): `psql "$DATABASE_URL" -v dim=1536 -f sql/schema.sql`
2. In n8n, create two credentials: **Postgres** and **OpenRouter**. The one OpenRouter key covers Claude, the embeddings and the reranker.
3. Import and run `n8n/ingest.workflow.json` (embeds and loads all 1,632 records, about $0.02 of OpenRouter usage).
4. Import `n8n/search.workflow.json`, then `n8n/chat.workflow.json`. In the chat workflow, point the *search_recalls* tool at the search workflow, then chat.

**Test the SQL and n8n code locally:**
```bash
docker run -d --name fkc-pg -e POSTGRES_PASSWORD=pg -p 55432:5432 pgvector/pgvector:pg16
psql postgresql://postgres:pg@localhost:55432/postgres -v dim=384 -f sql/schema.sql
.venv/bin/python sql/load_local.py postgresql://postgres:pg@localhost:55432/postgres
```

**Eval the production models (optional):** `export OPENROUTER_API_KEY=...`, then `EMBED_BACKEND=openrouter python -m copilot.embed` and `EMBED_BACKEND=openrouter RERANK_BACKEND=openrouter python -m evals.run_eval`. This scores the exact embedding and rerank models the n8n copilot uses against the same golden set.

**Refresh the corpus:** `python data/fetch.py` (stdlib only). Then rebuild embeddings (`python -m copilot.embed`) and re-run the eval: the gate tells you if retrieval regressed.

## Repo map

```
data/fetch.py              NHTSA + openFDA download → data/corpus/*.jsonl
copilot/retrieval.py       BM25, filters, RRF, rerank: the retrieval core
copilot/embed.py           embeddings + reranker: local (fastembed) or OpenRouter, cached
evals/                     golden set, eval runner, thresholds, results per mode
sql/schema.sql             recall_docs table + hybrid_search() (full text + pgvector + RRF)
n8n/                       ingest, search tool, chat agent (JSON + SDK source + code/*.js)
tests/                     unit tests + n8n code integration test
.github/workflows/eval.yml CI: unit tests + eval gates on every push
```

## Roadmap

- LLM query rewriting (HyDE / multi-query) for the remaining misses, kept only if the golden set improves
- Answer-level eval: citation faithfulness and "not found" accuracy with an LLM judge calibrated against hand labels
- NHTSA complaints (consumer reports) as a third corpus, to find failure modes *before* they become recalls
- Chunking for long FDA records, with a parent-document return

## Author

**Sasidhar Hari:** test and validation engineering leader moving agentic AI from proof of concept to production. Ten years building vehicle test benches and release gates at Ford, Scout Motors and GM, with a patent in ML-based CAN decoding; now applying the same rigor to AI systems. [LinkedIn](https://www.linkedin.com/in/sasidharhari)

Data: NHTSA and U.S. FDA (public domain). Code: MIT.

## Legal

Recall data comes from NHTSA (api.nhtsa.gov) and the U.S. FDA (openFDA, api.fda.gov), which are U.S. government works in the public domain. This project is not affiliated with or endorsed by NHTSA or FDA. It is a retrieval demo, not safety or medical advice: always check the official recall notice. Embedding and reranking models (BAAI bge, MIT) are downloaded at run time; other names are trademarks of their owners.
