-- Failure Knowledge Copilot: Postgres + pgvector schema (Neon, Supabase or any Postgres 15+ with pgvector).
-- Embedding size matches the model: 1536 for OpenAI text-embedding-3-small (n8n deployment),
-- 384 for BAAI/bge-small-en-v1.5 (local). Set it with: psql -v dim=1536 -f sql/schema.sql
\if :{?dim}
\else
  \set dim 1536
\endif

CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS recall_docs CASCADE;
CREATE TABLE recall_docs (
  id          text PRIMARY KEY,                -- NHTSA-23V059000, FDA-210591
  domain      text NOT NULL,                   -- automotive | medical_device
  title       text NOT NULL,
  body        text NOT NULL,
  source_url  text NOT NULL,
  metadata    jsonb NOT NULL DEFAULT '{}',
  years       int[] NOT NULL DEFAULT '{}',
  embedding   vector(:dim),
  tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', title || ' ' || body)) STORED
);

CREATE INDEX recall_docs_tsv_idx    ON recall_docs USING gin (tsv);
CREATE INDEX recall_docs_emb_idx    ON recall_docs USING hnsw (embedding vector_cosine_ops);
CREATE INDEX recall_docs_domain_idx ON recall_docs (domain);
CREATE INDEX recall_docs_years_idx  ON recall_docs USING gin (years);

-- Hybrid search: full-text (keyword) top-N and vector top-N, fused with Reciprocal Rank Fusion.
-- Filters are optional (pass NULL). Returns a candidate pool for a reranker (Cohere in n8n).
CREATE OR REPLACE FUNCTION hybrid_search(
  query_text      text,
  query_embedding vector,
  domain_filter   text DEFAULT NULL,
  year_filter     int  DEFAULT NULL,
  match_count     int  DEFAULT 20,
  pool            int  DEFAULT 50,
  rrf_k           int  DEFAULT 60
) RETURNS TABLE (id text, domain text, title text, body text, source_url text,
                 keyword_rank int, vector_rank int, rrf_score float8)
LANGUAGE sql STABLE AS $$
  WITH filtered AS (
    SELECT * FROM recall_docs d
    WHERE (domain_filter IS NULL OR d.domain = domain_filter)
      AND (year_filter   IS NULL OR year_filter = ANY (d.years))
  ),
  q AS (   -- OR-match every query term (BM25-style), ranked by cover density
    SELECT nullif(replace(plainto_tsquery('english', query_text)::text, ' & ', ' | '), '')::tsquery AS tsq
  ),
  keyword AS (
    SELECT f.id, row_number() OVER (ORDER BY ts_rank_cd(f.tsv, q.tsq, 32) DESC)::int AS r
    FROM filtered f, q
    WHERE q.tsq IS NOT NULL AND f.tsv @@ q.tsq
    ORDER BY ts_rank_cd(f.tsv, q.tsq, 32) DESC
    LIMIT pool
  ),
  vec AS (
    SELECT f.id, row_number() OVER (ORDER BY f.embedding <=> query_embedding)::int AS r
    FROM filtered f
    WHERE f.embedding IS NOT NULL
    ORDER BY f.embedding <=> query_embedding
    LIMIT pool
  ),
  fused AS (
    SELECT coalesce(keyword.id, vec.id) AS id,
           keyword.r AS keyword_rank,
           vec.r     AS vector_rank,
           coalesce(1.0 / (rrf_k + keyword.r), 0) + coalesce(1.0 / (rrf_k + vec.r), 0) AS rrf_score
    FROM keyword FULL OUTER JOIN vec ON keyword.id = vec.id
  )
  SELECT d.id, d.domain, d.title, d.body, d.source_url, fused.keyword_rank, fused.vector_rank, fused.rrf_score
  FROM fused JOIN recall_docs d ON d.id = fused.id
  ORDER BY fused.rrf_score DESC
  LIMIT match_count;
$$;
