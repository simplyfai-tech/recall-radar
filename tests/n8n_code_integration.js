// Integration test: runs the n8n Code-node sources (n8n/code/*.js) against a real Postgres + pgvector via psql,
// with local bge-small embeddings standing in for OpenAI and a stub Cohere response.
// Setup: see README "Test the SQL + n8n code locally". Usage:
//   node tests/n8n_code_integration.js . postgresql://postgres:pg@localhost:55432/postgres vecs.json qv.json
const fs = require('fs'); const { execFileSync } = require('child_process');
const R = process.argv[2], DSN = process.argv[3], VEC = process.argv[4], QV = JSON.parse(fs.readFileSync(process.argv[5]));
const read = (f) => fs.readFileSync(R + '/n8n/code/' + f + '.js', 'utf8');
const C = { files: read('corpus_files'), parse: read('parse_jsonl'), upsert: read('build_upsert_sql'),
  search_sql: read('build_search_sql'), prep: read('prepare_rerank'), format: read('format_cited_results') };
const assert = require('assert');
const run = (code, ctx) => new Function('$', '$input', code)(ctx.$, ctx.$input);
const psql = (sql) => execFileSync('psql', [DSN, '-At', '-F', '\t', '-v', 'ON_ERROR_STOP=1'], { input: sql }).toString();
// 1 ingest: parse real corpus text
const files = run(C.files, {});
const texts = ['nhtsa_recalls.jsonl', 'fda_software_recalls.jsonl'].map((f) => ({ json: { data: fs.readFileSync(R + '/data/corpus/' + f, 'utf8') } }));
const batches = run(C.parse, { $input: { all: () => texts } });
// fake OpenAI response using real local vectors (dim 384)
const vecs = JSON.parse(fs.readFileSync(VEC));
let k = 0;
const responses = batches.map((b) => ({ json: { data: b.json.docs.map(() => ({ embedding: vecs[k++] })) } }));
const sqls = run(C.upsert, { $: () => ({ all: () => batches }), $input: { all: () => responses } });
psql('TRUNCATE recall_docs;');
for (const s of sqls) psql(s.json.sql);
console.log('files', files.length, '| batches', batches.length, '| rows', psql('SELECT count(*) FROM recall_docs').trim());
// 2 search tool
const req = { query: "Chevy truck where brake module software failed to turn on the low brake fluid warning light", domain: 'automotive', year: 2023 };
const built = run(C.search_sql, { $: () => ({ first: () => ({ json: req }) }), $input: { first: () => ({ json: { data: [{ embedding: QV }] } }) } });
const cols = ['id', 'domain', 'title', 'body', 'source_url', 'keyword_rank', 'vector_rank', 'rrf_score'];
const rows = JSON.parse(psql('SELECT coalesce(json_agg(t), \'[]\') FROM (' + built[0].json.sql + ') t').trim());
const prep = run(C.prep, { $: () => ({ first: () => built[0] }), $input: { all: () => rows.map((r) => ({ json: r })) } });
console.log('candidates', prep[0].json.count, '| top3', rows.slice(0, 3).map((r) => r.id).join(', '));
const cohere = { json: { results: [{ index: 0, relevance_score: 0.91 }, { index: 1, relevance_score: 0.04 }] } };
const fmt = run(C.format, { $: () => ({ first: () => prep[0] }), $input: { first: () => cohere } });
console.log('formatted:', fmt[0].json.response.split('\n')[0]);
const none = run(C.format, { $: () => ({ first: () => prep[0] }), $input: { first: () => ({ json: { results: [{ index: 0, relevance_score: 0.02 }] } }) } });
console.log('below floor:', none[0].json.response.slice(0, 40));
// injection-safety: quote in query
const evil = run(C.search_sql, { $: () => ({ first: () => ({ json: { query: "x'); DROP TABLE recall_docs; --", domain: "automotive'; --", year: 'abc' } }) }), $input: { first: () => ({ json: { data: [{ embedding: QV }] } }) } });
psql(evil[0].json.sql);
const after = psql('SELECT count(*) FROM recall_docs').trim();
console.log('after injection attempt rows:', after);
assert.equal(after, '1632');
assert.equal(prep[0].json.count, 20);
assert.equal(rows[0].id, 'NHTSA-24V674000');
assert.ok(none[0].json.response.startsWith('NO_RELEVANT_RECORDS'));
console.log('n8n code integration test passed');
