import { workflow, trigger, node, ifElse, sticky, newCredential, expr } from '@n8n/workflow-sdk';

const request = trigger({
  type: 'n8n-nodes-base.executeWorkflowTrigger',
  version: 1.2,
  config: {
    name: 'Search request',
    parameters: { inputSource: 'workflowInputs', workflowInputs: { values: [{ name: 'query', type: 'string' }, { name: 'domain', type: 'string' }, { name: 'year', type: 'number' }] } }
  },
  output: [{ query: 'brake fluid warning light software', domain: 'automotive', year: 0 }]
});

const embedQuery = node({
  type: 'n8n-nodes-base.httpRequest',
  version: 4.5,
  config: {
    name: 'Embed query (OpenRouter)',
    parameters: {
      method: 'POST',
      url: 'https://openrouter.ai/api/v1/embeddings',
      authentication: 'predefinedCredentialType',
      nodeCredentialType: 'openRouterApi',
      sendBody: true,
      contentType: 'json',
      specifyBody: 'json',
      jsonBody: expr('{{ JSON.stringify({ model: "openai/text-embedding-3-small", input: [$json.query] }) }}'),
      options: { batching: { batch: { batchSize: 1, batchInterval: 300 } }, timeout: 60000 }
    },
    credentials: { openRouterApi: newCredential('OpenRouter') }
  },
  output: [{ data: [{ index: 0, embedding: [0.01, 0.02] }] }]
});

const buildSql = node({
  type: 'n8n-nodes-base.code',
  version: 2,
  config: { name: 'Build search SQL', parameters: { mode: 'runOnceForAllItems', language: 'javaScript', jsCode: "const input = $('Search request').first().json;\nconst q = (s) => \"'\" + String(s).replace(/'/g, \"''\") + \"'\";\nconst vec = $input.first().json.data[0].embedding;\nconst domain = ['automotive', 'medical_device'].includes(input.domain) ? q(input.domain) : 'NULL';\nconst y = Number(input.year);\nconst year = Number.isInteger(y) && y > 1990 && y < 2100 ? y : 'NULL';\nreturn [{ json: { query: input.query, sql:\n  'SELECT id, domain, title, body, source_url, keyword_rank, vector_rank, rrf_score FROM hybrid_search('\n  + q(input.query) + ', ' + q('[' + vec.join(',') + ']') + '::vector, ' + domain + ', ' + year + ', 20)' } }];" } },
  output: [{ query: 'brake fluid warning', sql: 'SELECT ... FROM hybrid_search(...)' }]
});

const runSql = node({
  type: 'n8n-nodes-base.postgres',
  version: 2.7,
  config: {
    name: 'Hybrid search (pgvector + full text)',
    alwaysOutputData: true,
    parameters: { operation: 'executeQuery', query: expr('{{ $json.sql }}'), options: {} },
    credentials: { postgres: newCredential('Postgres (pgvector)') }
  },
  output: [{ id: 'NHTSA-24V674000', domain: 'automotive', title: 'NHTSA recall 24V674000', body: '...', source_url: 'https://www.nhtsa.gov/', rrf_score: 0.03 }]
});

const prep = node({
  type: 'n8n-nodes-base.code',
  version: 2,
  config: { name: 'Prepare rerank', parameters: { mode: 'runOnceForAllItems', language: 'javaScript', jsCode: "const rows = $input.all().map((i) => i.json).filter((r) => r.id);\nconst query = $('Build search SQL').first().json.query;\nreturn [{ json: { query, rows, count: rows.length, documents: rows.map((r) => r.title + '\\n' + r.body) } }];" } },
  output: [{ query: 'brake fluid warning', rows: [], count: 1, documents: ['...'] }]
});

const hasCandidates = ifElse({
  version: 2.2,
  config: {
    name: 'Any candidates?',
    parameters: {
      conditions: {
        options: { caseSensitive: true, leftValue: '', typeValidation: 'loose' },
        conditions: [{ leftValue: expr('{{ $json.count }}'), operator: { type: 'number', operation: 'gt' }, rightValue: 0 }],
        combinator: 'and'
      }
    }
  }
});

const rerank = node({
  type: 'n8n-nodes-base.httpRequest',
  version: 4.5,
  config: {
    name: 'Rerank (Cohere via OpenRouter)',
    parameters: {
      method: 'POST',
      url: 'https://openrouter.ai/api/v1/rerank',
      authentication: 'predefinedCredentialType',
      nodeCredentialType: 'openRouterApi',
      sendBody: true,
      contentType: 'json',
      specifyBody: 'json',
      jsonBody: expr('{{ JSON.stringify({ model: "cohere/rerank-5-fast", query: $json.query, documents: $json.documents, top_n: 5 }) }}'),
      options: { timeout: 30000 }
    },
    credentials: { openRouterApi: newCredential('OpenRouter') }
  },
  output: [{ results: [{ index: 0, relevance_score: 0.92 }] }]
});

const format = node({
  type: 'n8n-nodes-base.code',
  version: 2,
  config: { name: 'Format cited results', parameters: { mode: 'runOnceForAllItems', language: 'javaScript', jsCode: "const rows = $('Prepare rerank').first().json.rows;\nconst results = $input.first().json.results || [];\nconst MIN_RELEVANCE = 0.1; // calibrate with the no-answer questions in evals/golden_set.jsonl\nconst kept = results.filter((r) => r.relevance_score >= MIN_RELEVANCE);\nif (!kept.length) {\n  return [{ json: { response: 'NO_RELEVANT_RECORDS: nothing in the corpus matches this question closely enough.' } }];\n}\nconst text = kept.map((r) => {\n  const d = rows[r.index];\n  return '[' + d.id + '] (' + d.domain + ', relevance ' + r.relevance_score.toFixed(2) + ')\\n'\n    + d.title + '\\n' + d.body + '\\nSource: ' + d.source_url;\n}).join('\\n\\n---\\n\\n');\nreturn [{ json: { response: text } }];" } },
  output: [{ response: '[NHTSA-24V674000] (automotive, relevance 0.92) ...' }]
});

const empty = node({
  type: 'n8n-nodes-base.code',
  version: 2,
  config: { name: 'No candidates', parameters: { mode: 'runOnceForAllItems', language: 'javaScript', jsCode: "return [{ json: { response: 'NO_RELEVANT_RECORDS: no candidates matched the search.' } }];" } },
  output: [{ response: 'NO_RELEVANT_RECORDS' }]
});

const note = sticky(
  '## search_recalls tool\nEmbed query → `hybrid_search()` (full-text + pgvector, fused with RRF, optional domain/year filters) → Cohere Rerank (via OpenRouter) top 5 → cited text block. Returns NO_RELEVANT_RECORDS below the relevance floor so the agent can say "not found" instead of guessing.',
  [embedQuery, buildSql, runSql, prep],
  { color: 4 }
);

export default workflow('fkc-search', 'Failure Knowledge Copilot: search_recalls tool')
  .add(request).to(embedQuery).to(buildSql).to(runSql).to(prep)
  .to(hasCandidates.onTrue(rerank.to(format)).onFalse(empty))
  .add(note);
