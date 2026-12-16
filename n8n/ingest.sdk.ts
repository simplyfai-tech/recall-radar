import { workflow, trigger, node, sticky, newCredential, expr } from '@n8n/workflow-sdk';

const start = trigger({ type: 'n8n-nodes-base.manualTrigger', version: 1, config: { name: 'Ingest corpus' }, output: [{}] });

const files = node({
  type: 'n8n-nodes-base.code',
  version: 2,
  config: { name: 'Corpus files', parameters: { mode: 'runOnceForAllItems', language: 'javaScript', jsCode: "return [\n  { json: { url: 'https://raw.githubusercontent.com/simplyfai-tech/failure-knowledge-copilot/main/data/corpus/nhtsa_recalls.jsonl' } },\n  { json: { url: 'https://raw.githubusercontent.com/simplyfai-tech/failure-knowledge-copilot/main/data/corpus/fda_software_recalls.jsonl' } },\n];" } },
  output: [{ url: 'https://raw.githubusercontent.com/.../nhtsa_recalls.jsonl' }]
});

const download = node({
  type: 'n8n-nodes-base.httpRequest',
  version: 4.5,
  config: {
    name: 'Download JSONL',
    parameters: { method: 'GET', url: expr('{{ $json.url }}'), options: { response: { response: { responseFormat: 'text', outputPropertyName: 'data' } } } }
  },
  output: [{ data: '{"id":"NHTSA-22V037000"}' }]
});

const parse = node({
  type: 'n8n-nodes-base.code',
  version: 2,
  config: { name: 'Parse JSONL into batches', parameters: { mode: 'runOnceForAllItems', language: 'javaScript', jsCode: "const BATCH = 50;\nconst docs = [];\nfor (const item of $input.all()) {\n  for (const line of String(item.json.data || '').split('\\n')) {\n    if (line.trim()) docs.push(JSON.parse(line));\n  }\n}\nconst out = [];\nfor (let i = 0; i < docs.length; i += BATCH) {\n  const batch = docs.slice(i, i + BATCH);\n  out.push({ json: { docs: batch, inputs: batch.map((d) => (d.title + '\\n' + d.text).slice(0, 8000)) } });\n}\nreturn out;" } },
  output: [{ docs: [], inputs: ['NHTSA recall 22V037000'] }]
});

const embed = node({
  type: 'n8n-nodes-base.httpRequest',
  version: 4.5,
  config: {
    name: 'Embed batch (OpenRouter)',
    parameters: {
      method: 'POST',
      url: 'https://openrouter.ai/api/v1/embeddings',
      authentication: 'predefinedCredentialType',
      nodeCredentialType: 'openRouterApi',
      sendBody: true,
      contentType: 'json',
      specifyBody: 'json',
      jsonBody: expr('{{ JSON.stringify({ model: "openai/text-embedding-3-small", input: $json.inputs }) }}'),
      options: { batching: { batch: { batchSize: 1, batchInterval: 300 } }, timeout: 60000 }
    },
    credentials: { openRouterApi: newCredential('OpenRouter') }
  },
  output: [{ data: [{ index: 0, embedding: [0.01, 0.02] }] }]
});

const upsert = node({
  type: 'n8n-nodes-base.code',
  version: 2,
  config: { name: 'Build upsert SQL', parameters: { mode: 'runOnceForAllItems', language: 'javaScript', jsCode: "const batches = $('Parse JSONL into batches').all();\nconst q = (s) => \"'\" + String(s).replace(/'/g, \"''\") + \"'\";\nreturn $input.all().map((res, i) => {\n  const docs = batches[i].json.docs;\n  const vecs = res.json.data.map((d) => d.embedding);\n  const values = docs.map((d, j) =>\n    '(' + [q(d.id), q(d.domain), q(d.title), q(d.text), q(d.source_url),\n      q(JSON.stringify(d.metadata)) + '::jsonb',\n      q('{' + (d.metadata.years || []).join(',') + '}') + '::int[]',\n      q('[' + vecs[j].join(',') + ']') + '::vector'].join(',') + ')');\n  return { json: { batch: i, count: docs.length,\n    sql: 'INSERT INTO recall_docs (id, domain, title, body, source_url, metadata, years, embedding) VALUES '\n      + values.join(',')\n      + ' ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title, body = EXCLUDED.body, source_url = EXCLUDED.source_url,'\n      + ' metadata = EXCLUDED.metadata, years = EXCLUDED.years, embedding = EXCLUDED.embedding' } };\n});" } },
  output: [{ batch: 0, count: 50, sql: 'INSERT INTO recall_docs ...' }]
});

const write = node({
  type: 'n8n-nodes-base.postgres',
  version: 2.7,
  config: {
    name: 'Upsert into pgvector',
    parameters: { operation: 'executeQuery', query: expr('{{ $json.sql }}'), options: {} },
    credentials: { postgres: newCredential('Postgres (pgvector)') }
  },
  output: [{ id: 'NHTSA-24V674000', domain: 'automotive', title: 'NHTSA recall 24V674000', body: '...', source_url: 'https://www.nhtsa.gov/', rrf_score: 0.03 }]
});

const note = sticky(
  '## Ingest\nDownloads the two corpus files from the GitHub repo, embeds them in batches of 50 with openai/text-embedding-3-small via OpenRouter, and upserts into `recall_docs` (run `sql/schema.sql` first). Re-runnable: upsert on id.',
  [files, download, parse, embed, upsert, write],
  { color: 5 }
);

export default workflow('fkc-ingest', 'Failure Knowledge Copilot: ingest')
  .add(start).to(files).to(download).to(parse).to(embed).to(upsert).to(write)
  .add(note);
