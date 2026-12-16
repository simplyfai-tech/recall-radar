const batches = $('Parse JSONL into batches').all();
const q = (s) => "'" + String(s).replace(/'/g, "''") + "'";
return $input.all().map((res, i) => {
  const docs = batches[i].json.docs;
  const vecs = res.json.data.map((d) => d.embedding);
  const values = docs.map((d, j) =>
    '(' + [q(d.id), q(d.domain), q(d.title), q(d.text), q(d.source_url),
      q(JSON.stringify(d.metadata)) + '::jsonb',
      q('{' + (d.metadata.years || []).join(',') + '}') + '::int[]',
      q('[' + vecs[j].join(',') + ']') + '::vector'].join(',') + ')');
  return { json: { batch: i, count: docs.length,
    sql: 'INSERT INTO recall_docs (id, domain, title, body, source_url, metadata, years, embedding) VALUES '
      + values.join(',')
      + ' ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title, body = EXCLUDED.body, source_url = EXCLUDED.source_url,'
      + ' metadata = EXCLUDED.metadata, years = EXCLUDED.years, embedding = EXCLUDED.embedding' } };
});
