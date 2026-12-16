const rows = $('Prepare rerank').first().json.rows;
const results = $input.first().json.results || [];
const MIN_RELEVANCE = 0.1; // calibrate with the no-answer questions in evals/golden_set.jsonl
const kept = results.filter((r) => r.relevance_score >= MIN_RELEVANCE);
if (!kept.length) {
  return [{ json: { response: 'NO_RELEVANT_RECORDS: nothing in the corpus matches this question closely enough.' } }];
}
const text = kept.map((r) => {
  const d = rows[r.index];
  return '[' + d.id + '] (' + d.domain + ', relevance ' + r.relevance_score.toFixed(2) + ')\n'
    + d.title + '\n' + d.body + '\nSource: ' + d.source_url;
}).join('\n\n---\n\n');
return [{ json: { response: text } }];
