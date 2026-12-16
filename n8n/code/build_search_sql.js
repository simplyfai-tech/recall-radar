const input = $('Search request').first().json;
const q = (s) => "'" + String(s).replace(/'/g, "''") + "'";
const vec = $input.first().json.data[0].embedding;
const domain = ['automotive', 'medical_device'].includes(input.domain) ? q(input.domain) : 'NULL';
const y = Number(input.year);
const year = Number.isInteger(y) && y > 1990 && y < 2100 ? y : 'NULL';
return [{ json: { query: input.query, sql:
  'SELECT id, domain, title, body, source_url, keyword_rank, vector_rank, rrf_score FROM hybrid_search('
  + q(input.query) + ', ' + q('[' + vec.join(',') + ']') + '::vector, ' + domain + ', ' + year + ', 20)' } }];
