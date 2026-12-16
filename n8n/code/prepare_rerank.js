const rows = $input.all().map((i) => i.json).filter((r) => r.id);
const query = $('Build search SQL').first().json.query;
return [{ json: { query, rows, count: rows.length, documents: rows.map((r) => r.title + '\n' + r.body) } }];
