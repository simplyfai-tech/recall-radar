const BATCH = 50;
const docs = [];
for (const item of $input.all()) {
  for (const line of String(item.json.data || '').split('\n')) {
    if (line.trim()) docs.push(JSON.parse(line));
  }
}
const out = [];
for (let i = 0; i < docs.length; i += BATCH) {
  const batch = docs.slice(i, i + BATCH);
  out.push({ json: { docs: batch, inputs: batch.map((d) => (d.title + '\n' + d.text).slice(0, 8000)) } });
}
return out;
