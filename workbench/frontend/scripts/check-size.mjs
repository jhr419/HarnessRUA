import { readdirSync, readFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { fileURLToPath } from 'node:url';
const dist = fileURLToPath(new URL('../dist/', import.meta.url));
const manifest = JSON.parse(readFileSync(`${dist}/.vite/manifest.json`, 'utf8'));
const core = new Set(['index.html']);
function collect(key) {
  const chunk = manifest[key];
  if (!chunk || core.has(chunk.file)) return;
  core.add(chunk.file);
  for (const css of chunk.css || []) core.add(css);
  for (const imported of chunk.imports || []) collect(imported);
}
for (const [key, chunk] of Object.entries(manifest)) if (chunk.isEntry) collect(key);
let total = 0, coreBytes = 0;
for (const name of readdirSync(`${dist}/assets`).filter(name => /\.(js|css)$/.test(name))) {
  const size = gzipSync(readFileSync(`${dist}/assets/${name}`)).length;
  total += size;
  console.log(`${name}: ${(size / 1024).toFixed(2)} KiB gzip ${core.has(`assets/${name}`) ? '(core)' : '(on demand)'}`);
}
for (const name of core) coreBytes += gzipSync(readFileSync(`${dist}/${name}`)).length;
console.log(`System core including HTML/CSS/static imports: ${coreBytes} bytes gzip (limit: 100000)`);
console.log(`All mode assets JS + CSS: ${total} bytes gzip; Live is loaded only when selected.`);
const allBytes = total + gzipSync(readFileSync(dist+'index.html')).length;
console.log(`All modes including HTML: ${allBytes} bytes gzip (limit: 140000)`);
if (coreBytes >= 100_000 || allBytes >= 140_000) process.exitCode = 1;
