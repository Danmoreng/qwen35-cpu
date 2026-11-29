// Run via benchmark-inference-seq.ps1. Only benchmark inputs are exposed on loopback.
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import assert from 'node:assert/strict';
import {fileURLToPath, pathToFileURL} from 'node:url';
const [bundle, model, playwright, chrome, flag, output] = process.argv.slice(2);
assert.equal(flag, '--profile-json');
const {chromium} = await import(pathToFileURL(path.resolve(playwright)));
const here = path.dirname(fileURLToPath(import.meta.url));
const files = new Map([
  ...['greedy.js', 'greedy.wasm'].map(name => ['/' + name, path.join(bundle, name)]),
  ...['model.q35h', 'config.json'].map(name => ['/' + name, path.join(model, name)]),
  ...['capabilities.js', 'workerfs.js'].map(name => ['/' + name, path.join('web', name)]),
  ['/greedy-worker.js', path.join(here, 'greedy-worker.js')],
]);
const server = http.createServer((req, res) => {
  res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
  res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
  if (req.url === '/') { res.setHeader('Content-Type', 'text/html'); res.end('<title>Greedy benchmark</title>'); return; }
  const file = files.get(req.url);
  if (!file) { res.writeHead(404); res.end(); return; }
  res.setHeader('Content-Type', file.endsWith('.wasm') ? 'application/wasm' : file.endsWith('.js') ? 'text/javascript' : 'application/octet-stream');
  res.setHeader('Content-Length', fs.statSync(file).size);
  fs.createReadStream(file).pipe(res);
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
let browser;
try {
  browser = await chromium.launch({executablePath: chrome});
  const page = await browser.newPage();
  await page.goto('http://127.0.0.1:' + server.address().port);
  const prompt = JSON.parse(fs.readFileSync(path.join(here, 'prompt.json')));
  const result = await page.evaluate(ids => new Promise((resolve, reject) => {
    const worker = new Worker('./greedy-worker.js');
    const timer = setTimeout(() => { worker.terminate(); reject(Error('Text benchmark timeout')); }, 180000);
    worker.onerror = e => { clearTimeout(timer); worker.terminate(); reject(Error(e.message)); };
    worker.onmessage = ({data}) => {
      clearTimeout(timer); worker.terminate();
      if (data.error) reject(Error(data.error)); else resolve(data);
    };
    worker.postMessage(ids);
  }), prompt);
  assert.deepEqual(result.measured.token_ids, result.warmup.token_ids);
  fs.writeFileSync(output, JSON.stringify({...result, browser: browser.version()}, null, 2));
} finally {
  if (browser) await browser.close();
  server.closeAllConnections();
  server.close();
}
