import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { startServer } from '../helpers/serve.js';

let server;
let base;

beforeAll(async () => {
  server = await startServer({ port: 0 });
  base = `http://127.0.0.1:${server.address().port}`;
});

afterAll(() => new Promise((done) => server.close(done)));

describe('the static server for web/', () => {
  it('serves a file under web/ with its content type', async () => {
    const r = await fetch(`${base}/tests/fixtures/subtitles/manifest.json`);
    expect(r.status).toBe(200);
    expect(r.headers.get('content-type')).toBe('application/json; charset=utf-8');
    expect((await r.json()).fixtures.length).toBeGreaterThan(0);
  });

  it('answers 404 for a missing file', async () => {
    expect((await fetch(`${base}/nope.js`)).status).toBe(404);
  });

  it('never serves a file outside web/', async () => {
    for (const path of ['/..%2fpyproject.toml', '/%2e%2e/pyproject.toml', '/tests/..%2f..%2fLICENSE']) {
      expect((await fetch(`${base}${path}`)).status).toBe(404);
    }
  });

  it('answers 404 for node_modules', async () => {
    expect((await fetch(`${base}/node_modules/vitest/package.json`)).status).toBe(404);
  });
});
