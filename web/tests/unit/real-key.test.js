import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { spawn } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { loadFixture } from '../helpers/fixtures.js';
import { keyLeaks, realKeySkipReason } from '../helpers/real-key.js';
import { startServer } from '../helpers/serve.js';

const WEB = resolve(import.meta.dirname, '..', '..');

const KEY = 'sk-fake-planted-visitor-key-0123456789';

describe('realKeySkipReason', () => {
  it('skips, saying why, when either variable is unset', () => {
    expect(realKeySkipReason({})).toMatch(/VISITOR_KEY and SERVICE_URL/);
    expect(realKeySkipReason({ VISITOR_KEY: KEY })).toMatch(/SERVICE_URL/);
    expect(realKeySkipReason({ SERVICE_URL: 'http://127.0.0.1:8000' })).toMatch(/VISITOR_KEY/);
    expect(realKeySkipReason({ VISITOR_KEY: '', SERVICE_URL: '' })).toMatch(/VISITOR_KEY and SERVICE_URL/);
  });

  it('skips under CI even when both variables are set', () => {
    for (const CI of ['true', '1', 'false']) {
      expect(realKeySkipReason({ VISITOR_KEY: KEY, SERVICE_URL: 'http://127.0.0.1:8000', CI })).toMatch(/CI is set/);
    }
  });

  it('runs only with both variables set and CI unset', () => {
    expect(realKeySkipReason({ VISITOR_KEY: KEY, SERVICE_URL: 'http://127.0.0.1:8000' })).toBeNull();
  });
});

const clean = () => ({
  urls: ['http://127.0.0.1:8000/', 'http://127.0.0.1:8000/v1/subtitles'],
  domText: '<html><body>Subtitles ready.</body></html>',
  localStorage: {},
  responses: [
    {
      url: 'http://127.0.0.1:8000/v1/subtitles',
      headers: { 'content-type': 'application/json' },
      body: Buffer.from('{"cues":[]}'),
    },
  ],
});

describe('keyLeaks', () => {
  it('passes a run that never shows the key', () => {
    expect(keyLeaks(KEY, clean())).toEqual([]);
  });

  it('catches the key in a request URL, raw or URL-encoded', () => {
    const seen = clean();
    seen.urls.push(`http://127.0.0.1:8000/v1/presets?key=${KEY}`);
    expect(keyLeaks(KEY, seen)).toEqual([`request URL http://127.0.0.1:8000/v1/presets?key=…`]);

    const odd = 'sk-fake planted/key+=';
    const encoded = clean();
    encoded.urls.push(`http://127.0.0.1:8000/x?k=${encodeURIComponent(odd)}`);
    expect(keyLeaks(odd, encoded)).toHaveLength(1);
  });

  it('catches the key in the DOM text', () => {
    const seen = clean();
    seen.domText = `<input value="${KEY}">`;
    expect(keyLeaks(KEY, seen)).toEqual(['the DOM']);
  });

  it('catches the key in local storage', () => {
    const seen = clean();
    seen.localStorage = { 'video-subtitles.credentials': JSON.stringify({ presetId: 'openai', secret: KEY }) };
    expect(keyLeaks(KEY, seen)).toEqual(['local storage video-subtitles.credentials']);
  });

  it('catches the key in a service response body or header', () => {
    const body = clean();
    body.responses.push({
      url: 'http://127.0.0.1:8000/v1/subtitles',
      headers: {},
      body: Buffer.from(`{"error":"bad key ${KEY}"}`),
    });
    expect(keyLeaks(KEY, body)).toEqual(['response body http://127.0.0.1:8000/v1/subtitles']);

    const header = clean();
    header.responses.push({ url: 'http://127.0.0.1:8000/v1/presets', headers: { 'x-echo': KEY }, body: null });
    expect(keyLeaks(KEY, header)).toEqual(['response headers http://127.0.0.1:8000/v1/presets']);
  });

  it('refuses an empty key, which would match everything', () => {
    expect(() => keyLeaks('', clean())).toThrow(/empty/);
  });
});

// The real-key test made to fail after the key is typed: a stand-in service
// answers the preset list but not the sample, so "Try a sample" never fills
// the file input. A dummy key stands in for the real one; no file Playwright
// writes for the failed test (error-context.md above all, whose page snapshot
// shows a password field's value) and none of its console output may hold it.
describe('real-key.spec.js on a failure', () => {
  const DUMMY_KEY = 'sk-dummy-real-key-for-output-check-9f3a7c';
  let service;
  let statics;
  let outputDir;

  beforeAll(async () => {
    statics = await startServer({ port: 0 });
    const staticsUrl = `http://127.0.0.1:${statics.address().port}`;
    const presets = loadFixture('presets.json').body;
    service = createServer(async (req, res) => {
      const path = new URL(req.url, 'http://x').pathname;
      if (path === '/v1/presets') {
        res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify(presets));
      } else if (path.startsWith('/v1/') || path.startsWith('/samples/')) {
        res.writeHead(404).end();
      } else {
        const answer = await fetch(new URL(req.url, staticsUrl));
        res.writeHead(answer.status, { 'content-type': answer.headers.get('content-type') ?? '' });
        res.end(Buffer.from(await answer.arrayBuffer()));
      }
    });
    await new Promise((done) => service.listen(0, '127.0.0.1', done));
    outputDir = mkdtempSync(join(tmpdir(), 'real-key-output-'));
  });

  afterAll(async () => {
    await new Promise((done) => service?.close(done));
    await new Promise((done) => statics?.close(done));
    if (outputDir) rmSync(outputDir, { recursive: true, force: true });
  });

  function filesUnder(dir) {
    return readdirSync(dir, { recursive: true, withFileTypes: true })
      .filter((entry) => entry.isFile())
      .map((entry) => join(entry.parentPath, entry.name));
  }

  // Async: the stand-in service runs in this process and must keep answering.
  function playwright(args, env) {
    return new Promise((done, fail) => {
      const child = spawn('npx', ['playwright', ...args], { cwd: WEB, env });
      let output = '';
      child.stdout.on('data', (chunk) => (output += chunk));
      child.stderr.on('data', (chunk) => (output += chunk));
      child.on('error', fail);
      child.on('close', (status) => done({ status, output }));
    });
  }

  it('leaves the key in no output file and no console output', async () => {
    const env = { ...process.env, VISITOR_KEY: DUMMY_KEY, SERVICE_URL: `http://127.0.0.1:${service.address().port}` };
    delete env.CI;
    const { status, output } = await playwright(
      ['test', 'tests/e2e/real-key.spec.js', '--project', 'chromium', '--grep', 'a real key']
        .concat(['--reporter', 'line', '--output', outputDir]),
      env,
    );

    // It failed after the key was typed, and Playwright wrote its error context.
    expect(status, output).toBe(1);
    expect(output).toMatch(/1 failed/);
    expect(output).toContain('.toBe(sample.file)');
    const files = filesUnder(outputDir);
    expect(files.some((file) => file.endsWith('error-context.md'))).toBe(true);

    // Compared as booleans, so a failure never prints the key.
    const holding = files.filter((file) => readFileSync(file).toString('latin1').includes(DUMMY_KEY));
    expect(holding.map((file) => file.slice(outputDir.length))).toEqual([]);
    expect(output.includes(DUMMY_KEY)).toBe(false);
  }, 120_000);
});
