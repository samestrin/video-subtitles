import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { keyLeaks, realKeySkipReason } from '../helpers/real-key.js';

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

describe('real-key.spec.js', () => {
  // A failing expect prints its received value and a trace saves typed values
  // and request headers: either would put a real key in the output.
  const spec = readFileSync(new URL('../e2e/real-key.spec.js', import.meta.url), 'utf8');

  it('keeps no trace', () => {
    expect(spec).toMatch(/^test\.use\(\{ trace: 'off' \}\);$/m);
  });

  it('never hands the key to an expect as a value to print', () => {
    expect(spec).not.toMatch(/\.(toBe|toEqual|toStrictEqual|toContain|toMatch|toHaveValue)\(\s*key\b/);
  });
});
