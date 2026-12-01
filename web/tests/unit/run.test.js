import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  DEADLINE_MS,
  MESSAGES,
  RunError,
  SERVICE_ERRORS,
  requestSubtitles,
  serviceErrorMessage,
} from '../../src/run.js';
import { loadFixture } from '../helpers/fixtures.js';

const OK = loadFixture('fr-translated-en.json').body;

function reply(status, body, { json = true } = {}) {
  const text = json ? JSON.stringify(body) : body;
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => JSON.parse(text),
  };
}

// A fetch that records its calls and answers with `answer(url, init)`.
function fakeFetch(answer) {
  const calls = [];
  const fetch = async (url, init) => {
    calls.push({ url, init });
    return answer(url, init);
  };
  fetch.calls = calls;
  return fetch;
}

// A fetch that never answers, and rejects only when its signal aborts, as the
// browser's does.
function hangingFetch() {
  return fakeFetch(
    (url, init) =>
      new Promise((_, reject) => {
        init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
      }),
  );
}

const audio = new Blob(['flac bytes'], { type: 'audio/flac' });

async function caught(promise) {
  try {
    await promise;
  } catch (e) {
    return e;
  }
  throw new Error('expected a rejection');
}

describe('requestSubtitles', () => {
  it('posts the audio, the languages and the credential headers to /v1/subtitles', async () => {
    const fetch = fakeFetch(() => reply(200, OK));
    const body = await requestSubtitles({
      audio,
      headers: { 'X-Demo-Code': 'demo-1' },
      language: 'fr',
      translateTo: 'en',
      fetch,
    });
    expect(body).toEqual(OK);
    expect(fetch.calls).toHaveLength(1);
    const { url, init } = fetch.calls[0];
    expect(url).toBe('/v1/subtitles');
    expect(init.method).toBe('POST');
    expect(init.headers).toEqual({ 'X-Demo-Code': 'demo-1' });
    const form = init.body;
    expect([...form.keys()]).toEqual(['audio', 'language', 'translate_to']);
    expect(form.get('audio').name).toBe('audio.flac');
    expect(await form.get('audio').text()).toBe('flac bytes');
    expect(form.get('language')).toBe('fr');
    expect(form.get('translate_to')).toBe('en');
  });

  it('leaves out the language fields that are not set', async () => {
    const fetch = fakeFetch(() => reply(200, OK));
    await requestSubtitles({ audio, headers: {}, language: '', translateTo: '', fetch });
    expect([...fetch.calls[0].init.body.keys()]).toEqual(['audio']);
  });

  it('refuses a 200 answer without the subtitle fields', async () => {
    for (const body of [{}, { ...OK, vtt: null }, { ...OK, srt: 3 }, { ...OK, language: '' }, 'text', null]) {
      const e = await caught(requestSubtitles({ audio, headers: {}, fetch: fakeFetch(() => reply(200, body)) }));
      expect(e).toBeInstanceOf(RunError);
      expect(e.code).toBe('bad-answer');
      expect(e.message).toBe(MESSAGES.badAnswer);
    }
  });

  it('refuses a 200 answer that is not JSON', async () => {
    const e = await caught(
      requestSubtitles({ audio, headers: {}, fetch: fakeFetch(() => reply(200, '<html>', { json: false })) }),
    );
    expect(e.code).toBe('bad-answer');
  });

  it('shows a service error in its own plain words', async () => {
    const { status, body } = loadFixture('error-stt-failed.json');
    const e = await caught(requestSubtitles({ audio, headers: {}, fetch: fakeFetch(() => reply(status, body)) }));
    expect(e.code).toBe('service');
    expect(e.message).toBe('Speech-to-text failed. Please try again.');
  });

  it('a network failure says the service could not be reached', async () => {
    const fetch = fakeFetch(() => Promise.reject(new TypeError('Failed to fetch')));
    const e = await caught(requestSubtitles({ audio, headers: {}, fetch }));
    expect(e.code).toBe('unreachable');
    expect(e.message).toBe(MESSAGES.unreachable);
  });

  it('stops waiting at the deadline, aborts the request, and says so', async () => {
    const fetch = hangingFetch();
    const e = await caught(requestSubtitles({ audio, headers: {}, fetch, deadlineMs: 20 }));
    expect(e.code).toBe('timeout');
    expect(e.message).toBe(MESSAGES.timeout);
    expect(fetch.calls[0].init.signal.aborted).toBe(true);
  });

  it('the deadline also covers an answer whose body never finishes', async () => {
    const fetch = fakeFetch((url, init) => ({
      ok: true,
      status: 200,
      json: () =>
        new Promise((_, reject) => {
          init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
        }),
    }));
    const e = await caught(requestSubtitles({ audio, headers: {}, fetch, deadlineMs: 20 }));
    expect(e.code).toBe('timeout');
  });

  it('Cancel aborts the request and says "Stopped waiting."', async () => {
    const fetch = hangingFetch();
    const cancel = new AbortController();
    const pending = requestSubtitles({ audio, headers: {}, fetch, signal: cancel.signal });
    cancel.abort();
    const e = await caught(pending);
    expect(e.code).toBe('stopped');
    expect(e.message).toBe('Stopped waiting.');
    expect(fetch.calls[0].init.signal.aborted).toBe(true);
  });

  it('an already-cancelled run sends nothing', async () => {
    const fetch = hangingFetch();
    const cancel = new AbortController();
    cancel.abort();
    const e = await caught(requestSubtitles({ audio, headers: {}, fetch, signal: cancel.signal }));
    expect(e.code).toBe('stopped');
    expect(fetch.calls).toEqual([]);
  });

  it('a normal answer clears the deadline, so it never fires later', async () => {
    const fetch = fakeFetch(() => reply(200, OK));
    await requestSubtitles({ audio, headers: {}, fetch, deadlineMs: 20 });
    await new Promise((done) => setTimeout(done, 60));
    expect(fetch.calls[0].init.signal.aborted).toBe(false);
  });

  it('waits 200 seconds by default', () => {
    expect(DEADLINE_MS).toBe(200_000);
    expect(MESSAGES.timeout).toContain('200 seconds');
  });

  it('the timeout message takes its seconds from DEADLINE_MS, not a second copy of the number', () => {
    const source = readFileSync(new URL('../../src/run.js', import.meta.url), 'utf8');
    expect(source).not.toMatch(/\b200 seconds\b/);
    expect(MESSAGES.timeout).toContain(`${DEADLINE_MS / 1000} seconds`);
  });
});

describe('serviceErrorMessage', () => {
  it('passes every error fixture message through as is', () => {
    for (const name of ['error-missing-credentials.json', 'error-audio-too-long.json', 'error-stt-failed.json']) {
      const { status, body } = loadFixture(name);
      expect(serviceErrorMessage(status, body)).toBe(body.message);
    }
  });

  it('shows the fixed wording for a used-up demo code', () => {
    const message = 'This demo code is used up or expired';
    expect(serviceErrorMessage(401, { error: 'demo_code_used_up', message })).toBe(message);
  });

  it('never shows an upstream body: anything but the service error shape gets the fixed wording', () => {
    const upstream = 'upstream said: {"error":{"message":"Invalid API key sk-live-123"}}';
    for (const body of [
      upstream,
      null,
      { detail: upstream },
      { error: 'stt_failed' },
      { error: 'stt_failed', message: { upstream } },
      { error: { message: upstream }, message: upstream },
      { message: upstream },
      { error: 'provider_error', message: upstream },
      { error: 'stt_failed', message: 'x'.repeat(301) },
    ]) {
      const message = serviceErrorMessage(502, body);
      expect(message).toBe('The service could not make the subtitles (error 502). Please try again.');
      expect(message).not.toContain('sk-live');
    }
  });

  it('knows exactly the error codes docs/api.md lists', () => {
    const doc = readFileSync(new URL('../../../docs/api.md', import.meta.url), 'utf8');
    const table = doc.slice(doc.indexOf('### Errors'), doc.indexOf('## GET /v1/presets'));
    const codes = [...table.matchAll(/^\| \d{3} \| `([a-z_]+)` \|/gm)].map((m) => m[1]);
    expect(codes.length).toBeGreaterThan(10);
    expect([...SERVICE_ERRORS].sort()).toEqual([...new Set(codes)].sort());
  });

  it('keeps a service message to one line', () => {
    expect(serviceErrorMessage(400, { error: 'bad_request', message: 'Bad\n  request.' })).toBe('Bad request.');
  });
});
