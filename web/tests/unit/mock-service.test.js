import { describe, expect, it } from 'vitest';
import { loadFixture } from '../helpers/fixtures.js';
import { mockService } from '../helpers/mock-service.js';

// A stand-in for Playwright's page and route: enough to drive the handlers.
function fakePage() {
  const routes = [];
  return {
    routes,
    async route(pattern, handler) {
      routes.push({ pattern, handler });
    },
    async hit(path, { method = 'GET', headers = {}, body = null } = {}) {
      const url = `http://localhost:4173${path}`;
      const { handler } = routes.find((r) => r.pattern.test(url));
      const outcome = {};
      await handler({
        request: () => ({
          url: () => url,
          method: () => method,
          headers: () => headers,
          postDataBuffer: () => body,
        }),
        fulfill: async (reply) => Object.assign(outcome, { fulfilled: reply }),
        abort: async (code) => Object.assign(outcome, { aborted: code }),
      });
      return outcome;
    },
  };
}

describe('mockService', () => {
  it('answers POST /v1/subtitles with the chosen fixture and its status', async () => {
    const page = fakePage();
    await mockService(page, { subtitles: 'error-stt-failed.json' });
    const { fulfilled } = await page.hit('/v1/subtitles', { method: 'POST' });
    expect(fulfilled.status).toBe(502);
    expect(fulfilled.contentType).toBe('application/json');
    expect(JSON.parse(fulfilled.body)).toEqual(loadFixture('error-stt-failed.json').body);
  });

  it('answers GET /v1/presets from the presets fixture by default', async () => {
    const page = fakePage();
    await mockService(page);
    const { fulfilled } = await page.hit('/v1/presets');
    expect(fulfilled.status).toBe(200);
    expect(JSON.parse(fulfilled.body)).toEqual(loadFixture('presets.json').body);
  });

  it('defaults to the translated answer', async () => {
    const page = fakePage();
    await mockService(page);
    const { fulfilled } = await page.hit('/v1/subtitles', { method: 'POST' });
    expect(JSON.parse(fulfilled.body).translation.language).toBe('en');
  });

  it('records every service request with its headers and body bytes', async () => {
    const page = fakePage();
    const service = await mockService(page);
    const bytes = Buffer.from([0x66, 0x4c, 0x61, 0x43]);
    await page.hit('/v1/presets');
    await page.hit('/v1/subtitles', { method: 'POST', headers: { 'x-demo-code': 'c' }, body: bytes });
    expect(service.requests.map((r) => [r.method, r.path])).toEqual([
      ['GET', '/v1/presets'],
      ['POST', '/v1/subtitles'],
    ]);
    expect(service.requests[1].headers['x-demo-code']).toBe('c');
    expect(service.requests[1].body.equals(bytes)).toBe(true);
    expect(service.requests[0].body.length).toBe(0);
  });

  it('aborts and records a request to a route the service does not have', async () => {
    const page = fakePage();
    const service = await mockService(page);
    const outcome = await page.hit('/v1/jobs/1');
    expect(outcome.aborted).toBe('failed');
    expect(service.unexpected.map((r) => r.path)).toEqual(['/v1/jobs/1']);
  });

  it('aborts a wrong method on a known route', async () => {
    const page = fakePage();
    const service = await mockService(page);
    expect((await page.hit('/v1/subtitles')).aborted).toBe('failed');
    expect(service.unexpected.map((r) => `${r.method} ${r.path}`)).toEqual(['GET /v1/subtitles']);
  });

  it('refuses a fixture name that is not in the manifest before any request', async () => {
    await expect(mockService(fakePage(), { subtitles: 'stale.json' })).rejects.toThrow(/not in the manifest/);
  });

  it('refuses a presets answer for the subtitles route, and the other way round', async () => {
    await expect(mockService(fakePage(), { subtitles: 'presets.json' })).rejects.toThrow(/kind presets/);
    await expect(mockService(fakePage(), { presets: 'fr-original-only.json' })).rejects.toThrow(/kind subtitles/);
  });
});
