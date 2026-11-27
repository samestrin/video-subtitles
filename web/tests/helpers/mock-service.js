// Answers the page's service requests from the recorded fixtures, so browser
// tests never reach a real service. Every request is kept, body bytes included,
// so a test can check what the page sent (for example, that no video went out).
import { loadFixture } from './fixtures.js';

const SERVICE_PATH = /\/v1\//;

function pick(name, kinds) {
  const fixture = loadFixture(name);
  if (!kinds.includes(fixture.kind)) {
    throw new Error(`fixture ${name} is of kind ${fixture.kind}; this route answers ${kinds.join(' or ')}`);
  }
  return fixture;
}

/**
 * Route /v1/ requests on a Playwright page to fixtures.
 *
 * @param page a Playwright Page (or anything with route(pattern, handler))
 * @param options.subtitles fixture for POST /v1/subtitles (a subtitles or error fixture)
 * @param options.presets fixture for GET /v1/presets
 * @returns {{requests: object[], unexpected: object[]}} each entry is
 *   { method, path, headers, body } with body a Buffer (empty when none)
 */
export async function mockService(page, { subtitles = 'fr-translated-en.json', presets = 'presets.json' } = {}) {
  const answers = {
    'POST /v1/subtitles': pick(subtitles, ['subtitles', 'error']),
    'GET /v1/presets': pick(presets, ['presets']),
  };
  const service = { requests: [], unexpected: [] };

  await page.route(SERVICE_PATH, async (route) => {
    const request = route.request();
    const seen = {
      method: request.method(),
      path: new URL(request.url()).pathname,
      headers: request.headers(),
      body: request.postDataBuffer() ?? Buffer.alloc(0),
    };
    service.requests.push(seen);
    const answer = answers[`${seen.method} ${seen.path}`];
    if (!answer) {
      service.unexpected.push(seen);
      await route.abort('failed');
      return;
    }
    await route.fulfill({
      status: answer.status,
      contentType: 'application/json',
      body: JSON.stringify(answer.body),
    });
  });
  return service;
}
