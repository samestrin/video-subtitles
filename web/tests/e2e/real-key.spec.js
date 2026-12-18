// A visitor's own key, end to end in a real browser: enter the key, run a
// video, check the captions switch in sync with the service's answer (the
// oracle of player.spec.js), and check the key never shows up in a request
// URL, the DOM, local storage (with "remember" unticked) or the service's
// responses.
//
// Two runs of the same assertions:
// - a planted key and a fixture video against the route-mocked service, in
//   the normal CI run;
// - a real OpenAI-compatible key and the bundled sonnet-18-en sample against
//   a running service, by hand only. The service serves web/ at /;
//   VISITOR_PRESET picks the provider (default openai). It is skipped whenever
//   CI is set, so a real key never runs in CI even if both variables leak into it.
//
//   read -rs VISITOR_KEY && export VISITOR_KEY
//   SERVICE_URL=http://127.0.0.1:8000 npx playwright test real-key --project chromium
//   unset VISITOR_KEY SERVICE_URL
import { expect, test } from '@playwright/test';
import { mockService } from '../helpers/mock-service.js';
import { keyLeaks, realKeySkipReason } from '../helpers/real-key.js';
import { SAMPLES } from '../../src/samples.js';

const VIDEO = new URL('../fixtures/video/player-10s.webm', import.meta.url).pathname;
const PLANTED_KEY = 'sk-fake-planted-visitor-key-0123456789';
const READY = 'Subtitles ready.';

// A trace records every typed value and request header, so a real key would
// land in test-results/ on a failure: this spec keeps no trace.
test.use({ trace: 'off' });

// On a failure Playwright writes error-context.md with a snapshot of the open
// page, and the snapshot shows a password field's value. Closing the page
// first leaves it nothing to snapshot (tests/unit/real-key.test.js checks).
test.afterEach(async ({ page }) => {
  await page.close();
});

const radio = (page, name) => page.getByRole('radio', { name });
const isSubtitlesPost = (response) =>
  response.request().method() === 'POST' && new URL(response.url()).pathname === '/v1/subtitles';

// Every request URL, and every response's headers (with the body for the
// service's /v1/ answers), so the key can be looked for in all of them.
function watchTraffic(page) {
  const seen = { urls: [], responses: [] };
  page.context().on('request', (request) => seen.urls.push(request.url()));
  page.context().on('response', (response) => {
    const service = new URL(response.url()).pathname.startsWith('/v1/');
    seen.responses.push(
      (service ? response.body() : Promise.resolve(null)).then(async (body) => ({
        url: response.url(),
        headers: await response.allHeaders(),
        body,
      })),
    );
  });
  return seen;
}

// The track modes and the text of every active cue on a showing track.
function captions(page) {
  return page.evaluate(() => {
    const video = document.querySelector('#player video');
    const tracks = [...video.textTracks];
    return {
      modes: tracks.map((t) => t.mode),
      active: tracks.filter((t) => t.mode === 'showing').flatMap((t) => [...(t.activeCues ?? [])].map((c) => c.text)),
    };
  });
}

function seek(page, seconds) {
  return page.evaluate(
    (seconds) =>
      new Promise((resolve) => {
        const video = document.querySelector('#player video');
        video.addEventListener('seeked', resolve, { once: true });
        video.currentTime = seconds;
      }),
    seconds,
  );
}

// The cue whose start and end span `seconds`, as text, or none.
function cueAt(cues, seconds) {
  return cues.filter((c) => c.start <= seconds && seconds < c.end).map((c) => c.text);
}

const differs = (body, at) => cueAt(body.cues, at).join('\n') !== cueAt(body.translation.cues, at).join('\n');

// Midpoints of up to five cues spread over the video, plus the first one
// whose translated text differs if none of those does.
function checkPoints(body) {
  const { cues } = body;
  const picks = new Set();
  for (let i = 0; i < 5; i += 1) picks.add(Math.round((i * (cues.length - 1)) / 4));
  const points = [...picks].map((i) => (cues[i].start + cues[i].end) / 2);
  if (!points.some((at) => differs(body, at))) {
    const other = cues.map((c) => (c.start + c.end) / 2).find((at) => differs(body, at));
    if (other !== undefined) points.push(other);
  }
  return points;
}

// The visitor's path: open the page, enter the key with "remember" unticked,
// pick a video, make the subtitles, then check the captions and the key.
async function visitorRun(page, { url, key, preset, language, translateTo, pickVideo, timeout }) {
  const seen = watchTraffic(page);
  const answered = page.waitForResponse(isSubtitlesPost, { timeout });

  await page.goto(url);
  await expect(page.locator(`#preset option[value="${preset}"]`)).toHaveCount(1);
  await page.selectOption('#preset', preset);
  await page.fill('#secret', key);
  await expect(page.locator('#remember')).not.toBeChecked();
  await page.selectOption('#language', language);
  await page.selectOption('#translate-to', translateTo);

  await pickVideo(page);
  await expect(page.locator('#status')).toHaveAttribute('data-length-check', 'ok');
  await page.getByRole('button', { name: 'Make subtitles' }).click();
  await expect(page.locator('#status')).toHaveText(READY, { timeout });

  // The key went out, in the request headers only. Compared as a boolean, so a
  // failure never prints the key.
  const response = await answered;
  expect((await response.request().allHeaders())['x-model-key'] === key).toBe(true);
  expect(response.status()).toBe(200);
  const body = await response.json();
  expect(body.cues.length).toBeGreaterThan(0);
  expect(body.translation?.cues?.length).toBeGreaterThan(0);

  // Captions switch in sync: at each point Original, Translated and Off show
  // exactly what the answer says.
  const points = checkPoints(body);
  expect(points.some((at) => differs(body, at))).toBe(true);
  for (const at of points) {
    await seek(page, at);
    expect(cueAt(body.cues, at).length).toBeGreaterThan(0);
    await radio(page, /^Original/).check();
    await expect.poll(() => captions(page)).toEqual({ modes: ['showing', 'disabled'], active: cueAt(body.cues, at) });
    await radio(page, /^Translated/).check();
    await expect
      .poll(() => captions(page))
      .toEqual({ modes: ['disabled', 'showing'], active: cueAt(body.translation.cues, at) });
    await radio(page, 'Off').check();
    await expect.poll(() => captions(page)).toEqual({ modes: ['disabled', 'disabled'], active: [] });
  }

  // The key is nowhere it must not be.
  const domText = await page.evaluate(() => `${document.documentElement.outerHTML}\n${document.body.innerText}`);
  const localStorage = await page.evaluate(() => ({ ...window.localStorage }));
  const responses = await Promise.all(seen.responses);
  expect(seen.urls.some((u) => new URL(u).pathname === '/v1/subtitles')).toBe(true);
  expect(responses.some((r) => new URL(r.url).pathname === '/v1/subtitles' && r.body)).toBe(true);
  expect(keyLeaks(key, { urls: seen.urls, domText, localStorage, responses })).toEqual([]);
}

test('a planted key against the mocked service: captions in sync, and the key never leaks', async ({ page }) => {
  test.setTimeout(120_000);
  const service = await mockService(page);
  await visitorRun(page, {
    url: '/',
    key: PLANTED_KEY,
    preset: 'openai',
    language: 'fr',
    translateTo: 'en',
    pickVideo: (page) => page.setInputFiles('#video-file', VIDEO),
    timeout: 60_000,
  });
  expect(service.requests.filter((r) => r.method === 'POST').map((r) => r.path)).toEqual(['/v1/subtitles']);
  expect(service.unexpected).toEqual([]);
});

const skipReal = realKeySkipReason(process.env);

test('a real key against the running service: captions in sync, and the key never leaks', async ({
  page,
  browserName,
}) => {
  test.skip(skipReal !== null, skipReal ?? '');
  test.skip(browserName !== 'chromium', 'the real-key run is Chromium only, to spend the key once');
  test.setTimeout(300_000);
  const sample = SAMPLES.find((s) => s.file === 'sonnet-18-en.webm');
  await visitorRun(page, {
    url: new URL('/', process.env.SERVICE_URL).href,
    key: process.env.VISITOR_KEY,
    preset: process.env.VISITOR_PRESET || 'openai',
    language: sample.language,
    translateTo: 'fr',
    pickVideo: async (page) => {
      await page.getByLabel('Sample').selectOption({ label: sample.label });
      await page.getByRole('button', { name: 'Try a sample' }).click();
      await expect
        .poll(() => page.evaluate(() => document.getElementById('video-file').files[0]?.name))
        .toBe(sample.file);
    },
    // The page gives up on the service after 200 s.
    timeout: 240_000,
  });
});
