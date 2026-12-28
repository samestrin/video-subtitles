// The whole run in a real browser, against the route-mocked service: pick a
// video, extract its sound, POST /v1/subtitles, play it captioned, download
// SRT and VTT; and the ways a run ends early (service error, deadline, Cancel)
// with nothing rendered and nothing overwritten by a late answer.
import { readFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';
import { loadFixture } from '../helpers/fixtures.js';
import { mockService } from '../helpers/mock-service.js';
import { bodiesWithVideo, recordSentBodies } from '../helpers/sent-bodies.js';
import { parseSrt, parseVtt } from '../helpers/subtitles.js';

const VIDEO = new URL('../fixtures/video/player-10s.webm', import.meta.url).pathname;
const VIDEO_BYTES = readFileSync(VIDEO);
// The same video with its Duration element blanked out, so the <video>
// metadata says Infinity, as some playable WebM recordings do.
const NO_DURATION = new URL('../fixtures/video/no-duration-10s.webm', import.meta.url).pathname;
const OK = loadFixture('fr-translated-en.json').body;

const TIMEOUT = 'The service did not answer within 200 seconds, so the page stopped waiting. Please try again.';
const STOPPED = 'Stopped waiting.';
const READY = 'Subtitles ready.';

const start = (page) => page.getByRole('button', { name: 'Make subtitles' });
const cancel = (page) => page.getByRole('button', { name: 'Cancel' });
const downloadButtons = (page) => page.locator('#downloads button');

// Open the page with a credential and the languages chosen, but no video yet.
async function openPage(page, { preset = 'demo', secret = 'demo-1', language = 'fr', translateTo = 'en' } = {}) {
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);
  await page.selectOption('#preset', preset);
  if (secret) await page.fill('#secret', secret);
  await page.selectOption('#language', language);
  await page.selectOption('#translate-to', translateTo);
  // Every text the live status shows, in order, so progress can be checked.
  await page.evaluate(() => {
    const status = document.getElementById('status');
    window.__statusLog = [];
    new MutationObserver(() => window.__statusLog.push(status.textContent)).observe(status, {
      childList: true,
      characterData: true,
      subtree: true,
    });
  });
}

async function chooseVideo(page, file = VIDEO) {
  await page.setInputFiles('#video-file', file);
  await expect(page.locator('#status')).toHaveAttribute('data-length-check', 'ok');
}

// Pick a video under any name: a File built in the page, so the name reaches
// the page exactly as given, control characters and all.
async function chooseVideoNamed(page, name) {
  await page.evaluate(async (name) => {
    const bytes = await (await fetch('/tests/fixtures/video/player-10s.webm')).blob();
    const input = document.getElementById('video-file');
    const list = new DataTransfer();
    list.items.add(new File([bytes], name, { type: 'video/webm' }));
    input.files = list.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }, name);
  await expect(page.locator('#status')).toHaveAttribute('data-length-check', 'ok');
}

// Shorten the 200 s deadline for this page's run.
function setDeadline(page, ms) {
  return page.evaluate(async (ms) => {
    const { run } = await import('/src/main.js');
    run.deadlineMs = ms;
  }, ms);
}

async function watchDeadlineTimer(page, deadlineMs) {
  await page.addInitScript((delay) => {
    const setTimeout = window.setTimeout;
    const clearTimeout = window.clearTimeout;
    window.__pendingDeadline = null;
    window.setTimeout = function (callback, ms, ...args) {
      const timer = setTimeout.call(this, callback, ms, ...args);
      if (ms === delay) window.__pendingDeadline = timer;
      return timer;
    };
    window.clearTimeout = function (timer) {
      if (window.__pendingDeadline === timer) window.__pendingDeadline = null;
      return clearTimeout.call(this, timer);
    };
  }, deadlineMs);
}

// Answer POST /v1/subtitles never, keeping the route so a test can answer late.
async function holdSubtitles(page) {
  const held = { route: null };
  await page.route('**/v1/subtitles', (route) => {
    held.route = route;
  });
  held.answerLate = async () => {
    await held.route
      .fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(OK) })
      .catch(() => {}); // the page has aborted it; a late answer may not even land
  };
  return held;
}

// The page's own request state proves a late answer cannot reach its run.
async function watchSubtitlesRequests(page) {
  await page.addInitScript(() => {
    const fetch = window.fetch;
    window.__subtitlesSignals = [];
    window.fetch = function (input, init) {
      const url = input instanceof Request ? input.url : input;
      if (String(url).endsWith('/v1/subtitles')) window.__subtitlesSignals.push(init?.signal);
      return fetch.call(this, input, init);
    };
  });
}

function subtitlesAborts(page) {
  return page.evaluate(() => window.__subtitlesSignals.map((signal) => signal?.aborted ?? false));
}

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

// Nothing of a result on the page: no captions, no downloads, ready for a new run.
async function expectNoResult(page) {
  await expect(downloadButtons(page)).toHaveCount(0);
  await expect(page.getByRole('group', { name: 'Captions' })).toBeHidden();
  expect(await page.evaluate(() => document.querySelector('#player video').textTracks.length)).toBe(0);
  await expect(start(page)).toBeEnabled();
  await expect(cancel(page)).toBeHidden();
}

test('the full path: sound extracted, sent with the credential, and the video plays captioned', async ({ page }) => {
  const service = await mockService(page);
  const sent = await recordSentBodies(page);
  await openPage(page);
  await chooseVideo(page);
  await expect(page.locator('#status')).toHaveAttribute('aria-live', 'polite');
  await start(page).click();
  await expect(page.locator('#status')).toHaveText(READY);
  await expect(cancel(page)).toBeHidden();

  // Progress went through the live region, in order.
  const log = await page.evaluate(() => window.__statusLog);
  const first = (re) => log.findIndex((t) => re.test(t));
  expect(first(/^Reading the sound track/)).toBeGreaterThanOrEqual(0);
  expect(first(/^Compressing the sound track/)).toBeGreaterThan(first(/^Reading the sound track/));
  expect(first(/^Waiting for the subtitles/)).toBeGreaterThan(first(/^Compressing the sound track/));
  expect(log.at(-1)).toBe(READY);

  // One POST, with the credential in its headers and FLAC (never video) in its body.
  const posts = service.requests.filter((r) => r.method === 'POST');
  expect(posts).toHaveLength(1);
  expect(posts[0].path).toBe('/v1/subtitles');
  expect(posts[0].headers['x-demo-code']).toBe('demo-1');
  const fetched = sent.filter((s) => s.via === 'fetch' && s.url.endsWith('/v1/subtitles'));
  expect(fetched).toHaveLength(1);
  const body = fetched[0].body;
  expect(body.includes(Buffer.from('audio=fLaC'))).toBe(true);
  expect(body.includes(Buffer.from('language=fr'))).toBe(true);
  expect(body.includes(Buffer.from('translate_to=en'))).toBe(true);
  expect(await bodiesWithVideo(page, sent, VIDEO_BYTES)).toEqual([]);
  expect(service.unexpected).toEqual([]);

  // Captions on, in the original language, and the video plays.
  await expect(page.getByRole('radio', { name: 'Original (French)' })).toBeChecked();
  await expect(page.getByRole('radio', { name: 'Translated (English)' })).toBeEnabled();
  await page.evaluate(() => {
    const video = document.querySelector('#player video');
    video.muted = true;
    return video.play();
  });
  await expect.poll(() => page.evaluate(() => document.querySelector('#player video').currentTime)).toBeGreaterThan(0.3);
  expect(await page.evaluate(() => document.querySelector('#player video').paused)).toBe(false);
  await expect.poll(() => captions(page)).toEqual({ modes: ['showing', 'disabled'], active: [OK.cues[0].text] });
});

test('the four downloads open as valid SRT and VTT, named from the video', async ({ page }) => {
  await mockService(page);
  await openPage(page);
  await chooseVideo(page);
  await start(page).click();
  await expect(page.locator('#status')).toHaveText(READY);

  const expected = [
    ['Download French SRT', 'player-10s.fr.srt', parseSrt, OK.cues],
    ['Download French VTT', 'player-10s.fr.vtt', parseVtt, OK.cues],
    ['Download English SRT', 'player-10s.en.srt', parseSrt, OK.translation.cues],
    ['Download English VTT', 'player-10s.en.vtt', parseVtt, OK.translation.cues],
  ];
  await expect(downloadButtons(page)).toHaveText(expected.map(([label]) => label));
  for (const [label, name, parse, cues] of expected) {
    const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: label }).click()]);
    expect(download.suggestedFilename()).toBe(name);
    const text = readFileSync(await download.path(), 'utf8');
    expect(parse(text)).toEqual(cues);
  }
});

test('without a translation only the original downloads are offered', async ({ page }) => {
  await mockService(page, { subtitles: 'fr-original-only.json' });
  await openPage(page, { translateTo: '' });
  await chooseVideo(page);
  await start(page).click();
  await expect(page.locator('#status')).toHaveText(READY);
  await expect(downloadButtons(page)).toHaveText(['Download French SRT', 'Download French VTT']);
  await expect(page.getByRole('radio', { name: 'Translated' })).toBeDisabled();
});

for (const [what, name, base] of [
  ['../ in it', '../../etc/passwd.webm', 'passwd'],
  ['control characters in it', 'bad\u0000na\u0007me\n\r‮.webm', 'badname'],
  ['both and characters a file system refuses', '..\\..\\a:b\u0001*?/c<d>|.webm', 'c_d__'],
]) {
  test(`a video name with ${what} is sanitised in the download names`, async ({ page }) => {
    await mockService(page);
    await openPage(page);
    await chooseVideoNamed(page, name);
    // The page really saw the hostile name.
    expect(await page.evaluate(() => document.getElementById('video-file').files[0].name)).toBe(name);
    await start(page).click();
    await expect(page.locator('#status')).toHaveText(READY);
    for (const [label, file] of [
      ['Download French SRT', `${base}.fr.srt`],
      ['Download English VTT', `${base}.en.vtt`],
    ]) {
      const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: label }).click()]);
      expect(download.suggestedFilename()).toBe(file);
    }
  });
}

test('a service error shows its plain text and nothing else', async ({ page }) => {
  await mockService(page, { subtitles: 'error-stt-failed.json' });
  await openPage(page);
  await chooseVideo(page);
  await start(page).click();
  await expect(page.locator('#status')).toHaveText(loadFixture('error-stt-failed.json').body.message);
  await expectNoResult(page);
});

test('an upstream body is never shown: a non-service error answer gets the fixed wording', async ({ page }) => {
  await mockService(page);
  const upstream = 'upstream gateway said: Invalid API key sk-live-123 for org-42';
  await page.route('**/v1/subtitles', (route) =>
    route.fulfill({ status: 502, contentType: 'text/html', body: `<html><body>${upstream}</body></html>` }),
  );
  await openPage(page);
  await chooseVideo(page);
  await start(page).click();
  await expect(page.locator('#status')).toHaveText('The service could not make the subtitles (error 502). Please try again.');
  expect(await page.evaluate(() => document.body.innerText)).not.toContain('sk-live');
  await expectNoResult(page);
});

test('a POST that never answers hits the (shortened) deadline; a late answer does not overwrite the page', async ({
  page,
}) => {
  await mockService(page);
  const held = await holdSubtitles(page);
  await watchSubtitlesRequests(page);
  await openPage(page);
  await chooseVideo(page);
  await setDeadline(page, 500);
  await start(page).click();
  await expect.poll(() => held.route).not.toBeNull();
  await expect(page.locator('#status')).toHaveText(TIMEOUT);
  await expectNoResult(page);

  await held.answerLate();
  await expect.poll(() => subtitlesAborts(page)).toEqual([true]);
  await expect(page.locator('#status')).toHaveText(TIMEOUT);
  await expectNoResult(page);
});

test('Cancel stops waiting; a late answer does not overwrite the page', async ({ page }) => {
  await mockService(page);
  const held = await holdSubtitles(page);
  await watchSubtitlesRequests(page);
  await openPage(page);
  await chooseVideo(page);
  await start(page).click();
  await expect.poll(() => held.route).not.toBeNull();
  await expect(start(page)).toBeDisabled();
  await cancel(page).click();
  await expect(page.locator('#status')).toHaveText(STOPPED);
  await expectNoResult(page);

  await held.answerLate();
  await expect.poll(() => subtitlesAborts(page)).toEqual([true]);
  await expect(page.locator('#status')).toHaveText(STOPPED);
  await expectNoResult(page);
});

test('Cancel while the sound is still being read sends nothing', async ({ page }) => {
  const service = await mockService(page);
  // Hold the FLAC encoder's files, so the run is stuck before any POST.
  await page.route('**/vendor/libflac/**', () => {});
  await openPage(page);
  await chooseVideo(page);
  await start(page).click();
  await expect(cancel(page)).toBeVisible();
  await cancel(page).click();
  await expect(page.locator('#status')).toHaveText(STOPPED);
  await expectNoResult(page);
  expect(service.requests.filter((r) => r.method === 'POST')).toEqual([]);
});

// Every Worker the page or ffmpeg.wasm starts, and whether it was terminated.
async function watchWorkers(page) {
  await page.addInitScript(() => {
    const Real = window.Worker;
    window.__workers = [];
    window.Worker = class extends Real {
      constructor(url, options) {
        super(url, options);
        this.__record = { url: String(url), live: true };
        window.__workers.push(this.__record);
      }
      terminate() {
        this.__record.live = false;
        return super.terminate();
      }
    };
  });
}

const workers = (page) => page.evaluate(() => window.__workers.map((w) => ({ ...w })));
const liveWorkers = async (page) => (await workers(page)).filter((w) => w.live).length;

test('Cancel while the sound is compressed terminates the FLAC worker', async ({ page }) => {
  const service = await mockService(page);
  await watchWorkers(page);
  await page.route('**/vendor/libflac/**', () => {});
  await openPage(page);
  await chooseVideo(page);
  await start(page).click();
  await expect.poll(async () => (await workers(page)).filter((w) => w.url.includes('flac-worker'))).toHaveLength(1);
  await cancel(page).click();
  await expect(page.locator('#status')).toHaveText(STOPPED);
  await expect.poll(() => liveWorkers(page)).toBe(0);
  await expectNoResult(page);

  // A new run after it is the only extraction, and completes.
  await page.unroute('**/vendor/libflac/**');
  await start(page).click();
  await expect(page.locator('#status')).toHaveText(READY);
  expect(await liveWorkers(page)).toBe(0);
  expect(service.requests.filter((r) => r.method === 'POST')).toHaveLength(1);
});

test('Cancel while ffmpeg.wasm decodes terminates it', async ({ page }) => {
  await mockService(page);
  await watchWorkers(page);
  await page.addInitScript(() => {
    BaseAudioContext.prototype.decodeAudioData = () =>
      Promise.reject(new DOMException('Unable to decode audio data', 'EncodingError'));
  });
  // Hold the core, so ffmpeg.wasm is still loading when Cancel is pressed.
  await page.route('**/vendor/ffmpeg-core/**', () => {});
  await openPage(page);
  await chooseVideo(page);
  await start(page).click();
  await expect.poll(async () => (await workers(page)).length).toBeGreaterThan(0);
  await cancel(page).click();
  await expect(page.locator('#status')).toHaveText(STOPPED);
  await expect.poll(() => liveWorkers(page)).toBe(0);
  await expectNoResult(page);
});

test('after Cancel, Make subtitles waits for a sound track Web Audio is still reading', async ({ page }) => {
  await mockService(page);
  // Web Audio's decode cannot be stopped; hold it until the test lets it go.
  await page.addInitScript(() => {
    const real = BaseAudioContext.prototype.decodeAudioData;
    BaseAudioContext.prototype.decodeAudioData = function (data) {
      return new Promise((resolve, reject) => {
        window.__releaseDecode = () => real.call(this, data).then(resolve, reject);
      });
    };
  });
  await openPage(page);
  await chooseVideo(page);
  await start(page).click();
  await expect.poll(() => page.evaluate(() => typeof window.__releaseDecode)).toBe('function');
  await cancel(page).click();
  await expect(page.locator('#status')).toHaveText(STOPPED);
  await expect(cancel(page)).toBeHidden();
  await expect(start(page)).toBeDisabled();
  await page.evaluate(() => window.__releaseDecode());
  await expect(start(page)).toBeEnabled();
  await expect(page.locator('#status')).toHaveText(STOPPED);
  await expectNoResult(page);
});

test('with a short deadline a normal answer still completes, and the deadline never fires afterwards', async ({
  page,
}) => {
  await mockService(page);
  await watchDeadlineTimer(page, 1500);
  await openPage(page);
  await chooseVideo(page);
  await setDeadline(page, 1500);
  await start(page).click();
  await expect(page.locator('#status')).toHaveText(READY);
  await expect.poll(() => page.evaluate(() => window.__pendingDeadline)).toBeNull();
  await expect(page.locator('#status')).toHaveText(READY);
  await expect(downloadButtons(page)).toHaveCount(4);
  await expect(page.getByRole('group', { name: 'Captions' })).toBeVisible();
});

test('a new run after a stopped one completes normally', async ({ page }) => {
  await mockService(page);
  const held = await holdSubtitles(page);
  await openPage(page);
  await chooseVideo(page);
  await start(page).click();
  await expect.poll(() => held.route).not.toBeNull();
  await cancel(page).click();
  await expect(page.locator('#status')).toHaveText(STOPPED);
  await page.unroute('**/v1/subtitles');
  await start(page).click();
  await expect(page.locator('#status')).toHaveText(READY);
  await held.answerLate();
  await expect(downloadButtons(page)).toHaveCount(4);
});

// Clear and a preset change drop the credential the run was sent with, so the
// run is dropped too, silently: the status goes back to the length check, not
// to an error or "Stopped waiting.". A finished run's results stay.
for (const [what, act] of [
  ['Clear', (page) => page.click('#clear')],
  ['a preset change', (page) => page.selectOption('#preset', 'openai')],
]) {
  test(`${what} after a finished run keeps its downloads, steps and captions`, async ({ page }) => {
    await mockService(page);
    await openPage(page);
    await chooseVideo(page);
    await start(page).click();
    await expect(page.locator('#status')).toHaveText(READY);
    await act(page);
    await expect(page.locator('#secret')).toHaveValue('');
    await expect(page.locator('#downloads')).toBeVisible();
    await expect(downloadButtons(page)).toHaveCount(4);
    await expect(page.locator('#steps details')).toBeVisible();
    await expect(page.getByRole('group', { name: 'Captions' })).toBeVisible();
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.getByRole('button', { name: 'Download French SRT' }).click(),
    ]);
    expect(parseSrt(readFileSync(await download.path(), 'utf8'))).toEqual(OK.cues);
  });

  test(`${what} during a run aborts it and leaves the page idle with no error`, async ({ page }) => {
    await mockService(page);
    const held = await holdSubtitles(page);
    await watchSubtitlesRequests(page);
    await openPage(page);
    await chooseVideo(page);
    await start(page).click();
    await expect.poll(() => held.route).not.toBeNull();
    await expect(cancel(page)).toBeVisible();
    await act(page);
    await expect.poll(() => subtitlesAborts(page)).toEqual([true]);
    await expectNoResult(page);
    const status = page.locator('#status');
    await expect(status).toHaveAttribute('data-length-check', 'ok');
    await expect(status).not.toHaveText(STOPPED);

    await held.answerLate();
    await expect(status).toHaveAttribute('data-length-check', 'ok');
    await expectNoResult(page);
  });
}

test('typing in the credential field during a run does not abort it', async ({ page }) => {
  await mockService(page);
  const held = await holdSubtitles(page);
  await watchSubtitlesRequests(page);
  await openPage(page);
  await chooseVideo(page);
  await start(page).click();
  await expect.poll(() => held.route).not.toBeNull();
  await page.locator('#secret').press('End');
  await page.locator('#secret').pressSequentially('-2');
  await expect(page.locator('#secret')).toHaveValue('demo-1-2');
  expect(await subtitlesAborts(page)).toEqual([false]);
  await expect(cancel(page)).toBeVisible();
  await held.answerLate();
  await expect(page.locator('#status')).toHaveText(READY);
  await expect(downloadButtons(page)).toHaveCount(4);
});

test('choosing another video drops the old results', async ({ page }) => {
  await mockService(page);
  await openPage(page);
  await chooseVideo(page);
  await start(page).click();
  await expect(page.locator('#status')).toHaveText(READY);
  await expect(downloadButtons(page)).toHaveCount(4);
  await chooseVideo(page, new URL('../fixtures/audio/clip-10s.webm', import.meta.url).pathname);
  await expectNoResult(page);
});

for (const [what, options, file, message] of [
  ['with no video', {}, null, 'Choose a video first.'],
  ['with no code or key', { secret: '' }, VIDEO, 'Enter a demo code or your own key first.'],
  [
    'over the demo-code cap',
    {},
    new URL('../fixtures/video/len-181.webm', import.meta.url).pathname,
    'This video is 181 s long, over the 180 s limit for a demo code.',
  ],
]) {
  test(`${what}, Make subtitles explains why and sends nothing`, async ({ page }) => {
    const service = await mockService(page);
    await openPage(page, options);
    if (file) await page.setInputFiles('#video-file', file);
    if (file) await expect(page.locator('#status')).toHaveAttribute('data-length-check', /ok|refused/);
    await start(page).click();
    await expect(page.locator('#status')).toHaveText(message);
    await expectNoResult(page);
    expect(service.requests.map((r) => `${r.method} ${r.path}`)).toEqual(['GET /v1/presets']);
  });
}

test('a video whose decoded sound is over the cap is refused after extraction, and nothing is sent', async ({
  page,
}) => {
  const service = await mockService(page);
  // The container says 10 s, but the sound decodes to 181 s: the length the
  // service would measure, so the page must refuse before sending.
  await page.addInitScript(() => {
    const length = 181 * 16000;
    BaseAudioContext.prototype.decodeAudioData = async () => ({
      numberOfChannels: 1,
      length,
      getChannelData: () => new Float32Array(length),
    });
  });
  await openPage(page);
  await chooseVideo(page);
  await start(page).click();
  await expect(page.locator('#status')).toHaveText('This video is 181 s long, over the 180 s limit for a demo code.');
  await expect(page.locator('#status')).toHaveAttribute('data-length-check', 'refused');
  await expectNoResult(page);
  expect(service.requests.map((r) => `${r.method} ${r.path}`)).toEqual(['GET /v1/presets']);
});

test('pressed before the length is read, Make subtitles says so and decodes and sends nothing', async ({ page }) => {
  const service = await mockService(page);
  await openPage(page);
  page.seen = [];
  page.on('request', (r) => page.seen.push(r.url()));
  // Choose the file and press in the same task, so the metadata cannot have arrived.
  const shown = await page.evaluate(async () => {
    const bytes = await (await fetch('/tests/fixtures/video/player-10s.webm')).blob();
    const input = document.getElementById('video-file');
    const list = new DataTransfer();
    list.items.add(new File([bytes], 'clip.webm', { type: 'video/webm' }));
    input.files = list.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
    document.getElementById('run-start').click();
    return document.getElementById('status').textContent;
  });
  expect(shown).toBe('The length of the video is still being read. Try again in a moment.');
  // The length check then lands as usual, and no run started.
  await expect(page.locator('#status')).toHaveAttribute('data-length-check', 'ok');
  await expectNoResult(page);
  expect((await page.evaluate(() => window.__statusLog)).filter((t) => /sound track|Waiting/.test(t))).toEqual([]);
  expect(service.requests.map((r) => `${r.method} ${r.path}`)).toEqual(['GET /v1/presets']);
  expect(page.seen.filter((u) => u.includes('/vendor/'))).toEqual([]);
});

// Chromium reads the fixture's length as Infinity; skip a browser that works
// the length out some other way, since it never takes this path.
async function expectInfiniteMetadata(page, browserName) {
  const duration = await page.evaluate(async (src) => {
    const video = document.createElement('video');
    video.src = src;
    await new Promise((done, fail) => {
      video.onloadedmetadata = done;
      video.onerror = fail;
    });
    return String(video.duration);
  }, '/tests/fixtures/video/no-duration-10s.webm');
  if (browserName === 'chromium') expect(duration).toBe('Infinity');
  test.skip(duration !== 'Infinity', `this browser reads the length as ${duration}`);
}

test('a video whose metadata length is Infinity goes on to extraction and gets its subtitles', async ({
  page,
  browserName,
}) => {
  const service = await mockService(page);
  await openPage(page);
  await expectInfiniteMetadata(page, browserName);
  await chooseVideo(page, NO_DURATION);
  await expect(page.locator('#status')).toHaveText(
    'The length of this video will be checked once its sound is read (the limit is 180 s).',
  );
  await start(page).click();
  await expect(page.locator('#status')).toHaveText(READY);
  expect(service.requests.map((r) => `${r.method} ${r.path}`)).toEqual(['GET /v1/presets', 'POST /v1/subtitles']);
});

test('a video whose metadata length is Infinity is capped by its decoded length, and nothing is sent', async ({
  page,
  browserName,
}) => {
  const service = await mockService(page);
  await page.addInitScript(() => {
    const length = 181 * 16000;
    BaseAudioContext.prototype.decodeAudioData = async () => ({
      numberOfChannels: 1,
      length,
      getChannelData: () => new Float32Array(length),
    });
  });
  await openPage(page);
  await expectInfiniteMetadata(page, browserName);
  await chooseVideo(page, NO_DURATION);
  await start(page).click();
  await expect(page.locator('#status')).toHaveText('This video is 181 s long, over the 180 s limit for a demo code.');
  await expect(page.locator('#status')).toHaveAttribute('data-length-check', 'refused');
  await expectNoResult(page);
  expect(service.requests.map((r) => `${r.method} ${r.path}`)).toEqual(['GET /v1/presets']);
});
