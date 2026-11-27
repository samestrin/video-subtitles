// src/audio.js in a real browser: the WebM fixture through Web Audio, the
// H.264/AAC MP4 fixture through the ffmpeg.wasm fallback, a video with no
// sound track, and no request to any host but the test server.
import { expect, test } from '@playwright/test';

const PAGE = '/tests/helpers/blank.html';

// Every request the page or its workers make, and any that left the test server.
test.beforeEach(async ({ page, baseURL }) => {
  const origin = new URL(baseURL).origin;
  page.seen = [];
  page.offHost = [];
  page.on('request', (r) => page.seen.push(r.url()));
  await page.context().route(
    (url) => url.origin !== origin,
    (route) => {
      page.offHost.push(route.request().url());
      return route.abort('blockedbyclient');
    },
  );
});

test.afterEach(async ({ page }) => {
  expect(page.offHost).toEqual([]);
});

// Run extractAudio on a fixture and report what came back.
function extract(page, fixture) {
  return page.evaluate(async (fixture) => {
    const { extractAudio } = await import('/src/audio.js');
    const blob = await (await fetch(`/tests/fixtures/audio/${fixture}`)).blob();
    const file = new File([blob], fixture, { type: blob.type });
    const progress = [];
    try {
      const result = await extractAudio(file, { onProgress: (p) => progress.push(p) });
      const head = new Uint8Array(await result.blob.slice(0, 42).arrayBuffer());
      const packed = new DataView(head.buffer).getBigUint64(18);
      return {
        via: result.via,
        duration: result.duration,
        type: result.blob.type,
        size: result.blob.size,
        marker: new TextDecoder().decode(head.subarray(0, 4)),
        sampleRate: Number(packed >> 44n),
        channels: Number((packed >> 41n) & 0x7n) + 1,
        samples: Number(packed & 0xfffffffffn),
        progress,
      };
    } catch (e) {
      return { error: { name: e.name, code: e.code, message: e.message }, progress };
    }
  }, fixture);
}

// Each stage's fractions climb to 1, and decoding finishes before encoding starts.
function expectProgress(progress) {
  const stages = [...new Set(progress.map((p) => p.stage))];
  expect(stages).toEqual(['decode', 'encode']);
  for (const stage of stages) {
    const fractions = progress.filter((p) => p.stage === stage).map((p) => p.fraction);
    expect(fractions).toEqual([...fractions].sort((a, b) => a - b));
    expect(fractions.at(-1)).toBe(1);
  }
  expect(progress.findLastIndex((p) => p.stage === 'decode')).toBeLessThan(
    progress.findIndex((p) => p.stage === 'encode'),
  );
}

// 10 s at 16 kHz is 160,000 samples. A lossy codec can add or drop up to one of
// its frames at the edges (Opus 20 ms, AAC 1024 samples at 48 kHz), so allow
// 20 ms (320 samples) either way.
const TEN_SECONDS = 160_000;
const ONE_FRAME = 320;

test('a WebM video decodes through Web Audio to 10 s of 16 kHz mono FLAC, without loading ffmpeg', async ({
  page,
}) => {
  await page.goto(PAGE);
  const out = await extract(page, 'clip-10s.webm');
  expect(out.error).toBeUndefined();
  expect(out).toMatchObject({ via: 'webaudio', type: 'audio/flac', marker: 'fLaC', sampleRate: 16000, channels: 1 });
  expect(Math.abs(out.samples - TEN_SECONDS)).toBeLessThanOrEqual(ONE_FRAME);
  expect(out.duration).toBe(out.samples / 16000);
  expect(out.size).toBeGreaterThan(1000);
  expectProgress(out.progress);
  expect(page.seen.filter((u) => u.includes('/vendor/ffmpeg'))).toEqual([]);
  expect(page.seen.some((u) => u.endsWith('/vendor/libflac/libflac.min.wasm.wasm'))).toBe(true);
});

test('an H.264/AAC MP4 that Web Audio refuses decodes through the ffmpeg.wasm fallback', async ({ page }) => {
  // Whether Web Audio reads AAC depends on the browser build's codecs; make it
  // refuse here so the fallback runs in every browser.
  await page.addInitScript(() => {
    BaseAudioContext.prototype.decodeAudioData = () =>
      Promise.reject(new DOMException('Unable to decode audio data', 'EncodingError'));
  });
  await page.goto(PAGE);
  const out = await extract(page, 'clip-10s.mp4');
  expect(out.error).toBeUndefined();
  expect(out).toMatchObject({ via: 'ffmpeg', type: 'audio/flac', marker: 'fLaC', sampleRate: 16000, channels: 1 });
  expect(Math.abs(out.samples - TEN_SECONDS)).toBeLessThanOrEqual(ONE_FRAME);
  expect(out.duration).toBe(out.samples / 16000);
  expectProgress(out.progress);
  expect(page.seen.some((u) => u.endsWith('/vendor/ffmpeg-core/ffmpeg-core.wasm'))).toBe(true);
});

test('a video with no sound track gives the plain no-audio message', async ({ page }) => {
  await page.goto(PAGE);
  const out = await extract(page, 'no-audio.webm');
  expect(out.error).toEqual({
    name: 'AudioError',
    code: 'no-audio',
    message: 'This video has no sound track, so there are no words to make subtitles from.',
  });
});

test('a file that is not a video at all gives the plain unreadable message', async ({ page }) => {
  await page.goto(PAGE);
  const out = await extract(page, '../subtitles/presets.json');
  expect(out.error).toEqual({
    name: 'AudioError',
    code: 'unreadable',
    message: 'This file could not be read as a video. Try an MP4 or WebM file.',
  });
});

test('when the ffmpeg.wasm core does not load, the message says so', async ({ page }) => {
  await page.addInitScript(() => {
    BaseAudioContext.prototype.decodeAudioData = () =>
      Promise.reject(new DOMException('Unable to decode audio data', 'EncodingError'));
  });
  await page.route('**/vendor/ffmpeg-core/ffmpeg-core.wasm', (route) => route.fulfill({ status: 404, body: '' }));
  await page.goto(PAGE);
  const out = await extract(page, 'clip-10s.mp4');
  expect(out.error).toEqual({
    name: 'AudioError',
    code: 'decoder-unavailable',
    message:
      "This video needs the page's second video reader, and it did not load. Check your connection and try again.",
  });
});

test('when the FLAC encoder does not load, the message says so instead of waiting forever', async ({ page }) => {
  await page.route('**/vendor/libflac/libflac.min.wasm.wasm', (route) => route.fulfill({ status: 404, body: '' }));
  await page.goto(PAGE);
  const out = await extract(page, 'clip-10s.webm');
  expect(out.error).toEqual({
    name: 'AudioError',
    code: 'encode-failed',
    message: 'The sound track could not be compressed for sending. Try again, or try another video.',
  });
});
