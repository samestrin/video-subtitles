// The player and the Off / original / translated switch, in a real browser:
// the chosen video plays from an object URL, the captions come from the
// route-mocked POST /v1/subtitles, and no request body ever carries the video.
import { readFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';
import { loadFixture } from '../helpers/fixtures.js';
import { mockService } from '../helpers/mock-service.js';
import { bodiesWithVideo, recordSentBodies } from '../helpers/sent-bodies.js';

const VIDEO = new URL('../fixtures/video/player-10s.webm', import.meta.url).pathname;
const VIDEO_BYTES = readFileSync(VIDEO);

// Open the page, pick the video, and hand the player the mocked service's
// answer for a run with the given translate_to.
async function openWithCaptions(page, { subtitles, translateTo }) {
  const service = await mockService(page, { subtitles });
  const sent = await recordSentBodies(page);
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);
  await page.setInputFiles('#video-file', VIDEO);
  await expect.poll(() => page.evaluate(() => document.querySelector('#player video').readyState)).toBeGreaterThan(0);
  await page.evaluate(async (translateTo) => {
    const form = new FormData();
    form.append('audio', new Blob(['stand-in audio'], { type: 'audio/flac' }), 'audio.flac');
    if (translateTo) form.append('translate_to', translateTo);
    const response = await fetch('/v1/subtitles', { method: 'POST', body: form });
    const { player } = await import('/src/main.js');
    player.setCaptions(await response.json(), { translateTo });
  }, translateTo);
  return { service, sent };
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

const radio = (page, name) => page.getByRole('radio', { name });

test('the video plays from an object URL, and no request body ever carries its bytes', async ({ page }) => {
  const { service, sent } = await openWithCaptions(page, { subtitles: 'fr-translated-en.json', translateTo: 'en' });
  const src = await page.evaluate(() => document.querySelector('#player video').src);
  expect(src).toMatch(/^blob:/);
  await expect.poll(() => page.evaluate(() => document.querySelector('#player video').duration)).toBeCloseTo(10, 0);
  // Playing and seeking read the object URL, never the network.
  await page.evaluate(() => document.querySelector('#player video').play());
  await seek(page, 6);
  await page.evaluate(() => document.querySelector('#player video').pause());

  // The POST went out and was seen at both layers, and neither carried the video.
  const posts = sent.filter((s) => s.url.endsWith('/v1/subtitles')).map((s) => s.via);
  expect(posts.sort()).toEqual(['fetch', 'network']);
  expect(await bodiesWithVideo(page, sent, VIDEO_BYTES)).toEqual([]);
  expect(service.unexpected).toEqual([]);
});

// The check itself, tested the other way: every way a page could post the
// chosen file is caught. FormData with a file is the one Chromium's request
// events cannot see, so the page-side layer must catch it.
for (const [how, post] of [
  ['a FormData file part', `const f = new FormData(); f.append('audio', file); await fetch(url, { method: 'POST', body: f });`],
  ['a raw Blob through fetch', `await fetch(url, { method: 'POST', body: file });`],
  ['the bytes through fetch', `await fetch(url, { method: 'POST', body: new Uint8Array(await file.arrayBuffer()) });`],
  ['a Request object', `await fetch(new Request(url, { method: 'POST', body: file }));`],
  ['XMLHttpRequest', `await new Promise((done) => { const x = new XMLHttpRequest(); x.onloadend = done; x.open('POST', url); x.send(file); });`],
  ['sendBeacon', `navigator.sendBeacon(url, file);`],
]) {
  test(`the video-bytes check catches the video sent as ${how}`, async ({ page }) => {
    await mockService(page);
    const sent = await recordSentBodies(page);
    await page.goto('/');
    await page.setInputFiles('#video-file', VIDEO);
    await page.evaluate(async (post) => {
      const file = document.querySelector('#video-file').files[0];
      const url = '/v1/subtitles';
      await new Function('file', 'url', `return (async () => { ${post} })();`)(file, url);
    }, post);
    const caught = await bodiesWithVideo(page, sent, VIDEO_BYTES);
    expect(caught.length).toBeGreaterThan(0);
    expect(caught.every((line) => line.endsWith('/v1/subtitles'))).toBe(true);
  });
}

test('the video-bytes check refuses a body it cannot read', async ({ page }) => {
  await mockService(page);
  const sent = await recordSentBodies(page);
  await page.goto('/');
  await page.evaluate(async () => {
    const body = new ReadableStream({ start: (c) => c.close() });
    await fetch('/v1/subtitles', { method: 'POST', body, duplex: 'half' }).catch(() => {});
  });
  expect(await bodiesWithVideo(page, sent, VIDEO_BYTES)).toContain('fetch /v1/subtitles');
});

test('two tracks from VTT Blob URLs; each option sets the track modes and the active cue', async ({ page }) => {
  await openWithCaptions(page, { subtitles: 'fr-translated-en.json', translateTo: 'en' });
  const body = loadFixture('fr-translated-en.json').body;

  const tracks = await page.evaluate(() =>
    [...document.querySelectorAll('#player video track')].map((t) => ({
      kind: t.kind,
      srclang: t.srclang,
      label: t.label,
      src: t.src,
    })),
  );
  expect(tracks).toEqual([
    { kind: 'subtitles', srclang: 'fr', label: 'French', src: expect.stringMatching(/^blob:/) },
    { kind: 'subtitles', srclang: 'en', label: 'English', src: expect.stringMatching(/^blob:/) },
  ]);

  // Captions are on by default, in the original language.
  await expect(radio(page, 'Original (French)')).toBeChecked();
  await seek(page, 1);
  await expect.poll(() => captions(page)).toEqual({ modes: ['showing', 'disabled'], active: cueAt(body.cues, 1) });

  await radio(page, 'Translated (English)').check();
  await expect
    .poll(() => captions(page))
    .toEqual({ modes: ['disabled', 'showing'], active: cueAt(body.translation.cues, 1) });

  await radio(page, 'Off').check();
  await expect.poll(() => captions(page)).toEqual({ modes: ['disabled', 'disabled'], active: [] });

  await radio(page, 'Original (French)').check();
  await expect.poll(() => captions(page)).toEqual({ modes: ['showing', 'disabled'], active: cueAt(body.cues, 1) });
});

test('at three seek positions the active cue is the one whose start and end span the current time', async ({ page }) => {
  await openWithCaptions(page, { subtitles: 'fr-translated-en.json', translateTo: 'en' });
  const body = loadFixture('fr-translated-en.json').body;
  const positions = [0.9, 3.1, 5.8];
  for (const [option, cues] of [
    ['Original (French)', body.cues],
    ['Translated (English)', body.translation.cues],
  ]) {
    await radio(page, option).check();
    for (const at of positions) {
      await seek(page, at);
      const expected = cueAt(cues, at);
      expect(expected).toHaveLength(1);
      await expect.poll(async () => (await captions(page)).active).toEqual(expected);
    }
    // Between cues, nothing.
    await seek(page, 1.9);
    await expect.poll(async () => (await captions(page)).active).toEqual([]);
  }
  // Off shows no caption at any of them.
  await radio(page, 'Off').check();
  for (const at of positions) {
    await seek(page, at);
    await expect.poll(() => captions(page)).toEqual({ modes: ['disabled', 'disabled'], active: [] });
  }
});

test('the switch is keyboard-operable', async ({ page }) => {
  await openWithCaptions(page, { subtitles: 'fr-translated-en.json', translateTo: 'en' });
  await radio(page, 'Original (French)').focus();
  await expect(radio(page, 'Original (French)')).toBeFocused();
  await page.keyboard.press('ArrowDown');
  await expect(radio(page, 'Translated (English)')).toBeChecked();
  await expect(radio(page, 'Translated (English)')).toBeFocused();
  await expect.poll(async () => (await captions(page)).modes).toEqual(['disabled', 'showing']);
  await page.keyboard.press('ArrowUp');
  await page.keyboard.press('ArrowUp');
  await expect(radio(page, 'Off')).toBeChecked();
  await expect.poll(async () => (await captions(page)).modes).toEqual(['disabled', 'disabled']);
  // The focused option shows a visible focus ring.
  const outline = await radio(page, 'Off').evaluate((el) => getComputedStyle(el).outlineStyle);
  expect(outline).not.toBe('none');
});

for (const { name, subtitles, translateTo, reason } of [
  {
    name: 'translate_to unset',
    subtitles: 'fr-original-only.json',
    translateTo: '',
    reason: 'No translation was asked for.',
  },
  {
    name: 'translation_error set',
    subtitles: 'fr-translation-failed.json',
    translateTo: 'en',
    reason: `Translation unavailable: ${loadFixture('fr-translation-failed.json').body.translation_error}`,
  },
]) {
  test(`with ${name}, the translated option is disabled with a one-line reason`, async ({ page }) => {
    await openWithCaptions(page, { subtitles, translateTo });
    const body = loadFixture(subtitles).body;
    const translated = radio(page, 'Translated');
    await expect(translated).toBeDisabled();
    await expect(page.locator('#captions-reason')).toHaveText(reason);
    await expect(translated).toHaveAccessibleDescription(reason);
    expect(reason).not.toMatch(/\n/);
    expect(await page.evaluate(() => document.querySelector('#player video').textTracks.length)).toBe(1);

    // Original still works; Off shows no caption; the keyboard skips the disabled option.
    await expect(radio(page, 'Original (French)')).toBeChecked();
    await seek(page, 3.1);
    await expect.poll(() => captions(page)).toEqual({ modes: ['showing'], active: cueAt(body.cues, 3.1) });
    await radio(page, 'Original (French)').focus();
    await page.keyboard.press('ArrowDown');
    await expect(radio(page, 'Off')).toBeChecked();
    await expect(translated).not.toBeChecked();
    await expect.poll(() => captions(page)).toEqual({ modes: ['disabled'], active: [] });
  });
}

test('before any captions the switch is hidden', async ({ page }) => {
  await mockService(page);
  await page.goto('/');
  await expect(page.locator('#player video')).toBeAttached();
  await expect(page.locator('#player fieldset')).toBeHidden();
  await page.setInputFiles('#video-file', VIDEO);
  await expect.poll(() => page.evaluate(() => document.querySelector('#player video').src)).toMatch(/^blob:/);
  await expect(page.locator('#player fieldset')).toBeHidden();
});

test('a new video drops the old captions', async ({ page }) => {
  await openWithCaptions(page, { subtitles: 'fr-translated-en.json', translateTo: 'en' });
  await expect(page.getByRole('group', { name: 'Captions' })).toBeVisible();
  const first = await page.evaluate(() => document.querySelector('#player video').src);

  await page.setInputFiles('#video-file', new URL('../fixtures/audio/clip-10s.webm', import.meta.url).pathname);
  await expect.poll(() => page.evaluate(() => document.querySelector('#player video').src)).not.toBe(first);
  // The old object URL is revoked, so it no longer loads.
  expect(await page.evaluate((url) => fetch(url).then(() => 'loaded', () => 'revoked'), first)).toBe('revoked');
  await expect(page.getByRole('group', { name: 'Captions' })).toBeHidden();
  expect(await page.evaluate(() => document.querySelector('#player video').textTracks.length)).toBe(0);
});
