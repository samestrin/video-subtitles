// The page shell and the key panel, in a real browser against the route mock.
import { expect, test } from '@playwright/test';
import { mockService } from '../helpers/mock-service.js';

const PRIVACY =
  'Your video stays in your browser. Only the audio track is sent to make the subtitles, and it is deleted when the job ends.';
const STORAGE_KEY = 'video-subtitles.credentials';
const PLANTED = 'sk-PLANTED-SECRET-9f3k2j7';

async function storage(page) {
  return page.evaluate((key) => ({
    session: sessionStorage.getItem(key),
    local: localStorage.getItem(key),
  }), STORAGE_KEY);
}

test('the shell has the mount points and the exact privacy statement', async ({ page }) => {
  await mockService(page);
  await page.goto('/');
  for (const id of ['player', 'run', 'steps']) {
    await expect(page.locator(`#${id}`)).toBeAttached();
  }
  await expect(page.getByText(PRIVACY, { exact: true })).toBeVisible();
});

test('the preset dropdown loads from GET /v1/presets, the one request the page makes', async ({ page }) => {
  const service = await mockService(page);
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);
  await expect(page.locator('#preset')).toHaveValue('demo');
  expect(await page.locator('#preset option').allTextContents()).toEqual(['Demo code', 'OpenAI', 'Groq']);
  expect(service.requests.map((r) => `${r.method} ${r.path}`)).toEqual(['GET /v1/presets']);
  expect(service.unexpected).toEqual([]);
});

test('the language and translate-to selectors offer the service languages', async ({ page }) => {
  await mockService(page);
  await page.goto('/');
  // 100 WHISPER_LANGUAGES plus the default option each.
  await expect(page.locator('#language option')).toHaveCount(101);
  await expect(page.locator('#translate-to option')).toHaveCount(101);
  await expect(page.locator('#language')).toHaveValue('');
  await expect(page.locator('#translate-to')).toHaveValue('');
  await page.selectOption('#language', 'fr');
  await page.selectOption('#translate-to', 'en');
  await expect(page.locator('#language')).toHaveValue('fr');
  await expect(page.locator('#translate-to')).toHaveValue('en');
});

test('no POST /v1/subtitles is made before Make subtitles, with or without credentials', async ({ page }) => {
  const service = await mockService(page);
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);
  // Without a key or code: pick a video, touch every control.
  await page.setInputFiles('#video-file', new URL('../fixtures/video/len-179.webm', import.meta.url).pathname);
  await expect(page.locator('#status')).toHaveAttribute('data-length-check', 'ok');
  await page.selectOption('#language', 'fr');
  await page.selectOption('#translate-to', 'en');
  // With credentials too: nothing is sent until "Make subtitles" is pressed.
  await page.selectOption('#preset', 'openai');
  await page.fill('#secret', PLANTED);
  await page.check('#remember');
  expect(service.requests.filter((r) => r.method === 'POST')).toEqual([]);
  expect(service.requests.map((r) => `${r.method} ${r.path}`)).toEqual(['GET /v1/presets']);
});

test('a planted key never appears in the DOM text, the HTML or any console message', async ({ page }) => {
  const consoleTexts = [];
  page.on('console', (message) => consoleTexts.push(message.text()));
  page.on('pageerror', (error) => consoleTexts.push(String(error)));
  const service = await mockService(page);
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);
  await page.selectOption('#preset', 'openai');
  await page.fill('#secret', PLANTED);
  await page.check('#remember');
  await page.setInputFiles('#video-file', new URL('../fixtures/video/len-179.webm', import.meta.url).pathname);
  await expect(page.locator('#status')).toHaveAttribute('data-length-check', 'ok');

  expect(await page.content()).not.toContain(PLANTED);
  expect(await page.evaluate(() => document.body.textContent)).not.toContain(PLANTED);
  for (const text of consoleTexts) expect(text).not.toContain(PLANTED);
  // No request carried it in the URL or the body either.
  for (const request of service.requests) {
    expect(request.path).not.toContain(PLANTED);
    expect(request.body.toString('utf8')).not.toContain(PLANTED);
  }

  // It left the panel only as headers, built by keys.js from storage.
  const headers = await page.evaluate(async () => {
    const keys = await import('/src/keys.js');
    const presets = (await (await fetch('/v1/presets')).json()).presets;
    return keys.credentialHeaders(keys.loadCredentials(sessionStorage, localStorage), presets);
  });
  expect(headers).toEqual({ 'X-Model-Key': PLANTED, 'X-Model-Preset': 'openai' });
});

test('the credential field asks browsers not to fill or save a password', async ({ page }) => {
  await mockService(page);
  await page.goto('/');
  await expect(page.locator('#secret')).toHaveAttribute('autocomplete', 'new-password');
});

test('the secret is stored per the tick, restored on reload, and clear wipes it', async ({ page }) => {
  await mockService(page);
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);

  // Default: session storage only, tick off.
  await page.fill('#secret', 'demo-1');
  let stored = await storage(page);
  expect(JSON.parse(stored.session)).toEqual({ presetId: 'demo', secret: 'demo-1' });
  expect(stored.local).toBeNull();
  await expect(page.locator('#remember')).not.toBeChecked();

  // Ticked: local storage only.
  await page.check('#remember');
  stored = await storage(page);
  expect(stored.session).toBeNull();
  expect(JSON.parse(stored.local)).toEqual({ presetId: 'demo', secret: 'demo-1' });

  // Reload: field and tick come back.
  await page.reload();
  await expect(page.locator('#secret')).toHaveValue('demo-1');
  await expect(page.locator('#remember')).toBeChecked();

  // Unticked: back to session storage.
  await page.uncheck('#remember');
  stored = await storage(page);
  expect(stored.local).toBeNull();
  expect(JSON.parse(stored.session)).toEqual({ presetId: 'demo', secret: 'demo-1' });
  await page.reload();
  await expect(page.locator('#secret')).toHaveValue('demo-1');
  await expect(page.locator('#remember')).not.toBeChecked();

  // Clear: field empty, both storages empty, and still empty after a reload.
  await page.click('#clear');
  await expect(page.locator('#secret')).toHaveValue('');
  stored = await storage(page);
  expect(stored.session).toBeNull();
  expect(stored.local).toBeNull();
  await page.reload();
  await expect(page.locator('#secret')).toHaveValue('');
  expect(await storage(page)).toEqual({ session: null, local: null });
});

test('the secret field label follows the preset credential kind', async ({ page }) => {
  await mockService(page);
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);
  await expect(page.locator('label[for="secret"]')).toHaveText('Demo code');
  await page.selectOption('#preset', 'groq');
  await expect(page.locator('label[for="secret"]')).toHaveText('Your Groq key');
  await expect(page.locator('#secret')).toHaveAttribute('type', 'password');
});

test('a preset list that cannot be loaded gives a plain message', async ({ page }) => {
  await page.route(/\/v1\//, (route) => route.abort('failed'));
  await page.goto('/');
  await expect(page.locator('#status')).toHaveText('The preset list could not be loaded. Please reload the page.');
});

test('switching the provider clears the secret, so one provider\'s key is never sent to another', async ({ page }) => {
  await mockService(page);
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);

  // A remembered OpenAI key: switching to Groq must wipe field and both storages.
  await page.selectOption('#preset', 'openai');
  await page.fill('#secret', PLANTED);
  await page.check('#remember');
  await page.selectOption('#preset', 'groq');
  await expect(page.locator('#secret')).toHaveValue('');
  expect(await storage(page)).toEqual({ session: null, local: null });
  const headersAfterSwitch = await page.evaluate(async () => {
    const keys = await import('/src/keys.js');
    const presets = (await (await fetch('/v1/presets')).json()).presets;
    return keys.credentialHeaders(keys.loadCredentials(sessionStorage, localStorage), presets);
  });
  expect(headersAfterSwitch).toBeNull();

  // A newly typed secret works again, for the new provider only.
  await page.fill('#secret', 'gsk-NEW-GROQ-KEY');
  const headersAfterRetype = await page.evaluate(async () => {
    const keys = await import('/src/keys.js');
    const presets = (await (await fetch('/v1/presets')).json()).presets;
    return keys.credentialHeaders(keys.loadCredentials(sessionStorage, localStorage), presets);
  });
  expect(headersAfterRetype).toEqual({ 'X-Model-Key': 'gsk-NEW-GROQ-KEY', 'X-Model-Preset': 'groq' });
});

test('switching from demo to a key preset clears the demo code, in session storage too', async ({ page }) => {
  await mockService(page);
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);
  await page.fill('#secret', 'demo-1');
  await page.selectOption('#preset', 'openai');
  await expect(page.locator('#secret')).toHaveValue('');
  expect(await storage(page)).toEqual({ session: null, local: null });
  const headers = await page.evaluate(async () => {
    const keys = await import('/src/keys.js');
    const presets = (await (await fetch('/v1/presets')).json()).presets;
    return keys.credentialHeaders(keys.loadCredentials(sessionStorage, localStorage), presets);
  });
  expect(headers).toBeNull();
});

test('a saved preset the list no longer has falls back to the first preset and wipes the stored secret', async ({ page }) => {
  await mockService(page);
  await page.addInitScript((key) => {
    sessionStorage.setItem(key, JSON.stringify({ presetId: 'gone', secret: 'demo-1' }));
  }, STORAGE_KEY);
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);
  await expect(page.locator('#preset')).toHaveValue('demo');
  // The secret was stored for a preset the list no longer has; it must not
  // be reused with the fallback preset (review finding on PR #21).
  await expect(page.locator('#secret')).toHaveValue('');
  expect(await storage(page)).toEqual({ session: null, local: null });
  await expect(page.locator('label[for="secret"]')).toHaveText('Demo code');
});