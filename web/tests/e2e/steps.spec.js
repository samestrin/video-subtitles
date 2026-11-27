// The step view under the player, in a real browser: hidden until an answer
// arrives, then a collapsed list the keyboard opens, with each stage once in
// order, numbers only; gone again when the run fails or a new video is chosen.
import { expect, test } from '@playwright/test';
import { loadFixture } from '../helpers/fixtures.js';
import { mockService } from '../helpers/mock-service.js';

const VIDEO = new URL('../fixtures/video/player-10s.webm', import.meta.url).pathname;
const OK = loadFixture('fr-translated-en.json').body;

const LABELS = [
  'Audio extracted',
  'Speech transcribed',
  'Speech found',
  'Cues built',
  'Lines wrapped',
  'Repetition check',
  'Translated',
];

const steps = (page) => page.locator('#steps details');
const summary = (page) => page.locator('#steps summary');
const items = (page) => page.locator('#steps li');

async function runTo(page, { subtitles = 'fr-translated-en.json', translateTo = 'en' } = {}) {
  await mockService(page, { subtitles });
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);
  await page.selectOption('#preset', 'demo');
  await page.fill('#secret', 'demo-1');
  await page.selectOption('#language', 'fr');
  await page.selectOption('#translate-to', translateTo);
  await page.setInputFiles('#video-file', VIDEO);
  await expect(page.locator('#status')).toHaveAttribute('data-length-check', 'ok');
  await page.getByRole('button', { name: 'Make subtitles' }).click();
}

test('no step view before a run', async ({ page }) => {
  await mockService(page);
  await page.goto('/');
  await expect(steps(page)).toBeHidden();
});

test('after a run: collapsed, opened by the keyboard, each stage once in order, no cue text', async ({ page }) => {
  await runTo(page);
  await expect(page.locator('#status')).toHaveText('Subtitles ready.');

  // Collapsed by default: the summary shows, the list does not.
  await expect(summary(page)).toBeVisible();
  await expect(steps(page)).not.toHaveAttribute('open', '');
  await expect(items(page).first()).toBeHidden();

  // Keyboard only: focus the summary and press Enter, then Space to close.
  await summary(page).focus();
  await expect(summary(page)).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(steps(page)).toHaveAttribute('open', '');
  await expect(items(page)).toHaveCount(LABELS.length);
  for (const [i, label] of LABELS.entries()) {
    await expect(items(page).nth(i)).toContainText(label);
  }
  await expect(items(page).nth(3)).toHaveText('Cues built: 3 cues, 0 ms');
  await expect(items(page).nth(6)).toHaveText('Translated: 2 chat calls, 2.2 s');

  const shown = await page.locator('#steps').innerText();
  for (const cue of [...OK.cues, ...OK.translation.cues]) {
    for (const line of cue.text.split('\n')) expect(shown).not.toContain(line);
  }

  await page.keyboard.press(' ');
  await expect(steps(page)).not.toHaveAttribute('open', '');
});

test('an untranslated run shows the translation step as not run', async ({ page }) => {
  await runTo(page, { subtitles: 'fr-original-only.json', translateTo: '' });
  await expect(page.locator('#status')).toHaveText('Subtitles ready.');
  await summary(page).click();
  await expect(items(page).nth(6)).toHaveText('Translated: not run');
});

test('a failed run shows no step view', async ({ page }) => {
  await runTo(page, { subtitles: 'error-stt-failed.json' });
  await expect(page.locator('#status')).toHaveText(loadFixture('error-stt-failed.json').body.message);
  await expect(steps(page)).toBeHidden();
});

test('choosing a new video clears the step view', async ({ page }) => {
  await runTo(page);
  await expect(summary(page)).toBeVisible();
  await page.setInputFiles('#video-file', []);
  await expect(steps(page)).toBeHidden();
  await expect(items(page)).toHaveCount(0);
});
