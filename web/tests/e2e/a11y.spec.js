// Accessibility in a real browser, on Chromium and Firefox: axe finds no
// serious or critical violation on the page idle, while a run is waiting for
// the service, and with the result shown (step view open); and Tab alone
// reaches every control the page shows in each of those states.
import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';
import { loadFixture } from '../helpers/fixtures.js';
import { mockService } from '../helpers/mock-service.js';

const VIDEO = new URL('../fixtures/video/player-10s.webm', import.meta.url).pathname;
const OK = loadFixture('fr-translated-en.json').body;

async function openPage(page) {
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);
}

async function chooseAndStart(page) {
  await page.selectOption('#preset', 'demo');
  await page.fill('#secret', 'demo-1');
  await page.selectOption('#language', 'fr');
  await page.selectOption('#translate-to', 'en');
  await page.setInputFiles('#video-file', VIDEO);
  await expect(page.locator('#status')).toHaveAttribute('data-length-check', 'ok');
  await page.getByRole('button', { name: 'Make subtitles' }).click();
}

// Hold POST /v1/subtitles unanswered, so the page stays in its running state.
async function holdSubtitles(page) {
  await page.route('**/v1/subtitles', () => {});
}

async function toRunning(page) {
  await mockService(page);
  await holdSubtitles(page);
  await openPage(page);
  await chooseAndStart(page);
  await expect(page.locator('#status')).toHaveText('Waiting for the subtitles…');
  await expect(page.getByRole('button', { name: 'Cancel' })).toBeVisible();
}

async function toResult(page) {
  await mockService(page);
  await openPage(page);
  await chooseAndStart(page);
  await expect(page.locator('#status')).toHaveText('Subtitles ready.');
  await page.locator('#steps summary').click();
  await expect(page.locator('#steps li')).toHaveCount(OK.stages.length);
}

const STATES = {
  idle: async (page) => {
    await mockService(page);
    await openPage(page);
  },
  running: toRunning,
  result: toResult,
};

// The serious and critical violations, as "rule: target" lines, so a failure
// names what to fix.
async function seriousViolations(page) {
  const { violations } = await new AxeBuilder({ page }).analyze();
  return violations
    .filter((v) => v.impact === 'serious' || v.impact === 'critical')
    .flatMap((v) => v.nodes.map((n) => `${v.id} (${v.impact}): ${n.target.join(' ')}`));
}

for (const [state, reach] of Object.entries(STATES)) {
  test(`axe: no serious or critical violations, ${state}`, async ({ page }) => {
    await reach(page);
    expect(await seriousViolations(page)).toEqual([]);
  });
}

test('axe checks the result state in the dark colour scheme too', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await toResult(page);
  expect(await seriousViolations(page)).toEqual([]);
});

// A name for each control the page shows: its id, else its tag and text.
// Radios count once per group: Tab enters a group, the arrow keys move in it.
// Defined in the page before it loads, for the two helpers below.
function defineControlKey() {
  window.__controlKey = (el) => {
    if (el.type === 'radio') return `radio:${el.name}`;
    if (el.id) return `#${el.id}`;
    if (el.tagName === 'VIDEO' && el.closest('#player')) return 'player video';
    return `${el.tagName.toLowerCase()}:${(el.textContent || el.getAttribute('aria-label') || '').trim()}`;
  };
}

test.beforeEach(async ({ page }) => {
  await page.addInitScript(defineControlKey);
});

function visibleControls(page) {
  return page.evaluate(() => {
    const shown = (el) =>
      el.checkVisibility() && !el.closest('[hidden]') && !el.closest('details:not([open]) > :not(summary)');
    const selector = 'a[href], button, input, select, textarea, summary, video[controls], [tabindex]:not([tabindex="-1"])';
    const controls = [...document.querySelectorAll(selector)].filter((el) => shown(el) && !el.disabled);
    return [...new Set(controls.map(window.__controlKey))];
  });
}

// Start where a reader starts, at the page heading (clicking it moves the
// browser's Tab starting point there), then press Tab until focus leaves the
// page or comes back round, naming every control it lands on. Firefox leaves
// the page after its last control instead of wrapping to the first, so the
// walk must start at the top rather than wherever focus last was.
async function tabbedControls(page) {
  await page.locator('h1').click();
  const reached = new Set();
  let first = null;
  for (let i = 0; i < 60; i += 1) {
    await page.keyboard.press('Tab');
    const name = await page.evaluate(() => {
      const el = document.activeElement;
      return el && el !== document.body ? window.__controlKey(el) : null;
    });
    if (name === null || name === first) break;
    first ??= name;
    reached.add(name);
  }
  return reached;
}

for (const [state, reach] of Object.entries(STATES)) {
  test(`keyboard only: Tab reaches every control, ${state}`, async ({ page }) => {
    await reach(page);
    const controls = await visibleControls(page);
    // Each state's own controls are among those checked.
    const expected = {
      idle: ['#video-file', '#preset', '#secret', '#remember', '#clear', '#language', '#translate-to', '#run-start'],
      running: ['#run-cancel', 'player video'],
      result: ['radio:captions', 'summary:Steps', 'button:Download French SRT'],
    }[state];
    for (const control of expected) expect(controls).toContain(control);
    const reached = await tabbedControls(page);
    expect(controls.filter((c) => !reached.has(c))).toEqual([]);
  });
}

test('keyboard only: the arrow keys reach every caption option', async ({ page }) => {
  await toResult(page);
  await page.locator('#captions-original').focus();
  await page.keyboard.press('ArrowDown');
  await expect(page.locator('#captions-translated')).toBeFocused();
  await expect(page.locator('#captions-translated')).toBeChecked();
  await page.keyboard.press('ArrowDown');
  await expect(page.locator('#captions-off')).toBeFocused();
  await expect(page.locator('#captions-off')).toBeChecked();
});
