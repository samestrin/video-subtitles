// "Try a sample" in a real browser, on Chromium and Firefox: each sample in
// web/samples/ goes in as if the visitor had picked it, passes the demo
// code's 3-minute length check, plays in the player, and runs through the
// same "Make subtitles" path as a picked file, with no video in any body.
import { readFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';
import { mockService } from '../helpers/mock-service.js';
import { bodiesWithVideo, recordSentBodies } from '../helpers/sent-bodies.js';
import { SAMPLES } from '../../src/samples.js';

const tryButton = (page) => page.getByRole('button', { name: 'Try a sample' });

async function openPage(page) {
  await page.goto('/');
  await expect(page.locator('#preset option')).toHaveCount(3);
  await page.selectOption('#preset', 'demo');
  await page.fill('#secret', 'demo-1');
}

for (const sample of SAMPLES) {
  test(`Try a sample runs ${sample.file} through the picked-file path`, async ({ page }) => {
    const bytes = readFileSync(new URL(`../../samples/${sample.file}`, import.meta.url));
    const service = await mockService(page);
    const sent = await recordSentBodies(page);
    await openPage(page);

    await page.getByLabel('Sample').selectOption({ label: sample.label });
    await tryButton(page).click();

    // In the file input, as a picked file would be, and under the demo cap.
    await expect
      .poll(() => page.evaluate(() => document.getElementById('video-file').files[0]?.name))
      .toBe(sample.file);
    await expect(page.locator('#status')).toHaveAttribute('data-length-check', 'ok');
    await expect
      .poll(() => page.evaluate(() => document.querySelector('#player video')?.readyState ?? 0))
      .toBeGreaterThanOrEqual(1);

    await page.getByRole('button', { name: 'Make subtitles' }).click();
    await expect(page.locator('#status')).toHaveText('Subtitles ready.', { timeout: 60_000 });

    const posts = service.requests.filter((r) => r.method === 'POST');
    expect(posts.map((r) => r.path)).toEqual(['/v1/subtitles']);
    const fetched = sent.filter((s) => s.via === 'fetch' && s.url.endsWith('/v1/subtitles'));
    expect(fetched).toHaveLength(1);
    expect(fetched[0].body.includes(Buffer.from('audio=fLaC'))).toBe(true);
    expect(await bodiesWithVideo(page, sent, bytes)).toEqual([]);
    expect(service.unexpected).toEqual([]);
  });
}

test('a sample that cannot be fetched gives a plain message and picks nothing', async ({ page }) => {
  await mockService(page);
  await page.route('**/samples/**', (route) => route.fulfill({ status: 404, body: 'Not found' }));
  await openPage(page);
  await tryButton(page).click();
  await expect(page.locator('#status')).toHaveText('The sample could not be loaded. Please try again.');
  expect(await page.evaluate(() => document.getElementById('video-file').files.length)).toBe(0);
  await expect(tryButton(page)).toBeEnabled();
});
