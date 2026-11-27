// The sample clips in web/samples/: every file there is listed in LICENSES.md
// with a public-domain or CC0 licence and a source URL, and the page offers
// exactly those files, one in English and one in another language.
import { readFileSync, readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { expect, test } from 'vitest';
import { SAMPLES, loadSample } from '../../src/samples.js';

const DIR = resolve(import.meta.dirname, '..', '..', 'samples');
const licences = readFileSync(join(DIR, 'LICENSES.md'), 'utf8');
const files = readdirSync(DIR).filter((name) => name !== 'LICENSES.md');

// The section for one file: from its "## <file>" heading to the next heading.
function section(name) {
  const start = licences.indexOf(`\n## ${name}\n`);
  if (start < 0) return null;
  const end = licences.indexOf('\n## ', start + 1);
  return licences.slice(start, end < 0 ? undefined : end);
}

// The value of a "- Name: value" line in a section, or null.
function field(text, name) {
  return text.match(new RegExp(`^- ${name}: (.+)$`, 'm'))?.[1].trim() ?? null;
}

test('the samples folder holds sample files', () => {
  expect(files.length).toBeGreaterThanOrEqual(2);
});

test.each(files)('%s is listed in LICENSES.md with a licence and a source URL', (name) => {
  const text = section(name);
  expect(text, `no "## ${name}" section in LICENSES.md`).not.toBeNull();
  expect(field(text, 'Licence'), `no "- Licence:" line for ${name}`).toMatch(/public domain|CC0/i);
  const source = field(text, 'Source');
  expect(source, `no "- Source:" line for ${name}`).not.toBeNull();
  expect(new URL(source).protocol).toBe('https:');
});

test('LICENSES.md lists no file that is not there', () => {
  const listed = [...licences.matchAll(/^## (.+)$/gm)].map((m) => m[1].trim());
  expect(listed.sort()).toEqual([...files].sort());
});

test('the page offers every sample file, one English and one in another language', () => {
  expect(SAMPLES.map((s) => s.file).sort()).toEqual([...files].sort());
  expect(SAMPLES.filter((s) => s.language === 'en')).toHaveLength(1);
  expect(SAMPLES.filter((s) => s.language !== 'en')).toHaveLength(1);
  for (const sample of SAMPLES) expect(sample.label).toBeTruthy();
});

test('loadSample fetches the clip from samples/ and returns it as a named video File', async () => {
  const asked = [];
  const fakeFetch = async (url) => {
    asked.push(url);
    return new Response(new Uint8Array([1, 2, 3]), { headers: { 'content-type': 'video/webm' } });
  };
  const file = await loadSample(SAMPLES[0], fakeFetch);
  expect(asked).toEqual([`./samples/${SAMPLES[0].file}`]);
  expect(file).toBeInstanceOf(File);
  expect(file.name).toBe(SAMPLES[0].file);
  expect(file.type).toBe('video/webm');
  expect(new Uint8Array(await file.arrayBuffer())).toEqual(new Uint8Array([1, 2, 3]));
});

test('loadSample rejects when the clip cannot be fetched', async () => {
  const notFound = async () => new Response('Not found', { status: 404 });
  await expect(loadSample(SAMPLES[0], notFound)).rejects.toThrow(/404/);
});
