// The recorded service answers in tests/fixtures/subtitles/, read through their
// manifest. video_subtitles_service/tests/test_web_fixtures.py keeps them in step with the API.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const DIR = join(import.meta.dirname, '..', 'fixtures', 'subtitles');

function manifest() {
  return JSON.parse(readFileSync(join(DIR, 'manifest.json'), 'utf8')).fixtures;
}

export function fixtureNames() {
  return manifest().map((entry) => entry.file);
}

// { file, kind, status, body } for a fixture the manifest lists.
export function loadFixture(name) {
  const entry = manifest().find((e) => e.file === name);
  if (!entry) {
    throw new Error(`fixture ${name} is not in the manifest; it lists ${fixtureNames().join(', ')}`);
  }
  return { ...entry, body: JSON.parse(readFileSync(join(DIR, name), 'utf8')) };
}
