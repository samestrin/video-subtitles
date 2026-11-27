// The page serves its third-party code from web/vendor/ (scripts/vendor.js
// copies it out of node_modules/), and THIRD_PARTY.md names every package and
// every file it serves, with the installed version and licence.
import { existsSync, mkdtempSync, readFileSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { expect, test } from 'vitest';
import { VENDORED, copyVendor } from '../../scripts/vendor.js';

const WEB = resolve(import.meta.dirname, '..', '..');
const notices = readFileSync(join(WEB, 'THIRD_PARTY.md'), 'utf8');
const { dependencies } = JSON.parse(readFileSync(join(WEB, 'package.json'), 'utf8'));
const installed = (name) => JSON.parse(readFileSync(join(WEB, 'node_modules', name, 'package.json'), 'utf8'));

// The notice section for one package: from its heading to the next.
function section(name) {
  const start = notices.indexOf(`\n## ${name} `);
  if (start < 0) return null;
  const end = notices.indexOf('\n## ', start + 1);
  return notices.slice(start, end < 0 ? undefined : end);
}

test('every runtime dependency is vendored, and only those', () => {
  expect(VENDORED.map((v) => v.package).sort()).toEqual(Object.keys(dependencies).sort());
});

test.each(Object.keys(dependencies))('%s has a notice with its installed version, licence and source', (name) => {
  const text = section(name);
  expect(text, `no "## ${name} <version>" section`).not.toBeNull();
  const { version, license } = installed(name);
  expect(dependencies[name]).toBe(version);
  expect(text.split('\n')[1]).toBe(`## ${name} ${version}`);
  expect(text).toContain(`Licence: ${license}`);
  expect(text).toMatch(/Source: https:\/\/\S+/);
});

test.each(VENDORED.flatMap((v) => v.files.map((f) => [v.package, `vendor/${v.to}/${f}`])))(
  '%s: %s is listed under its package',
  (name, path) => {
    expect(section(name)).toContain(`\`${path}\``);
  },
);

test('no file is listed that is not vendored', () => {
  const listed = [...notices.matchAll(/`(vendor\/[^`]+)`/g)].map((m) => m[1]);
  const vendored = VENDORED.flatMap((v) => v.files.map((f) => `vendor/${v.to}/${f}`));
  expect(listed.sort()).toEqual(vendored.sort());
});

test('the copy puts exactly the listed files in place', () => {
  const out = mkdtempSync(join(tmpdir(), 'vendor-'));
  copyVendor(out);
  for (const { to, files } of VENDORED) {
    expect(readdirSync(join(out, to)).sort()).toEqual([...files].sort());
    for (const f of files) expect(existsSync(join(out, to, f))).toBe(true);
  }
});
