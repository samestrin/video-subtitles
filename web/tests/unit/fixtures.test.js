import { describe, expect, it } from 'vitest';
import { fixtureNames, loadFixture } from '../helpers/fixtures.js';

describe('loadFixture', () => {
  it('returns the body and the status the manifest gives', () => {
    const { status, body } = loadFixture('error-missing-credentials.json');
    expect(status).toBe(401);
    expect(body.error).toBe('missing_credentials');
  });

  it('refuses a name that is not in the manifest, and lists the ones that are', () => {
    expect(() => loadFixture('nope.json')).toThrow(/not in the manifest.*fr-translated-en\.json/s);
  });

  it('lists every manifest entry', () => {
    expect(fixtureNames()).toContain('presets.json');
    expect(fixtureNames()).toContain('fr-translated-en.json');
  });
});
