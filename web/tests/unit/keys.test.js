// The key panel's credential logic: storage per the remember tick, clear,
// and the headers-only way a credential leaves the panel.
import { describe, expect, test } from 'vitest';
import {
  STORAGE_KEY,
  clearCredentials,
  credentialHeaders,
  credentialType,
  loadCredentials,
  saveCredentials,
} from '../../src/keys.js';
import { loadFixture } from '../helpers/fixtures.js';

const PRESETS = loadFixture('presets.json').body.presets;

// A Storage stand-in with the three methods the panel uses.
function fakeStorage() {
  const map = new Map();
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
    removeItem: (k) => map.delete(k),
    get size() {
      return map.size;
    },
  };
}

describe('storage per the remember tick', () => {
  test('an empty panel loads empty, unticked', () => {
    const state = loadCredentials(fakeStorage(), fakeStorage());
    expect(state).toEqual({ presetId: '', secret: '', remember: false });
  });

  test('without the tick the secret goes to session storage only', () => {
    const session = fakeStorage();
    const local = fakeStorage();
    saveCredentials({ presetId: 'demo', secret: 'demo-1', remember: false }, session, local);
    expect(JSON.parse(session.getItem(STORAGE_KEY))).toEqual({ presetId: 'demo', secret: 'demo-1' });
    expect(local.getItem(STORAGE_KEY)).toBeNull();
    expect(loadCredentials(session, local)).toEqual({ presetId: 'demo', secret: 'demo-1', remember: false });
  });

  test('with the tick the secret goes to local storage only', () => {
    const session = fakeStorage();
    const local = fakeStorage();
    saveCredentials({ presetId: 'openai', secret: 'sk-1', remember: true }, session, local);
    expect(JSON.parse(local.getItem(STORAGE_KEY))).toEqual({ presetId: 'openai', secret: 'sk-1' });
    expect(session.getItem(STORAGE_KEY)).toBeNull();
    expect(loadCredentials(session, local)).toEqual({ presetId: 'openai', secret: 'sk-1', remember: true });
  });

  test('ticking remember moves an existing secret out of session storage', () => {
    const session = fakeStorage();
    const local = fakeStorage();
    saveCredentials({ presetId: 'demo', secret: 'demo-1', remember: false }, session, local);
    saveCredentials({ presetId: 'demo', secret: 'demo-1', remember: true }, session, local);
    expect(session.getItem(STORAGE_KEY)).toBeNull();
    expect(local.getItem(STORAGE_KEY)).not.toBeNull();
  });

  test('unticking remember moves it back', () => {
    const session = fakeStorage();
    const local = fakeStorage();
    saveCredentials({ presetId: 'demo', secret: 'demo-1', remember: true }, session, local);
    saveCredentials({ presetId: 'demo', secret: 'demo-1', remember: false }, session, local);
    expect(local.getItem(STORAGE_KEY)).toBeNull();
    expect(session.getItem(STORAGE_KEY)).not.toBeNull();
  });

  test('an empty secret stores nothing', () => {
    const session = fakeStorage();
    const local = fakeStorage();
    saveCredentials({ presetId: 'demo', secret: 'demo-1', remember: false }, session, local);
    saveCredentials({ presetId: 'demo', secret: '', remember: false }, session, local);
    expect(session.getItem(STORAGE_KEY)).toBeNull();
    expect(local.getItem(STORAGE_KEY)).toBeNull();
  });

  test('clear wipes both storages', () => {
    const session = fakeStorage();
    const local = fakeStorage();
    saveCredentials({ presetId: 'demo', secret: 'demo-1', remember: false }, session, local);
    saveCredentials({ presetId: 'openai', secret: 'sk-1', remember: true }, session, local);
    clearCredentials(session, local);
    expect(session.getItem(STORAGE_KEY)).toBeNull();
    expect(local.getItem(STORAGE_KEY)).toBeNull();
    expect(loadCredentials(session, local)).toEqual({ presetId: '', secret: '', remember: false });
  });

  test('a corrupt record is ignored, not thrown', () => {
    const session = fakeStorage();
    const local = fakeStorage();
    session.setItem(STORAGE_KEY, '{not json');
    local.setItem(STORAGE_KEY, JSON.stringify({ secret: 42 }));
    expect(loadCredentials(session, local)).toEqual({ presetId: '', secret: '', remember: false });
  });

  test('a remembered secret wins over a session one', () => {
    const session = fakeStorage();
    const local = fakeStorage();
    session.setItem(STORAGE_KEY, JSON.stringify({ presetId: 'demo', secret: 'old' }));
    local.setItem(STORAGE_KEY, JSON.stringify({ presetId: 'openai', secret: 'kept' }));
    expect(loadCredentials(session, local)).toEqual({ presetId: 'openai', secret: 'kept', remember: true });
  });
});

describe('credentialType', () => {
  test('reads the credential kind from the preset', () => {
    expect(credentialType('demo', PRESETS)).toBe('demo_code');
    expect(credentialType('openai', PRESETS)).toBe('model_key');
    expect(credentialType('groq', PRESETS)).toBe('model_key');
  });

  test('an unknown or missing preset has no type', () => {
    expect(credentialType('nope', PRESETS)).toBeNull();
    expect(credentialType('', PRESETS)).toBeNull();
  });
});

describe('credentialHeaders: the only way out is headers', () => {
  test('a demo code becomes X-Demo-Code and nothing else', () => {
    const headers = credentialHeaders({ presetId: 'demo', secret: 'demo-1' }, PRESETS);
    expect(headers).toEqual({ 'X-Demo-Code': 'demo-1' });
  });

  test('a key becomes X-Model-Key with X-Model-Preset and nothing else', () => {
    const headers = credentialHeaders({ presetId: 'groq', secret: 'gsk_1' }, PRESETS);
    expect(headers).toEqual({ 'X-Model-Key': 'gsk_1', 'X-Model-Preset': 'groq' });
  });

  test('the secret is trimmed', () => {
    expect(credentialHeaders({ presetId: 'demo', secret: '  demo-1 \n' }, PRESETS)).toEqual({ 'X-Demo-Code': 'demo-1' });
  });

  test('no secret means no headers: the caller must not send the request', () => {
    expect(credentialHeaders({ presetId: 'demo', secret: '' }, PRESETS)).toBeNull();
    expect(credentialHeaders({ presetId: 'openai', secret: '   ' }, PRESETS)).toBeNull();
    expect(credentialHeaders({ presetId: 'openai' }, PRESETS)).toBeNull();
  });

  test('an unknown preset means no headers', () => {
    expect(credentialHeaders({ presetId: 'nope', secret: 'sk-1' }, PRESETS)).toBeNull();
    expect(credentialHeaders({ presetId: '', secret: 'sk-1' }, PRESETS)).toBeNull();
  });

  test('an unknown credential kind means no headers', () => {
    const odd = [{ id: 'odd', label: 'Odd', credential: 'password' }];
    expect(credentialHeaders({ presetId: 'odd', secret: 'x' }, odd)).toBeNull();
  });
});