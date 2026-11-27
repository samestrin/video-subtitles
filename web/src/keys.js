// The key panel's credential state. The secret lives only in web storage —
// session storage by default, local storage when "remember on this device"
// is ticked — and, when a request is made, in its headers. It is never put
// into the DOM, a URL, a request body or a log line.

export const STORAGE_KEY = 'video-subtitles.credentials';

function read(storage) {
  try {
    const raw = storage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const record = JSON.parse(raw);
    if (typeof record?.presetId !== 'string' || typeof record?.secret !== 'string') return null;
    return record;
  } catch {
    return null; // a corrupt record is treated as no credential
  }
}

// { presetId, secret, remember }. A remembered secret wins over a session one.
export function loadCredentials(session, local) {
  const remembered = read(local);
  if (remembered) return { presetId: remembered.presetId, secret: remembered.secret, remember: true };
  const current = read(session);
  if (current) return { presetId: current.presetId, secret: current.secret, remember: false };
  return { presetId: '', secret: '', remember: false };
}

// Save into the storage the tick names and wipe the other, so the secret is
// only ever in one place. An empty secret stores nothing.
export function saveCredentials(state, session, local) {
  const keep = state.remember ? local : session;
  const drop = state.remember ? session : local;
  drop.removeItem(STORAGE_KEY);
  if (!state.secret) {
    keep.removeItem(STORAGE_KEY);
    return;
  }
  keep.setItem(STORAGE_KEY, JSON.stringify({ presetId: state.presetId ?? '', secret: state.secret }));
}

export function clearCredentials(session, local) {
  session.removeItem(STORAGE_KEY);
  local.removeItem(STORAGE_KEY);
}

export function presetFor(presetId, presets) {
  return presets.find((preset) => preset.id === presetId) ?? null;
}

// 'demo_code', 'model_key', or null when the preset is unknown.
export function credentialType(presetId, presets) {
  return presetFor(presetId, presets)?.credential ?? null;
}

// The only way a credential leaves the panel: request headers, per docs/api.md.
// Returns null when there is no usable credential; a caller must not send
// POST /v1/subtitles then. Never both headers at once.
export function credentialHeaders(state, presets) {
  const secret = (state.secret ?? '').trim();
  if (!secret) return null;
  const preset = presetFor(state.presetId, presets);
  if (!preset) return null;
  if (preset.credential === 'demo_code') return { 'X-Demo-Code': secret };
  if (preset.credential === 'model_key') return { 'X-Model-Key': secret, 'X-Model-Preset': preset.id };
  return null;
}