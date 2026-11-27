// The length check, before anything is decoded or sent. Mirrors the service
// (service/limits.py): 180 s with a demo code, 900 s with a visitor key, and
// the stricter demo cap when the credential is not known.

export const DEMO_DURATION_CAP = 180;
export const KEY_DURATION_CAP = 900;

export const UNREADABLE_MESSAGE = 'The length of this video could not be read. Please choose another file.';

export function capFor(credentialType) {
  return credentialType === 'model_key' ? KEY_DURATION_CAP : DEMO_DURATION_CAP;
}

function labelFor(credentialType) {
  return credentialType === 'model_key' ? 'your own key' : 'a demo code';
}

// Plain seconds, at most one decimal.
function seconds(duration) {
  return String(Math.round(duration * 10) / 10);
}

// For a refusal, round up instead: a duration just over the cap (180.001 s)
// must never display as the cap itself ("180 s long, over the 180 s limit").
function secondsOver(duration) {
  return String(Math.ceil(duration * 10) / 10);
}

// { ok, cap, message }. The message always names both numbers — the video's
// length and the cap — so the visitor can see why. A zero, negative, NaN or
// non-numeric duration is refused with the plain unreadable message.
export function checkDuration(duration, credentialType) {
  const cap = capFor(credentialType);
  if (typeof duration !== 'number' || !Number.isFinite(duration) || duration <= 0) {
    return { ok: false, cap, message: UNREADABLE_MESSAGE };
  }
  const label = labelFor(credentialType);
  if (duration > cap) {
    return { ok: false, cap, message: `This video is ${secondsOver(duration)} s long, over the ${cap} s limit for ${label}.` };
  }
  return { ok: true, cap, message: `This video is ${seconds(duration)} s long, within the ${cap} s limit for ${label}.` };
}