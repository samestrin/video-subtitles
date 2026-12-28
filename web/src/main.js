// The page shell: preset dropdown, key panel, language selectors, the length
// check, the player, the run and the step view. Nothing is decoded or sent
// until "Make subtitles" is pressed; the run (src/run.js) takes its credential
// from keys.js credentialHeaders, which returns null when there is no
// credential.
import { LANGUAGES } from './languages.js';
import {
  clearCredentials,
  credentialHeaders,
  credentialType,
  loadCredentials,
  presetFor,
  saveCredentials,
} from './keys.js';
import { precheckDuration } from './limits.js';
import { createPlayer } from './player.js';
import { createRun } from './run.js';
import { SAMPLES, loadSample } from './samples.js';
import { createSteps } from './steps.js';

const byId = (id) => document.getElementById(id);

const presetSelect = byId('preset');
const secretInput = byId('secret');
const secretLabel = byId('secret-label');
const rememberTick = byId('remember');
const clearButton = byId('clear');
const fileInput = byId('video-file');
const lengthVideo = byId('length-video');
const status = byId('status');
const sampleSelect = byId('sample');
const trySampleButton = byId('try-sample');

export const player = createPlayer(byId('player'));

let presets = [];
let state = loadCredentials(sessionStorage, localStorage);
let videoUrl = null;
let lastDuration = null; // seconds once metadata arrives; NaN when unreadable

function setStatus(message, lengthCheck) {
  status.textContent = message;
  if (lengthCheck) status.dataset.lengthCheck = lengthCheck;
  else delete status.dataset.lengthCheck;
}

// The cap follows the credential the visitor could actually send: a preset
// with no secret gets the stricter demo cap, as on the service.
function currentType() {
  return credentialHeaders(state, presets) ? credentialType(state.presetId, presets) : null;
}

function recheckLength() {
  if (lastDuration === null) return;
  const result = precheckDuration(lastDuration, fileInput.files?.[0]?.size, currentType());
  setStatus(result.message, result.ok ? 'ok' : 'refused');
}

function syncSecretLabel() {
  const preset = presetFor(state.presetId, presets);
  secretLabel.textContent = preset?.credential === 'model_key' ? `Your ${preset.label} key` : 'Demo code';
}

function save() {
  saveCredentials(state, sessionStorage, localStorage);
}

// A secret belongs to one preset: a key typed for one provider must never be
// sent to another, and a demo code must never become a model key. Wipe it
// wherever the selected preset id changes.
function clearSecret() {
  clearCredentials(sessionStorage, localStorage);
  state.secret = '';
  secretInput.value = '';
}

function fillLanguages() {
  const entries = Object.entries(LANGUAGES).sort((a, b) => a[1].localeCompare(b[1]));
  const language = byId('language');
  const translateTo = byId('translate-to');
  language.append(new Option('Detect automatically', ''));
  translateTo.append(new Option('No translation', ''));
  for (const [code, name] of entries) {
    language.append(new Option(name, code));
    translateTo.append(new Option(name, code));
  }
}

async function loadPresets() {
  let response;
  try {
    response = await fetch('/v1/presets');
    if (!response.ok) throw new Error(`status ${response.status}`);
    presets = (await response.json()).presets ?? [];
  } catch {
    setStatus('The preset list could not be loaded. Please reload the page.');
    return;
  }
  for (const preset of presets) presetSelect.append(new Option(preset.label, preset.id));
  if (!presets.some((preset) => preset.id === state.presetId)) {
    state.presetId = presetSelect.value;
    clearSecret();
  }
  presetSelect.value = state.presetId;
  syncSecretLabel();
  recheckLength();
}

// Clear and a preset change drop the credential a run in flight was sent
// with, so they drop the run too, silently; typing in the field does not. A
// finished run's results stay.
presetSelect.addEventListener('change', () => {
  run.abort();
  clearSecret(); // a change event only fires when the selection differs
  state.presetId = presetSelect.value;
  save();
  syncSecretLabel();
  recheckLength();
});

secretInput.addEventListener('input', () => {
  // Property only: the secret never becomes an attribute or DOM text.
  state.secret = secretInput.value;
  save();
  recheckLength();
});

rememberTick.addEventListener('change', () => {
  state.remember = rememberTick.checked;
  save();
});

clearButton.addEventListener('click', () => {
  run.abort();
  clearSecret();
  state.remember = false;
  rememberTick.checked = false;
  recheckLength();
});

fileInput.addEventListener('change', () => {
  const file = fileInput.files?.[0];
  run.reset(); // a run for the old video must not caption the new one
  if (videoUrl) {
    URL.revokeObjectURL(videoUrl);
    videoUrl = null;
  }
  player.load(file ?? null);
  if (!file) {
    lastDuration = null;
    lengthVideo.removeAttribute('src');
    setStatus('');
    return;
  }
  lastDuration = null;
  setStatus('Reading the length of the video…');
  videoUrl = URL.createObjectURL(file);
  lengthVideo.src = videoUrl;
});

// A sample goes into the file input as if picked, so the change handler
// above, the length check and the run treat it exactly like a picked file.
trySampleButton.addEventListener('click', async () => {
  trySampleButton.disabled = true;
  try {
    const file = await loadSample(SAMPLES[sampleSelect.selectedIndex]);
    const list = new DataTransfer();
    list.items.add(file);
    fileInput.files = list.files;
    fileInput.dispatchEvent(new Event('change', { bubbles: true }));
  } catch {
    setStatus('The sample could not be loaded. Please try again.');
  } finally {
    trySampleButton.disabled = false;
  }
});

lengthVideo.addEventListener('loadedmetadata', () => {
  lastDuration = lengthVideo.duration;
  recheckLength();
});

lengthVideo.addEventListener('error', () => {
  if (!fileInput.files?.length) return;
  lastDuration = NaN; // refused with the plain unreadable message
  recheckLength();
});

// The run hands the service's answer to player.setCaptions, the downloads and
// the step view.
export const run = createRun({
  container: byId('run'),
  player,
  steps: createSteps(byId('steps')),
  setStatus,
  getInput: () => ({
    file: fileInput.files?.[0] ?? null,
    duration: lastDuration,
    credentialType: currentType(),
    headers: credentialHeaders(state, presets),
    language: byId('language').value,
    translateTo: byId('translate-to').value,
  }),
});

fillLanguages();
for (const sample of SAMPLES) sampleSelect.append(new Option(sample.label, sample.file));
// Restore the saved credential through properties, never attributes.
secretInput.value = state.secret;
rememberTick.checked = state.remember;
loadPresets();