// The run: from the chosen video to captions and downloads. The length check
// first, then the sound track is extracted here in the browser (src/audio.js),
// sent as FLAC to POST /v1/subtitles with the credential headers, and the
// answer goes to the player, the step view and the download buttons. Progress and every
// error are plain sentences in the page's aria-live status.
//
// A run can end three ways before its answer: the service errors, it does not
// answer within 200 s, or the visitor presses Cancel. In each the request is
// aborted, and every step checks it still belongs to the current run, so a
// late answer never lands on a page that has moved on. Cancel also stops the
// extraction; the one part of it that cannot be stopped (Web Audio's decode)
// keeps Make subtitles off until it ends, so two never run at once.
import { AudioError, extractAudio } from './audio.js';
import { downloadsFor, saveFile } from './download.js';
import { checkDuration, precheckDuration } from './limits.js';

// Longer than the service's own worst case (120 s speech-to-text, then the
// translation), so the page gives up only when the service has.
export const DEADLINE_MS = 200_000;

export const MESSAGES = {
  noFile: 'Choose a video first.',
  noCredential: 'Enter a demo code or your own key first.',
  lengthPending: 'The length of the video is still being read. Try again in a moment.',
  waiting: 'Waiting for the subtitles…',
  ready: 'Subtitles ready.',
  stopped: 'Stopped waiting.',
  timeout: `The service did not answer within ${DEADLINE_MS / 1000} seconds, so the page stopped waiting. Please try again.`,
  unreachable: 'The service could not be reached. Check your connection and try again.',
  badAnswer: 'The service sent an answer the page could not read. Please try again.',
  failed: (status) => `The service could not make the subtitles (error ${status}). Please try again.`,
  unexpected: 'Something went wrong on this page. Please try again.',
};

// The error codes docs/api.md lists. Only an answer with one of these and a
// short string message is the service's own wording; anything else (a proxy's
// page, a provider's JSON) gets the fixed message, so no upstream body shows.
export const SERVICE_ERRORS = new Set([
  'bad_request',
  'ambiguous_credentials',
  'missing_preset',
  'unknown_preset',
  'unsupported_language',
  'missing_credentials',
  'demo_code_used_up',
  'audio_too_large',
  'audio_too_long',
  'audio_unreadable',
  'missing_audio',
  'internal_error',
  'stt_failed',
  'demo_unavailable',
  'stt_timeout',
  'too_many_jobs',
]);

const MAX_MESSAGE = 300;

export class RunError extends Error {
  constructor(code, message) {
    super(message);
    this.name = 'RunError';
    this.code = code;
  }
}

/** The one line to show for a non-200 answer with this status and parsed body. */
export function serviceErrorMessage(status, body) {
  const known = body && typeof body === 'object' && SERVICE_ERRORS.has(body.error);
  if (!known || typeof body.message !== 'string' || body.message.length > MAX_MESSAGE) return MESSAGES.failed(status);
  return body.message.replace(/\s+/g, ' ').trim() || MESSAGES.failed(status);
}

function isSubtitles(body) {
  return (
    body !== null &&
    typeof body === 'object' &&
    typeof body.language === 'string' &&
    body.language !== '' &&
    typeof body.srt === 'string' &&
    typeof body.vtt === 'string'
  );
}

/**
 * POST the audio to /v1/subtitles and return the parsed answer.
 *
 * @param options.signal aborts the request: the visitor's Cancel
 * @param options.deadlineMs stop waiting after this long (the whole answer,
 *   body included)
 * @throws RunError with a plain message: stopped, timeout, unreachable,
 *   service or bad-answer
 */
export async function requestSubtitles({
  audio,
  headers,
  language = '',
  translateTo = '',
  signal,
  deadlineMs = DEADLINE_MS,
  fetch = globalThis.fetch,
}) {
  if (signal?.aborted) throw new RunError('stopped', MESSAGES.stopped);
  const form = new FormData();
  form.append('audio', audio, 'audio.flac');
  if (language) form.append('language', language);
  if (translateTo) form.append('translate_to', translateTo);

  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, deadlineMs);
  const stop = () => controller.abort();
  signal?.addEventListener('abort', stop);

  const ended = () => {
    if (timedOut) return new RunError('timeout', MESSAGES.timeout);
    if (signal?.aborted) return new RunError('stopped', MESSAGES.stopped);
    return null;
  };

  try {
    let response;
    try {
      response = await fetch('/v1/subtitles', { method: 'POST', headers, body: form, signal: controller.signal });
    } catch {
      throw ended() ?? new RunError('unreachable', MESSAGES.unreachable);
    }
    let body;
    try {
      body = await response.json();
    } catch {
      body = undefined;
    }
    const end = ended();
    if (end) throw end;
    if (!response.ok) throw new RunError('service', serviceErrorMessage(response.status, body));
    if (!isSubtitles(body)) throw new RunError('bad-answer', MESSAGES.badAnswer);
    return body;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', stop);
  }
}

const percent = (fraction) => `${Math.round(fraction * 100)}%`;

function progressMessage({ stage, fraction }) {
  const what = stage === 'decode' ? 'Reading the sound track' : 'Compressing the sound track';
  return `${what}… ${percent(fraction)}`;
}

function button(text, id) {
  const el = document.createElement('button');
  el.type = 'button';
  if (id) el.id = id;
  el.textContent = text;
  return el;
}

/**
 * Build the run controls inside `container`.
 *
 * @param options.getInput () => {file, duration, credentialType, headers,
 *   language, translateTo}: what the page has chosen right now
 * @param options.setStatus (message) => void: the page's aria-live status
 * @param options.player the player from src/player.js
 * @param options.steps the step view from src/steps.js, given each answer's
 *   `stages`
 * @param options.onResult called with each answer that reaches the page
 * @returns {{deadlineMs: number, abort(): void, reset(): void}} both drop any
 *   run in flight, silently; abort keeps a finished run's results (the
 *   credential changed), reset drops them too (a new video was chosen)
 */
export function createRun({
  container,
  getInput,
  setStatus,
  player,
  steps = { show() {}, clear() {} },
  onResult = () => {},
  extract = extractAudio,
}) {
  const startButton = button('Make subtitles', 'run-start');
  const cancelButton = button('Cancel', 'run-cancel');
  cancelButton.hidden = true;

  const downloads = document.createElement('div');
  downloads.id = 'downloads';
  downloads.hidden = true;
  const heading = document.createElement('h2');
  heading.textContent = 'Download subtitles';
  const list = document.createElement('div');
  list.className = 'download-list';
  downloads.append(heading, list);

  container.append(startButton, cancelButton, downloads);

  // The run in flight: its id and its Cancel. A step whose id is no longer
  // current belongs to a run that was stopped, and does nothing.
  let current = 0;
  let cancel = null;
  // Extractions not yet ended, a stopped one included: Start waits for them.
  let extracting = 0;

  const api = { deadlineMs: DEADLINE_MS, abort: stop, reset };

  function idle() {
    cancel = null;
    startButton.disabled = extracting > 0;
    cancelButton.hidden = true;
  }

  function clearResults() {
    list.replaceChildren();
    downloads.hidden = true;
    steps.clear();
  }

  function stop() {
    current += 1;
    cancel?.abort();
    idle();
  }

  function reset() {
    stop();
    clearResults();
  }

  function showDownloads(response, videoName, translateTo) {
    for (const item of downloadsFor(response, videoName, { translateTo })) {
      const el = button(`Download ${item.label}`);
      el.addEventListener('click', () => saveFile(item));
      list.append(el);
    }
    downloads.hidden = false;
  }

  async function start() {
    const input = getInput();
    if (!input.file) return setStatus(MESSAGES.noFile);
    if (!input.headers) return setStatus(MESSAGES.noCredential);
    if (input.duration === null) return setStatus(MESSAGES.lengthPending);
    const length = precheckDuration(input.duration, input.file.size, input.credentialType);
    if (!length.ok) return setStatus(length.message, 'refused');

    if (extracting > 0) return;
    stop();
    clearResults();
    player.clearCaptions();
    const id = current;
    const controller = new AbortController();
    cancel = controller;
    const live = () => id === current;
    startButton.disabled = true;
    cancelButton.hidden = false;

    try {
      extracting += 1;
      let audio;
      try {
        audio = await extract(input.file, {
          signal: controller.signal,
          onProgress: (progress) => live() && setStatus(progressMessage(progress)),
        });
      } finally {
        extracting -= 1;
        if (!cancel) idle();
      }
      if (!live()) return;
      // The decoded sound is the length the service will measure; check it too.
      const decoded = checkDuration(audio.duration, input.credentialType);
      if (!decoded.ok) {
        setStatus(decoded.message, 'refused');
        return;
      }
      setStatus(MESSAGES.waiting);
      const response = await requestSubtitles({
        audio: audio.blob,
        headers: input.headers,
        language: input.language,
        translateTo: input.translateTo,
        signal: controller.signal,
        deadlineMs: api.deadlineMs,
      });
      if (!live()) return;
      player.setCaptions(response, { translateTo: input.translateTo });
      showDownloads(response, input.file.name, input.translateTo);
      steps.show(response.stages);
      onResult(response);
      setStatus(MESSAGES.ready);
    } catch (error) {
      if (!live()) return;
      if (error instanceof RunError || error instanceof AudioError) setStatus(error.message);
      else setStatus(MESSAGES.unexpected);
    } finally {
      if (live()) idle();
    }
  }

  startButton.addEventListener('click', start);
  cancelButton.addEventListener('click', () => {
    if (!cancel) return;
    stop();
    setStatus(MESSAGES.stopped);
  });

  return api;
}
