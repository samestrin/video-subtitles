// The player: one <video> playing the visitor's file from an object URL (it is
// never read into a request), two <track kind="subtitles"> fed from Blob URLs
// of the service's VTT, and a native radio group (Off / original / translated)
// that sets textTracks[i].mode to showing or disabled. No overlay: captions
// follow the native timeline, seeking and fullscreen.
import { LANGUAGES } from './languages.js';

export const NOT_ASKED_MESSAGE = 'No translation was asked for.';
export const NOT_RETURNED_MESSAGE = 'The service returned no translation.';

export function languageLabel(code) {
  const name = Object.hasOwn(LANGUAGES, code) ? LANGUAGES[code] : null;
  return name ? name.charAt(0).toUpperCase() + name.slice(1) : String(code);
}

/**
 * The language of the answer's translation: its own, else the translate_to
 * the run sent; null when neither is known. The player and the downloads both
 * use this, so they never disagree.
 */
export function translatedLanguage(response, translateTo) {
  return response.translation?.language || translateTo || null;
}

/**
 * Why the translated option is off for this response, or null when it is on.
 *
 * @param response a POST /v1/subtitles answer
 * @param translateTo the translate_to the run sent ('' or null when none)
 * @returns {string|null} one line of plain text
 */
export function translationReason(response, translateTo) {
  if (!translateTo) return NOT_ASKED_MESSAGE;
  if (response.translation_error) {
    return `Translation unavailable: ${String(response.translation_error).replace(/\s+/g, ' ').trim()}`;
  }
  if (!response.translated_vtt) return NOT_RETURNED_MESSAGE;
  return null;
}

const OPTIONS = [
  { value: 'off', label: () => 'Off' },
  { value: 'original', label: (langs) => `Original (${languageLabel(langs.original)})` },
  { value: 'translated', label: (langs) => (langs.translated ? `Translated (${languageLabel(langs.translated)})` : 'Translated') },
];

/**
 * Build the player inside `container`.
 *
 * @returns {{video: HTMLVideoElement, load(file: File|null): void, clearCaptions(): void,
 *   setCaptions(response: object, options: {translateTo?: string}): void}}
 */
export function createPlayer(container) {
  const video = document.createElement('video');
  video.controls = true;
  video.preload = 'metadata';
  video.playsInline = true;

  const fieldset = document.createElement('fieldset');
  fieldset.hidden = true;
  const legend = document.createElement('legend');
  legend.textContent = 'Captions';
  fieldset.append(legend);

  const reason = document.createElement('p');
  reason.id = 'captions-reason';
  reason.hidden = true;

  const radios = {};
  const labels = {};
  for (const option of OPTIONS) {
    const input = document.createElement('input');
    input.type = 'radio';
    input.name = 'captions';
    input.value = option.value;
    input.id = `captions-${option.value}`;
    const label = document.createElement('label');
    label.className = 'tick';
    label.htmlFor = input.id;
    const text = document.createElement('span');
    label.append(input, text);
    fieldset.append(label);
    radios[option.value] = input;
    labels[option.value] = text;
  }
  fieldset.append(reason);
  container.append(video, fieldset);

  let videoUrl = null;
  let trackUrls = [];
  let tracks = {}; // option value -> TextTrack

  function apply() {
    const chosen = Object.values(radios).find((r) => r.checked)?.value ?? 'off';
    for (const [value, track] of Object.entries(tracks)) {
      track.mode = value === chosen ? 'showing' : 'disabled';
    }
  }

  function dropCaptions() {
    for (const el of video.querySelectorAll('track')) el.remove();
    for (const url of trackUrls) URL.revokeObjectURL(url);
    trackUrls = [];
    tracks = {};
    fieldset.hidden = true;
  }

  function addTrack(vtt, srclang) {
    const url = URL.createObjectURL(new Blob([vtt], { type: 'text/vtt' }));
    trackUrls.push(url);
    const el = document.createElement('track');
    el.kind = 'subtitles';
    el.srclang = srclang;
    el.label = languageLabel(srclang);
    el.src = url;
    video.append(el);
    return el.track;
  }

  for (const input of Object.values(radios)) input.addEventListener('change', apply);
  // The browser may switch a track on by itself (Chromium's automatic track
  // selection does, as tracks load); the switch stays the one source of truth.
  video.textTracks.addEventListener('change', apply);

  return {
    video,

    // Play the visitor's own file. The object URL stays in this page.
    load(file) {
      dropCaptions();
      if (videoUrl) URL.revokeObjectURL(videoUrl);
      videoUrl = null;
      if (!file) {
        video.removeAttribute('src');
        video.load();
        return;
      }
      videoUrl = URL.createObjectURL(file);
      video.src = videoUrl;
    },

    // Back to no captions, keeping the video (a new run is starting).
    clearCaptions() {
      dropCaptions();
    },

    // Captions from a POST /v1/subtitles answer; on in the original language.
    setCaptions(response, { translateTo = '' } = {}) {
      dropCaptions();
      const why = translationReason(response, translateTo);
      tracks.original = addTrack(response.vtt, response.language);
      const translated = why ? null : translatedLanguage(response, translateTo);
      if (!why) tracks.translated = addTrack(response.translated_vtt, translated);

      const langs = { original: response.language, translated };
      for (const option of OPTIONS) labels[option.value].textContent = option.label(langs);
      radios.translated.disabled = Boolean(why);
      if (why) radios.translated.setAttribute('aria-describedby', reason.id);
      else radios.translated.removeAttribute('aria-describedby');
      reason.textContent = why ?? '';
      reason.hidden = !why;
      radios.original.checked = true;
      fieldset.hidden = false;
      apply();
    },
  };
}
