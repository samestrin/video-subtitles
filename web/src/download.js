// SRT and VTT downloads from a POST /v1/subtitles answer. The file names come
// from the visitor's video name, which is anything the file system allowed on
// their machine, so it is cut down to one safe name part before use.
import { languageLabel, translatedLanguage } from './player.js';

const FALLBACK = 'subtitles';
const MAX_LENGTH = 100;

// C0 and C1 controls, and the bidi overrides and isolates that can make a
// name read differently from what it is ("clip‮gnp.exe").
const INVISIBLE = /[\u0000-\u001f\u007f-\u009f‎‏‪-‮⁦-⁩]/g;
// Characters Windows refuses in a file name.
const REFUSED = /[<>:"|?*]/g;
const RESERVED = /^(con|prn|aux|nul|com[0-9]|lpt[0-9])$/i;

/**
 * The video's name as one safe file name part, without its extension:
 * no path, no control characters, no leading dot, at most 100 characters.
 * "subtitles" when nothing is left.
 */
export function baseName(videoName) {
  let name = String(videoName ?? '').replace(INVISIBLE, '');
  name = name.split(/[/\\]/).pop();
  name = name.replace(/\.[^.\s]{1,8}$/, '');
  name = name.replace(REFUSED, '_');
  name = name.replace(/^[.\s]+/, '').replace(/[.\s]+$/, '');
  name = name.slice(0, MAX_LENGTH).replace(/[.\s]+$/, '');
  if (!name) return FALLBACK;
  return RESERVED.test(name) ? `_${name}` : name;
}

// A language code is only used when it looks like one; the response is not
// trusted to name a path.
const LANGUAGE = /^[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})?$/;

/** "<video>.<language>.<srt|vtt>", or "<video>.<srt|vtt>" for an odd language code. */
export function fileName(videoName, language, format) {
  const base = baseName(videoName);
  return LANGUAGE.test(String(language ?? '')) ? `${base}.${language}.${format}` : `${base}.${format}`;
}

const TYPES = { srt: 'application/x-subrip', vtt: 'text/vtt' };

/**
 * The downloads one answer offers: SRT and VTT in the original language, and
 * in the translated one when the answer has it.
 *
 * @param options.translateTo the translate_to the run sent, for an answer
 *   that does not name its translation's language
 * @returns {{label: string, name: string, type: string, text: string}[]}
 */
export function downloadsFor(response, videoName, { translateTo = '' } = {}) {
  const sets = [{ language: response.language, srt: response.srt, vtt: response.vtt }];
  if (response.translated_srt && response.translated_vtt) {
    sets.push({ language: translatedLanguage(response, translateTo), srt: response.translated_srt, vtt: response.translated_vtt });
  }
  return sets.flatMap(({ language, srt, vtt }) =>
    [
      ['srt', srt],
      ['vtt', vtt],
    ].map(([format, text]) => ({
      label: `${language ? languageLabel(language) : 'Translated'} ${format.toUpperCase()}`,
      name: fileName(videoName, language, format),
      type: TYPES[format],
      text,
    })),
  );
}

// How long the Blob URL outlives the click. Revoked at once, a browser may not
// have started reading it yet, and the download fails.
const REVOKE_AFTER_MS = 10_000;

/** Save `text` as a file named `name`, through a Blob URL that is revoked after. */
export function saveFile({ name, type, text }) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.hidden = true;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), REVOKE_AFTER_MS);
}
