// When the translated option is offered, and the one-line reason when not.
import { describe, expect, test } from 'vitest';
import {
  NOT_ASKED_MESSAGE,
  NOT_RETURNED_MESSAGE,
  languageLabel,
  translatedLanguage,
  translationReason,
} from '../../src/player.js';
import { loadFixture } from '../helpers/fixtures.js';

const translated = loadFixture('fr-translated-en.json').body;
const originalOnly = loadFixture('fr-original-only.json').body;
const failed = loadFixture('fr-translation-failed.json').body;

describe('translationReason', () => {
  test('null when a translation was asked for and came back', () => {
    expect(translationReason(translated, 'en')).toBeNull();
  });

  test('translate_to unset: no translation was asked for', () => {
    for (const unset of ['', null, undefined]) {
      expect(translationReason(originalOnly, unset)).toBe(NOT_ASKED_MESSAGE);
      // Unset wins even over a response that carries a translation.
      expect(translationReason(translated, unset)).toBe(NOT_ASKED_MESSAGE);
    }
  });

  test('translation_error set: the reason is the response\'s own message', () => {
    expect(failed.translation_error).toBe('translation_timeout');
    expect(translationReason(failed, 'en')).toBe('Translation unavailable: translation_timeout');
    expect(translationReason({ ...failed, translation_error: 'translation_failed' }, 'en')).toBe(
      'Translation unavailable: translation_failed',
    );
  });

  test('asked for, no error, but no translated VTT: a plain reason, never the option', () => {
    expect(translationReason(originalOnly, 'en')).toBe(NOT_RETURNED_MESSAGE);
  });

  test('every reason is one line', () => {
    const reasons = [
      translationReason(originalOnly, ''),
      translationReason(failed, 'en'),
      translationReason({ ...failed, translation_error: 'a\nb\r\nc' }, 'en'),
      translationReason(originalOnly, 'en'),
    ];
    for (const reason of reasons) expect(reason).not.toMatch(/[\r\n]/);
  });
});

describe('languageLabel', () => {
  test('a known code gets its capitalised name, an unknown one its code', () => {
    expect(languageLabel('fr')).toBe('French');
    expect(languageLabel('en')).toBe('English');
    expect(languageLabel('xx')).toBe('xx');
  });

  test('a code that is a name every object inherits is still just unknown', () => {
    for (const code of ['constructor', 'toString', 'hasOwnProperty', '__proto__']) {
      expect(languageLabel(code)).toBe(code);
    }
  });
});

describe('translatedLanguage', () => {
  test('the answer\'s own translation language, else the one the run asked for', () => {
    expect(translatedLanguage(translated, 'de')).toBe('en');
    expect(translatedLanguage({ ...translated, translation: null }, 'de')).toBe('de');
    expect(translatedLanguage({ ...translated, translation: undefined }, '')).toBeNull();
  });
});
