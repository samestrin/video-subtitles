// The length check: both sides of each cap, and a plain refusal for a
// duration that could not be read. Mirrors video_subtitles_service/limits.py duration_cap_for.
import { describe, expect, test } from 'vitest';
import {
  DEMO_DURATION_CAP,
  KEY_DURATION_CAP,
  UNREADABLE_MESSAGE,
  capFor,
  checkDuration,
  precheckDuration,
} from '../../src/limits.js';
import { MAX_SOURCE_BYTES } from '../../src/audio.js';

describe('capFor', () => {
  test('180 s for a demo code, 900 s for a visitor key', () => {
    expect(DEMO_DURATION_CAP).toBe(180);
    expect(KEY_DURATION_CAP).toBe(900);
    expect(capFor('demo_code')).toBe(180);
    expect(capFor('model_key')).toBe(900);
  });

  test('no credential gets the stricter demo cap, as on the service', () => {
    expect(capFor(null)).toBe(180);
    expect(capFor(undefined)).toBe(180);
    expect(capFor('something-else')).toBe(180);
  });
});

describe('both sides of the demo cap', () => {
  test.each([
    [179, true],
    [180, true],
    [181, false],
  ])('%i s with a demo code: ok=%s', (duration, ok) => {
    const result = checkDuration(duration, 'demo_code');
    expect(result.ok).toBe(ok);
    expect(result.cap).toBe(180);
    expect(result.message).toContain(String(duration));
    expect(result.message).toContain('180');
  });
});

describe('both sides of the key cap', () => {
  test.each([
    [899, true],
    [900, true],
    [901, false],
  ])('%i s with a visitor key: ok=%s', (duration, ok) => {
    const result = checkDuration(duration, 'model_key');
    expect(result.ok).toBe(ok);
    expect(result.cap).toBe(900);
    expect(result.message).toContain(String(duration));
    expect(result.message).toContain('900');
  });
});

describe('the refusal is plain and names both numbers', () => {
  test('over the demo cap', () => {
    const result = checkDuration(181, 'demo_code');
    expect(result.message).toBe('This video is 181 s long, over the 180 s limit for a demo code.');
  });

  test('over the key cap', () => {
    const result = checkDuration(901, 'model_key');
    expect(result.message).toBe('This video is 901 s long, over the 900 s limit for your own key.');
  });

  test('a fractional duration is shown with one decimal', () => {
    const result = checkDuration(180.25, 'demo_code');
    expect(result.ok).toBe(false);
    expect(result.message).toContain('180.3');
    expect(result.message).toContain('180 s');
  });

  test('a duration just over the cap never displays as the cap itself', () => {
    const result = checkDuration(180.001, 'demo_code');
    expect(result.ok).toBe(false);
    expect(result.message).toBe('This video is 180.1 s long, over the 180 s limit for a demo code.');
    const key = checkDuration(900.0001, 'model_key');
    expect(key.message).toBe('This video is 900.1 s long, over the 900 s limit for your own key.');
  });

  test('no credential is refused at the demo cap', () => {
    expect(checkDuration(181, null).ok).toBe(false);
    expect(checkDuration(180, null).ok).toBe(true);
  });
});

describe('a duration that could not be read is refused with a plain message', () => {
  test.each([[0], [-1], [NaN], [Infinity], [-Infinity], [null], [undefined], ['180']])('%s', (duration) => {
    for (const type of ['demo_code', 'model_key', null]) {
      const result = checkDuration(duration, type);
      expect(result.ok).toBe(false);
      expect(result.message).toBe(UNREADABLE_MESSAGE);
    }
  });

  test('the message is plain, with no numbers to misread', () => {
    expect(UNREADABLE_MESSAGE).toBe('The length of this video could not be read. Please choose another file.');
  });
});
// Some playable WebM files (a MediaRecorder recording, a stream saved to disk)
// report Infinity until fully read. Within the source size guard the page
// lets them through to extraction, where the decoded length is checked.
describe('precheckDuration: the check on the <video> metadata, before decoding', () => {
  test('an Infinity length within the source size guard is let through to the decoded check', () => {
    for (const size of [1, 10_000_000, MAX_SOURCE_BYTES]) {
      for (const type of ['demo_code', 'model_key', null]) {
        const result = precheckDuration(Infinity, size, type);
        expect(result.ok).toBe(true);
        expect(result.cap).toBe(capFor(type));
        expect(result.message).toBe(`The length of this video will be checked once its sound is read (the limit is ${capFor(type)} s).`);
      }
    }
  });

  test('an Infinity length over the source size guard is refused as unreadable', () => {
    const result = precheckDuration(Infinity, MAX_SOURCE_BYTES + 1, 'demo_code');
    expect(result.ok).toBe(false);
    expect(result.message).toBe(UNREADABLE_MESSAGE);
  });

  test.each([[0], [-1], [NaN], [-Infinity], [null], [undefined], ['180'], ['Infinity']])(
    '%s is still refused, whatever the size',
    (duration) => {
      for (const type of ['demo_code', 'model_key', null]) {
        const result = precheckDuration(duration, 1000, type);
        expect(result.ok).toBe(false);
        expect(result.message).toBe(UNREADABLE_MESSAGE);
      }
    },
  );

  test('a finite length gets exactly the same answer as checkDuration', () => {
    for (const duration of [179, 180, 180.001, 181, 899, 900, 901]) {
      for (const type of ['demo_code', 'model_key', null]) {
        expect(precheckDuration(duration, 1000, type)).toEqual(checkDuration(duration, type));
      }
    }
  });

  test('an unknown size never lets an Infinity length through', () => {
    for (const size of [undefined, null, NaN, -1, '10']) {
      expect(precheckDuration(Infinity, size, 'demo_code').ok).toBe(false);
    }
  });
});
