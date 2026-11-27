// The step view's rows: each of the service's seven stages once, in the
// order docs/api.md fixes, with counts and timings only; "not run" for a
// stage that did not run or whose data is missing, never an exception.
import { describe, expect, test } from 'vitest';
import { NOT_RUN, STAGES, stageRows } from '../../src/steps.js';
import { loadFixture } from '../helpers/fixtures.js';

const translated = loadFixture('fr-translated-en.json').body;
const originalOnly = loadFixture('fr-original-only.json').body;
const failed = loadFixture('fr-translation-failed.json').body;

const ORDER = [
  'audio_extracted',
  'transcribed',
  'speech_found',
  'cues_built',
  'lines_wrapped',
  'repetition_check',
  'translated',
];

describe('stageRows', () => {
  test('the stage list is the seven ids docs/api.md lists, in its order', () => {
    expect(STAGES.map((s) => s.id)).toEqual(ORDER);
  });

  test('a fixture response renders each stage once, in order, with counts and timings', () => {
    expect(stageRows(translated.stages)).toEqual([
      { id: 'audio_extracted', label: 'Audio extracted', detail: '12 ms' },
      { id: 'transcribed', label: 'Speech transcribed', detail: '14 words, 1.8 s' },
      { id: 'speech_found', label: 'Speech found', detail: '3 speech regions, 35 ms' },
      { id: 'cues_built', label: 'Cues built', detail: '3 cues, 0 ms' },
      { id: 'lines_wrapped', label: 'Lines wrapped', detail: '3 cues, 4 ms' },
      { id: 'repetition_check', label: 'Repetition check', detail: '0 repeats flagged, 1 ms' },
      { id: 'translated', label: 'Translated', detail: '2 chat calls, 2.2 s' },
    ]);
  });

  test('a skipped stage shows "not run"', () => {
    const rows = stageRows(originalOnly.stages);
    expect(rows.map((r) => r.id)).toEqual(ORDER);
    expect(rows.at(-1)).toEqual({ id: 'translated', label: 'Translated', detail: NOT_RUN });
    expect(NOT_RUN).toBe('not run');
  });

  test('one of a count is singular', () => {
    const rows = stageRows([{ id: 'cues_built', status: 'ran', count: 1, ms: 1 }]);
    expect(rows.find((r) => r.id === 'cues_built').detail).toBe('1 cue, 1 ms');
  });

  test('the order is the fixed one whatever order the response uses, and a repeated id shows once', () => {
    const shuffled = [...translated.stages].reverse();
    shuffled.push({ id: 'cues_built', status: 'ran', count: 99, ms: 99 });
    const rows = stageRows(shuffled);
    expect(rows.map((r) => r.id)).toEqual(ORDER);
    expect(rows.find((r) => r.id === 'cues_built').detail).toBe('3 cues, 0 ms');
  });

  test.each([
    ['undefined', undefined],
    ['null', null],
    ['an object', { audio_extracted: { status: 'ran', ms: 1 } }],
    ['a string', 'audio_extracted'],
    ['an empty list', []],
    ['a list of junk', [null, 1, 'x', [], {}]],
  ])('stages that are %s: every stage "not run", no throw', (_, stages) => {
    const rows = stageRows(stages);
    expect(rows.map((r) => r.id)).toEqual(ORDER);
    for (const row of rows) expect(row.detail).toBe(NOT_RUN);
  });

  test.each([
    ['no status', { id: 'cues_built', count: 3, ms: 4 }],
    ['an unknown status', { id: 'cues_built', status: 'done', count: 3, ms: 4 }],
    ['no ms', { id: 'cues_built', status: 'ran', count: 3 }],
    ['a null ms', { id: 'cues_built', status: 'ran', count: 3, ms: null }],
    ['a negative ms', { id: 'cues_built', status: 'ran', count: 3, ms: -1 }],
    ['a fractional ms', { id: 'cues_built', status: 'ran', count: 3, ms: 1.5 }],
    ['a string ms', { id: 'cues_built', status: 'ran', count: 3, ms: '4' }],
  ])('a stage with %s shows "not run"', (_, stage) => {
    expect(stageRows([stage]).find((r) => r.id === 'cues_built').detail).toBe(NOT_RUN);
  });

  test.each([
    ['missing', undefined],
    ['null', null],
    ['negative', -2],
    ['fractional', 2.5],
    ['a string', '3'],
  ])('a ran stage whose count is %s shows its time only', (_, count) => {
    expect(stageRows([{ id: 'cues_built', status: 'ran', count, ms: 4 }])[3].detail).toBe('4 ms');
  });

  test('no response text reaches the rows: not cue text, not unknown ids, not extra fields', () => {
    const cueText = [...translated.cues, ...translated.translation.cues].map((c) => c.text);
    const planted = [
      ...translated.stages.map((s) => ({ ...s, text: cueText[0], label: cueText[1] })),
      { id: cueText[2], status: 'ran', count: 1, ms: 1 },
    ];
    for (const stages of [translated.stages, originalOnly.stages, failed.stages, planted]) {
      const shown = stageRows(stages)
        .map((r) => `${r.label} ${r.detail}`)
        .join('\n');
      for (const text of cueText) {
        for (const line of text.split('\n')) expect(shown).not.toContain(line);
      }
    }
    // Every detail is numbers and fixed words only.
    for (const row of stageRows(translated.stages)) {
      expect(row.detail).toMatch(/^(not run|(\d+ [a-z ]+, )?\d+(\.\d)? m?s)$/);
    }
  });

  test('times of a second or more are in seconds with one decimal', () => {
    const at = (ms) => stageRows([{ id: 'audio_extracted', status: 'ran', ms }])[0].detail;
    expect(at(999)).toBe('999 ms');
    expect(at(1000)).toBe('1.0 s');
    expect(at(61_250)).toBe('61.3 s');
  });
});
