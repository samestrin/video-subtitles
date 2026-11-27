import { describe, expect, it } from 'vitest';
import { fixtureNames, loadFixture } from '../helpers/fixtures.js';
import { parseSrt, parseVtt } from '../helpers/subtitles.js';

const answers = fixtureNames()
  .map(loadFixture)
  .filter((f) => f.kind === 'subtitles');

describe('the SRT and VTT readers the download tests use', () => {
  it('read every recorded answer back to its own cues', () => {
    expect(answers.length).toBeGreaterThan(0);
    for (const { body } of answers) {
      expect(parseSrt(body.srt)).toEqual(body.cues);
      expect(parseVtt(body.vtt)).toEqual(body.cues);
      if (body.translation) {
        expect(parseSrt(body.translated_srt)).toEqual(body.translation.cues);
        expect(parseVtt(body.translated_vtt)).toEqual(body.translation.cues);
      }
    }
  });

  it('read CRLF files and VTT cue settings', () => {
    expect(parseSrt('1\r\n00:00:01,000 --> 00:00:02,500\r\nHi\r\n')).toEqual([{ start: 1, end: 2.5, text: 'Hi' }]);
    expect(parseVtt('WEBVTT\n\n00:00:01.000 --> 00:00:02.000 align:start\nHi\n')).toEqual([
      { start: 1, end: 2, text: 'Hi' },
    ]);
  });

  const { body } = loadFixture('fr-translated-en.json');
  for (const [what, parse, text] of [
    ['an empty SRT', parseSrt, ''],
    ['a VTT given as SRT', parseSrt, body.vtt],
    ['an SRT given as VTT', parseVtt, body.srt],
    ['a VTT with no header', parseVtt, body.vtt.replace('WEBVTT', '')],
    ['a VTT with only a header', parseVtt, 'WEBVTT\n'],
    ['an SRT numbered out of order', parseSrt, body.srt.replace('\n2\n', '\n3\n')],
    ['a cue that ends before it starts', parseSrt, '1\n00:00:02,000 --> 00:00:01,000\nHi\n'],
    ['a cue with no text', parseSrt, '1\n00:00:01,000 --> 00:00:02,000\n'],
    ['a JSON error body', parseVtt, JSON.stringify(loadFixture('error-stt-failed.json').body)],
    ['an HTML page', parseSrt, '<html><body>Not found</body></html>'],
  ]) {
    it(`refuse ${what}`, () => {
      expect(() => parse(text)).toThrow();
    });
  }
});
