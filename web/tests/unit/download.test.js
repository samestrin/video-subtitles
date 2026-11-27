import { describe, expect, it } from 'vitest';
import { baseName, downloadsFor, fileName } from '../../src/download.js';
import { loadFixture } from '../helpers/fixtures.js';

describe('baseName', () => {
  it('keeps a plain video name without its extension', () => {
    expect(baseName('holiday clip.mp4')).toBe('holiday clip');
    expect(baseName('Vidéo de Noël.webm')).toBe('Vidéo de Noël');
    expect(baseName('a.b.c.mov')).toBe('a.b.c');
  });

  it('drops every path part, so ../ cannot climb out of the downloads folder', () => {
    expect(baseName('../../etc/passwd.mp4')).toBe('passwd');
    expect(baseName('..\\..\\Windows\\system.webm')).toBe('system');
    expect(baseName('../')).toBe('subtitles');
    expect(baseName('..')).toBe('subtitles');
    expect(baseName('....mp4')).toBe('subtitles');
  });

  it('removes control characters, bidi overrides and characters a file system refuses', () => {
    expect(baseName('ab\u0000c\nd\re\u001f\u007f\u0085f.mp4')).toBe('abcdef');
    expect(baseName('clip‮gnp.exe.mp4')).toBe('clipgnp.exe');
    expect(baseName('a:b*c?d"e<f>g|h.mp4')).toBe('a_b_c_d_e_f_g_h');
  });

  it('never starts with a dot or ends with a dot or space', () => {
    expect(baseName('.hidden.mp4')).toBe('hidden');
    expect(baseName(' . name . .mp4')).toBe('name');
  });

  it('prefixes a reserved Windows device name', () => {
    expect(baseName('CON.mp4')).toBe('_CON');
    expect(baseName('lpt1.webm')).toBe('_lpt1');
    expect(baseName('console.mp4')).toBe('console');
  });

  it('caps the length and falls back when nothing is left', () => {
    expect(baseName(`${'x'.repeat(500)}.mp4`)).toHaveLength(100);
    expect(baseName('')).toBe('subtitles');
    expect(baseName(undefined)).toBe('subtitles');
    expect(baseName('\u0000\u0001')).toBe('subtitles');
  });
});

describe('fileName', () => {
  it('is the base name, the language and the format', () => {
    expect(fileName('holiday.mp4', 'fr', 'srt')).toBe('holiday.fr.srt');
    expect(fileName('../x\u0000y.mp4', 'en', 'vtt')).toBe('xy.en.vtt');
  });

  it('never trusts the language code from the response as a path part', () => {
    expect(fileName('a.mp4', '../../x', 'srt')).toBe('a.srt');
    expect(fileName('a.mp4', 'pt-BR', 'vtt')).toBe('a.pt-BR.vtt');
    expect(fileName('a.mp4', null, 'vtt')).toBe('a.vtt');
  });
});

describe('downloadsFor', () => {
  it('offers SRT and VTT for both languages when there is a translation', () => {
    const body = loadFixture('fr-translated-en.json').body;
    const list = downloadsFor(body, 'clip.webm');
    expect(list.map((d) => [d.label, d.name, d.type])).toEqual([
      ['French SRT', 'clip.fr.srt', 'application/x-subrip'],
      ['French VTT', 'clip.fr.vtt', 'text/vtt'],
      ['English SRT', 'clip.en.srt', 'application/x-subrip'],
      ['English VTT', 'clip.en.vtt', 'text/vtt'],
    ]);
    expect(list.map((d) => d.text)).toEqual([body.srt, body.vtt, body.translated_srt, body.translated_vtt]);
  });

  it('offers only the original language without a translation', () => {
    for (const name of ['fr-original-only.json', 'fr-translation-failed.json']) {
      const list = downloadsFor(loadFixture(name).body, 'clip.webm');
      expect(list.map((d) => d.name)).toEqual(['clip.fr.srt', 'clip.fr.vtt']);
    }
  });
});
