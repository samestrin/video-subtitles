// The FLAC encoder the worker runs (src/flac-encode.js), here in Node with the
// same libflac.js build the page serves.
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { beforeAll, describe as group, expect, test } from 'vitest';
import { MAX_ENCODED_BYTES, SAMPLE_RATE } from '../../src/audio.js';
import { describe, synthSpeech } from '../helpers/speech.js';
import '../../src/flac-encode.js';

const { encodeFlac } = globalThis;
let Flac;

beforeAll(async () => {
  // libflac.js fetches its .wasm whenever fetch() exists, which in Node fails
  // on a file path; without fetch it reads the file from disk.
  const { fetch } = globalThis;
  delete globalThis.fetch;
  try {
    Flac = createRequire(import.meta.url)('libflacjs/dist/libflac.min.wasm.js');
  } finally {
    globalThis.fetch = fetch;
  }
  if (!Flac.isReady()) await new Promise((ready) => (Flac.onready = ready));
});

// STREAMINFO is the first metadata block, right after the "fLaC" marker.
function streamInfo(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const packed = view.getBigUint64(18);
  return {
    marker: new TextDecoder().decode(bytes.subarray(0, 4)),
    blockType: bytes[4] & 0x7f,
    sampleRate: Number(packed >> 44n),
    channels: Number((packed >> 41n) & 0x7n) + 1,
    bitsPerSample: Number((packed >> 36n) & 0x1fn) + 1,
    totalSamples: Number(packed & 0xfffffffffn),
    md5: Buffer.from(bytes.subarray(26, 42)).toString('hex'),
  };
}

// The 16-bit little-endian PCM the encoder should have been given.
function pcmMd5(samples) {
  const pcm = Buffer.alloc(samples.length * 2);
  samples.forEach((x, i) => pcm.writeInt16LE(Math.round(Math.max(-1, Math.min(1, x)) * 32767), i * 2));
  return createHash('md5').update(pcm).digest('hex');
}

test('10 s of 16 kHz mono becomes a FLAC stream whose header gives its exact length', () => {
  const samples = synthSpeech({ seconds: 10, seed: 7 });
  const progress = [];
  const bytes = encodeFlac(Flac, samples, SAMPLE_RATE, (fraction) => progress.push(fraction));

  expect(streamInfo(bytes)).toEqual({
    marker: 'fLaC',
    blockType: 0,
    sampleRate: 16000,
    channels: 1,
    bitsPerSample: 16,
    totalSamples: 160000,
    md5: pcmMd5(samples),
  });
  expect(progress.at(-1)).toBe(1);
  expect(progress).toEqual([...progress].sort((a, b) => a - b));
});

test('samples outside -1..1 are clipped, not wrapped', () => {
  const samples = new Float32Array([0, 1.5, -1.5, 1, -1, 0.5]);
  const bytes = encodeFlac(Flac, samples, SAMPLE_RATE, () => {});
  expect(streamInfo(bytes).md5).toBe(pcmMd5(samples));
});

test('no samples at all is refused', () => {
  expect(() => encodeFlac(Flac, new Float32Array(0), SAMPLE_RATE, () => {})).toThrow(/no samples/);
});

group('15 minutes of generated speech', () => {
  const samples = synthSpeech({ seconds: 15 * 60, seed: 2026 });

  test('is speech-shaped: mostly sound, with pauses, voiced and hiss-like parts', () => {
    expect(samples.length).toBe(15 * 60 * SAMPLE_RATE);
    const shape = describe(samples);
    expect(shape.activeShare).toBeGreaterThan(0.4);
    expect(shape.activeShare).toBeLessThan(0.9);
    expect(shape.pauses).toBeGreaterThan(100);
    expect(shape.voicedFrames).toBeGreaterThan(10000);
    expect(shape.hissFrames).toBeGreaterThan(2000);
  });

  test(`encodes to at most ${MAX_ENCODED_BYTES} bytes`, { timeout: 60_000 }, () => {
    const bytes = encodeFlac(Flac, samples, SAMPLE_RATE, () => {});
    expect(streamInfo(bytes).totalSamples).toBe(samples.length);
    expect(bytes.byteLength).toBeLessThanOrEqual(MAX_ENCODED_BYTES);
    // Uncompressed it would not fit: this is the case the encoder is for.
    expect(samples.length * 2).toBeGreaterThan(MAX_ENCODED_BYTES);
  });
});
