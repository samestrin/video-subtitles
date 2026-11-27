// The parts of src/audio.js that need no browser: the two byte guards, the
// plain messages, and the downmix. The decode paths run in tests/e2e/audio.spec.js.
import { expect, test, vi } from 'vitest';
import {
  AudioError,
  MAX_ENCODED_BYTES,
  MAX_SOURCE_BYTES,
  checkEncodedSize,
  checkSourceSize,
  downmix,
  encodeInWorker,
  extractAudio,
} from '../../src/audio.js';

test('the limits are the ones the plan names', () => {
  expect(MAX_SOURCE_BYTES).toBe(250_000_000);
  expect(MAX_ENCODED_BYTES).toBe(25_000_000);
});

test('a source of exactly 250,000,000 bytes passes; one byte more is refused with both sizes', () => {
  expect(() => checkSourceSize(250_000_000)).not.toThrow();
  const error = (() => {
    try {
      checkSourceSize(250_000_001);
    } catch (e) {
      return e;
    }
  })();
  expect(error).toBeInstanceOf(AudioError);
  expect(error.code).toBe('source-too-large');
  expect(error.message).toBe('This file is 250.1 MB. The page can read files up to 250 MB.');
});

test('a source over the limit is refused before anything is read or decoded', async () => {
  const file = { name: 'big.mp4', size: 250_000_001, arrayBuffer: vi.fn(), slice: vi.fn(), stream: vi.fn() };
  const decode = vi.fn();
  const loadFallback = vi.fn();
  await expect(extractAudio(file, { decode, loadFallback })).rejects.toMatchObject({ code: 'source-too-large' });
  expect(file.arrayBuffer).not.toHaveBeenCalled();
  expect(file.slice).not.toHaveBeenCalled();
  expect(file.stream).not.toHaveBeenCalled();
  expect(decode).not.toHaveBeenCalled();
  expect(loadFallback).not.toHaveBeenCalled();
});

test('encoded audio of exactly 25,000,000 bytes passes; one byte more is refused', () => {
  expect(() => checkEncodedSize(25_000_000)).not.toThrow();
  expect(() => checkEncodedSize(25_000_001)).toThrow(
    new AudioError(
      'encoded-too-large',
      'The sound track is 25.1 MB once compressed, over the 25 MB the speech service accepts. Try a shorter video.',
    ),
  );
});

test('stereo is averaged to mono; mono is copied, so the worker can take the samples without detaching the AudioBuffer', () => {
  const stereo = {
    numberOfChannels: 2,
    length: 3,
    getChannelData: (c) => (c === 0 ? new Float32Array([1, 0.5, -1]) : new Float32Array([0, 0.5, 1])),
  };
  expect(Array.from(downmix(stereo))).toEqual([0.5, 0.5, 0]);
  const left = new Float32Array([0.25, -0.25]);
  const mono = downmix({ numberOfChannels: 1, length: 2, getChannelData: () => left });
  expect(mono).not.toBe(left);
  expect(mono.buffer).not.toBe(left.buffer);
  expect(Array.from(mono)).toEqual([0.25, -0.25]);
});

test('Web Audio decoding to nothing is the no-audio message, and the fallback is not tried', async () => {
  const file = { name: 'a.webm', size: 10, arrayBuffer: async () => new ArrayBuffer(10) };
  const loadFallback = vi.fn();
  const decode = async () => new Float32Array(0);
  await expect(extractAudio(file, { decode, loadFallback })).rejects.toEqual(
    new AudioError('no-audio', 'This video has no sound track, so there are no words to make subtitles from.'),
  );
  expect(loadFallback).not.toHaveBeenCalled();
});

test('when Web Audio refuses the file, the fallback decodes it, and its errors come through unchanged', async () => {
  const file = { name: 'a.mp4', size: 10, arrayBuffer: async () => new ArrayBuffer(10) };
  const decode = async () => {
    throw new DOMException('Unable to decode audio data', 'EncodingError');
  };
  const noAudio = new AudioError('no-audio', 'x');
  const loadFallback = vi.fn(async () => ({
    decodeWithFfmpeg: async () => {
      throw noAudio;
    },
  }));
  await expect(extractAudio(file, { decode, loadFallback })).rejects.toBe(noAudio);
  expect(loadFallback).toHaveBeenCalledOnce();
});

// Cancel: the run hands extractAudio its abort signal, and every stage stops on it.
const aFile = { name: 'a.webm', size: 10, arrayBuffer: async () => new ArrayBuffer(10) };

test('the signal reaches the decoder, the ffmpeg.wasm fallback and the encoder', async () => {
  const { signal } = new AbortController();
  const seen = {};
  const decode = async (file, options) => {
    seen.decode = options?.signal;
    throw new DOMException('Unable to decode audio data', 'EncodingError');
  };
  const loadFallback = async () => ({
    decodeWithFfmpeg: async (file, options) => {
      seen.ffmpeg = options.signal;
      return new Float32Array(16000);
    },
  });
  const encode = async (samples, onProgress, options) => {
    seen.encode = options?.signal;
    return new Blob(['fLaC']);
  };
  await extractAudio(aFile, { signal, decode, loadFallback, encode });
  expect(seen).toEqual({ decode: signal, ffmpeg: signal, encode: signal });
});

test('Cancel while decoding: nothing is encoded, and extraction rejects with the abort', async () => {
  const cancel = new AbortController();
  const decode = async () => {
    cancel.abort(); // Web Audio cannot be stopped; it finishes, and its result is dropped
    return new Float32Array(16000);
  };
  const encode = vi.fn();
  await expect(extractAudio(aFile, { signal: cancel.signal, decode, encode })).rejects.toMatchObject({
    name: 'AbortError',
  });
  expect(encode).not.toHaveBeenCalled();
});

test('Cancel while Web Audio refuses the file: the ffmpeg.wasm fallback is not even loaded', async () => {
  const cancel = new AbortController();
  const decode = async () => {
    cancel.abort();
    throw new DOMException('Unable to decode audio data', 'EncodingError');
  };
  const loadFallback = vi.fn();
  await expect(extractAudio(aFile, { signal: cancel.signal, decode, loadFallback })).rejects.toMatchObject({
    name: 'AbortError',
  });
  expect(loadFallback).not.toHaveBeenCalled();
});

test('an already-cancelled run reads nothing', async () => {
  const cancel = new AbortController();
  cancel.abort();
  const decode = vi.fn();
  await expect(extractAudio(aFile, { signal: cancel.signal, decode })).rejects.toMatchObject({ name: 'AbortError' });
  expect(decode).not.toHaveBeenCalled();
});

// A Worker that records itself and never answers, as a slow encode would.
function fakeWorkers() {
  const made = [];
  class FakeWorker {
    constructor(url) {
      this.url = String(url);
      this.terminated = false;
      this.posted = [];
      made.push(this);
    }
    postMessage(message) {
      this.posted.push(message);
    }
    terminate() {
      this.terminated = true;
    }
  }
  vi.stubGlobal('Worker', FakeWorker);
  return made;
}

test('Cancel while encoding terminates the FLAC worker and rejects with the abort', async () => {
  const workers = fakeWorkers();
  try {
    const cancel = new AbortController();
    const pending = encodeInWorker(new Float32Array(8), () => {}, { signal: cancel.signal });
    expect(workers).toHaveLength(1);
    expect(workers[0].terminated).toBe(false);
    cancel.abort();
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    expect(workers[0].terminated).toBe(true);
  } finally {
    vi.unstubAllGlobals();
  }
});

test('an encode that finishes lets go of the signal, and an already-cancelled one starts no worker', async () => {
  const workers = fakeWorkers();
  try {
    const cancel = new AbortController();
    const pending = encodeInWorker(new Float32Array(8), () => {}, { signal: cancel.signal });
    workers[0].onmessage({ data: { type: 'done', bytes: new Uint8Array([1, 2]) } });
    expect((await pending).size).toBe(2);
    cancel.abort(); // after the answer: nothing left to stop
    expect(workers[0].terminated).toBe(true);

    const gone = new AbortController();
    gone.abort();
    await expect(encodeInWorker(new Float32Array(8), () => {}, { signal: gone.signal })).rejects.toMatchObject({
      name: 'AbortError',
    });
    expect(workers).toHaveLength(1);
  } finally {
    vi.unstubAllGlobals();
  }
});
