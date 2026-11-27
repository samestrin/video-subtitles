// Audio extraction, in the browser: the visitor's video never leaves the page,
// only the FLAC made here does. Decode with Web Audio to 16 kHz mono; if Web
// Audio cannot read the container, load ffmpeg.wasm (only then) and decode
// with that; encode to FLAC in a worker. Both size limits are checked before
// the work they guard.

export const SAMPLE_RATE = 16000;
// The largest video the page reads into memory.
export const MAX_SOURCE_BYTES = 250_000_000;
// The upload limit the speech providers set (Groq and OpenAI: 25 MB).
export const MAX_ENCODED_BYTES = 25_000_000;

export class AudioError extends Error {
  constructor(code, message) {
    super(message);
    this.name = 'AudioError';
    this.code = code;
  }
}

// Bytes as MB rounded up to one decimal, so a size over a limit never reads as
// equal to it.
const mb = (bytes) => `${Math.ceil(bytes / 100_000) / 10} MB`;

export const MESSAGES = {
  noAudio: 'This video has no sound track, so there are no words to make subtitles from.',
  unreadable: 'This file could not be read as a video. Try an MP4 or WebM file.',
  decoderUnavailable:
    'This video needs the page\'s second video reader, and it did not load. Check your connection and try again.',
  encodeFailed: 'The sound track could not be compressed for sending. Try again, or try another video.',
};

export function checkSourceSize(size) {
  if (size > MAX_SOURCE_BYTES) {
    throw new AudioError('source-too-large', `This file is ${mb(size)}. The page can read files up to ${mb(MAX_SOURCE_BYTES)}.`);
  }
}

export function checkEncodedSize(size) {
  if (size > MAX_ENCODED_BYTES) {
    throw new AudioError(
      'encoded-too-large',
      `The sound track is ${mb(size)} once compressed, over the ${mb(MAX_ENCODED_BYTES)} the speech service accepts. Try a shorter video.`,
    );
  }
}

/**
 * Average an AudioBuffer's channels into a new Float32Array. Always a copy:
 * the samples are handed to the encoder worker, and the AudioBuffer's own
 * channel data is not ours to give away.
 */
export function downmix(buffer) {
  const channels = buffer.numberOfChannels;
  if (channels === 1) return buffer.getChannelData(0).slice();
  const mono = new Float32Array(buffer.length);
  for (let c = 0; c < channels; c++) {
    const data = buffer.getChannelData(c);
    for (let i = 0; i < mono.length; i++) mono[i] += data[i];
  }
  for (let i = 0; i < mono.length; i++) mono[i] /= channels;
  return mono;
}

/**
 * Decode with Web Audio. An OfflineAudioContext at 16 kHz resamples as it
 * decodes; rejects if the browser cannot read the file. The decode itself
 * cannot be stopped, so options.signal is checked before it starts.
 */
export async function decodeWithWebAudio(file, { signal } = {}) {
  const bytes = await file.arrayBuffer();
  signal?.throwIfAborted();
  const context = new OfflineAudioContext(1, 1, SAMPLE_RATE);
  return downmix(await context.decodeAudioData(bytes));
}

/**
 * Encode in a worker (src/flac-worker.js); the samples are handed over, not
 * copied. options.signal terminates the worker and rejects with its reason.
 */
export function encodeInWorker(samples, onProgress, { signal } = {}) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const worker = new Worker(new URL('./flac-worker.js', import.meta.url));
    const end = () => {
      worker.terminate();
      signal?.removeEventListener('abort', stop);
    };
    const stop = () => {
      end();
      reject(signal.reason);
    };
    const fail = () => {
      end();
      reject(new AudioError('encode-failed', MESSAGES.encodeFailed));
    };
    signal?.addEventListener('abort', stop);
    worker.onerror = fail;
    worker.onmessage = ({ data }) => {
      if (data.type === 'progress') return onProgress(data.fraction);
      if (data.type !== 'done') return fail();
      end();
      resolve(new Blob([data.bytes], { type: 'audio/flac' }));
    };
    worker.postMessage({ samples, sampleRate: SAMPLE_RATE }, [samples.buffer]);
  });
}

/**
 * Turn a video File into the FLAC to send.
 *
 * @param file the visitor's File (anything with size, name and arrayBuffer())
 * @param options.onProgress called with { stage: 'decode' | 'encode', fraction }
 *   (0..1; each stage ends at 1)
 * @param options.signal the visitor's Cancel: stops ffmpeg.wasm and the FLAC
 *   worker at once. Web Audio's decode cannot be stopped; its result is
 *   dropped. Rejects with the signal's reason (an AbortError).
 * @returns {Promise<{blob: Blob, duration: number, via: 'webaudio' | 'ffmpeg'}>}
 *   duration in seconds; via names the decoder that read the file
 * @throws AudioError with a plain message: source-too-large, no-audio,
 *   unreadable, decoder-unavailable, encode-failed or encoded-too-large
 */
export async function extractAudio(
  file,
  {
    onProgress = () => {},
    signal,
    decode = decodeWithWebAudio,
    loadFallback = () => import('./audio-ffmpeg.js'),
    encode = encodeInWorker,
  } = {},
) {
  checkSourceSize(file.size);
  signal?.throwIfAborted();
  onProgress({ stage: 'decode', fraction: 0 });
  let samples;
  let via = 'webaudio';
  try {
    samples = await decode(file, { signal });
  } catch {
    signal?.throwIfAborted();
    via = 'ffmpeg';
    const { decodeWithFfmpeg } = await loadFallback();
    signal?.throwIfAborted();
    samples = await decodeWithFfmpeg(file, {
      sampleRate: SAMPLE_RATE,
      signal,
      onProgress: (fraction) => onProgress({ stage: 'decode', fraction }),
    });
  }
  signal?.throwIfAborted();
  if (!samples.length) throw new AudioError('no-audio', MESSAGES.noAudio);
  onProgress({ stage: 'decode', fraction: 1 });

  const duration = samples.length / SAMPLE_RATE;
  onProgress({ stage: 'encode', fraction: 0 });
  const blob = await encode(samples, (fraction) => onProgress({ stage: 'encode', fraction }), { signal });
  checkEncodedSize(blob.size);
  return { blob, duration, via };
}
