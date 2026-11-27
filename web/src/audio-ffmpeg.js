// The decode fallback for containers Web Audio cannot read (H.264/AAC MP4 in
// a browser built without those codecs, for one). src/audio.js imports this
// module only when Web Audio fails, and this module loads ffmpeg.wasm (about
// 31 MB) only when called; every file comes from web/vendor/ on this host.
import { AudioError, MESSAGES } from './audio.js';

const VENDOR = new URL('../vendor/', import.meta.url);

// What FFmpeg logs when the input has no audio stream to map.
const NO_AUDIO = /matches no streams|does not contain any stream/;

/**
 * Decode `file` to mono float samples at `sampleRate` Hz with ffmpeg.wasm. The
 * File is mounted, not copied, into the worker's file system.
 * onProgress(fraction) climbs from 0 to 1. signal terminates ffmpeg.wasm at
 * once and rejects with its reason.
 */
export async function decodeWithFfmpeg(file, { sampleRate, signal, onProgress = () => {} }) {
  const log = [];
  let done = 0;
  let ffmpeg;
  const stop = () => ffmpeg?.terminate();
  try {
    const { FFmpeg } = await import(new URL('ffmpeg/index.js', VENDOR).href);
    signal?.throwIfAborted();
    ffmpeg = new FFmpeg();
    signal?.addEventListener('abort', stop);
    ffmpeg.on('log', ({ message }) => log.push(message));
    ffmpeg.on('progress', ({ progress }) => {
      // FFmpeg's estimate can jump about or run past 1; report it climbing only.
      if (progress > done && progress <= 1) onProgress((done = progress));
    });
    await ffmpeg.load({
      coreURL: new URL('ffmpeg-core/ffmpeg-core.js', VENDOR).href,
      wasmURL: new URL('ffmpeg-core/ffmpeg-core.wasm', VENDOR).href,
    });
  } catch {
    signal?.removeEventListener('abort', stop);
    ffmpeg?.terminate();
    signal?.throwIfAborted();
    throw new AudioError('decoder-unavailable', MESSAGES.decoderUnavailable);
  }
  try {
    await ffmpeg.createDir('/in');
    // A fixed name: the visitor's file name never reaches FFmpeg's arguments.
    await ffmpeg.mount('WORKERFS', { files: [new File([file], 'input')] }, '/in');
    const status = await ffmpeg.exec([
      '-nostdin', '-i', '/in/input', '-map', '0:a:0',
      '-ac', '1', '-ar', String(sampleRate), '-f', 'f32le', '/out.pcm',
    ]);
    if (status !== 0) {
      if (log.some((line) => NO_AUDIO.test(line))) throw new AudioError('no-audio', MESSAGES.noAudio);
      throw new AudioError('unreadable', MESSAGES.unreadable);
    }
    const pcm = await ffmpeg.readFile('/out.pcm');
    onProgress(1);
    return pcm.byteOffset % 4 === 0
      ? new Float32Array(pcm.buffer, pcm.byteOffset, pcm.byteLength >> 2)
      : new Float32Array(pcm.slice().buffer, 0, pcm.byteLength >> 2);
  } catch (error) {
    signal?.throwIfAborted();
    if (error instanceof AudioError) throw error;
    throw new AudioError('unreadable', MESSAGES.unreadable);
  } finally {
    signal?.removeEventListener('abort', stop);
    ffmpeg.terminate();
  }
}
