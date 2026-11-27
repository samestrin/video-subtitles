// FLAC encoding of mono float samples with libflac.js. A classic script, not a
// module: the worker loads it with importScripts() next to libflac.js (which
// only runs as a classic script), and the unit tests import it in Node. Either
// way it defines globalThis.encodeFlac.

(function () {
  const CHUNK = 16000 * 10;
  const COMPRESSION = 5;

  /**
   * Encode samples (Float32Array, -1..1, mono) at sampleRate Hz to 16-bit FLAC.
   * Calls onProgress(fraction) after each chunk, ending at 1. Returns the
   * whole file as a Uint8Array, with STREAMINFO carrying the sample count and
   * MD5 (a streamed encode leaves them blank).
   */
  function encodeFlac(Flac, samples, sampleRate, onProgress) {
    if (!samples.length) throw new Error('no samples to encode');
    const encoder = Flac.create_libflac_encoder(sampleRate, 1, 16, COMPRESSION, samples.length, false, 0);
    if (!encoder) throw new Error('the FLAC encoder could not be created');
    const pieces = [];
    let info = null;
    try {
      const status = Flac.init_encoder_stream(
        encoder,
        (data) => pieces.push(data.slice()),
        (meta) => (info = meta),
      );
      if (status !== 0) throw new Error(`the FLAC encoder did not start (status ${status})`);
      const chunk = new Int32Array(CHUNK);
      for (let start = 0; start < samples.length; start += CHUNK) {
        const end = Math.min(start + CHUNK, samples.length);
        for (let i = start; i < end; i++) {
          const x = samples[i];
          chunk[i - start] = Math.round((x > 1 ? 1 : x < -1 ? -1 : x) * 32767);
        }
        const part = end - start === CHUNK ? chunk : chunk.subarray(0, end - start);
        if (!Flac.FLAC__stream_encoder_process_interleaved(encoder, part, part.length)) {
          throw new Error('the FLAC encoder failed part-way');
        }
        onProgress(end / samples.length);
      }
      if (!Flac.FLAC__stream_encoder_finish(encoder)) throw new Error('the FLAC encoder did not finish');
    } finally {
      Flac.FLAC__stream_encoder_delete(encoder);
    }
    const bytes = join(pieces);
    if (info) patchStreamInfo(bytes, info);
    return bytes;
  }

  function join(pieces) {
    let size = 0;
    for (const p of pieces) size += p.length;
    const bytes = new Uint8Array(size);
    let at = 0;
    for (const p of pieces) {
      bytes.set(p, at);
      at += p.length;
    }
    return bytes;
  }

  // STREAMINFO follows "fLaC" and its 4-byte block header: frame sizes at
  // 12-17, the 36-bit sample count in the low nibble of 21 and bytes 22-25,
  // then the 16-byte MD5 at 26.
  function patchStreamInfo(bytes, info) {
    if (bytes[0] !== 0x66 || bytes[1] !== 0x4c || bytes[2] !== 0x61 || bytes[3] !== 0x43 || (bytes[4] & 0x7f) !== 0) {
      return;
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const put24 = (at, n) => {
      view.setUint16(at, n >>> 8);
      view.setUint8(at + 2, n & 0xff);
    };
    put24(12, info.min_framesize);
    put24(15, info.max_framesize);
    const total = info.total_samples;
    view.setUint8(21, (view.getUint8(21) & 0xf0) | (Math.floor(total / 2 ** 32) & 0x0f));
    view.setUint32(22, total >>> 0);
    for (let i = 0; i < 16; i++) bytes[26 + i] = parseInt(info.md5sum.slice(i * 2, i * 2 + 2), 16);
  }

  globalThis.encodeFlac = encodeFlac;
})();
