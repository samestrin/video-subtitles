// The FLAC encoder worker for src/audio.js. A classic worker, because
// libflac.js runs only as a classic script; both scripts come from this host
// (libflac.js from web/vendor/libflac/, its .wasm next to it).
self.FLAC_SCRIPT_LOCATION = new URL('../vendor/libflac/', self.location.href).href;
importScripts('../vendor/libflac/libflac.min.wasm.js', './flac-encode.js');

// If libflac.js cannot load its .wasm it never becomes ready; it rejects a
// promise nobody holds instead. Report that, so the page does not wait forever.
const fail = (error) => self.postMessage({ type: 'error', message: String(error?.message ?? error) });
self.addEventListener('unhandledrejection', (event) => fail(event.reason));

const ready = new Promise((resolve) => (Flac.isReady() ? resolve() : (Flac.onready = resolve)));

// In: { samples: Float32Array, sampleRate }. Out: { type: 'progress', fraction }
// messages, then { type: 'done', bytes } or { type: 'error', message }.
self.onmessage = async ({ data: { samples, sampleRate } }) => {
  await ready;
  try {
    const bytes = encodeFlac(Flac, samples, sampleRate, (fraction) => self.postMessage({ type: 'progress', fraction }));
    self.postMessage({ type: 'done', bytes }, [bytes.buffer]);
  } catch (error) {
    fail(error);
  }
};
