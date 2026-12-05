# Web demo

`web/` contains a browser-based demo for choosing a local video, generating subtitles, and playing the video with captions switched off, in the original language, or translated. It can also download SRT and WebVTT files for each available language, show a short summary of the processing steps, and run either of the bundled sample clips.

**Your video stays in your browser. Only the audio track is sent to make the subtitles, and it is deleted when the job ends.** The page decodes the audio to 16 kHz mono and compresses it as FLAC in the browser, using Web Audio with an ffmpeg.wasm fallback. It checks the duration before decoding, or once the sound is decoded when the browser reports no finite length, and always before sending: up to **180 seconds with a demo code** or **900 seconds with a visitor key**.

## Run locally

Node 22 or newer is required. From the repository root:

```bash
cd web
npm ci --include=dev
npm run serve
```

Open <http://127.0.0.1:4173>. Set `PORT` to use a different port. This command serves only the static page; a real subtitle run also needs the [subtitle API service](hosting.md#subtitle-api-service) and its `/v1/` routes available from the page's origin. The browser tests use a mock service instead.

## Test

Run these commands from `web/` after the installation above:

```bash
npx playwright install chromium firefox
npm run test:unit   # Vitest logic tests
npm run test:e2e    # Playwright on Chromium and Firefox
```

The browser tests serve `web/` locally and answer `/v1/` requests from recorded responses in `web/tests/fixtures/subtitles/`; they never call a real service. `web/tests/e2e/a11y.spec.js` checks for serious or critical axe violations in idle, running, and result states and checks keyboard access to the visible controls. The two public-domain clips in `web/samples/` are documented with their licences and source URLs in `web/samples/LICENSES.md`.
