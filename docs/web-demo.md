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

The browser tests serve `web/` locally and answer `/v1/` requests from recorded responses in `web/tests/fixtures/subtitles/`; they never call a real service. The one exception is opt-in: `web/tests/e2e/real-key.spec.js` runs the `sonnet-18-en` sample with your own key against a running service and checks that the captions switch in sync and that the key never appears in a request URL, the page, local storage or the service's answers. It runs only when `VISITOR_KEY` and `SERVICE_URL` are set and `CI` is not; `VISITOR_PRESET` picks the provider (default `openai`). To avoid putting the key in shell history, read it without echo and export it for the test process, then unset both variables:

```bash
read -rs VISITOR_KEY && export VISITOR_KEY
SERVICE_URL=http://127.0.0.1:8000 npx playwright test real-key --project chromium
unset VISITOR_KEY SERVICE_URL
```

The same file runs those checks with a planted key against the mock service in every normal run. `web/tests/e2e/a11y.spec.js` checks for serious or critical axe violations in idle, running, and result states and checks keyboard access to the visible controls. The two public-domain clips in `web/samples/` are documented with their licences and source URLs in `web/samples/LICENSES.md`.
