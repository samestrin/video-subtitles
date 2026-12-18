# Hosting the demo

This page is for the operator who hosts the demo: the service the web page talks to, how to run the page and the service in one container, the settings the service reads on the host, the limits that guard anonymous visitors, the image it runs from, and the one-command check that proves the host is working.

## Subtitle API service

The repo also ships the HTTP service the web page uses: audio in, cues and SRT/VTT out for the original and a translated language. It stores nothing and takes the provider key or demo code from the request headers.

```bash
uv sync --extra service
uv run uvicorn video_subtitles_service.main:app
```

`POST /v1/subtitles` is the route; [api.md](api.md) has the headers, the multipart fields, the response fields and the error table, and it is checked against the service's OpenAPI document by the tests. Interactive docs are served at `/docs`.

## Run the web page and API in one container

```bash
docker build --tag video-subtitles .
docker run --rm --publish 8000:8000 video-subtitles
```

Open <http://127.0.0.1:8000>. The image includes FFmpeg and the browser's vendored assets, and serves `web/index.html` at `/` on the same port as the API. `GET /healthz` remains available for container health checks.

Each `v*` release tag also publishes `ghcr.io/samestrin/video-subtitles:X.Y.Z` without the leading `v`: for example, `v1.2.3` publishes `ghcr.io/samestrin/video-subtitles:1.2.3`.

## Server settings

The settings are read from the server's environment; provider keys and demo codes arrive per request in headers, never in files or environment variables on the host.

- **`DEMO_GATEWAY_URL`** — the URL of the gateway the demo codes run through (for example a litellm proxy). It fails closed: while it is unset, the demo routes answer `503` with the fixed error `demo_unavailable` and nothing runs a model. Plain `http` is accepted only for a LAN host (a private IP, `localhost`, or a name ending `.lan`, `.local`, `.internal` or `.localhost`); any other URL must be `https`. A URL that breaks this rule is treated as unset: demo codes get `503 demo_unavailable` and the service logs a warning that names the rule, never the URL.
- **`MAX_CONCURRENT_JOBS`** — how many `POST /v1/subtitles` jobs may run at once; a positive integer, default `2`. While that many jobs are already running, the service refuses the request with `429` and a `Retry-After` header before any model call, and a job's slot is freed when it finishes, after success and failure alike. An unset or invalid value (blank, not an integer, zero or negative) falls back to the default, never to unlimited. Plan memory for it: each translation job loads its own language-drift detector (about 0.6 GB), so up to `MAX_CONCURRENT_JOBS` copies can be in memory at once.
- **`VIDEO_SUBTITLES_SERVICE_TMPDIR`** — optional: where the service writes its per-job upload directories. Unset means the system temp directory.
- **`VIDEO_SUBTITLES_WEB_ROOT`** — optional: the folder the service serves the demo page from. The Docker image sets it to `/app/web`. Unset means the `web` folder next to the package.

## Limits

The service enforces its own caps on every request, in front of any model call:

- **25 MB** is the per-request audio cap; a larger upload is refused with `413` and never read.
- **180 seconds with a demo code**, **900 seconds with a visitor key**; anything longer is refused with `422`.
- The concurrency cap above: one `429` with `Retry-After` per busy slot.

The host adds more layers in front of these (a per-IP rate limit on `POST /v1/subtitles` at the reverse proxy and per-code and monthly budgets at the gateway); those live in the host's deploy setup, not in this service.

## Image

The public demo runs from the same one-port image described in [Run the web page and API in one container](#run-the-web-page-and-api-in-one-container): the `Dockerfile` serves the page, the `/v1/` routes and `GET /healthz` on port 8000, with FFmpeg built in, and CI builds the image and checks that `/healthz` answers `200` on every push. The release image is `ghcr.io/samestrin/video-subtitles:X.Y.Z` — the package version, with no leading `v` — and that tag is what the demo host deploys.

## Operator check

`scripts/check_demo.py` is the demo host's operator check. From a checkout of this repository, with FFmpeg on `PATH` and a demo code in hand:

```bash
DEMO_HOST_URL=https://subtitles.example.com DEMO_CODE=<a-demo-code> python3 scripts/check_demo.py
```

The host URL (`DEMO_HOST_URL`) and the demo code (`DEMO_CODE`) come from the environment. The script cuts the first 5 seconds of a `web/samples/` WebM clip with ffmpeg, POSTs them to `/v1/subtitles` as the `audio` multipart field with the `X-Demo-Code` header, and prints exactly one line:

```text
PASS: the host answered 200 with N cue(s) (language xx)
```

The verdict is one of `PASS`, `FAIL` or `SKIP`, and the exit code is `0` for `PASS` and `SKIP` and `1` for `FAIL`, so an operator's own script can branch on it. An unset `DEMO_CODE`, an unset `DEMO_HOST_URL` or a missing ffmpeg is a `SKIP`. Failures report the HTTP status and the service's own error codes only: the demo code is never printed, and neither is any response body — a spent, expired or revoked code is reported with the service's fixed wording `This demo code is used up or expired`.
