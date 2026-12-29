<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/video-subtitles-logo-white.png">
  <img src="docs/images/video-subtitles-logo-black.png" alt="video-subtitles logo" width="480">
</picture>

---

Subtitles for your videos, made on your own hardware. It picks the best speech-to-text engine for each language and switches when one fails. It also translates with drift checks, finds and repairs caption holes, checks subtitles you already have, and never overwrites them unless you ask.

[![CI](https://github.com/samestrin/video-subtitles/actions/workflows/ci.yml/badge.svg)](https://github.com/samestrin/video-subtitles/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/samestrin/video-subtitles)](https://github.com/samestrin/video-subtitles/releases) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![A street scene from the animated film Ada & Zangemann with the English subtitle "Adults and children alike loved his inventions."](docs/images/demo-street.jpg)

![Ada in the animated film Ada & Zangemann with the English subtitle "No skateboard, no speakers, no ice cream."](docs/images/demo-ada.jpg)

*German audio, English subtitles made by `video-subtitles` (Whisper large-v3, then `--translate-to en`). Frames from "[Ada & Zangemann](https://commons.wikimedia.org/wiki/File:Ada-zangemann-ein-maerchen-ueber-software-skateboards-und-himbeereis.webm)" by the FSFE, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); these subtitled frames are shared under the same license.*

How it works: [Translated subtitles for your Plex library, made on your own hardware](https://dev.to/samestrin/translated-subtitles-for-your-plex-library-made-on-your-own-hardware-3pbl) (DEV).

## Why

You can't always find subtitles for the videos you'd like to watch.

- **Privacy:** Your media stays on your hardware: transcription runs locally with [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper), or on a speech-to-text server you choose.
- **LLM translation:** `--translate-to` translates the subtitle text with any OpenAI-compatible chat API, keeps the timecodes, and stops before translating a transcript that looped or drifted into another language.
- **Model agnostic:** No single model works for every show, movie, or video, so you can pick the engine per language (Whisper, or the included Parakeet server) and fall back to another engine when one loops.
- **Diagnostics:** `--check` reviews subtitles you already have for loops, caption holes, language drift and timing problems, with no model call and no network request, and prints the settings to try next.
- **Batch subtitle generation:** A whole folder runs in one command, and subtitles you already have are never overwritten unless you pass `--overwrite`.

## Install

You need [FFmpeg](https://ffmpeg.org/) on your `PATH` and Python 3.9 through 3.13 (CPython, for the CTranslate2 wheels).

- macOS: `brew install ffmpeg`
- Ubuntu or Debian: `sudo apt update && sudo apt install -y ffmpeg`
- Windows: `choco install ffmpeg` or `winget install Gyan.FFmpeg`

### With uv

Install the `video-subtitles` command with [uv](https://docs.astral.sh/uv/) (tested on Python 3.9 and 3.12; Python 3.13 also installs and works):

```bash
uv tool install --python 3.12 git+https://github.com/samestrin/video-subtitles.git@v0.5.0
```

To follow the main branch instead, leave off the tag:

```bash
uv tool install --python 3.12 git+https://github.com/samestrin/video-subtitles.git
uv tool upgrade video-subtitles
video-subtitles --help
```

### Docker image

Each release publishes the web demo and its subtitle API as one image. It serves the page and the API on port 8000; it does not run the command-line tool.

```bash
docker run --rm --publish 8000:8000 ghcr.io/samestrin/video-subtitles:0.5.0
```

Then open <http://127.0.0.1:8000>. The tag is the release version with no leading `v`. [Hosting the demo](docs/hosting.md) covers the settings and limits.

### From source

```bash
git clone https://github.com/samestrin/video-subtitles.git
cd video-subtitles
uv sync --python 3.12
source .venv/bin/activate
cp .env.example .env   # optional: API keys and server URLs
```

`uv sync` installs the package and its locked dependencies into `.venv`. Python 3.12 is recommended. A source checkout reads `.env` from its own folder; variables already set in your shell take priority.

## Quick start

From a source checkout, check one of the bundled subtitle files, then subtitle your own video:

```bash
git clone https://github.com/samestrin/video-subtitles.git
cd video-subtitles
uv sync --python 3.12
source .venv/bin/activate
python video_subtitles.py fixtures/check/loop.srt --check --language en
python video_subtitles.py /path/to/lecture.mp4 --language en
```

The check finds the loop in the bundled file and prints the settings to try:

```text
fixtures/check/loop.srt: 1 finding(s) (1 error, 0 warn, 0 info)
  repeated_cues (1):
    [error] repeated_cues 00:00:06,000 --> 00:00:29,800: cues 3-14 repeat "Thank you for watching."
    try (template): python video_subtitles.py '<your-video-file>' --beam-size 1 --language en --overwrite --temperature 0.2
    try (template): python video_subtitles.py '<your-video-file>' --language en --model large-v3 --overwrite
  past_media_end: skipped: no media duration
  speech_hole: skipped: no audio
  music_hole: skipped: no audio
```

The last command writes `/path/to/lecture.srt` next to the video. The first run downloads the Whisper `medium` model.

## Usage

```text
python video_subtitles.py [options] [input]
```

`input` is a video file or a folder of videos. The [command-line reference](docs/usage.md) lists every option.

| Command | What it does |
|---|---|
| `python video_subtitles.py VIDEO` | Writes `VIDEO.srt` with local Whisper. |
| `python video_subtitles.py FOLDER --output-format both` | Writes SRT and VTT for every video in the folder, loading the model once. |
| `python video_subtitles.py VIDEO --api-url URL` | Sends the audio to an OpenAI-compatible speech-to-text server instead. |
| `python video_subtitles.py VIDEO --translate-to en --llm-url URL --llm-model NAME` | Transcribes in the original language, then translates the text with a chat LLM. |
| `python video_subtitles.py VIDEO --from-subs auto --translate-to en --llm-url URL --llm-model NAME` | Translates existing `<name>.<lang>.srt`/`.vtt` subtitles, or the video's text subtitle tracks, instead of transcribing. |
| `python video_subtitles.py VIDEO --embed` | Also writes a copy of the video with the subtitles as a soft track. |
| `python video_subtitles.py FILE --check` | Reports problems in subtitles you already have. Takes a single file or a folder of videos. Writes nothing. Retry suggestions keep a transcript's language tag; translation retries use `--translate-to` for their output tags. |
| `python video_subtitles.py --recommend VIDEO` | Ranks every engine in the engines file on a few sample clips of VIDEO for its spoken language, and prints the `engines.yaml` line to copy. Writes nothing. |
| `python video_subtitles.py --show-engines` | Prints which engine each language uses as a human-readable table, including in a pipe, then exits. |

**Translate existing subtitles:** `--from-subs` works only with `--translate-to`. `--from-subs auto` uses the subtitles in the spoken language first — the spoken language comes from `--language`, else the default audio track's tag, else a 30-second Whisper probe when a local model is available — and then any other language it finds; or list the languages to try, in order, for example `sv,da,no`. Nothing is transcribed, and the translated files keep the source's timecodes. When the source is not in the spoken language, the tool warns that a translation of a translation can lose meaning. Image-only tracks (PGS, VobSub, DVB) are not supported; there is no OCR. See [Two-pass translation](docs/translation.md#translate-existing-subtitles).

Transcribe a folder of Spanish videos into SRT and VTT:

```bash
python video_subtitles.py /path/to/videos/ --language es --output-format both
```

Transcribe on a remote Whisper server and translate to English with an LLM:

```bash
python video_subtitles.py /path/to/italian_show/ \
  --api-url http://gpu-server:8000 \
  --language it \
  --translate-to en \
  --llm-url http://litellm:4000 \
  --llm-model your-model-name
```

Soft-embed the subtitles into the video container:

```bash
python video_subtitles.py interview.mkv --language es --embed
```

Check a translation against its source:

```bash
python video_subtitles.py episode.es.srt --check --against episode.en.srt --language es --translate-to en
```

Print the engine per language from the example engines file (the example needs `PARAKEET_API_KEY` set):

```bash
python video_subtitles.py --show-engines --engines-file engines.example.yaml
```

## Configuration

The command-line tool reads these environment variables, from your shell or from `.env` in a source checkout. Command-line flags win over them.

| Name | Default | Meaning |
|---|---|---|
| `VIDEO_SUBTITLES_OUTPUT` | `auto` | Output mode: `auto` selects AXI when stdout is not a terminal, `human` always keeps the original text output, and `axi` selects AXI even on a terminal. Explicit `--axi`, `--json` and `--min` flags force AXI. |
| `VIDEO_SUBTITLES_API_KEY` | unset | Secret. Bearer token for the `--api-url` server; the default for `--api-key`. |
| `VIDEO_SUBTITLES_LLM_URL` | unset | OpenAI-compatible chat API for `--translate-to`; the default for `--llm-url`. |
| `VIDEO_SUBTITLES_LLM_MODEL` | unset | Model name for `--translate-to`; the default for `--llm-model`. |
| `VIDEO_SUBTITLES_LLM_API_KEY` | unset | Secret. Bearer token for the chat API; the default for `--llm-api-key`. |
| `VIDEO_SUBTITLES_ENGINES` | unset | Path to an engines file, used when `--engines-file` is not given. |
| `~/.config/video-subtitles/engines.yaml\|json` | built-in defaults | The engines file when neither of the above is set. See [Choose the engine per language](docs/engines.md). |
| The variable an engine names in `api_key_env` | unset | Secret. The API key of that engine (for example `PARAKEET_API_KEY` in `engines.example.yaml`). An engines file names the variable, never the key. |

The subtitle API service, the web demo, the Parakeet server and the tests have their own settings:

| Name | Default | Meaning |
|---|---|---|
| `DEMO_GATEWAY_URL` | unset | Service: the gateway demo codes run through. Must be `https`; plain `http` only for a LAN host (private IP, `localhost`, `.lan`, `.local`, `.internal`, `.localhost`). Unset, or any other URL, means demo routes answer `503 demo_unavailable`. |
| `MAX_CONCURRENT_JOBS` | `2` | Service: jobs that may run at once; more get `429` with `Retry-After`. |
| `VIDEO_SUBTITLES_SERVICE_TMPDIR` | system temp directory | Service: where per-job upload directories go. |
| `PORT` | `4173` | `npm run serve` in `web/`: the port of the local page. |
| `PARAKEET_MODEL` | `nvidia/parakeet-tdt-0.6b-v3` | Parakeet server: the Hugging Face model. See [Parakeet server](docs/parakeet-server.md). |
| `PARAKEET_CHUNK_SECONDS` | `120` | Parakeet server: chunk length for long audio. |
| `PARAKEET_BATCH_SIZE` | `4` | Parakeet server: chunks sent to the GPU at once. |
| `DEMO_HOST_URL` | unset | `scripts/check_demo.py`: the demo host to check. |
| `DEMO_CODE` | unset | Secret. `scripts/check_demo.py`: the demo code to check with. |
| `VIDEO_SUBTITLES_TEST_API_URL` | unset | Tests: a live speech-to-text server. Unset skips those tests. |
| `VIDEO_SUBTITLES_TEST_LLM_URL`, `VIDEO_SUBTITLES_TEST_LLM_MODEL` | unset | Tests: a live chat API. Unset skips those tests. |

Provider keys and demo codes for the service arrive per request in headers, never from the host's environment. [Hosting the demo](docs/hosting.md) explains each service setting.

## Output and exit codes

For each video the tool writes, next to the video or in `--output-dir`:

| File | When |
|---|---|
| `<name>.srt`, `<name>.vtt` | Always, per `--output-format` (default `srt`). |
| `<name>.<tag>.srt` | With `--sub-lang-tag <tag>`. |
| `<name>.<source>.srt` and `<name>.<target>.srt` | With `--translate-to`. Both keep the same timecodes. |
| `<name>_subtitled.<ext>` | With `--embed`: a copy of the video with the subtitles as a soft track, without re-encoding. |
| `<subtitle name>.holes.txt` | When hole repair leaves speech with no caption. Removed when a later run leaves none. |

The tool never overwrites subtitles you already have: see [Existing subtitles](docs/existing-subtitles.md).

| Exit code | Meaning |
|---|---|
| `0` | Every video was written or was already done, or `--show-engines` printed its report. |
| `1` | At least one video failed. This wins over `3`. |
| `2` | Usage error, including an engines file that cannot be read or does not validate. |
| `3` | At least one video was refused because its subtitles already exist. |

`--check` has its own codes: `0` when the report has no `error` or `warn` finding, `1` when it has at least one — or when a video in a folder run could not be checked — and `2` for a usage error, a path it cannot read, or a folder with no videos. See [Check your subtitles](docs/check.md).

## AXI mode for agents

Pass `--axi` for a short, structured result suitable for an agent. AXI mode also turns on automatically when stdout is not a terminal; a person at a terminal keeps the output above unchanged. Set `VIDEO_SUBTITLES_OUTPUT=human` to keep the original output in pipes and cron, or `VIDEO_SUBTITLES_OUTPUT=axi` to select AXI everywhere.

```bash
video-subtitles lecture.mp4 --language en --axi          # TOON result
video-subtitles lecture.mp4 --language en --axi --json   # the same data as JSON
video-subtitles lecture.mp4 --language en --axi --min    # written paths only
video-subtitles lecture.srt --check --axi                # TOON check report
```

A generation result lists every subtitle or embedded-video file written with its language, cue count, duration and engine, followed by totals for succeeded, skipped, refused and failed videos. Progress is short and goes to stderr, with no per-segment transcript chatter. Errors are structured on stdout with a code, message and next-step hint, and keep the exit codes above. `--check --axi` is TOON of the same version-1 report as `--check --json`.

Flags that do not apply are usage errors rather than being ignored: `--min` cannot be used for a check or combined with `--json`, and the human-only `--show-engines` view cannot be combined with an explicit `--axi`, `--json` or `--min`. [AXI output mode](docs/axi.md) documents the schemas, automatic selection, errors and exit codes.

## Use with agents

An agent skill for this tool is in [skills/video-subtitles/SKILL.md](skills/video-subtitles/SKILL.md). It lists the commands the tool prints when run with no arguments, how to read the `--axi` output and the exit codes. Copy that folder into your agent's skills folder to use it. Running `video-subtitles` with no arguments prints the same commands.

## How it works

1. FFmpeg extracts the main audio track to a temporary 16 kHz mono WAV file, removed when the video is done.
2. Speech-to-text runs on `faster-whisper` (CTranslate2), whose [upstream benchmark reports up to 4 times the speed](https://github.com/SYSTRAN/faster-whisper#benchmark) of reference Whisper and lower memory use, or on a remote server with `--api-url`. Any server with the OpenAI `/v1/audio/transcriptions` endpoint can work: speaches (formerly faster-whisper-server) is tested; vLLM and LocalAI should work but are untested; Ollama has no such endpoint. The included [Parakeet server](docs/parakeet-server.md) is a faster option for European languages that rarely loops.
3. The local model picks CUDA when it is available and falls back from `float16` to `int8` or `float32`, and to the CPU if CUDA fails at load or during transcription. In batch mode the model is loaded once for all files.
4. Words are grouped into cues of at most 2 lines and about 42 characters per line, with balanced lines and breaks at punctuation. Silero VAD ends each cue when the voice stops.
5. [Hole repair](docs/hole-repair.md) looks for speech and songs with no caption and transcribes them again. `--fill-gaps` does the same for every gap of 3 seconds or more.
6. With `--translate-to`, the cues go to the chat LLM in batches, and code checks every reply. See [Two-pass translation](docs/translation.md).
7. The SRT (`00:00:00,000 --> 00:00:00,000`) and WebVTT (`WEBVTT`, `00:00:00.000 --> 00:00:00.000`) files are written. With `--embed`, FFmpeg copies the video and audio streams into a new MKV (`-c:s srt`), MP4 (`-c:s mov_text`) or WebM file with the subtitle track added.

A `tqdm` progress bar shows the audio processed, the speed and the current text.

## Limits

- Whisper covers about 99 languages but can loop on long files, repeating one line for minutes. Parakeet covers 25 European languages, rarely loops, skips shouting and speech over loud music, and sometimes mixes in English words on accented speech.
- `--task translate` translates to English only, and does not work with Parakeet. Use `--translate-to` for other target languages.
- `--fill-gaps` works only with `--task transcribe`.
- The lyrics thresholds in hole repair are first guesses, not yet measured on real episodes.
- The subtitle API refuses audio over 25 MB, and audio longer than 180 seconds with a demo code or 900 seconds with a visitor key.
- No setup is best for every video. [Choosing a speech-to-text setup](docs/choosing-a-setup.md) has results from real shows and what to try when something goes wrong.

## Documentation

- [Command-line reference](docs/usage.md): every option, with examples.
- [AXI output mode](docs/axi.md): TOON, JSON and paths-only output for agents, structured errors and exit codes.
- [AXI audit](docs/axi-audit.md): the ten AXI principles, evidence and remaining gaps.
- [Choosing a speech-to-text setup](docs/choosing-a-setup.md): results from real shows, how to choose, and Parakeet or Whisper.
- [Choose the engine per language](docs/engines.md): the engines file, `--show-engines`, the fallback on loops, and [finding the best engine with `--recommend`](docs/engines.md#find-the-best-engine---recommend).
- [Two-pass translation](docs/translation.md): how `--translate-to` works, the language check, translating existing subtitles with `--from-subs`, and choosing a translation model (Qwen, Hy-MT3).
- [Repairing caption holes](docs/hole-repair.md): hole repair, `--repair-only` and filling gaps.
- [Existing subtitles](docs/existing-subtitles.md): when a video is refused, and `--overwrite`.
- [Check your subtitles](docs/check.md): every check, an example report, and the try-again loop.
- [The `--check` report](docs/check-report.md): the text layout and the JSON schema.
- [Parakeet server](docs/parakeet-server.md): the included NVIDIA Parakeet server, its settings and limits.
- [Web demo](docs/web-demo.md): the browser page, how to run it locally and test it.
- [Hosting the demo](docs/hosting.md): the subtitle API service, the container image, server settings, limits and the operator check.
- [Subtitle API](docs/api.md): the `POST /v1/subtitles` request and response.
- [Verification and testing](docs/testing.md): the verification script and the test suites.

## Development

```bash
uv sync --extra service
uv run ruff check .
uv run pytest --cov=video_subtitles --cov=video_subtitles_service --cov-report=term-missing
```

CI runs these on Python 3.9 and 3.12, plus the web tests, the image build and `actionlint`. The web tests run from `web/`:

```bash
cd web
npm ci --include=dev
npx playwright install chromium firefox
npm run test:unit
npm run test:e2e
```

[Verification and testing](docs/testing.md) covers the live-server tests and the verification script.

### Run the real-key test against the hosted demo

`web/tests/e2e/real-key.spec.js` has one more opt-in run: with a real visitor key, it runs the bundled `sonnet-18-en` sample against a running service and checks that the captions switch in sync and that the key never appears in a request URL, the page, local storage or the service's answers. It skips whenever `CI` is set or `VISITOR_KEY` or `SERVICE_URL` is unset, so a real key never runs in CI. To run it against the hosted demo without putting the key in shell history, read the key without echo and export it for the test process, then unset both variables:

```bash
cd web
read -rs VISITOR_KEY && export VISITOR_KEY
SERVICE_URL=https://demo.example.com npx playwright test real-key --project chromium
unset VISITOR_KEY SERVICE_URL
```

`VISITOR_PRESET` picks the provider (default `openai`). [Web demo](docs/web-demo.md) documents the same run against a local service.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

MIT, see [LICENSE](LICENSE).
