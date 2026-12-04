# Video Subtitles Generator (`video_subtitles.py`)

A standalone, production-ready Python CLI tool that extracts audio from video files and generates accurate SRT and WebVTT subtitle files using local Whisper inference powered by [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (CTranslate2).

---

## Features

- **High-Performance Whisper Inference:** Uses `faster-whisper` (CTranslate2) for 4x faster execution and lower memory usage compared to vanilla Whisper.
- **Audio Extraction:** Direct demuxing of primary audio into a 16kHz mono PCM WAV temporary stream via FFmpeg, with automatic cleanup via context managers.
- **Batch Processing:** Pass either a single video file or an entire directory of videos. In batch mode, the Whisper model is loaded once into memory and reused across all files.
- **Automatic Device & Quantization Selection:** Automatically detects CUDA GPU availability. Falls back from `float16` to `int8` or `float32` if half-precision is not supported, and falls back to CPU if CUDA fails, at model load or during transcription.
- **Strict Formatting & Chunking:**
  - Standard SRT numbering and timecode format (`00:00:00,000 --> 00:00:00,000`).
  - Standard WebVTT format (`WEBVTT` header, `00:00:00.000 --> 00:00:00.000`).
  - **Broadcast-standard line wrapping:** Subtitles never exceed **2 lines** or **~42 characters per line**, with balanced line lengths and natural punctuation breaks.
- **Remote Inference (Optional):** `--api-url` sends the audio to any server that implements the OpenAI speech-to-text API (`/v1/audio/transcriptions`), for example a GPU box on your network running speaches (formerly faster-whisper-server). Other servers with this endpoint, such as vLLM or LocalAI, should also work but are untested. Ollama does not provide this endpoint. For European languages, the included [Parakeet server](#parakeet-server-optional) is a faster option that rarely loops. No single setup is best for every video; see [Choosing a Speech-to-Text Setup](#choosing-a-speech-to-text-setup).
- **Two-Pass Translation (Optional):** `--translate-to LANG` transcribes the speech in its original language, then translates the subtitle text with a text LLM behind any OpenAI-compatible chat API (`/v1/chat/completions`), such as litellm, vLLM, or OpenAI. Both files keep the same timecodes. It works for any target language, and it avoids the repeat loops that Whisper translate mode can produce on long files.
- **Read-Only Quality Check:** `--check` reviews subtitles and translations you already have for loops, caption holes, language drift and timing problems, then prints the settings to try next. It calls no speech-to-text or translation model, makes no network request and writes nothing. See [Check your subtitles](#check-your-subtitles).
- **Container Soft-Embedding:** `--embed` flag soft-embeds generated subtitles directly into an output MKV (`-c:s srt`) or MP4 (`-c:s mov_text`) container using stream copy without re-encoding video/audio tracks.
- **Interactive Progress Bar:** Visual progress tracking via `tqdm` indicating processed audio duration in seconds, transcription speed, and active text snippet.

---

## Prerequisites

1. **FFmpeg:** Must be installed and available on your system `PATH`.
   - **macOS:** `brew install ffmpeg`
   - **Ubuntu/Debian:** `sudo apt update && sudo apt install -y ffmpeg`
   - **Windows:** `choco install ffmpeg` or `winget install Gyan.FFmpeg`
2. **Python:** Python 3.9 through 3.12 (CPython recommended for CTranslate2 wheel support).

---

## Installation

```bash
# Clone repository
git clone https://github.com/samestrin/video-subtitles.git
cd video-subtitles

# Install the package and its locked dependencies into .venv
# (needs uv: https://docs.astral.sh/uv/; Python 3.11 or 3.12 recommended)
uv sync --python 3.12
source .venv/bin/activate

# Optional: local settings (API key, test server URL)
cp .env.example .env
```

The script reads `.env` from its own folder. Variables already set in your shell take priority.

---

## Web demo

`web/` contains a browser-based demo for choosing a local video, generating subtitles, and playing the video with captions switched off, in the original language, or translated. It can also download SRT and WebVTT files for each available language, show a short summary of the processing steps, and run either of the bundled sample clips.

**Your video stays in your browser. Only the audio track is sent to make the subtitles, and it is deleted when the job ends.** The page decodes the audio to 16 kHz mono and compresses it as FLAC in the browser, using Web Audio with an ffmpeg.wasm fallback. It checks the duration before decoding, or once the sound is decoded when the browser reports no finite length, and always before sending: up to **180 seconds with a demo code** or **900 seconds with a visitor key**.

### Run locally

Node 22 or newer is required. From the repository root:

```bash
cd web
npm ci --include=dev
npm run serve
```

Open <http://127.0.0.1:4173>. Set `PORT` to use a different port. This command serves only the static page; a real subtitle run also needs the [Subtitle API Service](#subtitle-api-service-optional) and its `/v1/` routes available from the page's origin. The browser tests use a mock service instead.

### Test

Run these commands from `web/` after the installation above:

```bash
npx playwright install chromium firefox
npm run test:unit   # Vitest logic tests
npm run test:e2e    # Playwright on Chromium and Firefox
```

The browser tests serve `web/` locally and answer `/v1/` requests from recorded responses in `web/tests/fixtures/subtitles/`; they never call a real service. `web/tests/e2e/a11y.spec.js` checks for serious or critical axe violations in idle, running, and result states and checks keyboard access to the visible controls. The two public-domain clips in `web/samples/` are documented with their licences and source URLs in `web/samples/LICENSES.md`.

---

## Subtitle API Service (Optional)

The repo also ships the HTTP service the web page uses: audio in, cues and SRT/VTT out for the original and a translated language. It stores nothing and takes the provider key or demo code from the request headers.

```bash
uv sync --extra service
uv run uvicorn service.main:app
```

`POST /v1/subtitles` is the route; `docs/api.md` has the headers, the multipart fields, the response fields and the error table, and it is checked against the service's OpenAPI document by the tests. Interactive docs are served at `/docs`.

### Run the web page and API in one container

```bash
docker build --tag video-subtitles .
docker run --rm --publish 8000:8000 video-subtitles
```

Open <http://127.0.0.1:8000>. The image includes FFmpeg and the browser's vendored assets, and serves `web/index.html` at `/` on the same port as the API. `GET /healthz` remains available for container health checks.

Each `v*` release tag also publishes `ghcr.io/samestrin/video-subtitles:X.Y.Z` without the leading `v`: for example, `v1.2.3` publishes `ghcr.io/samestrin/video-subtitles:1.2.3`.

---

## Hosting the demo

This section is for the operator who hosts the public demo: the settings the service reads on the host, the limits that guard anonymous visitors, the image it runs from, and the one-command check that proves the host is working.

### Server settings

The settings are read from the server's environment; provider keys and demo codes arrive per request in headers, never in files or environment variables on the host.

- **`DEMO_GATEWAY_URL`** — the URL of the gateway the demo codes run through (on the demo host, the internal litellm service). It fails closed: while it is unset, the demo routes answer `503` with the fixed error `demo_unavailable` and nothing runs a model.
- **`MAX_CONCURRENT_JOBS`** — how many `POST /v1/subtitles` jobs may run at once; a positive integer, default `2`. While that many jobs are already running, the service refuses the request with `429` and a `Retry-After` header before any model call, and a job's slot is freed when it finishes, after success and failure alike. An unset or invalid value (blank, not an integer, zero or negative) falls back to the default, never to unlimited.
- **`VIDEO_SUBTITLES_SERVICE_TMPDIR`** — optional: where the service writes its per-job upload directories. Unset means the system temp directory.

### Limits

The service enforces its own caps on every request, in front of any model call:

- **25 MB** is the per-request audio cap; a larger upload is refused with `413` and never read.
- **180 seconds with a demo code**, **900 seconds with a visitor key**; anything longer is refused with `422`.
- The concurrency cap above: one `429` with `Retry-After` per busy slot.

The host adds more layers in front of these (a per-IP rate limit on `POST /v1/subtitles` at the reverse proxy and per-code and monthly budgets at the gateway); those live in the fleet-deploy repo, not in this service.

### Image

The public demo runs from the same one-port image described above ([Run the web page and API in one container](#run-the-web-page-and-api-in-one-container)): the `Dockerfile` serves the page, the `/v1/` routes and `GET /healthz` on port 8000, with FFmpeg built in, and CI builds the image and checks that `/healthz` answers `200` on every push. The release image is `ghcr.io/samestrin/video-subtitles:X.Y.Z` — the package version, with no leading `v` — and that tag is what the demo host's deploy receiver pulls.

### Operator check

`scripts/check_demo.py` is the demo host's operator check. From a checkout of this repository, with FFmpeg on `PATH` and a demo code in hand:

```bash
DEMO_HOST_URL=https://subtitles.example.com DEMO_CODE=<a-demo-code> python3 scripts/check_demo.py
```

The host URL (`DEMO_HOST_URL`) and the demo code (`DEMO_CODE`) come from the environment. The script cuts the first 5 seconds of a `web/samples/` WebM clip with ffmpeg, POSTs them to `/v1/subtitles` as the `audio` multipart field with the `X-Demo-Code` header, and prints exactly one line:

```text
PASS: the host answered 200 with N cue(s) (language xx)
```

The verdict is one of `PASS`, `FAIL` or `SKIP`, and the exit code is `0` for `PASS` and `SKIP` and `1` for `FAIL`, so an operator's own script can branch on it. An unset `DEMO_CODE`, an unset `DEMO_HOST_URL` or a missing ffmpeg is a `SKIP`. Failures report the HTTP status and the service's own error codes only: the demo code is never printed, and neither is any response body — a spent, expired or revoked code is reported with the service's fixed wording `This demo code is used up or expired`.

---

## CLI Usage

```text
usage: video_subtitles.py [-h] [--engines-file ENGINES_FILE] [--show-engines]
                          [--no-engine-fallback]
                          [--check] [--against TRANSLATED] [--json]
                          [--model MODEL] [--device {auto,cuda,cpu}]
                          [--compute-type COMPUTE_TYPE]
                          [--output-format {srt,vtt,both}]
                          [--output-dir OUTPUT_DIR]
                          [--sub-lang-tag SUB_LANG_TAG] [--embed]
                          [--overwrite] [--language LANGUAGE]
                          [--max-line-len MAX_LINE_LEN]
                          [--max-lines MAX_LINES] [--beam-size BEAM_SIZE]
                          [--temperature TEMPERATURE] [--no-vad]
                          [--no-word-timestamps] [--api-url API_URL]
                          [--api-key API_KEY] [--fill-gaps]
                          [--fill-gaps-url FILL_GAPS_URL]
                          [--fill-gaps-model FILL_GAPS_MODEL]
                          [--api-timeout API_TIMEOUT]
                          [--task {transcribe,translate}]
                          [--translate-to TRANSLATE_TO] [--llm-url LLM_URL]
                          [--llm-model LLM_MODEL] [--llm-api-key LLM_API_KEY]
                          [--skip-lang-check]
                          [--lang-check-threshold LANG_CHECK_THRESHOLD]
                          [--skip-hole-repair] [--min-hole MIN_HOLE]
                          [--min-gap MIN_GAP] [--min-music-gap MIN_MUSIC_GAP]
                          [--repair-only] [--verbose]
                          [input]
```

### Options

| Argument | Description | Default |
|---|---|---|
| `input` | Path to video file or directory of videos (batch mode) | *(Required except with `--show-engines`)* |
| `--engines-file` | Path to an engines YAML or JSON file. With no explicit `--model` or `--api-url`, each video uses the first engine for its `--language` or detected source language, falling back to `default` when the language is unknown or unlisted. Detection uses one 30-second local Whisper probe only when the default engine is local. Direct `--task translate` ignores the file; `--translate-to` still uses it. `--show-engines` reports the resolved configuration. Looked up in order: this path, `$VIDEO_SUBTITLES_ENGINES`, then `~/.config/video-subtitles/engines.yaml\|json`, then the built-in defaults. See [Choose the engine per language](#choose-the-engine-per-language). | `None` |
| `--show-engines` | Print the resolved transcription engine per language and where it came from, then exit. Needs no video, so `input` may be omitted. | `False` |
| `--no-engine-fallback` | Do not re-transcribe spans of 10 or more identical cues with the remaining engines in the language's list. By default, each looping span is retried in order until an engine returns cues without a 10-cue loop; the repaired span and repairing engine are logged. If none succeeds, the original cues stay and a warning is logged. | `False` (fallback on) |
| `--check` | Check subtitles you already have instead of making them, and print what is wrong with them and the settings to try next. Reads only, with no model call and no network request; only read-only options may be combined with it. See [Check your subtitles](#check-your-subtitles). | `False` |
| `--against` | With `--check`: a translated `.srt`/`.vtt` file that is checked too and compared with `input` (the source) cue by cue. | `None` |
| `--json` | With `--check`: print the report as JSON instead of text (stable schema, version 1; see [docs/check-report.md](docs/check-report.md)). | `False` |
| `--model` | Whisper model size (`tiny`, `base`, `small`, `medium`, `large-v3`, etc.) | `medium` (local) / `large-v3` (remote) |
| `--device` | Compute device (`auto`, `cuda`, `cpu`) | `auto` |
| `--compute-type` | Quantization type (`float16`, `int8`, `float32`, etc.) | Auto-detected with fallback |
| `--output-format` | Subtitle format to generate (`srt`, `vtt`, `both`) | `srt` |
| `--output-dir`, `-o` | Output directory for subtitles and embedded videos. In batch mode, the input folder structure is mirrored inside it. | Same directory as input |
| `--sub-lang-tag` | Language code appended to subtitle filenames (e.g. `en` produces `video.en.srt`), so media servers such as Plex display the track's language instead of "Unknown". | None (no tag) |
| `--embed` | Soft-embed subtitles directly back into container (MP4, MKV, WebM). Existing subtitle tracks in the source are not copied to the new file. If embedding fails, the file counts as failed (exit code 1), but the subtitle files are kept. | `False` |
| `--overwrite` | Reprocess videos whose requested outputs already exist (see [Existing subtitles](#existing-subtitles)). Without it, a video whose requested subtitle files already exist is refused with one message per existing file, and the run exits with code 3 (1 stays runtime failure, 2 usage error). In batch mode the other videos are still processed and the refused ones are listed in a summary at the end. A video that already carries a subtitle track in the run's language (`--translate-to`, `--task translate` = `en`, or `--language`) is refused the same way, naming the track (`embedded track #<n> in <file>`); untagged tracks and unreadable files only warn. With `--embed --overwrite`, the new video keeps only the new subtitle track (all source subtitle tracks are dropped). With `--embed`, existing subtitle files are reused instead of refused. If only the embedded video is missing, the existing subtitle files (including hand edits) are embedded without transcribing again. | `False` |
| `--language` | ISO 639-1 language code (e.g. `en`, `es`, `fr`, `de`) | Auto-detect |
| `--task` | Task: `transcribe` (original language) or `translate` (to English) | `transcribe` |
| `--translate-to` | Two-pass mode: transcribe in the original language, then translate the subtitle text to this language with a text LLM. Writes `<name>.<source>.srt` and `<name>.<target>.srt`. Cannot be used with `--task translate` or `--sub-lang-tag`. | None |
| `--llm-url` | URL of an OpenAI-compatible chat API for `--translate-to` | `$VIDEO_SUBTITLES_LLM_URL` |
| `--llm-model` | Model name for `--translate-to` | `$VIDEO_SUBTITLES_LLM_MODEL` |
| `--llm-api-key` | Bearer token for the chat API | `$VIDEO_SUBTITLES_LLM_API_KEY` |
| `--skip-lang-check` | Two-pass mode: turn off the [language check](#language-check) on the source subtitles | `False` (check on) |
| `--lang-check-threshold` | Two-pass mode: the share (0-1) of scored source cues in another language above which translation stops | `0.1` |
| `--skip-hole-repair` | Turn off [hole repair](#repairing-caption-holes): speech with no caption is not looked for | `False` (repair on) |
| `--min-hole` | Shortest stretch of speech with no caption, in seconds, that counts as a hole | `1.5` |
| `--min-gap` | Shortest stretch with no caption at all, in seconds, that is transcribed again whatever the voice detector says | `20` |
| `--min-music-gap` | Shortest stretch with no caption inside music, in seconds, that is transcribed again (see [songs](#repairing-caption-holes)) | `3` |
| `--repair-only` | Two-pass mode: repair the holes in an existing `<name>.<source>.srt` and `<name>.<target>.srt` pair without transcribing or translating the whole file again. Needs `--language`. | `False` |
| `--api-url` | URL of a remote OpenAI-compatible speech-to-text server (e.g. `http://gpu-server:8000`) | `None` (local) |
| `--api-key` | Bearer token for remote servers that require auth (e.g. OpenAI). Prefer setting `VIDEO_SUBTITLES_API_KEY` in `.env` or your environment, so the key does not appear in your shell history. | `$VIDEO_SUBTITLES_API_KEY` |
| `--api-timeout` | Timeout in seconds for remote API inference requests and FFmpeg jobs | `600.0` |
| `--max-line-len` | Maximum characters per subtitle line | `42` |
| `--max-lines` | Maximum lines per subtitle cue | `2` |
| `--beam-size` | Beam size for decoding | `5` |
| `--temperature` | Sampling temperature | `0.0` |
| `--no-vad` | Disable Silero Voice Activity Detection (VAD), used to skip silence and to end each subtitle when the voice stops | `False` |
| `--fill-gaps` | After the main pass, transcribe each 3s+ span with no subtitles again with Whisper (see [Filling Gaps](#filling-gaps)) | `False` |
| `--fill-gaps-url` | Whisper server for `--fill-gaps` | `--api-url`, or the local model |
| `--fill-gaps-model` | Whisper model name for `--fill-gaps` | `large-v3` |
| `--no-word-timestamps` | Disable word-level timing extraction | `False` |
| `--verbose`, `-v` | Enable debug-level logging | `False` |

---

## Examples

### 1. French to English Translation on a Remote GPU Server
Translate French speech directly into English subtitles and soft-embed into the MP4 container:
```bash
python video_subtitles.py french_film.mp4 \
  --api-url http://gpu-server:8000 \
  --task translate \
  --language fr \
  --output-format both \
  --embed
```

### 2. French to English Translation on a Directory (Batch Mode)
Translate an entire folder of French videos into English subtitles using the remote server:
```bash
python video_subtitles.py /path/to/french_videos/ \
  --api-url http://gpu-server:8000 \
  --task translate \
  --language fr \
  --output-format srt
```

### 3. Two-Pass Translation with a Text LLM
Transcribe Italian speech with a remote Whisper server, then translate the subtitles to English with an LLM:
```bash
python video_subtitles.py /path/to/italian_show/ \
  --api-url http://gpu-server:8000 \
  --language it \
  --translate-to en \
  --llm-url http://litellm:4000 \
  --llm-model your-model-name
```
Each video gets `<name>.it.srt` and `<name>.en.srt`. How it works:
- Cues go to the LLM in batches of 40, with the 5 cues before each batch as context.
- Code checks each reply: every cue ID must come back, in order, with text. A bad reply is sent again, then split in half.
- A translation that is too long is shortened once. If it is still too long, it uses extra lines, so no words are dropped.
- If the source subtitles repeat the same cue 10 or more times in a row (a Whisper loop), the file stops before translation. The error lists every such run — cue range, timecodes and the repeated text, worst first, up to 20 runs plus a count of the rest — and shorter runs (3–9 identical cues) are logged as one warning line.
- If more than 10% of the source cues are in another language, the file stops before translation. See [Language check](#language-check).
- When `--language` is set and `<name>.<source>.srt` already exists, it is reused, so a re-run after an LLM failure skips Whisper.

For reasoning models, thinking improved the translation in testing, at about 1.8x the time. Set it on the server side (for example in a litellm model alias).

#### Language check

Parakeet picks the language for each chunk of audio and cannot be forced to one language, so a Spanish transcript can have some lines in English. Those lines then translate badly. Before translation, an offline language detector ([lingua](https://github.com/pemistahl/lingua-py), no network call) checks each source cue:

- The expected language is `--language`, or the language detected from the speech.
- Only cues with at least 20 letters are checked. Short cues such as "OK" or a name give wrong answers.
- Cues marked as song lyrics with `♪` are never counted, so a show with a song in another language still translates.
- If more than 10% of the checked cues are in another language, the file stops with exit code 1. The error gives the count, the language, the cue numbers and a few example lines. The source subtitle file is kept, so you can look at it. Re-transcribe with a model that can be forced to one language, for example Whisper with `--language es`.
- If the detector does not know the expected language, a warning is logged and the file is translated.

`--lang-check-threshold 0.2` raises the limit to 20%. `--skip-lang-check` turns the check off. The first check in a run loads the detector's models (about 0.6 GB of memory, a few seconds).

#### Repairing caption holes

Speech-to-text sometimes drops a line, and the timing rules can end a caption while the voice goes on. Hole repair is on by default for `--task transcribe` and for two-pass mode. After the timing rules, before translation:

- **Caption ended too early.** When the voice detector finds speech with no caption, starting within 0.3 s of a caption's end, that caption is lengthened to the end of the speech. It never runs into the next caption and never lasts more than 10 s; speech that goes on past 10 s is transcribed again as a hole of its own (below). Lengthening calls no model.
- **No caption at all.** Other speech with no caption (at least `--min-hole` seconds, default 1.5) is cut out with 0.5 s on each side and transcribed again on its own: the source language forced, the voice filter off and, on a local model, a beam of 8. It uses the `--fill-gaps-url` server when you set one, otherwise the same backend as the main run. Lines Whisper rates as noise, lines that repeat 3 or more times (a loop), and dialogue lines the [language check](#language-check) puts in another language are dropped.
- **Long gaps.** Singing is often not detected as speech. So every stretch of `--min-gap` seconds (default 20) with no caption is transcribed again in windows of up to 30 s, whatever the voice detector says. Silence and music with no words come back empty and stay uncaptioned.
- **Gaps inside songs.** The gaps between the lines of a song are often shorter than `--min-gap`, and the voice detector misses singing. So a small offline audio tagger finds where music plays, once per file: Google's [YAMNet](https://huggingface.co/zeropointnine/yamnet-onnx) (Apache-2.0, 16 MB, run on the CPU with onnxruntime, a few seconds for an hour of audio). It is downloaded to the Hugging Face cache the first time hole repair runs, pinned to one version and checked by hash. A second is music when its "Music" or "Singing" score is at least 0.4; music seconds up to 2 s apart are joined, and stretches shorter than 5 s (stings, jingles) are left out. Inside music, every stretch of `--min-music-gap` seconds (default 3) with no caption is transcribed again like a long gap. Music that still has no words gets one `♪ instrumental music ♪` caption of up to 4 s at its start, however long the music lasts. Silence gets nothing. If the tagger cannot be downloaded or run, a warning is logged and the other repairs go on without it.
- **Lyrics.** Text found in a long gap or inside music is marked as a song (`♪ … ♪`) only on evidence: the audio tagger's *Singing* score (not just *Music*) covers at least half of the cue, or the voice detector found no speech under it. Anything else is dialogue over background music and is not marked. The thresholds (a second counts as singing at a *Singing* score of 0.3; half of the cue must be covered) are first guesses and have not been measured on real episodes yet. If neither detector ran, the old rule applies (text from a long gap or music is lyrics).
- **Whisper hallucinations.** Cues that hole repair or `--fill-gaps` add are checked against a per-language list (English, Italian, Spanish, French, German) of phrases Whisper makes up over music and silence: "thanks for watching", "subscribe to the channel", subtitle credits ("sottotitoli a cura di …", "subtitles by …"), amara.org. A cue that is one of them as a whole is dropped and logged; short real dialogue such as "Grazie." stays. The main transcript is never filtered.
- **Lyrics (continued).** Lyrics are kept in any language. In two-pass mode, lyrics already in the target language (at least 20 letters, checked offline) are copied as they are; other lyrics are translated and keep their marks.

The run log lists each hole with its time, its kind and the result. Speech holes that are still empty are written to `<subtitle name>.holes.txt` next to the subtitles (for example `video.es.holes.txt`), so you can jump to them; the file is removed when a later run leaves no holes. `--skip-hole-repair` turns all of this off.

**Repairing an episode you already translated.** `--repair-only` works on an existing pair, without transcribing or translating the whole file again:

```bash
python video_subtitles.py /path/to/show/ \
  --api-url http://gpu-server:8000 \
  --language es \
  --translate-to en \
  --llm-url http://litellm:4000 \
  --llm-model your-model-name \
  --repair-only
```

It reads `<name>.es.srt` and `<name>.en.srt`, repairs the holes in the Spanish file with the video's audio, sends only the new cues to the LLM (with the 5 cues before each as context), and adds them to the English file by time. Every other English cue keeps its text and timing; a lengthened Spanish cue gives its new end time to the English cue. Both files are written back with the same timecodes. If either file is missing, or the two files do not have the same timecodes, the video fails with a clear message and nothing is written. Without `--repair-only`, a video whose files all exist is still skipped, so a daily run over a folder does not re-check finished episodes.

When only `<name>.<source>.srt` exists (for example after a failed translation), it is repaired before it is translated.

### 3b. Local French to English Translation (CPU or Local CUDA)
Translate locally without any remote network server:
```bash
python video_subtitles.py french_clip.mp4 \
  --task translate \
  --language fr \
  --model medium
```

### 4. Basic Transcription (Single File)
Generate a standard `.srt` subtitle file for a video using the default `medium` model:
```bash
python video_subtitles.py /path/to/lecture.mp4
```

### 5. Generate Both SRT and VTT with Language Code
Transcribe a Spanish video and generate both `.srt` and `.vtt` subtitles:
```bash
python video_subtitles.py interview.mkv --language es --output-format both
```

### 6. Batch Directory Mode
Process all video files (`.mp4`, `.mkv`, `.mov`, `.webm`, etc.) in a folder, saving outputs to a dedicated subtitles folder:
```bash
python video_subtitles.py /path/to/videos/ --output-dir /path/to/subtitles/ --output-format both
```

---

## Existing subtitles

By default the tool never overwrites subtitles that are already there. Before it does any work, it works out the final subtitle files the run would write, and checks two things:

- **Subtitle files.** If a final file already exists (for example `video.en.srt` when `--translate-to en`), the video is refused. A half-finished `srt`+`vtt` pair counts, and each existing file gets one line:

  ```text
  subtitles for "en" already exist: video.en.srt — use --overwrite to recreate subtitles in en
  ```

- **Embedded tracks.** If the input video already carries a subtitle track in the language the run makes, the video is refused the same way, and the line names the track:

  ```text
  subtitles for "en" already exist: embedded track #2 in video.mkv — use --overwrite to recreate subtitles in en
  ```

  Tracks count from 1, and the check never blocks on doubt: an untagged track, a run with no known language, or an `ffprobe` that is missing, fails or times out only logs a warning, and the subtitle-file check still applies.

The language the run makes is `--translate-to`, else `en` for `--task translate`, else `--language`; the message names it (`--sub-lang-tag` first, then `--language`, then `the spoken language`).

`--overwrite` recreates the subtitles. In batch mode the other videos are still processed, and the run ends with a summary of everything it refused:

```text
Done! Successfully processed 3/5 file(s), refused 2 with existing subtitles in 12.4s.
Refused 2 video(s) with existing subtitles (use --overwrite to recreate):
  /path/to/videos/a.mkv: /path/to/videos/a.en.srt
  /path/to/videos/b.mkv: /path/to/videos/b.en.srt
```

The exit code is **3** when any video was refused, **1** for a runtime failure (which takes precedence), **2** for a usage error, and **0** when everything was written.

Some cases are exempt on purpose: `--embed` reuses existing subtitle files instead of refusing them, an existing source-language file in two-pass mode is reused to resume a failed translation, an existing `<name>_subtitled` video keeps its quiet skip, and `--repair-only` works on existing files.

With `--embed --overwrite`, the new video keeps only the new subtitle track: every source subtitle track, in any language, is dropped.

---

## Check your subtitles

`--check` reads subtitles you already have and tells you what is wrong with them and which settings to try next. It calls no speech-to-text or translation model, makes no network request and writes nothing, so it is safe to run on a finished file, a hand-edited file, or a whole season before you start over. Because results depend on the model and the settings, the fastest way to a good file is to measure, change one setting, and measure again.

```bash
# A video: its subtitle files are found the same way a run writes them
python video_subtitles.py episode.mkv --check --language es --translate-to en

# A single subtitle file
python video_subtitles.py episode.es.srt --check --language es

# A translation checked against its source, cue by cue
python video_subtitles.py episode.es.srt --check --against episode.en.srt --language es --translate-to en
```

For a video, the files are found by the export naming: `<name>.srt`/`<name>.vtt`, or `<name>.<language>.srt`/`.vtt` when `--language` and `--translate-to` are given, in `--output-dir` when one is set. `--output-format` picks the format to read; without it the SRT is checked, and the VTT only where there is no SRT. `--sub-lang-tag` is not used, because it names one transcript rather than a source and a translation.

Only read-only options can be combined with `--check` (`--language`, `--translate-to`, `--max-line-len`, `--max-lines`, `--min-hole`, `--api-url`, `--llm-url`, `--llm-model`, `--fill-gaps*` and their keys). An option that would write files is a usage error, so checking can never overwrite a good file.

### What each check means

| Check | What it means | Severity |
|---|---|---|
| `repeated_cues` | The same line three or more cues in a row: the transcript looped. The instrumental-music cue may repeat. | `warn`; `error` at 10 or more in a row |
| `overlap` | A cue starts before the cue before it ends, so the two are on screen together. | `warn` |
| `long_cue` | A cue stays on screen for more than 7 seconds. | `warn` |
| `reading_speed` | A cue carries more than 20 characters per second of its own duration. | `warn` |
| `empty_cue` | A cue with no text. | `warn` |
| `past_media_end` | A cue ends after the media ends, so its tail is cut off. Needs the media length (from `ffprobe`). | `warn`; `error` when the cue starts after the end |
| `speech_hole` | The voice detector hears speech that no cue covers, for at least `--min-hole` seconds (default 1.5), or speech that runs on after a cue ends. Needs the video's audio. | `warn` |
| `music_hole` | A stretch of music of 3 seconds or more with no cue and no speech hole: lyrics may be missing. Needs the audio and the cached music tagger. | `warn` |
| `language_drift` | More than 10% of the scored cues are in another language than the file's: the transcript drifted. Needs a known language. | `info`; `error` above the limit |
| `missing_cue` | Translation pair: a source cue with no translated cue. | `error` |
| `merged_cues` | Translation pair: one translated cue holds two or more source cues. | `warn` |
| `split_cue` | Translation pair: one source cue is split across several translated cues. | `warn` |
| `extra_cue` | Translation pair: a translated cue with no source cue. | `warn` |
| `misaligned` | Translation pair: a cue's start or end is more than 0.5 s away from its source cue. | `warn` |
| `untranslated` | Translation pair: a line is identical to the source, or still in the source language. Lines with fewer than 20 letters are not scored. | `error` |
| `wrong_language` | Translation pair: a line is not in the target language. | `error` |
| `length_ratio` | Translation pair: a translation under 0.3 or over 3 times the length of its source line. | `warn` |
| `filler` | Translation pair: three or more different source lines all get the same translation. | `warn` |
| `over_line_limits` | Translation pair: a translated cue does not fit `--max-line-len` × `--max-lines`. | `warn` |

A check that needs something the input does not have says `skipped: <why>` instead of failing, for example `skipped: no media duration` for a bare subtitle file, `skipped: no audio` for the speech and music checks, `skipped: music model not downloaded` when the YAMNet tagger is not in the Hugging Face cache (it is never downloaded), and `skipped: language unknown` when neither the flags nor the file name give a language.

### An example report

`fixtures/check/loop.srt` ships with the repository so the output below can be tested. Run:

```bash
python video_subtitles.py fixtures/check/loop.srt --check --language en
```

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

The first line names the file and counts the findings by severity. The findings then come grouped by check, each with its time range and one line of evidence, and under the group are the settings to try, in the order to try them. `try:` is a command you can run as printed. `try (template):` carries a quoted, labelled placeholder (here `'<your-video-file>'`, because a bare `.srt` has no video next to it); fill the placeholder in before you run it. The checks that could not run are listed at the end with their reason.

A file with nothing to report looks like this:

```bash
python video_subtitles.py fixtures/check/good.srt --check --language en
```

```text
fixtures/check/good.srt: 0 finding(s) (0 error, 0 warn, 0 info)
  past_media_end: skipped: no media duration
  speech_hole: skipped: no audio
  music_hole: skipped: no audio
```

### The try-again loop: check, change settings, run, check

1. **Check** one episode. Run `--check` on the files you have and read the findings and the `try:` lines under each.
2. **Change one setting.** Take the first suggestion, or the one that matches what you see. A suggestion is built from the flags you gave `--check`, plus the setting it suggests, and it always carries `--overwrite`, without which a run refuses subtitle files that already exist. Fill in the placeholders of a `try (template):` command first.
3. **Run** that command. It writes new subtitle files, replacing the old ones.
4. **Check again.** Run the same `--check` command on the new files. When the finding is gone, keep those settings for the rest of the show. When it is still there, go back to step 2 and try the next suggestion.

The suggestions come from a fixed table in code, not from a model, and they are what the owner found works for these problems: a loop gets sampling settings (`--beam-size 1 --temperature 0.2`) and another model, or Parakeet for Italian, which Whisper loops on; holes get `--fill-gaps`, a lower `--min-hole` or no VAD; language drift gets `--language` (in a translated file, the translation's settings instead: a cue the pair report already flags as untranslated or in the wrong language is reported there only); a translation problem gets another `--llm-model` or `--llm-url`; a timing problem gets the line limits. A suggestion is a starting point, not a promise: check again after every run.

### Exit codes and `--json`

The exit code is **0** when checking completes with no `error` or `warn` finding (a report with only `info` findings counts as clean), **1** when it completes with at least one, and **2** for a usage error or a path that is missing, unreadable, unsupported or a directory.

`--json` prints the same report as one JSON object with a stable schema, for scripts. [docs/check-report.md](docs/check-report.md) has the text layout, the JSON schema (version 1, field by field) and the exit-code table.

---

## Choosing a Speech-to-Text Setup

No single speech-to-text model or setting works best for every video. Results depend on the language, the accent, the background sound, and the length of the file. The same model can be the best choice for one show and the worst for the next. For this reason, the tool supports more than one speech-to-text backend, and options that fix the problems each one has:

- **Whisper** (local, or a remote server with `--api-url`): about 99 languages. On long files it can loop, which means it repeats one line for minutes.
- **Parakeet** (the included server, see [Parakeet Server](#parakeet-server-optional)): 25 European languages. It rarely loops and is much faster. It skips noisy speech, and on some accents it switches to English words.
- **`--fill-gaps`**: sends the spots with no subtitles to Whisper again as short clips, to recover shouting and speech over loud music.
- **`--temperature`, `--model`** (for example `large-v2` instead of `large-v3`): other Whisper settings that can stop a loop.

### Results from real shows

| Show | Audio | Setup | Result |
|---|---|---|---|
| Culte (2024) | French, 47 min | Whisper `large-v3` | Looped: one line 38 times. Translation stopped. |
| Culte (2024) | French, 47 min | Whisper `large-v3`, `--temperature 0.2` | Looped worse: one line 123 times. |
| Culte (2024) | French, 47 min | Whisper `large-v2` | Worked. |
| Culte (2024) | French, 12 episodes | Parakeet | Worked on all 12, with no loops. About 12 seconds per episode for the speech-to-text step. |
| Juegos de amor y poder (2025) | Mexican Spanish, 49 min | Parakeet | Missed 7% of the lines (shouting, parties). 23 lines had English words mixed in, such as "And you también". |
| Juegos de amor y poder (2025) | Mexican Spanish, 49 min | Whisper `large-v3` | No loops and no English words, but missed 10% of the lines. |
| Juegos de amor y poder (2025) | Mexican Spanish, 49 min | Whisper `large-v3`, `--fill-gaps` | Missed 4% of the lines. Some recovered lines in loud scenes were misheard. |

The missed-line numbers come from a comparison with the human-made subtitles in the video file.

### How to choose

1. **Test one episode first.** Do not start with a whole season.
2. **Start with Whisper** for most languages. Add `--fill-gaps` if the show has loud music, action, or party scenes.
3. **Watch the log.** If it shows a `Possible transcription loop` warning with 10 or more repeats, or translation stops, try Parakeet (for European languages) or Whisper `--model large-v2`.
4. **Watch a few minutes with subtitles.** Check one quiet scene and one loud scene. If you see English words in the source-language file, or long blank spots, change the setup and test again.
5. **When one setup works, run it on the rest of the show.** Keep the same setup for the whole season, so the subtitles stay consistent.

| What you see | What to try |
|---|---|
| The same line repeated many times | Parakeet, or Whisper `--model large-v2` |
| Blank spots in loud or busy scenes | `--fill-gaps` (with `--fill-gaps-url` when you use Parakeet) |
| English words inside non-English subtitles | Whisper instead of Parakeet |
| A language Parakeet does not support (e.g. Japanese, Korean, Chinese, Arabic) | Whisper |
| A line stays on screen after the speaker stops | Keep VAD on (do not use `--no-vad`) |

### Parakeet or Whisper?

| | Parakeet TDT 0.6B v3 | Whisper |
|---|---|---|
| Languages | 25 European languages | About 99 languages |
| Repeat loops on long files | Rare | Common in some files |
| Shouting, speech over loud music | Often skipped, with no text | Skipped when VAD is on; use `--fill-gaps` |
| Mixing in English words | Sometimes, on accented speech (e.g. Mexican Spanish) | Rare when `--language` is set |
| Translation | No (use `--translate-to`) | To English only (`--task translate`) |
| Speed (speech-to-text step) | About 12 seconds for 40 minutes on an RTX 3090 | About 3 minutes for 47 minutes |
| GPU memory | About 2-3 GB | About 3-4 GB for `large-v3` |

---

## Choose the engine per language

No single engine is best in every language, and the engines fail differently per show ([see the table above](#results-from-real-shows)). An engines file records what works for your files: each language picks its own engine — Whisper for Spanish, Parakeet for Italian — with a per-language list of fallbacks for loops. The repository ships a commented example, `engines.example.yaml`, and this section explains it:

```yaml
# Transcription engines, picked by language. See the README section
# "Choose the engine per language" for what each part does.
#
# Copy this file to ~/.config/video-subtitles/engines.yaml (or pass it with
# --engines-file, or list it in $VIDEO_SUBTITLES_ENGINES) and adapt the table
# to what works for your files. A .json file with the same keys works too.
#
# The keys:
#   engines   the named engines you can use. type is "local" (faster-whisper in
#             this process) or "api" (any OpenAI /v1/audio/transcriptions server).
#   languages the table. Each language code maps to an ordered list of engine
#             names: the first is used, the rest are fallbacks for looping spans.
#   default   the list for languages with no entry and for an unknown language.

engines:
  whisper:
    type: local          # faster-whisper in this process
    model: large-v3
  parakeet:
    type: api            # any OpenAI-compatible speech-to-text server
    url: http://localhost:8000/v1
    model: parakeet-tdt
    api_key_env: PARAKEET_API_KEY   # the NAME of an env var that holds the key; a key is never written in this file

languages:
  # The owner's table: Whisper works for Spanish, Parakeet for Italian
  # (Whisper loops on Italian). First is used; the next ones are fallbacks.
  es: [whisper, parakeet]
  it: [parakeet, whisper]

default: [whisper]
```

### The file and its precedence

The engines table is `engines.yaml` or `engines.json` (the same schema). With no `--engines-file` you copy the example — or write your own file — to `~/.config/video-subtitles/engines.yaml`. It is found in this order:

1. `--engines-file PATH`
2. `$VIDEO_SUBTITLES_ENGINES`
3. `~/.config/video-subtitles/engines.yaml|json`
4. built-in defaults: one local Whisper engine for every language, so a user with no file sees no change.

An explicit `--model` or `--api-url` on the command line always wins for that run, overriding the file. Direct `--task translate` ignores the file (Parakeet cannot translate; one log line says the file is ignored), while `--translate-to` is not affected and still uses it. Per video, the language is `--language` when given; otherwise, when the first `default` engine is local, one 30-second local Whisper probe on the extracted audio detects it (no full transcription, no network call). An unknown or unlisted language uses `default`, and the log says the source language is unknown.

A file that cannot be read or does not validate stops the run with a plain message and exit code 2: an unknown engine name in `languages` or `default`, an unknown `type` (only `local` or `api`), a missing `url` on an `api` engine, an `api` engine whose `api_key_env` variable is not set, or two language keys that normalise to the same code (`Spanish` and `es`).

### `--show-engines`

`--show-engines` prints the resolved choice per language and where the config came from, then exits 0. It needs no video, so `input` may be omitted. With the example file (export the engine's key env var first, see below):

```text
$ python video_subtitles.py --show-engines --engines-file engines.example.yaml
engines (engines.example.yaml)
  es: whisper, parakeet
  it: parakeet, whisper
  default: whisper
```

With no file at all, `--show-engines` reports the built-in defaults instead.

### Fallback on loops

When transcription loops — 10 or more identical cues in a row — each looping span is re-transcribed as its own audio clip with the next engine in the language's list, in order, until one returns cues with no 10-cue loop; the version without the loop is kept. One INFO log line per repaired span names the file, the span's time range and the repairing engine, and the `stages['engine_fallback']` counter reports the span, attempt, repaired and unresolved counts. If every engine in the list still loops (or fails) on a span, the original cues stay and a warning names the span. `--no-engine-fallback` turns the fallback off; the existing 3-cue repetition warning is unchanged.

### Keys: by env var only

`api_key_env` names the environment variable that holds the API key — never the key itself, so a config file can be shared or committed. On load, any value that looks like a key is refused (exit code 2): a value starting `sk-` or `gsk_`, a 32-character-or-longer token, or a `url` with a user, password or query string. The named env var must be set before the engine is used (even for `--show-engines`), so with the example above:

```bash
export PARAKEET_API_KEY="<your key>"   # in your environment, never in the file
python video_subtitles.py /path/to/italian_show/ --language it
```

Then `it` runs on Parakeet, and a span that loops on Parakeet falls back to Whisper.

---

## Filling Gaps

VAD skips speech it cannot tell apart from noise, such as shouting or talking over loud music. Parakeet skips the same speech. Without VAD, Whisper hears it, but on a full episode it often loops (one test repeated "¡Gracias!" 1,254 times).

`--fill-gaps` gets both: after the main pass, it finds every span of 3 seconds or more with no words, and sends each one to Whisper as its own short clip with VAD off. A short clip cannot loop for long. Lines that Whisper itself rates as likely noise (no-speech probability over 0.6, average log probability under -1.0, or compression ratio over 2.4) are dropped, and so are 3 or more identical lines in a row.

```bash
python video_subtitles.py /path/to/spanish_show/ \
  --api-url http://gpu-server:8000 \
  --language es \
  --fill-gaps \
  --translate-to en \
  --llm-url http://litellm:4000 \
  --llm-model your-model-name
```

On a 49-minute Mexican Spanish episode, measured against the human subtitles in the file, Whisper alone missed 10% of the lines. With `--fill-gaps` it missed 4%, and added 7 short lines (such as "¡Salud!") with no human line at that time. It took about 1 minute more.

When `--api-url` points at a Parakeet server, set `--fill-gaps-url` to a Whisper server. Gap filling works only for `--task transcribe`.

---

## Parakeet Server (Optional)

Whisper can get stuck on long files and repeat one line for minutes. NVIDIA Parakeet TDT 0.6B v3 does not decode word by word from its own past output, so it rarely loops. It is also much faster. `servers/parakeet/` contains a small server that runs Parakeet behind the same OpenAI-compatible API that `--api-url` uses, so `video_subtitles.py` needs no change.

See [Choosing a Speech-to-Text Setup](#choosing-a-speech-to-text-setup) for when to use Parakeet instead of Whisper.

### Limitations

- **Noisy speech is skipped.** Parakeet returns no text for shouting or speech over loud music. Add `--fill-gaps --fill-gaps-url <whisper-server>` to fill those spots with Whisper.
- **Always pass `--language`.** Parakeet detects the language internally but does not report it. Without `--language`, the source subtitle file is named `<name>.und.srt`.
- **No translate mode.** `--task translate` fails with Parakeet. Use `--translate-to` with a text LLM instead.
- **No decoding options.** `--temperature` and `--model` are ignored. The server always uses the model set in `PARAKEET_MODEL`.

### Run the server

You need Docker with the NVIDIA Container Toolkit on a machine with an NVIDIA GPU.

```bash
cd servers/parakeet
docker compose up -d --build
```

The first build installs NeMo and takes several minutes. The first start downloads the model to `./hf-cache`. The server listens on port 8083.

Settings (environment variables in `docker-compose.yml`):

| Variable | Default | Description |
|---|---|---|
| `PARAKEET_MODEL` | `nvidia/parakeet-tdt-0.6b-v3` | Hugging Face model name |
| `PARAKEET_CHUNK_SECONDS` | `120` | Long audio is cut into chunks of about this length, at the quietest point near each cut |
| `PARAKEET_BATCH_SIZE` | `4` | Chunks sent to the GPU at once |

### Use it

```bash
python video_subtitles.py /path/to/french_show/ \
  --api-url http://gpu-server:8083 \
  --language fr \
  --translate-to en \
  --llm-url http://litellm:4000 \
  --llm-model your-model-name
```

---

## Verification & Testing

A verification script using synthetic FFmpeg audio/video generation is provided to verify all core components without requiring external media files.

### Run Verification Script
```bash
python verify_video_subtitles.py
```
This tests:
1. FFmpeg presence and compatibility.
2. Synthetic 5-second beep/silence video end-to-end transcription and format checks.
3. Spoken audio video testing word-level alignment, line wrapping (<= 2 lines, <= 42 chars/line), and MP4 container soft-embedding.
4. Batch directory processing across multiple files.
5. Temp file cleanup verification.
6. French to English translation, on a remote server when `VIDEO_SUBTITLES_TEST_API_URL` is set and reachable, otherwise with the local model.

### Run Unit Tests
```bash
python -m unittest test_video_subtitles.py -v
```
All 141 unit tests (97% line coverage) verify timecode formatting, word chunking, text wrapping, VTT escaping, MP4/MKV/WebM container embedding, collision guards, directory filtering, model loading, CUDA fallback, skip/overwrite behavior, CLI validation, SRT/VTT parsing, and two-pass translation (reply checks, retries, batch splits, the loop gate, and source reuse).

To also test against a live remote server, set `VIDEO_SUBTITLES_TEST_API_URL` in `.env` (or export it in your shell):

```bash
VIDEO_SUBTITLES_TEST_API_URL=http://gpu-server:8000
```

Both the unit tests and `verify_video_subtitles.py` use this variable. Without it, the remote tests are skipped.

To test translation against a live chat API, set `VIDEO_SUBTITLES_TEST_LLM_URL` and `VIDEO_SUBTITLES_TEST_LLM_MODEL` (and `VIDEO_SUBTITLES_LLM_API_KEY` if the API needs a key).

### Run the Web Tests

See [Web demo](#web-demo) for local setup and the web test commands. The recorded service responses are also checked by `service/tests/test_web_fixtures.py`, which fails if one no longer matches the API or is missing from `manifest.json`. `web/tests/unit/samples.test.js` fails when a sample clip is missing its licence or source URL.

---

## Licence

This project is licensed under the [MIT License](LICENSE).

