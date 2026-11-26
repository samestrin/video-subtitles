# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Subtitle API service skeleton (`service/`, install with `pip install -e ".[service]"`, run with `uvicorn service.main:app`): `GET /healthz`, and an upload intake for `POST /v1/subtitles` that streams the `audio` part into a per-request temp dir (removed in a `finally`, after success and after every error), rejects bodies over 25 MB (25,000,000 bytes of audio) while they arrive with a plain 413, reads the duration with ffprobe for any format and rejects audio over 180 s with a demo code or 900 s with a visitor key with a plain 422, and makes the 16 kHz WAV for voice detection in the same temp dir. Unexpected errors return a fixed message, never the exception text. `extract_audio_track` gains an optional `temp_dir`.
- Service credentials and presets: `POST /v1/subtitles` now needs credentials in the request headers, either `X-Demo-Code` (sent to the gateway at `DEMO_GATEWAY_URL`; refused with 503 when that is not set) or `X-Model-Key` with `X-Model-Preset`, an id from `service/presets.json` (`demo`, `openai`, `groq`). The base URL always comes from the presets file or the gateway setting, never from the request, and no model route can run on a key from the server's environment. Missing credentials are 401 and an unknown preset is 400, both checked before the upload is read. The duration cap follows the resolved credential. New `GET /v1/presets` lists ids, labels and models without URLs or keys. The key is never echoed, logged or shown in `repr`; unexpected errors are now stopped inside the app and logged as a fixed line, so the server never logs their text.
- `POST /v1/subtitles` now returns subtitles: it sends the uploaded audio to the preset's speech-to-text with a 120 s timeout, runs the CLI's cue pipeline (`build_cues`), and answers `{language, cues:[{start,end,text}], translation, srt, vtt, translated_srt, translated_vtt, translation_error, duration, stages}`. Without `translate_to`, `translation`, `translated_srt`, `translated_vtt` and `translation_error` are null (the translation step is described below). `stages` lists seven steps in order (`audio_extracted`, `transcribed`, `speech_found`, `cues_built`, `lines_wrapped`, `repetition_check`, `translated`), each `ran` or `skipped` with an optional count and integer milliseconds, and no text. A speech-to-text timeout is a plain 504 `stt_timeout`; any other speech-to-text failure is a plain 502 `stt_failed`. The provider's error text never reaches the client or the log.
- `POST /v1/subtitles` now translates: with `translate_to` set to a language code (an unknown code is a plain 400 `unsupported_language`, checked before any model call), the cues go through the CLI's two-pass translation on the request's own credentials (the preset's chat model, same base URL and key, 60 s per chat call) and the response carries `translation: {language, cues}`, `translated_srt` and `translated_vtt`, with the original cue times. Translation is best effort: if it fails, the response is still 200 with the original subtitles only and `translation_error` set to `translation_failed`, or `translation_timeout` when the chat API stalls (a timed-out call is not retried). The `translated` stage reports the number of chat calls. The provider's raw reply or error body never reaches the client, and neither it, the key nor cue text is written to the log. `translate_cues` gains an optional `stats` counter of chat calls and `retry_timeouts` (default on, as before), and a chat timeout raises the new `TranslationTimeout`, a `TranslationError`.
- Release workflow: pushing a `v*` tag builds the sdist and wheel and attaches them to a GitHub release (no PyPI upload; only the release job gets `contents: write`, and every action is pinned to a full commit SHA). CI gains an `actionlint` job (pinned actionlint release, checksum-verified) and a `python -m build` job that verifies both artifacts exist. New hygiene tests keep the newest CHANGELOG version heading equal to the `pyproject.toml` version and inspect every built-sdist member, failing on `.env`, anything under `.git`, or a secret-bearing file.
- Language check in two-pass mode, on by default: before translation, an offline detector (`lingua-language-detector`, pinned in `requirements.txt`; models ship in the wheel, no network call) checks each source cue with at least 20 letters. If more than 10% of them are in another language than `--language` (or the detected language), the file stops with exit code 1 and a plain error that gives the count, the language, the cue ranges, example lines, and the advice to re-transcribe with Whisper and `--language`. Parakeet can drift, for example from Spanish into English. The source file is kept. Cues marked as lyrics with `♪` are not counted, so a song in another language does not stop the file (EST-8834). If the detector does not know the language, a warning is logged and the file is translated. `--skip-lang-check` turns it off and `--lang-check-threshold` sets the share. `detect_language_drift` and `language_drift_error` are public, so the service can use them later.
- Docs for the subtitle API service: `docs/api.md` writes down `POST /v1/subtitles` (headers, multipart fields, every response field, the seven stage ids and the full error table), `GET /v1/presets` and `GET /healthz`, and the README gains a short service section that links it. The service's OpenAPI document now publishes the multipart request body and an enum of every `error` code and of the seven stage ids, and `service/tests/test_api_docs.py` fails when the page and the document drift apart in either direction. Route behaviour and the response JSON shape are unchanged: the response models only gained narrower field types (`Stage.id` is now the stage-id enum and `ErrorResponse.error` the error-code enum), which the routes never validate against because they return the JSON bodies directly.

## [0.2.0] - 2026-11-25

### Added

- Repo hygiene: `.gitignore` now excludes `.planning/`, `.cadence/` and `.claude/` (planning docs live in the private `video-subtitles-planning` repo), and `test_repo_hygiene.py` fails if any tracked file path has one of those components or if the `.gitignore` entries go missing. The check is tested both ways: it catches a temp repo with `.planning/x.md` tracked and passes on the real tree and on three known-good layouts.

- CI: `.github/workflows/ci.yml` runs on every push and pull request on Python 3.9 and 3.12 — installs FFmpeg, `pip install -e .` plus test dependencies, `ruff check` (rules E4/E7/E9/F), and `pytest` with coverage gated by a `fail_under` floor in `pyproject.toml`. Actions are pinned to full commit SHAs and the workflow only gets `contents: read`. Remote-server and live-LLM tests skip themselves in CI (unset `VIDEO_SUBTITLES_TEST_*` variables); FFmpeg tests run. New `test_ci.py` checks the workflow and the coverage/ruff configuration.
- Packaging: `pyproject.toml` (setuptools) makes the tool installable with `pip install .` — version 0.2.0, MIT licence, Python >= 3.9, dependencies read from `requirements.txt` (no second list), and a `video-subtitles` console command. New `test_packaging.py` checks the installed metadata, the console script's `--help` against the parser, and importing the module from outside the repo.
- MIT `LICENSE` (Copyright (c) 2026 Sam Estrin) and `VISION.md` (Purpose, Audience, Out of scope: no sale, no storage of visitor media, no accounts), with `test_repo_hygiene.py` tests that keep both in place.
- Two-pass translation: `--translate-to LANG` transcribes the speech in its original language with Whisper, then translates the subtitle text with a text LLM behind any OpenAI-compatible chat API (`--llm-url`, `--llm-model`, `--llm-api-key`, or the `VIDEO_SUBTITLES_LLM_*` variables). It writes `<name>.<source>.srt` and `<name>.<target>.srt` with the same timecodes. This replaces Whisper translate mode for long files, which looped in 7 of 8 Petra episodes, and it can translate to any language, not only English.
- Every LLM reply is checked in code: the cue IDs must come back exactly, in order, with no empty text. A bad reply is sent again (2 retries), then the batch is split in half. A translation that is too long for the cue is shortened once; if it is still too long, it uses extra lines instead of dropping words.
- Loop gate: in two-pass mode, a run of 10+ identical source cues stops the file before translation, so a Whisper loop is never translated. The source file is kept for inspection.
- An existing source-language file is reused when `--language` is set, so a failed translation does not need another Whisper pass. `--overwrite` transcribes again.
- `--sub-lang-tag` appends a language code to subtitle filenames (e.g. `en` produces `video.en.srt`), so media servers such as Plex display the track's language instead of "Unknown".
- Repetition guard: runs of 3+ consecutive identical cues are flagged with a `Possible transcription loop` warning. Whisper in translate mode with beam search can latch onto a phrase during silence and repeat it until the end of the file (this happened in 7 of 8 Petra episodes); the warning names the file, the cue range, and the repeated text, and suggests re-transcribing with sampling decoding.
- Cue timing fixes: each subtitle ends ~0.5s after the speech under it stops, using Silero VAD speech regions detected from the temporary WAV; speech that starts just before the next subtitle's start belongs to that subtitle. Cues with no detected speech are left alone, and cues never get longer. If voice detection fails, a warning is logged and Whisper end times are kept. `--no-vad` disables it.
- Reading-time cap as a backup: a cue never stays on screen much longer than it takes to read it (12 chars/s + 0.8s pad, between 1.5s and 7s).
- `servers/parakeet/`: a small Docker server that runs NVIDIA Parakeet TDT 0.6B v3 behind the OpenAI-compatible speech-to-text API, so `--api-url` can use it with no code change. Parakeet rarely loops on long files. It does not report the detected language, so pass `--language`.
- `--fill-gaps` (with `--fill-gaps-url` and `--fill-gaps-model`): after the main pass, each 3s+ span with no words is transcribed again with Whisper as its own short clip with VAD off, so shouting and speech over loud music are no longer lost. Lines Whisper rates as noise, and runs of 3+ identical lines, are dropped. On a Mexican Spanish episode, missed lines fell from 10% to 4%.

### Changed

- README installation now uses `pip install .` and the README links to the MIT `LICENSE`.
- `detect_speech_regions` reads the temporary WAV with the stdlib `wave` module instead of `faster_whisper.audio.decode_audio`, which calls `av.open(..., metadata_errors="ignore")` — a keyword the current PyAV releases do not accept (faster-whisper 1.2.1, PyAV 19.x).
- Test suite grew to 109 tests, covering VAD-based cue trimming, the reading-time cap, the loop detector, the language-tag filenames, and the new CLI option.

## [0.1.0] - 2026-09-28

First MVP release.

### Added

- `video_subtitles.py` CLI that extracts audio from a video with FFmpeg and writes SRT, WebVTT, or both (`--output-format`).
- Local transcription with `faster-whisper` (default model `medium`), with automatic CUDA/CPU and compute-type selection (`--device`, `--compute-type`).
- CPU fallback when CUDA fails, both when the model loads and during transcription.
- Remote transcription on a faster-whisper-server or OpenAI-compatible API (`--api-url`, default model `large-v3`), with optional Bearer auth (`--api-key` or `VIDEO_SUBTITLES_API_KEY`) and a configurable timeout (`--api-timeout`).
- Translation of foreign speech to English subtitles (`--task translate`).
- Readable subtitle cues: at most 2 lines of 42 characters by default (`--max-lines`, `--max-line-len`), balanced line breaks, and new cues at pauses, sentence ends, and after 6 seconds, using word-level timestamps.
- Soft-embedding of subtitles into a `<name>_subtitled` copy of the video (`--embed`) for MP4, M4V, MOV, MKV, and WebM, with an ISO 639-2 language tag. A failed embed marks the file as failed and keeps the subtitle files.
- Batch mode for directories. The model loads once, hidden files and folders are skipped, and `--output-dir` mirrors the input folder tree.
- Safe re-runs. Videos with all requested outputs are skipped, only missing outputs are written, and existing files (including hand edits) are kept unless `--overwrite` is given.
- Atomic subtitle and embedded-video writes, so an interrupted run never leaves a partial file that later runs would skip. Subtitle files keep normal read permissions for media servers.
- Word joining that follows the segment text, so Chinese and Japanese subtitles have no spaces between characters and pieces like `Q&A` stay together.
- `.env` support for `VIDEO_SUBTITLES_API_KEY` and `VIDEO_SUBTITLES_TEST_API_URL`, with a `.env.example` template.
- Progress bar for local transcription.
- Unit test suite (94 tests, 97% line coverage) and an end-to-end verification script (`verify_video_subtitles.py`).

[Unreleased]: https://github.com/samestrin/video-subtitles/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/samestrin/video-subtitles/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/samestrin/video-subtitles/releases/tag/v0.1.0
