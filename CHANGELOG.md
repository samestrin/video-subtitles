# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/samestrin/video-subtitles/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/samestrin/video-subtitles/releases/tag/v0.1.0
