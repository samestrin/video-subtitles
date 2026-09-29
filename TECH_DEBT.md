# Technical Debt & Deferred Improvements

This document tracks all **MEDIUM** and **LOW** severity findings identified during the multi-agent code review conducted by `atcr` (10 independent reviewer agents) and an adversarial code review by Gemini Flash.

All **CRITICAL** and **HIGH** severity defects have been resolved in the codebase for this shippable MVP. The items below represent non-blocking architectural refinements, edge-case hardening, style unifications, and future feature enhancements deferred to future iterations.

---

## Summary Matrix

| ID | Source | Severity | Category | Component | Summary | Target Milestone |
|---|---|---|---|---|---|---|
| TD-01 | ATCR #6 | MEDIUM | Architecture | `video_subtitles.py` | Consolidate `transcribe_video_file` parameters into `TranscriptionConfig` dataclass | v1.1 Refactor |
| TD-02 | ATCR #42 | MEDIUM | Networking | `request_remote_inference` | Granular `httpx.Timeout` configuration (connect, read, write, pool) | v1.1 Network |
| TD-03 | Adversarial #7 | MEDIUM | Performance | `request_remote_inference` | Stream audio payloads via generator rather than reading full WAV into memory | v1.1 Performance |
| TD-04 | Adversarial #8 | MEDIUM | Internationalization | `format_cue_lines` | CJK and full-width character width handling via `unicodedata.east_asian_width` | v1.2 i18n |
| TD-05 | Adversarial #10 | MEDIUM | Audio / FFmpeg | `extract_audio_track` | Multi-track audio stream selector (`--audio-track` flag) | v1.2 Features |
| TD-06 | ATCR #26 | MEDIUM | Chunking | `chunk_words_into_cues` | Configurable sentence-end length threshold (currently fixed at 28 chars) | v1.1 Heuristics |
| TD-07 | ATCR #46 | MEDIUM | FFmpeg Embedding | `embed_subtitles_into_container` | Dynamic subtitle stream index targeting for `-metadata:s:s:{idx}` | v1.1 Embedding |
| TD-08 | ATCR #18 | MEDIUM | Typing | `TranscriptionResult` | Enforce cue list immutability via `Sequence[SubtitleCue]` or tuple | v1.1 Types |
| TD-09 | ATCR #20 | LOW | Formatting | `format_timestamp` | Log warning on negative timestamp clamping instead of silent clamp | v1.1 Cleanup |
| TD-10 | ATCR #21 | LOW | Formatting | `split_long_word` | Deprecate redundant `max_len` parameter in favor of `max_line_len` | v1.1 Cleanup |
| TD-11 | ATCR #32 | LOW | Code Quality | `load_whisper_model` | Replace candidate deduplication loop with `dict.fromkeys` ordered set | v1.1 Cleanup |
| TD-12 | ATCR #43 | LOW | Output Formatting | `render_vtt` | Suppress blank `WEBVTT` header block when cue list is empty | v1.1 Formatting |
| TD-13 | ATCR #8, 9, 15 | LOW | Tests & Verification | Test Suite | Consolidate synthetic media generator fixtures in `test_video_subtitles.py` | v1.1 Tests |
| TD-14 | Adversarial #9 | LOW | Features | Exporters | Support advanced subtitle formats (ASS / SSA with styles) | v1.3 Features |

---

## Detailed Item Specifications

### TD-01: Configuration Dataclass for Transcription Parameters
- **Severity:** MEDIUM
- **Component:** `video_subtitles.py` (`transcribe_video_file`)
- **Description:** `transcribe_video_file` currently accepts 14 individual positional and keyword arguments (`video_path`, `model`, `api_url`, `task`, `language`, `vad_filter`, `word_timestamps`, `beam_size`, `temperature`, `max_line_len`, `max_lines`, `show_progress`, `remote_model`, `api_timeout`).
- **Remediation Plan:** Define a `@dataclass(frozen=True) class TranscriptionOptions` to encapsulate model and formatting settings, decoupling invocation from the underlying engine parameters.

### TD-02: Granular Network Timeouts for Remote Inference
- **Severity:** MEDIUM
- **Component:** `video_subtitles.py` (`request_remote_inference`)
- **Description:** Remote requests currently apply a single float timeout (`timeout=600.0`). A slow socket handshake or high upload latency on large audio files can consume the entire timeout pool before the remote Whisper server begins inference.
- **Remediation Plan:** Replace single float with `httpx.Timeout(connect=15.0, read=timeout, write=120.0, pool=10.0)`.

### TD-03: Streaming Request Body for Large Audio Uploads
- **Severity:** MEDIUM
- **Component:** `video_subtitles.py` (`request_remote_inference`)
- **Description:** For 2-hour video files, a 16kHz mono 16-bit WAV file can reach ~230 MB. Uploading via `files={"file": (wav_path.name, f, "audio/wav")}` loads file chunks, but utilizing streaming multipart generators prevents peak RSS memory spikes during concurrent batch execution.
- **Remediation Plan:** Implement chunked file streaming generator in `httpx` multipart payload upload.

### TD-04: CJK and Full-Width Character Width Calculation
- **Severity:** MEDIUM
- **Component:** `video_subtitles.py` (`split_long_word`, `can_fit_in_cue`, `format_cue_lines`)
- **Description:** Line length checks currently rely on `len(text) <= 42`. In East Asian languages (Chinese, Japanese, Korean), full-width glyphs take double the visual screen width compared to Latin characters. A 42-character CJK line spans 84 terminal/video columns and can overflow screen bounds.
- **Remediation Plan:** Use `unicodedata.east_asian_width` to calculate display column widths (1 for half-width/Latin, 2 for full-width 'F'/'W' glyphs).

### TD-05: Multi-Track Audio Stream Selector
- **Severity:** MEDIUM
- **Component:** `video_subtitles.py` (`extract_audio_track`)
- **Description:** FFmpeg audio extraction currently demuxes using `-vn`, which selects the default primary audio stream. In videos with commentary tracks, multi-language audio (e.g. English track 1, Director Commentary track 2), or descriptive audio, users cannot select specific audio tracks.
- **Remediation Plan:** Add `--audio-track` CLI option (defaulting to 0) and pass `-map 0:a:{args.audio_track}` to FFmpeg during demuxing.

### TD-06: Configurable Sentence-End Heuristic Threshold
- **Severity:** MEDIUM
- **Component:** `video_subtitles.py` (`chunk_words_into_cues`)
- **Description:** Sentence breaking heuristic triggers when word ends with `.` / `!` / `?` and accumulated cue length exceeds 28 characters (`len(...) >= 28`). This hardcoded value works well for English, but may cause premature line breaks in languages with longer average word lengths (e.g. German).
- **Remediation Plan:** Expose `--sentence-break-min-chars` with a default of 28.

### TD-07: Dynamic Subtitle Stream Metadata Indexing
- **Severity:** MEDIUM
- **Component:** `video_subtitles.py` (`embed_subtitles_into_container`)
- **Description:** Subtitle track language tag currently uses `-metadata:s:s:0 language={language}`. When embedding into a container that already has 2 subtitle streams, the newly added stream is stream #2, but FFmpeg overwrites metadata on stream #0.
- **Remediation Plan:** Probe container stream layout via `ffprobe` prior to muxing and set `-metadata:s:s:{new_stream_index}` appropriately.

### TD-08: TranscriptionResult Immutability
- **Severity:** MEDIUM
- **Component:** `video_subtitles.py` (`TranscriptionResult`)
- **Description:** `TranscriptionResult.cues` is typed and held as a mutable `List[SubtitleCue]`. Modifying cue lists post-transcription could cause index mismatch across multiple exporter formats.
- **Remediation Plan:** Wrap `cues` in `tuple` or expose read-only sequence property.

### TD-09 to TD-14: Code Style, Deprecations & Test Fixtures
- **Severity:** LOW
- **Remediation Plan:**
  - Deprecate `max_len` parameter in `split_long_word` in favor of consistent `max_line_len`.
  - Replace candidate deduplication loop in `load_whisper_model` with `list(dict.fromkeys(candidates))`.
  - Refactor test suite to share a centralized synthetic video fixture across unit tests rather than spawning separate testsrc processes per test method.
  - Implement ASS / SSA subtitle exporter for advanced styling and positioning.
