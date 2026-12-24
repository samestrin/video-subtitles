# Command-line reference

Every option of `video_subtitles.py`, with worked examples. The [README](../README.md) has the short version.

`VIDEO_SUBTITLES_OUTPUT=auto|human|axi`, from the shell (or `.env` in a source checkout), controls the output mode. `auto` selects AXI when stdout is not a terminal, `human` always keeps the original text output, and `axi` selects AXI even on a terminal. The shell wins over `.env`; explicit `--axi`, `--json` and `--min` flags force AXI. Any other setting is a usage error.

## CLI usage

```text
usage: video_subtitles.py [-h] [--engines-file ENGINES_FILE] [--show-engines]
                          [--version] [--no-engine-fallback] [--check]
                          [--recommend VIDEO] [--sample-clips N]
                          [--sample-seconds S] [--engines NAMES]
                          [--against TRANSLATED] [--axi] [--min] [--json]
                          [--full] [--model MODEL] [--device {auto,cuda,cpu}]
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
                          [--translate-to TRANSLATE_TO]
                          [--from-subs auto|LANGS] [--llm-url LLM_URL]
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
| `input` | Path to video file or directory of videos (batch mode and `--check`) | *(Read-only home view when omitted)* |
| `--version`, `-V` | Print the installed version, then exit. | `False` |
| `--engines-file` | Path to an engines YAML or JSON file. With no explicit `--model` or `--api-url`, each video uses the first engine for its `--language` or detected source language, falling back to `default` when the language is unknown or unlisted. Detection uses one 30-second local Whisper probe only when the default engine is local. Direct `--task translate` ignores the file; `--translate-to` still uses it. `--show-engines` reports the resolved configuration. Looked up in order: this path, `$VIDEO_SUBTITLES_ENGINES`, then `~/.config/video-subtitles/engines.yaml\|json`, then the built-in defaults. See [Choose the engine per language](engines.md). | `None` |
| `--show-engines` | Print the resolved transcription engine per language and where it came from, then exit. Needs no video, so `input` may be omitted. | `False` |
| `--no-engine-fallback` | Do not re-transcribe spans of 10 or more identical cues with the remaining engines in the language's list. By default, each looping span is retried in order until an engine returns cues without a 10-cue loop; the repaired span and repairing engine are logged. If none succeeds, the original cues stay and a warning is logged. | `False` (fallback on) |
| `--check` | Check subtitles you already have instead of making them, and print what is wrong with them and the settings to try next. Takes a single video or subtitle file or a folder of videos; `--against` is only valid with a single file. Reads only, with no model call and no network request; only read-only options may be combined with it. See [Check your subtitles](check.md). | `False` |
| `--recommend VIDEO` | Try every engine in the engines file on a few sample clips of one video file and rank them for its spoken language (`--language` wins over the detected one). Takes no `input`; a directory is a usage error. Cannot be combined with `--translate-to`, `--embed`, `--overwrite`, `--repair-only`, `--check`, `--from-subs`, `--show-engines` or `--task translate`, nor with `--model` or `--api-url` (it compares the engines in the engines file). Options it does not use are usage errors too, not ignored: `--against`, `--fill-gaps`, `--fill-gaps-url`, `--fill-gaps-model`, `--api-key`, `--no-engine-fallback`, `--output-format`, `--output-dir`, `--sub-lang-tag`, `--skip-lang-check`, `--lang-check-threshold`, `--skip-hole-repair`, `--min-hole`, `--min-gap`, `--min-music-gap` and `--min` (the report has no paths-only form). Prints a ranking table and, last, the `engines.yaml` line to copy (`--json`: one JSON object; off a terminal: TOON). A video with no speech, or no engine that passes the checks, exits with code 1. Writes nothing; the temporary clips are deleted. | `None` |
| `--sample-clips N` | With `--recommend`: how many clips to take (1-10). The speech time is split into N equal parts and each clip is the window with the most speech in its part, so the clips are spread over the video and skip intro music and silence. A video with less speech than N x `--sample-seconds` gives one clip of all its speech. | `3` |
| `--sample-seconds S` | With `--recommend`: the length of each clip in seconds (10-300) | `60` |
| `--engines NAMES` | With `--recommend`: the engines to compare, as comma-separated names from the engines file (`--engines-file`, `$VIDEO_SUBTITLES_ENGINES`, the user file, then the built-in defaults); by default every engine in it. An unknown name, or fewer than 2 engines, is a usage error. Each engine transcribes each clip with the spoken language and no hole repair, gap fill or engine fallback; local engines are loaded one at a time. An API engine's request times out after `--api-timeout`; a local engine has no per-clip timeout (faster-whisper cannot be interrupted). An engine that fails or times out on a clip is recorded as failed and the run goes on. | `None` |
| `--against` | With `--check`: a translated `.srt`/`.vtt` file that is checked too and compared with `input` (the source) cue by cue. | `None` |
| `--axi` | Agent eXperience Interface output: TOON on stdout and short progress on stderr. Enabled automatically when stdout is not a terminal; `VIDEO_SUBTITLES_OUTPUT` overrides that rule. See [AXI output mode](axi.md). | `False` (automatic off a terminal) |
| `--min` | Select AXI generation mode and print only written output paths, one per line. Not valid for `--check` or with `--json`. | `False` |
| `--json` | Select AXI mode and print the result as JSON instead of TOON. With `--check`, this is the stable version-1 schema in [check-report.md](check-report.md); AXI check JSON uses that same schema. | `False` |
| `--full` | With `--check` in TOON output: list every finding. TOON lists at most 50 findings per file and prints `shown: 50 of N` with a hint; `--json` always lists all of them. | `False` |
| `--model` | Whisper model size (`tiny`, `base`, `small`, `medium`, `large-v3`, etc.) | `medium` (local) / `large-v3` (remote) |
| `--device` | Compute device (`auto`, `cuda`, `cpu`) | `auto` |
| `--compute-type` | Quantization type (`float16`, `int8`, `float32`, etc.) | Auto-detected with fallback |
| `--output-format` | Subtitle format to generate (`srt`, `vtt`, `both`) | `srt` |
| `--output-dir`, `-o` | Output directory for subtitles and embedded videos. In batch mode, the input folder structure is mirrored inside it. | Same directory as input |
| `--sub-lang-tag` | Language code appended to subtitle filenames (e.g. `en` produces `video.en.srt`), so media servers such as Plex display the track's language instead of "Unknown". | None (no tag) |
| `--embed` | Soft-embed subtitles directly back into container (MP4, MKV, WebM). Existing subtitle tracks in the source are not copied to the new file. If embedding fails, the file counts as failed (exit code 1), but the subtitle files are kept. | `False` |
| `--overwrite` | Reprocess videos whose requested outputs already exist (see [Existing subtitles](existing-subtitles.md)). Without it, a video whose requested subtitle files already exist is refused with one message per existing file, and the run exits with code 3 (1 stays runtime failure, 2 usage error). In batch mode the other videos are still processed and the refused ones are listed in a summary at the end. A video that already carries a subtitle track in the run's language (`--translate-to`, `--task translate` = `en`, or `--language`) is refused the same way, naming the track with its 1-based number among the subtitle streams and its ffprobe stream index (`embedded track #2 (counting subtitle streams from 1; ffprobe stream index 3) in <file>`); untagged tracks and unreadable files only warn. With `--embed --overwrite`, the new video keeps only the new subtitle track (all source subtitle tracks are dropped). With `--embed`, existing subtitle files are reused instead of refused. If only the embedded video is missing, the existing subtitle files (including hand edits) are embedded without transcribing again. | `False` |
| `--language` | ISO 639-1 language code (e.g. `en`, `es`, `fr`, `de`) | Auto-detect |
| `--task` | Task: `transcribe` (original language) or `translate` (to English) | `transcribe` |
| `--translate-to` | Two-pass mode: transcribe in the original language, then translate the subtitle text to this language with a text LLM. Writes `<name>.<source>.srt` and `<name>.<target>.srt`. Cannot be used with `--task translate` or `--sub-lang-tag`. See [Two-pass translation](translation.md). | None |
| `--from-subs` | With `--translate-to`: translate existing `<name>.<lang>.srt` or `.vtt` subtitles, or the video's text subtitle tracks, instead of transcribing. `auto` uses the spoken language's subtitles first, then any other language found; or list languages to try, e.g. `sv,da`. A video with no source fails and is never transcribed. Cannot be used with `--repair-only`, `--task translate`, `--recommend`, `--check` or without `--translate-to`. See [Translate existing subtitles](translation.md#translate-existing-subtitles). | None |
| `--llm-url` | URL of an OpenAI-compatible chat API for `--translate-to`, and for the optional tie-break of `--recommend` (with `--llm-model`; the request times out after `--api-timeout`) | `$VIDEO_SUBTITLES_LLM_URL` |
| `--llm-model` | Model name for `--translate-to` and the `--recommend` tie-break | `$VIDEO_SUBTITLES_LLM_MODEL` |
| `--llm-api-key` | Bearer token for the chat API | `$VIDEO_SUBTITLES_LLM_API_KEY` |
| `--skip-lang-check` | Two-pass mode: turn off the [language check](translation.md#language-check) on the source subtitles | `False` (check on) |
| `--lang-check-threshold` | Two-pass mode: the share (0-1) of scored source cues in another language above which translation stops | `0.1` |
| `--skip-hole-repair` | Turn off [hole repair](hole-repair.md): speech with no caption is not looked for | `False` (repair on) |
| `--min-hole` | Shortest stretch of speech with no caption, in seconds, that counts as a hole | `1.5` |
| `--min-gap` | Shortest stretch with no caption at all, in seconds, that is transcribed again whatever the voice detector says | `20` |
| `--min-music-gap` | Shortest stretch with no caption inside music, in seconds, that is transcribed again (see [songs](hole-repair.md)) | `3` |
| `--repair-only` | Two-pass mode: repair the holes in an existing `<name>.<source>.srt` and `<name>.<target>.srt` pair without transcribing or translating the whole file again. Needs `--language` and `--translate-to`. Cannot be combined with `--overwrite`, `--skip-hole-repair` or `--embed`. | `False` |
| `--api-url` | URL of a remote OpenAI-compatible speech-to-text server (e.g. `http://gpu-server:8000`) | `None` (local) |
| `--api-key` | Bearer token for remote servers that require auth (e.g. OpenAI). Prefer setting `VIDEO_SUBTITLES_API_KEY` in `.env` or your environment, so the key does not appear in your shell history. | `$VIDEO_SUBTITLES_API_KEY` |
| `--api-timeout` | Timeout in seconds for remote API inference requests and FFmpeg jobs; a remote transcription request runs under one overall deadline (upload, response headers and streamed body), so a slow-drip server fails within the budget (with `--recommend`, per API engine request; local engines have no timeout) | `600.0` |
| `--max-line-len` | Maximum characters per subtitle line | `42` |
| `--max-lines` | Maximum lines per subtitle cue | `2` |
| `--beam-size` | Beam size for decoding | `5` |
| `--temperature` | Sampling temperature | `0.0` |
| `--no-vad` | Disable Silero Voice Activity Detection (VAD), used to skip silence and to end each subtitle when the voice stops | `False` |
| `--fill-gaps` | After the main pass, transcribe each 3s+ span with no subtitles again with Whisper (see [Filling gaps](hole-repair.md#filling-gaps)) | `False` |
| `--fill-gaps-url` | Whisper server for `--fill-gaps` | `--api-url`, or the local model |
| `--fill-gaps-model` | Whisper model name for `--fill-gaps` | `large-v3` |
| `--no-word-timestamps` | Disable word-level timing extraction | `False` |
| `--verbose`, `-v` | Enable debug-level logging | `False` |

## Examples

### French to English translation on a remote GPU server

Translate French speech directly into English subtitles and soft-embed into the MP4 container:

```bash
python video_subtitles.py french_film.mp4 \
  --api-url http://gpu-server:8000 \
  --task translate \
  --language fr \
  --output-format both \
  --embed
```

### French to English translation on a directory (batch mode)

Translate an entire folder of French videos into English subtitles using the remote server:

```bash
python video_subtitles.py /path/to/french_videos/ \
  --api-url http://gpu-server:8000 \
  --task translate \
  --language fr \
  --output-format srt
```

### Two-pass translation with a text LLM

Transcribe Italian speech with a remote Whisper server, then translate the subtitles to English with an LLM. [Two-pass translation](translation.md) explains each step, the language check and hole repair.

```bash
python video_subtitles.py /path/to/italian_show/ \
  --api-url http://gpu-server:8000 \
  --language it \
  --translate-to en \
  --llm-url http://litellm:4000 \
  --llm-model your-model-name
```

### Local French to English translation (CPU or local CUDA)

Translate locally without any remote network server:

```bash
python video_subtitles.py french_clip.mp4 \
  --task translate \
  --language fr \
  --model medium
```

### Basic transcription (single file)

Generate a standard `.srt` subtitle file for a video using the default `medium` model:

```bash
python video_subtitles.py /path/to/lecture.mp4
```

### Generate both SRT and VTT with a language code

Transcribe a Spanish video and generate both `.srt` and `.vtt` subtitles:

```bash
python video_subtitles.py interview.mkv --language es --output-format both
```

### Batch directory mode

Process all video files (`.mp4`, `.mkv`, `.mov`, `.webm`, etc.) in a folder, saving outputs to a dedicated subtitles folder:

```bash
python video_subtitles.py /path/to/videos/ --output-dir /path/to/subtitles/ --output-format both
```
