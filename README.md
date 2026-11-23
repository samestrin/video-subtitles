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
- **Remote Inference (Optional):** `--api-url` sends the audio to any server that implements the OpenAI speech-to-text API (`/v1/audio/transcriptions`), for example a GPU box on your network running speaches (formerly faster-whisper-server). Other servers with this endpoint, such as vLLM or LocalAI, should also work but are untested. Ollama does not provide this endpoint.
- **Two-Pass Translation (Optional):** `--translate-to LANG` transcribes the speech in its original language, then translates the subtitle text with a text LLM behind any OpenAI-compatible chat API (`/v1/chat/completions`), such as litellm, vLLM, or OpenAI. Both files keep the same timecodes. It works for any target language, and it avoids the repeat loops that Whisper translate mode can produce on long files.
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

# Create virtual environment (Python 3.11 or 3.12 recommended)
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Optional: local settings (API key, test server URL)
cp .env.example .env
```

The script reads `.env` from its own folder. Variables already set in your shell take priority.

---

## CLI Usage

```text
usage: video_subtitles.py [-h]
                          [--model MODEL]
                          [--device {auto,cuda,cpu}]
                          [--compute-type COMPUTE_TYPE]
                          [--output-format {srt,vtt,both}]
                          [--output-dir OUTPUT_DIR]
                          [--sub-lang-tag SUB_LANG_TAG]
                          [--embed]
                          [--overwrite]
                          [--language LANGUAGE]
                          [--max-line-len MAX_LINE_LEN]
                          [--max-lines MAX_LINES]
                          [--beam-size BEAM_SIZE]
                          [--temperature TEMPERATURE]
                          [--no-vad]
                          [--no-word-timestamps]
                          [--api-url API_URL]
                          [--api-key API_KEY]
                          [--api-timeout API_TIMEOUT]
                          [--task {transcribe,translate}]
                          [--translate-to TRANSLATE_TO]
                          [--llm-url LLM_URL]
                          [--llm-model LLM_MODEL]
                          [--llm-api-key LLM_API_KEY]
                          [--verbose]
                          input
```

### Options

| Argument | Description | Default |
|---|---|---|
| `input` | Path to video file or directory of videos (batch mode) | *(Required)* |
| `--model` | Whisper model size (`tiny`, `base`, `small`, `medium`, `large-v3`, etc.) | `medium` (local) / `large-v3` (remote) |
| `--device` | Compute device (`auto`, `cuda`, `cpu`) | `auto` |
| `--compute-type` | Quantization type (`float16`, `int8`, `float32`, etc.) | Auto-detected with fallback |
| `--output-format` | Subtitle format to generate (`srt`, `vtt`, `both`) | `srt` |
| `--output-dir`, `-o` | Output directory for subtitles and embedded videos. In batch mode, the input folder structure is mirrored inside it. | Same directory as input |
| `--sub-lang-tag` | Language code appended to subtitle filenames (e.g. `en` produces `video.en.srt`), so media servers such as Plex display the track's language instead of "Unknown". | None (no tag) |
| `--embed` | Soft-embed subtitles directly back into container (MP4, MKV, WebM). Existing subtitle tracks in the source are not copied to the new file. If embedding fails, the file counts as failed (exit code 1), but the subtitle files are kept. | `False` |
| `--overwrite` | Reprocess videos whose requested outputs already exist. Without it, those videos are skipped. If only the embedded video is missing, the existing subtitle files (including hand edits) are embedded without transcribing again. | `False` |
| `--language` | ISO 639-1 language code (e.g. `en`, `es`, `fr`, `de`) | Auto-detect |
| `--task` | Task: `transcribe` (original language) or `translate` (to English) | `transcribe` |
| `--translate-to` | Two-pass mode: transcribe in the original language, then translate the subtitle text to this language with a text LLM. Writes `<name>.<source>.srt` and `<name>.<target>.srt`. Cannot be used with `--task translate` or `--sub-lang-tag`. | None |
| `--llm-url` | URL of an OpenAI-compatible chat API for `--translate-to` | `$VIDEO_SUBTITLES_LLM_URL` |
| `--llm-model` | Model name for `--translate-to` | `$VIDEO_SUBTITLES_LLM_MODEL` |
| `--llm-api-key` | Bearer token for the chat API | `$VIDEO_SUBTITLES_LLM_API_KEY` |
| `--api-url` | URL of a remote OpenAI-compatible speech-to-text server (e.g. `http://gpu-server:8000`) | `None` (local) |
| `--api-key` | Bearer token for remote servers that require auth (e.g. OpenAI). Prefer setting `VIDEO_SUBTITLES_API_KEY` in `.env` or your environment, so the key does not appear in your shell history. | `$VIDEO_SUBTITLES_API_KEY` |
| `--api-timeout` | Timeout in seconds for remote API inference requests and FFmpeg jobs | `600.0` |
| `--max-line-len` | Maximum characters per subtitle line | `42` |
| `--max-lines` | Maximum lines per subtitle cue | `2` |
| `--beam-size` | Beam size for decoding | `5` |
| `--temperature` | Sampling temperature | `0.0` |
| `--no-vad` | Disable Silero Voice Activity Detection (VAD), used to skip silence and to end each subtitle when the voice stops | `False` |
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
- If the source subtitles repeat the same cue 10 or more times in a row (a Whisper loop), the file stops before translation.
- When `--language` is set and `<name>.<source>.srt` already exists, it is reused, so a re-run after an LLM failure skips Whisper.

For reasoning models, thinking improved the translation in testing, at about 1.8x the time. Set it on the server side (for example in a litellm model alias).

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

