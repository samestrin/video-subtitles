---
name: video-subtitles
description: Use when the user wants subtitles (SRT or WebVTT) made from a video, translated into another language, embedded in a video file, or checked for problems such as repeated lines or timing holes. Runs the video-subtitles command line tool.
---

# video-subtitles

Make, translate and check subtitles for video files with the `video-subtitles` command. It works in two stages. Stage one is speech-to-text: local Whisper, the included Parakeet server, or any OpenAI-compatible speech-to-text server. Stage two is optional: an LLM translates the subtitle text through any OpenAI-compatible chat API. The output is an `.srt` or `.vtt` file next to the video.

## Commands

These are the commands the tool prints when you run it with no arguments.

```text
video-subtitles VIDEO
video-subtitles SUBTITLE --check
video-subtitles --help
```

Replace `VIDEO` with a video file or a folder of videos. Replace `SUBTITLE` with an `.srt` or `.vtt` file, or a video whose subtitles sit beside it.

## Output for agents

When stdout is not a terminal, the tool prints short structured TOON by itself. These flags select a format on purpose:

- `--axi` prints the result as TOON.
- `--axi --json` prints the same data as JSON.
- `--axi --min` prints only the paths of the files it wrote.
- `--check --axi` prints the check report. `--check --json` prints the version-1 JSON report with every finding.

A TOON check report lists at most 50 findings per file and prints `shown: 50 of N` when it cut the list. Pass `--full` to list all of them.

## Workflow

1. Run `video-subtitles VIDEO --language en`. Name the spoken language when you know it.
2. Read the `next:` line of the result. It is the check command for the file just written.
3. Run `video-subtitles SUBTITLE --check` and fix what the report suggests. The report gives commands to try.
4. Add `--translate-to LANGUAGE` to translate, or `--embed` to put the subtitles into a copy of the video.

## Speech-to-text

- With no engine flag, it runs local Whisper, or the engine an engines file picks for the language.
- `--api-url URL` sends the audio to an OpenAI-compatible speech-to-text server (`/v1/audio/transcriptions`). `--api-key` or `VIDEO_SUBTITLES_API_KEY` holds its token.
- An engines file (`--engines-file PATH` or `VIDEO_SUBTITLES_ENGINES`) picks an engine per language and a fallback engine when one loops. `--model` or `--api-url` overrides the file for that run.

## Translation

`--translate-to LANGUAGE` transcribes in the spoken language, then translates the subtitle text with a chat LLM. It needs an OpenAI-compatible chat API (`/v1/chat/completions`):

```text
video-subtitles VIDEO --language it --translate-to en --llm-url URL --llm-model NAME
```

- `--llm-url`, `--llm-model` and `--llm-api-key` set the chat API. Their defaults are `VIDEO_SUBTITLES_LLM_URL`, `VIDEO_SUBTITLES_LLM_MODEL` and `VIDEO_SUBTITLES_LLM_API_KEY`. Do not put a key on the command line when the variable is set.
- Each video gets two files with the same timecodes: `<name>.<source>.srt` and `<name>.<target>.srt`.
- When `--language` is set and `<name>.<source>.srt` already exists, it is reused. After an LLM failure, run the same command again; speech-to-text is not run again.
- The translation stops before the LLM call, with exit code 1, when the source subtitles repeat the same cue 10 or more times in a row (a speech-to-text loop). The error lists each loop with its cue range and timecodes. Fix: transcribe again with another engine or model, with `--overwrite`.
- It also stops when more than 10% of the source cues are in another language. The source file is kept. Fix: transcribe again with an engine that can be forced to one language, for example Whisper with `--language`. `--lang-check-threshold 0.2` raises the limit, and `--skip-lang-check` turns the check off. Use these only when the user agrees.
- `translation_api_unavailable` in `error.code` means the chat API could not be reached. Check `--llm-url` and `--llm-api-key`.
- To check a translation against its source: `video-subtitles SOURCE.srt --check --against TARGET.srt --language SOURCE_LANGUAGE --translate-to TARGET_LANGUAGE`.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Every video was written or was already done. For `--check`: no `error` or `warn` finding. |
| 1 | At least one video failed, or a subfolder could not be read (`folders_unreadable`; the readable videos are still processed, the skipped folders are in `skipped_folders`). For `--check`: at least one `error` or `warn` finding. |
| 2 | Usage error. Read `error.hint` in the output and fix the command. |
| 3 | A video was refused because its subtitles already exist. Add `--overwrite` to replace them. |

## Rules

- The tool never overwrites subtitles unless you pass `--overwrite`.
- `--check` reads files only. It writes no subtitle or project files and makes no model call.
- `--show-engines` is a human view and cannot be combined with `--axi`, `--json` or `--min`.
