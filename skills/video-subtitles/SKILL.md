---
name: video-subtitles
description: Use when the user wants subtitles (SRT or WebVTT) made from a video, translated into another language, embedded in a video file, or checked for problems such as repeated lines or timing holes. Runs the video-subtitles command line tool.
---

# video-subtitles

Make, translate and check subtitles for video files with the `video-subtitles` command. Speech-to-text runs on Whisper or Parakeet. The output is an `.srt` or `.vtt` file next to the video.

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

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Every video was written or was already done. For `--check`: no `error` or `warn` finding. |
| 1 | At least one video failed. For `--check`: at least one `error` or `warn` finding. |
| 2 | Usage error. Read `error.hint` in the output and fix the command. |
| 3 | A video was refused because its subtitles already exist. Add `--overwrite` to replace them. |

## Rules

- The tool never overwrites subtitles unless you pass `--overwrite`.
- `--check` reads files only. It writes no subtitle or project files and makes no model call.
- `--show-engines` is a human view and cannot be combined with `--axi`, `--json` or `--min`.
