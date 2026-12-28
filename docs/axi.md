# AXI output mode

AXI (Agent eXperience Interface) mode gives agents one structured result on stdout and keeps short progress and diagnostics on stderr. It uses [TOON specification 4.4](https://toonformat.dev/reference/spec.html) by default, JSON on request, or a paths-only result for generation.

## Selecting a mode

| Invocation | Output |
|---|---|
| `video-subtitles VIDEO --axi` | TOON generation result. |
| `video-subtitles VIDEO --axi --json` | The same generation data as JSON. |
| `video-subtitles VIDEO --axi --min` | Written output paths only, one per line. |
| `video-subtitles FILE --check --axi` | TOON of the stable version-1 check report. |
| `video-subtitles FILE --check --axi --json` | JSON of that same check report. |
| Any command with stdout redirected or piped | With the default `auto` setting, AXI mode is selected automatically; add `--json` for JSON. |
| `VIDEO_SUBTITLES_OUTPUT=human` | Original human-readable output everywhere, including pipes and cron. |
| `VIDEO_SUBTITLES_OUTPUT=axi` | AXI mode everywhere, including a terminal. |

The default `VIDEO_SUBTITLES_OUTPUT=auto` keeps the original text output for a person at a terminal and selects AXI off a terminal. Set `VIDEO_SUBTITLES_OUTPUT=human` to preserve the old output when scripts call the CLI. Set it to `axi` to force AXI even on a terminal. The setting can come from the shell, or from `.env` in a source checkout; the shell wins. Explicit `--axi`, `--json` and `--min` flags always force AXI. Any other setting value is a usage error with exit 2. `--help` remains ordinary help text.

`--show-engines` prints its human-readable table even off a terminal: automatic AXI selection does not block it. An explicit `--axi`, `--json` or `--min` with it is refused (exit 2).

## Generation result

A completed generation run prints one object with `files` and `summary`. Each subtitle or embedded-video file written by this run gets one row. An existing file that is reused or refused is not listed as newly written; the diagnostic `.holes.txt` report is not a subtitle output and is not listed.

```json
{
  "files": [
    {
      "path": "/videos/clip.srt",
      "language": "en",
      "cues": 42,
      "duration": 125.4,
      "engine": "medium"
    }
  ],
  "summary": {
    "videos": 1,
    "succeeded": 1,
    "skipped": 0,
    "refused": 0,
    "failed": 0
  }
}
```

| Field | Type | Meaning |
|---|---|---|
| `files` | array | Subtitle and embedded-video files written by this run, in write order. |
| `files[].path` | string | Output path. |
| `files[].language` | string | Subtitle language code, or `und` if it cannot be determined. |
| `files[].cues` | integer | Number of subtitle cues represented by the output. `0` when `--embed` reuses an existing sidecar whose cues cannot be counted (for example short-form WebVTT timings); the video still succeeds, as in human mode. |
| `files[].duration` | number | Media duration in seconds, rounded to milliseconds. It is `0` when existing subtitles are reused (including `--repair-only`) and no duration was measured. |
| `files[].engine` | string | The selected model name, or the engine name from the engines file. `from-subs` when the cues came from existing subtitles (`--from-subs`): no engine ran. |
| `summary.videos` | integer | Number of videos discovered for this run. |
| `summary.succeeded` | integer | Videos processed successfully, including runs that wrote no file because nothing needed repair. |
| `summary.skipped` | integer | Videos whose requested outputs were already complete. |
| `summary.refused` | integer | Videos refused because subtitles already exist. |
| `summary.failed` | integer | Videos that failed. A runtime failure makes the exit code 1 even when other videos succeeded. |
| `skipped_folders` | array | Only when a subfolder of the input folder cannot be read: one `{path, error}` row per skipped folder, with the OS reason (for example `Permission denied`). The readable videos are still processed; the run reports `folders_unreadable` and exits 1. |

The default TOON form carries the same data:

```text
files[1]{path,language,cues,duration,engine}:
  /videos/clip.srt,en,42,125.4,medium
summary:
  videos: 1
  succeeded: 1
  skipped: 0
  refused: 0
  failed: 0
```

An empty successful result is explicit: `files: []` and zero counts, or `skipped: 1` for an already-complete `--embed` run. A plain rerun instead reports `refused: 1` with `subtitles_exist` and exit 3. No discoverable videos is a `no_videos_found` usage error, not an empty successful result.

A subfolder that cannot be read is skipped with a warning on stderr, never silently: every readable video is still processed, the result lists the folder in `skipped_folders`, and the run exits 1 with `folders_unreadable`. Human mode prints the same list after the run (`Skipped N folder(s) that cannot be read`). Folders the system keeps for itself are not walked and never count: `lost+found`, and in any letter case `System Volume Information` and `$RECYCLE.BIN`. Folder `--check` lists an unreadable subfolder as a `not checked` entry instead. `--min` prints only `files[].path` on success, with no summary; a successful no-op prints `No output files written.`. Errors remain structured in TOON even when `--min` was requested.

## Check report

`--check --axi` encodes the object documented in [The `--check` report](check-report.md) as TOON. `--check --axi --json` keeps the existing version-1 JSON schema byte-for-data; no fields are removed or renamed. Check findings are report data, not a structured runtime error: a completed check with an `error` or `warn` finding still exits 1 and prints the report. A folder input gives the same object with its `videos` array and the exit codes of the [check-report exit-code table](check-report.md), so a video that could not be checked exits 1.

`--min` does not apply to check reports and is refused with exit 2.

## Errors

AXI errors go to stdout in the selected TOON or JSON format. The error object has three fields:

```json
{
  "files": [],
  "summary": {"videos": 1, "succeeded": 0, "skipped": 0, "refused": 1, "failed": 0},
  "error": {
    "code": "subtitles_exist",
    "message": "subtitles for \"en\" already exist: /videos/clip.srt — use --overwrite to recreate subtitles in en",
    "hint": "To recreate the subtitles, run: video-subtitles /videos/clip.mp4 --json --language en --overwrite"
  }
}
```

An error before video processing starts prints this object alone. A completed batch prints `files` and `summary` as well as `error`, so successful outputs are not lost when another video fails.

| `error.code` | Exit | Meaning and next step |
|---|---|---|
| `usage` | 2 | Invalid flags, values, input for `--check`, or an engines file that cannot be loaded. Follow `hint`. |
| `subtitles_exist` | 3 | One or more videos were refused. Use `--overwrite` if replacement is intended: `hint` is the same command with every flag you gave, including `--json` and `--min`, plus `--overwrite`; a key given with `--api-key` or `--llm-api-key` appears only as a placeholder such as `'<your-llm-api-key>'`. |
| `processing_failed` | 1 | At least one video failed during processing. Successful outputs remain listed in `files`. |
| `folders_unreadable` | 1 | No video failed, but at least one subfolder could not be read and was skipped; it is listed in `skipped_folders`. Fix the folder permissions and rerun. This takes precedence over `subtitles_exist`. |
| `ffmpeg_unavailable` | 1 | Install FFmpeg and put it on `PATH`. |
| `input_not_found` | 2 | Pass an existing video or directory. |
| `no_videos_found` | 2 | Pass a supported video or a directory containing one. |
| `input_unreadable` | 2 | The input folder itself cannot be read; no video is processed. Check directory permissions. A subfolder that cannot be read is `folders_unreadable` instead. |
| `output_collision` | 2 | Give same-named videos distinct output paths. |
| `model_load_failed` | 1 | Check `--model`, `--device`, and `--compute-type`. |
| `speech_to_text_unavailable` | 1 | Check `--api-url` and the remote server. |
| `translation_api_unavailable` | 1 | Check `--llm-url` and `--llm-api-key`. |

Progress is a short per-video line on stderr. The interactive per-segment progress bar and its transcript snippets are disabled in AXI mode. `--verbose` still enables debug diagnostics on stderr; it never changes stdout's schema.

## Exit codes and refused flags

| Code | Generation | `--check` |
|---|---|---|
| 0 | All videos succeeded or were already complete. | Check completed with no `error` or `warn` finding. |
| 1 | At least one video failed, or a subfolder could not be read; this takes precedence over 3. | Check completed with an `error` or `warn` finding. |
| 2 | Usage error. | Usage error or a path that cannot be checked. |
| 3 | At least one video was refused because its subtitles exist. | Not used. |

Flags are never silently ignored: inapplicable combinations are usage errors and an engines file overridden by `--model`/`--api-url` or `--task translate` produces a warning. These combinations are usage errors:

- `--show-engines` with `--axi`, `--json` or `--min`: the engine-description view has no AXI schema; remove the flag. Automatic AXI selection alone prints the normal table.
- `--json --min`: choose one output format.
- `--check --show-engines`: choose either the read-only check or engine-description view.
- `--full` outside a TOON check report (without `--check`, with `--json`, or with the human report, which already lists every finding): `--full` only lifts the TOON finding cap.
