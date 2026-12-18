# The `--check` report

`video_subtitles.py PATH --check` reads finished subtitle files and reports problems. It writes nothing, calls no model and makes no network request. This page documents the report layout, the `--json` schema and the exit codes. [Check your subtitles](check.md) explains the checks themselves and the try-again loop.

## Text report

One block per subtitle file, in the order the files were found (a translation pair gets its own block after the two files):

```text
overlap.srt: 1 finding(s) (0 error, 1 warn, 0 info)
  overlap (1):
    [warn] overlap 00:00:01,000 --> 00:00:05,500: cue 2 starts at 00:00:03,000, 1.000 s before cue 1 ends
  past_media_end: skipped: no media duration
  speech_hole: skipped: no audio
  music_hole: skipped: no audio
  language_drift: skipped: language unknown
```

- The first line is the summary: the file name and the finding counts by severity. A pair report names its source: `filler.en.srt (translation of source.es.srt): ...`. A cue of the translation that the pair report flags as `untranslated` or `wrong_language` is not also reported as `language_drift` in the translation's own block.
- Findings are grouped by check (`overlap (1):` is the check and its finding count). Each finding line carries its severity, check, time range and evidence.
- Under each group, the settings to try, in the order to try them. A finding with no setting to change (such as the overlap above) has no `try` line. `try:` is a runnable command built from the flags you supplied with `--check` plus the suggested settings, always with `--overwrite`. `try (template):` marks a command with a quoted, labelled placeholder (such as `'<your-video-file>'` or `'<your-parakeet-url>'`); fill the placeholder in before running it. An Italian loop's Parakeet retry is labelled `try (template; alternative engine (Parakeet)):` and keeps `'<your-parakeet-url>'` even when `--api-url` was supplied. A hole-filling retry uses only an explicitly supplied `--fill-gaps-url`, never the main transcription's `--api-url`; with none supplied it carries the `'<your-whisper-url>'` template. A key you gave with `--api-key` or `--llm-api-key` is never printed: the command carries `--api-key '<your-api-key>'` or `--llm-api-key '<your-llm-api-key>'` instead and is a template. A key read from `VIDEO_SUBTITLES_API_KEY` or `VIDEO_SUBTITLES_LLM_API_KEY` is not added to the commands; the suggested run reads it from the environment again. The same holds for `suggestions[].command` in `--json`. Language drift in a translated file gets the translation's settings (another `--llm-model` or `--llm-url`), never `--language` with the target language.
- Checks that could not run say `skipped: <why>` instead of failing.

## `--json` schema (version 1)

`--check --json` prints one JSON object. The schema is stable: fields are only added, and a breaking change bumps `version`. This page documents version 1.

```json
{
  "version": 1,
  "summary": {"error": 0, "warn": 1, "info": 0},
  "files": [
    {
      "path": "overlap.srt",
      "findings": [
        {
          "id": "overlap:2",
          "check": "overlap",
          "severity": "warn",
          "start": 1.0,
          "end": 5.5,
          "cues": [1, 2],
          "evidence": "cue 2 starts at 00:00:03,000, 1.000 s before cue 1 ends"
        }
      ],
      "skipped": {
        "past_media_end": "skipped: no media duration",
        "speech_hole": "skipped: no audio",
        "music_hole": "skipped: no audio",
        "language_drift": "skipped: language unknown"
      },
      "suggestions": {
        "overlap:2": []
      }
    }
  ]
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `version` | integer | The schema version, currently `1`. |
| `summary` | object | Finding counts by severity (`error`, `warn`, `info`) across all files. |
| `files` | array | One report per subtitle file, in text-report order. |
| `files[].path` | string | The subtitle file, as given on the command line or found for the video. |
| `files[].source` | string or null | Pair reports only: the source file, or null when unknown. |
| `files[].findings` | array | The findings, ordered by start time. |
| `findings[].id` | string | `<check>:<cue number>`, or `<check>:<start>s` for a stretch of time. Unique within a file. |
| `findings[].check` | string | The check that found the problem (for example `repeated_cues`, `overlap`, `filler`). |
| `findings[].severity` | string | `error`, `warn` or `info`. |
| `findings[].start`, `findings[].end` | number | The time range in seconds. |
| `findings[].cues` | array of integers | The cue numbers involved (1-based). |
| `findings[].evidence` | string | One readable line saying what is wrong. |
| `files[].skipped` | object | Check name to the reason it could not run (`skipped: ...`). |
| `files[].suggestions` | object | Finding id to its suggested commands, in the order to try them. Every finding id has an entry (possibly an empty array). |
| `suggestions[][].command` | string | The full command line, shell-quoted. A key given with `--check` is a placeholder here, never its value. |
| `suggestions[][].template` | boolean | `true` when the command carries a labelled placeholder and is not runnable as printed. |
| `suggestions[][].label` | string or null | An extra report label, such as `alternative engine (Parakeet)`; null when there is none. |

## Folder report

`--check DIR` checks every video in the folder (and its subfolders) that batch generation would process, each on its own, in path order. The text report puts each video's line first, with its finding counts, and indents that video's file blocks under it. A video that cannot be checked gets one `not checked` line saying why. A subfolder that cannot be read is never skipped silently: it gets its own `not checked` line (`Cannot read folder '<path>': ...`), in path order, so the run exits 1. One totals line ends the report:

```text
season1/e01.mp4: not checked: No subtitle files for 'e01.mp4' in 'season1'.
season1/e02.mp4: 1 finding(s) (0 error, 1 warn, 0 info)
  season1/e02.srt: 1 finding(s) (0 error, 1 warn, 0 info)
    overlap (1):
      [warn] overlap 00:00:01,000 --> 00:00:05,500: cue 2 starts at 00:00:03,000, 1.000 s before cue 1 ends
    speech_hole: skipped: no audio
    music_hole: skipped: no audio
    language_drift: skipped: language unknown
2 video(s): 1 checked, 1 with findings, 1 not checked
```

In the totals line, `checked` counts the videos whose subtitle files were read, `with findings` the checked videos with at least one `error` or `warn` finding (an `info`-only video is clean), and `not checked` the videos that could not be read or have no subtitle files, plus each unreadable subfolder.

`--json` keeps every version-1 key and adds `videos`. `summary` and `files` cover every video, so a tool that reads only `files` sees every file report. A single video or subtitle file has no `videos` key; its report is exactly the one above.

```json
{
  "version": 1,
  "summary": {"error": 0, "warn": 1, "info": 0},
  "files": [
    {
      "path": "season1/e02.srt",
      "findings": [
        {
          "id": "overlap:2",
          "check": "overlap",
          "severity": "warn",
          "start": 1.0,
          "end": 5.5,
          "cues": [1, 2],
          "evidence": "cue 2 starts at 00:00:03,000, 1.000 s before cue 1 ends"
        }
      ],
      "skipped": {
        "speech_hole": "skipped: no audio",
        "music_hole": "skipped: no audio",
        "language_drift": "skipped: language unknown"
      },
      "suggestions": {
        "overlap:2": []
      }
    }
  ],
  "videos": [
    {
      "path": "season1/e01.mp4",
      "error": "No subtitle files for 'e01.mp4' in 'season1'.",
      "summary": {"error": 0, "warn": 0, "info": 0},
      "files": []
    },
    {
      "path": "season1/e02.mp4",
      "error": null,
      "summary": {"error": 0, "warn": 1, "info": 0},
      "files": [
        {
          "path": "season1/e02.srt",
          "findings": [
            {
              "id": "overlap:2",
              "check": "overlap",
              "severity": "warn",
              "start": 1.0,
              "end": 5.5,
              "cues": [1, 2],
              "evidence": "cue 2 starts at 00:00:03,000, 1.000 s before cue 1 ends"
            }
          ],
          "skipped": {
            "speech_hole": "skipped: no audio",
            "music_hole": "skipped: no audio",
            "language_drift": "skipped: language unknown"
          },
          "suggestions": {
            "overlap:2": []
          }
        }
      ]
    }
  ]
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `summary` | object | Finding counts by severity across every video. |
| `files` | array | Every file report of every video, in video order. |
| `videos` | array | Folder reports only: one entry per video, in path order. |
| `videos[].path` | string | The video, or a subfolder that could not be read (its `error` says so). |
| `videos[].error` | string or null | Why the video was not checked (it cannot be read, or has no subtitle files), or `Cannot read folder '<path>': ...` for an unreadable subfolder; null when it was checked. |
| `videos[].summary` | object | That video's finding counts by severity. All zero when it was not checked. |
| `videos[].files` | array | That video's file reports, the same entries as in `files`. Empty when it was not checked. |

## AXI TOON report

`--check --axi` prints the version-1 object as TOON (specification 4.4), sized for an agent's context. It is a projection of the JSON report, not the same object:

- `files[].findings` lists at most 50 findings per file. When a file has more, the file also gets `shown` (for example `"50 of 120"`) and `hint` (`"Pass --full to list all 120 findings."`). `--full` lists every finding and adds neither field.
- `files[].suggestions` is keyed by check type (for example `speech_hole` or `music_hole`), once per check among the findings shown, instead of by finding id. The commands are the same ones the JSON report gives each finding of that check.
- A folder report's `videos[].files` get the same form as `files`.
- Every other field, `summary` included, is the same as in the JSON report, so the counts cover every finding, shown or not.

`--check --json` (with or without `--axi`) prints the JSON form above, unchanged: every finding and suggestions keyed by finding id; `--full` cannot be combined with `--json`. AXI mode is also selected automatically when stdout is not a terminal, so a piped `--check` defaults to TOON unless `--json` is present or `VIDEO_SUBTITLES_OUTPUT=human` keeps the human report. The exit code does not change with the encoding. See [AXI output mode](axi.md).

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Checking completed with no `error` or `warn` finding. An `info`-only report counts as clean. For a folder, every video was checked and is clean. |
| 1 | Checking completed with at least one `error` or `warn` finding. For a folder, also when any video was not checked. |
| 2 | A usage error (for example `--check` with a flag that would write files, `--against` without `--check`, or `--against` with a folder), a PATH that is missing, unreadable or unsupported, or a folder with no videos (`no_videos_found`). Check-mode loading failures never reuse generation's exit code 1. |