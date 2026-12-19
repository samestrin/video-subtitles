# Check your subtitles

`--check` reads subtitles you already have and tells you what is wrong with them and which settings to try next. It calls no speech-to-text or translation model, makes no network request and writes no subtitle or project files (the speech-to-text runtime may write its own cache), so it is safe to run on a finished file, a hand-edited file, or a whole season before you start over. Because results depend on the model and the settings, the fastest way to a good file is to measure, change one setting, and measure again.

```bash
# A video: its subtitle files are found the same way a run writes them
python video_subtitles.py episode.mkv --check --language es --translate-to en

# A single subtitle file
python video_subtitles.py episode.es.srt --check --language es

# A translation checked against its source, cue by cue
python video_subtitles.py episode.es.srt --check --against episode.en.srt --language es --translate-to en

# A whole folder: every video batch generation would process, each on its own
python video_subtitles.py season1 --check --language es
```

For a video, `--check` checks `<name>.srt`/`.vtt` and `<name>.<lang>.srt`/`.vtt` for each known language tag (found among the files, or given with `--language` and `--translate-to`), in `--output-dir` when one is set, else next to the video. `--output-format` picks the format to read; without it the SRT is checked, and the VTT only where there is no SRT. `--sub-lang-tag` is not used, because it names one transcript rather than a source and a translation.

A folder argument (`--check DIR`) walks the folder the way batch generation does: the same video extensions, subfolders included, hidden folders, the system folders `lost+found`, `System Volume Information` and `$RECYCLE.BIN`, and `<name>_subtitled` copies skipped, videos in path order, one result per video so one unreadable video does not stop the rest. A subfolder that cannot be read is reported as a `not checked` entry (so the run exits 1), and an input folder that cannot be read is a usage error (`Cannot read '<path>'`), not "no videos". With `--output-dir`, each video's subtitle files are looked up in `--output-dir/<its folder relative to the input>`, the mirroring batch generation uses. A folder with no videos, and `--against` with a folder, are usage errors. The folder report groups the findings per video and ends with one totals line; [check-report.md](check-report.md) documents its shape.

Only read-only options can be combined with `--check` (the engine's `CHECK_OPTIONS`, pinned against this page by `test_docs_check_readme.py`): the input PATH itself, plus `--check`, `--against`, `--axi`, `--full`, `--json`, `--verbose`, `--language`, `--translate-to`, `--max-line-len`, `--max-lines`, `--min-hole`, `--output-dir`, `--output-format`, `--api-url`, `--api-key`, `--llm-url`, `--llm-model`, `--llm-api-key`, `--fill-gaps`, `--fill-gaps-url` and `--fill-gaps-model`. An option that would write files is a usage error, so checking can never overwrite a good file. `--axi` gives the same report as TOON; `--min` has no check form and is refused.

## What each check means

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

## An example report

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

## The try-again loop: check, change settings, run, check

1. **Check** one episode. Run `--check` on the files you have and read the findings and the `try:` lines under each.
2. **Change one setting.** Take the first suggestion, or the one that matches what you see. A suggestion is built from the flags you gave `--check`, plus the setting it suggests, and it always carries `--overwrite`, without which a run refuses subtitle files that already exist. Fill in the placeholders of a `try (template):` command first.
3. **Run** that command. It writes new subtitle files, replacing the old ones.
4. **Check again.** Run the same `--check` command on the new files. When the finding is gone, keep those settings for the rest of the show. When it is still there, go back to step 2 and try the next suggestion.

The suggestions come from a fixed table in code, not from a model, and they were measured on real shows: a loop gets sampling settings (`--beam-size 1 --temperature 0.2`) and another model, or Parakeet for Italian, which Whisper loops on — that retry keeps the `<your-parakeet-url>` template even when you passed `--api-url`, and its line is labelled `alternative engine (Parakeet)`; holes get `--fill-gaps`, a lower `--min-hole` or no VAD, and the fill-gaps retry names its own Whisper server with `--fill-gaps-url` or a labelled template — a supplied `--api-url` is never reused as it; language drift gets `--language` (in a translated file, the translation's settings instead: a cue the pair report already flags as untranslated or in the wrong language is reported there only); a translation problem gets another `--llm-model` or `--llm-url`; a cue that is too long or too fast to read (`long_cue`, `reading_speed`) gets smaller line limits (`--max-line-len` 6 below the one in force, or `--max-lines` 1 below it; the defaults are 42 and 2); a cue over the line limits (`over_line_limits`) gets larger ones (6 above, or 1 above); an overlap, an empty cue and a cue past the end of the media (`overlap`, `empty_cue`, `past_media_end`) get no suggestion, because no setting fixes them. A suggestion that would not change a setting already in force (a flag you gave `--check`, or its default) is left out, so a finding can have no `try` line. A supplied `--api-key` or `--llm-api-key` is never copied into a retry: its flag carries a labelled template instead. A suggestion is a starting point, not a promise: check again after every run.

## Exit codes and `--json`

The exit code is **0** when checking completes with no `error` or `warn` finding (a report with only `info` findings counts as clean), **1** when it completes with at least one — for a folder, also when any video was not checked — and **2** for a usage error, a path that is missing, unreadable or unsupported, or a folder with no videos (`no_videos_found`). A folder otherwise exits 0 or 1 like a single file: every video in it is checked. For a single video, a video that exists but cannot be read is a usage error too, reported as `Cannot read '<path>'`; in a folder run, that video becomes a `not checked` entry and the others are still checked.

`--json` prints the same report as one JSON object with a stable schema, for scripts. [docs/check-report.md](check-report.md) has the text layout, the JSON schema (version 1, field by field) and the exit-code table.

## Known limits

- **A tagged file's retry drops its tag.** When `--check` reads a tagged file `<name>.<lang>.srt` (written by `--sub-lang-tag`), the suggested retry writes `<name>.srt`, because `--check` does not take `--sub-lang-tag`. Add `--sub-lang-tag <lang>` to the retry command by hand before you run it. A fix is planned for 0.6.0.
