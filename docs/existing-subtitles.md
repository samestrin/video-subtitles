# Existing subtitles

By default the tool never overwrites subtitles that are already there. Before it does any work, it works out the final subtitle files the run would write, and checks two things:

- **Subtitle files.** If a final file already exists (for example `video.en.srt` when `--translate-to en`), the video is refused. A half-finished `srt`+`vtt` pair counts, and each existing file gets one line:

  ```text
  subtitles for "en" already exist: video.en.srt — use --overwrite to recreate subtitles in en
  ```

- **Embedded tracks.** If the input video already carries a subtitle track in the language the run makes, the video is refused the same way, and the line names the track:

  ```text
  subtitles for "en" already exist: embedded track #2 (counting subtitle streams from 1; ffprobe stream index 3) in video.mkv — use --overwrite to recreate subtitles in en
  ```

  Tracks count from 1, and the check never blocks on doubt: an untagged track, a run with no known language, or an `ffprobe` that is missing, fails or times out only logs a warning, and the subtitle-file check still applies.

The language the run makes is `--translate-to`, else `en` for `--task translate`, else `--language`; the message names it (`--sub-lang-tag` first, then `--language`, then `the spoken language`).

`--overwrite` recreates the subtitles. In batch mode the other videos are still processed, and the run ends with a summary of everything it refused:

```text
Done! Successfully processed 3/5 file(s), refused 2 with existing subtitles in 12.4s.
Refused 2 video(s) with existing subtitles (use --overwrite to recreate):
  /path/to/videos/a.mkv: /path/to/videos/a.en.srt
  /path/to/videos/b.mkv: /path/to/videos/b.en.srt
```

The exit code is **3** when any video was refused, **1** for a runtime failure (which takes precedence), **2** for a usage error, and **0** when everything was written.

Some cases are exempt on purpose: `--embed` reuses existing subtitle files instead of refusing them, an existing source-language file in two-pass mode is reused to resume a failed translation, an existing `<name>_subtitled` video keeps its quiet skip, `--repair-only` works on existing files, and `--from-subs` reads existing files as a translation source while the guard still refuses the video when the target language's subtitles exist.

With `--embed --overwrite`, the new video keeps only the new subtitle track: every source subtitle track, in any language, is dropped.
