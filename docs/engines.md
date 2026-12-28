# Choose the engine per language

No single engine is best in every language, and the engines fail differently per show ([see the results from real shows](choosing-a-setup.md#results-from-real-shows)). An engines file records what works for your files: each language picks its own engine — Whisper for Spanish, Parakeet for Italian — with a per-language list of fallbacks for loops. The repository ships a commented example, `engines.example.yaml`, and this page explains it:

```yaml
# Transcription engines, picked by language. See docs/engines.md
# ("Choose the engine per language") for what each part does.
#
# Copy this file to ~/.config/video-subtitles/engines.yaml (or pass it with
# --engines-file, or list it in $VIDEO_SUBTITLES_ENGINES) and adapt the table
# to what works for your files. A .json file with the same keys works too.
#
# The keys:
#   engines   the named engines you can use. type is "local" (faster-whisper in
#             this process) or "api" (any OpenAI /v1/audio/transcriptions server).
#   languages the table. Each language code maps to an ordered list of engine
#             names: the first is used, the rest are fallbacks for looping spans.
#   default   the list for languages with no entry and for an unknown language.

engines:
  whisper:
    type: local          # faster-whisper in this process
    model: large-v3
  parakeet:
    type: api            # any OpenAI-compatible speech-to-text server
    url: http://localhost:8000/v1
    model: parakeet-tdt
    api_key_env: PARAKEET_API_KEY   # the NAME of an env var that holds the key; a key is never written in this file

languages:
  # Measured on real shows: Whisper works for Spanish, Parakeet for Italian
  # (Whisper loops on Italian). First is used; the next ones are fallbacks.
  es: [whisper, parakeet]
  it: [parakeet, whisper]

default: [whisper]
```

## The file and its precedence

The engines table is `engines.yaml` or `engines.json` (the same schema). With no `--engines-file` you copy the example — or write your own file — to `~/.config/video-subtitles/engines.yaml`. It is found in this order:

1. `--engines-file PATH`
2. `$VIDEO_SUBTITLES_ENGINES`
3. `~/.config/video-subtitles/engines.yaml|json`
4. built-in defaults: one local Whisper engine for every language, so a user with no file sees no change.

An explicit `--model` or `--api-url` on the command line always wins for that run, overriding the file (a warning says the file is ignored). Direct `--task translate` ignores the file with a warning, while `--translate-to` is not affected and still uses it. Per video, the language is `--language` when given; otherwise, when the first `default` engine is local, one 30-second local Whisper probe on the extracted audio detects it (no full transcription, no network call). An unknown or unlisted language uses `default`, and the log says the source language is unknown.

A file that cannot be read or does not validate stops the run with a plain message and exit code 2: an unknown engine name in `languages` or `default`, an unknown `type` (only `local` or `api`), a missing `url` on an `api` engine, an `api` engine whose `api_key_env` variable is not set, two language keys that normalise to the same code (`Spanish` and `es`), or a `languages` key that YAML reads as a boolean (write Norwegian as `"no"`, with the quotes).

## `--show-engines`

`--show-engines` prints the resolved choice per language and where the config came from, then exits 0. It needs no video, so `input` may be omitted. With the example file (export the engine's key env var first, see below):

```text
$ python video_subtitles.py --show-engines --engines-file engines.example.yaml
engines (engines.example.yaml)
  es: whisper, parakeet
  it: parakeet, whisper
  default: whisper
```

With no file at all, `--show-engines` reports the built-in defaults instead. It prints the same human-readable table when stdout is piped; an explicit `--axi`, `--json` or `--min` is refused because this view has no AXI schema.

## Fallback on loops

When transcription loops — 10 or more identical cues in a row — each looping span is re-transcribed as its own audio clip with the next engine in the language's list, in order, until one returns cues with no 10-cue loop; the version without the loop is kept. One INFO log line per repaired span names the file, the span's time range and the repairing engine, and the `stages['engine_fallback']` counter reports the span, attempt, repaired and unresolved counts. If every engine in the list still loops (or fails) on a span, the original cues stay and a warning names the span. `--no-engine-fallback` turns the fallback off; the existing 3-cue repetition warning is unchanged.

## Keys: by env var only

`api_key_env` names the environment variable that holds the API key — never the key itself, so a config file can be shared or committed. On load, any value that looks like a key is refused (exit code 2): a value starting `sk-` or `gsk_`, a 32-character-or-longer token, or a `url` with a user, password or query string. The named env var must be set before the engine is used (even for `--show-engines`), so with the example above:

```bash
export PARAKEET_API_KEY="<your key>"   # in your environment, never in the file
python video_subtitles.py /path/to/italian_show/ --language it
```

Then `it` runs on Parakeet, and a span that loops on Parakeet falls back to Whisper.

## Find the best engine: `--recommend`

`--recommend VIDEO` tries every engine on a few short clips of one video and ranks them for the video's spoken language, so you know which `languages` entry to write. It never edits the engines file and writes no other file.

```bash
python video_subtitles.py --recommend /path/to/french_show.mp4
```

### What it runs

- The spoken language comes from `--language` when given, otherwise from the audio track's language tag or a 30-second local Whisper probe (the epic 09 lookup). The report names the language and where it came from.
- The engines are every entry of the resolved engines file (the same precedence as a normal run: `--engines-file`, `$VIDEO_SUBTITLES_ENGINES`, `~/.config/video-subtitles/engines.yaml|json`, the built-in defaults), or only the names in `--engines a,b`. Fewer than 2 engines is a usage error:

  ```text
  --recommend needs at least 2 engines; list them in engines.yaml (see docs/engines.md)
  ```

- Each engine transcribes each clip with the spoken language: no engine fallback, no hole repair, no gap filling. Local engines load one at a time and are released before the next one loads. An API engine's request times out after `--api-timeout`; a local engine has no per-clip timeout (faster-whisper cannot be interrupted, and an abandoned thread would keep the model loaded). An engine that fails or times out on a clip is recorded as failed (its keys redacted) and the run goes on.
- `--recommend` takes one video file and no `input`; a directory is a usage error. It cannot be combined with `--translate-to`, `--embed`, `--overwrite`, `--repair-only`, `--check`, `--from-subs`, `--show-engines` or `--task translate`, nor with the options it does not use (`--against`, `--fill-gaps`, `--fill-gaps-url`, `--fill-gaps-model`, `--api-key`, `--no-engine-fallback`, `--output-format`, `--output-dir`, `--sub-lang-tag`, `--skip-lang-check`, `--lang-check-threshold`, `--skip-hole-repair`, `--min-hole`, `--min-gap`, `--min-music-gap`, `--min`): each is a usage error (exit 2) before any audio is read; with `--model` or `--api-url` the usage error is:

  ```text
  --recommend compares the engines in the engines file; drop --model/--api-url
  ```

### The clips

`--sample-clips N` (1-10, default 3) clips of `--sample-seconds S` (10-300, default 60) seconds each. The audio is extracted once and the speech regions found; the speech time is split into N equal parts and each clip is the window with the most speech in its part, so the clips are spread over the video and skip intro music and silence. A video with less speech than N x `--sample-seconds` gets one clip that concatenates all of its speech. Each clip is a temporary 16 kHz WAV, deleted when the run ends whatever happens, and its cue times are shifted back onto the video's clock before any check. A video with no speech exits 1 with:

```text
no speech found in music.mp4; nothing to compare
```

### How it scores

Hard checks (the same epic 07 code a `--check` run uses, on the clip cues): loops, cues in another language than the spoken one, and failed clips. An engine that fails any of these is marked `fails checks: ...` and ranks below every engine that passes, whatever its other scores. Speech with no cues is reported and scored but never fails an engine.

Passing engines rank by **agreement**: each engine's mean symmetric word error rate against every other passing engine on the same clips (the text normalised, `difflib.SequenceMatcher` over word lists, the mean of both directions). Equal scores keep the order of the engines file, so the same input always gives the same ranking.

**The LLM only breaks ties.** A text LLM cannot hear the audio, so it never decides which engine is best. With `--llm-url` and `--llm-model` it is asked once, under shuffled labels seeded by the video name, which text reads as the most plausible and complete transcription in the spoken language, with a one-line reason each. Its order only reorders passing engines within 0.02 WER of each other; it never lifts a failing engine and never overrides a reference ranking. An invalid reply or an API error is a warning and the ranking stands. Without both flags the tie-break is skipped with an info line.

**The reference.** When the spoken language is known, the run looks for subtitles in that language the way `--from-subs` looks for a source: first the subtitle files next to the video (`<stem>.<lang>.srt` or `.vtt`, any tag that names the language), then the video's embedded text subtitle tracks in that language (SRT, ASS/SSA, mov_text, WebVTT), in track order. The first one with text is the reference, and the log names the file or the track. Each engine is also scored by word error rate against its cues inside each clip, and passing engines rank by that reference WER instead of agreement; the report says `reference: spoken-language subtitles; ranked by WER against them`. A file or track with no text, one that cannot be read or extracted, and image tracks (PGS, DVD, DVB: no OCR) are skipped. With nothing found, an unknown language or no reference text inside the clips, the run ranks by agreement and the report says `reference: none; ranked by agreement between the engines`.

### The report and the copy line

The report is a table (rank, engine, model, checks, agreement WER, reference WER or `-`, time per clip, LLM reason or `-`), then the clips used, the spoken language and its source, and whether a reference was used. It ends with the line to copy into your engines file — the passing engines in rank order:

```yaml
"fr": [parakeet, whisper]
```

The language code is quoted because YAML reads a bare `no` (Norwegian) as false.

For an unknown language the copy line uses `default:` instead. `--json` prints the same data as one JSON object (TOON in AXI mode); the keys are:

The `--json` keys of the report, in order:
version, video, language, language_source, clips, reference, engines, copy_line

Each entry of `engines` has these keys, in order:
rank, name, model, passed, checks, agreement_wer, reference_wer, seconds_per_clip, reason

Exit codes: 0 when at least one engine passes; 1 when no speech is found or no engine passes:

```text
no engine passed the checks on music.mp4
```

and 2 for a usage error. Nothing is written; the temporary clips are deleted.

### What it costs

Every engine transcribes every clip, so the cost is engines x clips x seconds of transcription: the defaults with three engines are 3 x 3 x 60 = 540 seconds (9 minutes) of audio, plus one audio extraction and one speech detection of the video. Use `--engines` and a smaller `--sample-clips` to keep a comparison short.
