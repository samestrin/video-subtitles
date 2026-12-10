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

A file that cannot be read or does not validate stops the run with a plain message and exit code 2: an unknown engine name in `languages` or `default`, an unknown `type` (only `local` or `api`), a missing `url` on an `api` engine, an `api` engine whose `api_key_env` variable is not set, or two language keys that normalise to the same code (`Spanish` and `es`).

## `--show-engines`

`--show-engines` prints the resolved choice per language and where the config came from, then exits 0. It needs no video, so `input` may be omitted. With the example file (export the engine's key env var first, see below):

```text
$ python video_subtitles.py --show-engines --engines-file engines.example.yaml
engines (engines.example.yaml)
  es: whisper, parakeet
  it: parakeet, whisper
  default: whisper
```

With no file at all, `--show-engines` reports the built-in defaults instead. It prints the same human-readable table when stdout is piped; an explicit `--axi` is refused because this view has no AXI schema.

## Fallback on loops

When transcription loops — 10 or more identical cues in a row — each looping span is re-transcribed as its own audio clip with the next engine in the language's list, in order, until one returns cues with no 10-cue loop; the version without the loop is kept. One INFO log line per repaired span names the file, the span's time range and the repairing engine, and the `stages['engine_fallback']` counter reports the span, attempt, repaired and unresolved counts. If every engine in the list still loops (or fails) on a span, the original cues stay and a warning names the span. `--no-engine-fallback` turns the fallback off; the existing 3-cue repetition warning is unchanged.

## Keys: by env var only

`api_key_env` names the environment variable that holds the API key — never the key itself, so a config file can be shared or committed. On load, any value that looks like a key is refused (exit code 2): a value starting `sk-` or `gsk_`, a 32-character-or-longer token, or a `url` with a user, password or query string. The named env var must be set before the engine is used (even for `--show-engines`), so with the example above:

```bash
export PARAKEET_API_KEY="<your key>"   # in your environment, never in the file
python video_subtitles.py /path/to/italian_show/ --language it
```

Then `it` runs on Parakeet, and a span that loops on Parakeet falls back to Whisper.
