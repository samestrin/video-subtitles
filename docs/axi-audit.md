# AXI audit: video-subtitles against the ten principles

Audit of v0.5.0 against the ten principles at <https://axi.md> and the integration rules in `kunchenguid/axi` `.agents/skills/axi/SKILL.md`. The scope is the main `video-subtitles` CLI's generation and `--check` modes. The output mode follows the TTY rule (AXI off a terminal), and `VIDEO_SUBTITLES_OUTPUT` overrides it. The behavior probes are in `test_axi.py` and `test_review_round2.py`; the TOON check report was also decoded with the official TOON 4.4 CLI and compared with the existing version-1 JSON document.

| # | Principle | Verdict | Evidence and gaps |
|---|---|---|---|
| 1 | Token-efficient output (TOON) | **Exception** | TOON is the default off a terminal, and `--json` selects the same data as JSON. At a terminal the original text output stays on purpose, so existing interactive users see no change. |
| 2 | Minimal default schemas | **Exception** | Each generation row has only `path`, `language`, `cues`, `duration` and `engine`. The check report keeps its version-1 schema so TOON and JSON carry the same data. |
| 3 | Content truncation with a size hint and `--full` | **Met** | TOON `--check` shows at most 50 findings per file, reports how many are shown, and `--full` prints all of them. Suggestions are deduplicated. Generation returns paths and numbers only, so it has nothing to truncate. |
| 4 | Pre-computed aggregates, always a total | **Met** | Every generation result carries `summary.videos`, succeeded, skipped, refused and failed totals. The check report keeps its error, warn and info totals across all files. |
| 5 | Definitive empty states | **Met** | A complete `--embed` no-op prints `skipped: 1`; a plain rerun reports `refused: 1`, `subtitles_exist`, exit 3. No videos is `no_videos_found`, not an empty successful document. An empty check report has zero finding totals and an empty findings list. |
| 6 | Structured errors, exit codes, idempotence, no prompts | **Exception** | Errors are `{code,message,hint}` on stdout in TOON or JSON; usage is 2, runtime failure 1, and nothing prompts. The output mode never changes whether a video succeeds: `--embed` reusing a sidecar the strict parser rejects (short-form WebVTT timings) reports `cues: 0` and exits 0, as in human mode. A subfolder that cannot be read is skipped, listed in `skipped_folders` and reported as `folders_unreadable` (exit 1); the readable videos are still processed. Exit 3 for "output exists, use `--overwrite`" is a documented compatibility contract, so the tool refuses instead of treating the rerun as a no-op. |
| 7 | Ambient context via session integrations | **Exception** | Session hooks are out of scope; the CLI has no session state; a skill file (`skills/video-subtitles/SKILL.md`) is the discovery path. |
| 8 | Content first on a no-argument run | **Exception** | A no-argument run is read-only, exits 0 and prints the absolute `bin`, a one-line `description` and `next_commands`. The view is static: the CLI keeps no state, so it has no live data to show. |
| 9 | Contextual disclosure | **Met** | Every structured error has a concrete `hint` (the `subtitles_exist` hint is the same command with every flag given, `--json` and `--min` included, plus `--overwrite`, keys as placeholders), close flag typos suggest the fix, and a successful result carries a `next` step. |
| 10 | Consistent help and version fast path | **Met** | `--help` has worked examples. `--version` / `-V` is read-only, does not import the speech-to-text libraries, and answers in about 0.2 s; `-v` remains verbose. |

Unjustified gaps: 0
