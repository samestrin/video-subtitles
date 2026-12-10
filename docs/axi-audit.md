# AXI audit: video-subtitles against the ten principles

Audit of the v0.5.0 AXI working tree against the ten principles at <https://axi.md> and the integration rules in `kunchenguid/axi` `.agents/skills/axi/SKILL.md`. The scope is the main `video-subtitles` CLI's generation and `--check` modes. The behavior probes are in `test_axi.py`; the TOON check report was also decoded with the official TOON 4.4 CLI and compared with the existing version-1 JSON document.

| # | Principle | Verdict | Evidence and gaps |
|---|---|---|---|
| 1 | Token-efficient output (TOON) | **Met** | TOON is the default whenever `--axi` is explicit or stdout is not a TTY. `--json` selects the same data as JSON. Generation's `--min` is paths-only. Human terminal output intentionally remains text. |
| 2 | Minimal default schemas | **Met** | Each generation row has only the five required decision fields: `path`, `language`, `cues`, `duration`, and `engine`. The five summary counters are run-level, not repeated per row. Check keeps its existing schema for compatibility. |
| 3 | Content truncation with a size hint and `--full` | **Not applicable** | Generation returns paths and numeric metadata, not transcript text or another large field. Check returns the complete stable report; truncating its evidence would make TOON differ from the required version-1 JSON data. There is therefore no large field to preview or `--full` escape hatch to provide. |
| 4 | Pre-computed aggregates, always a total | **Met** | Every completed generation result carries discovered, succeeded, skipped, refused, and failed totals. The check report retains its error/warn/info totals across all files. |
| 5 | Definitive empty states | **Met** | A no-op generation prints `files: []` with explicit summary counters, including `skipped: 1` where that is the reason. An empty check report has zero finding totals and an empty findings list. |
| 6 | Structured errors, exit codes, idempotence, no prompts | **Met within the existing CLI contract** | Errors are `{code,message,hint}` on stdout in TOON or JSON; usage is 2, runtime failure 1, and no flag is ignored. Nothing prompts. The existing-subtitles guard deliberately remains exit 3 rather than AXI's usual idempotent no-op convention: the owner-required compatibility contract explicitly reserves 3 for this refusal and forbids renumbering it. |
| 7 | Ambient context via session integrations | **Not met; out of scope** | There is no setup command, session hook, plugin, or installable agent skill. This task explicitly excludes an MCP server and other catalog/submission work; adding hooks to user agent configuration would be a separate, opt-in integration project. The CLI itself has no session state to capture. |
| 8 | Content first on a no-argument run | **Not met; compatibility constraint** | A no-argument run remains a usage error instead of inventing a dashboard or selecting media from the current directory. The tool needs an explicit input path, and changing the established human CLI behavior is outside this output-mode task. |
| 9 | Contextual disclosure | **Met** | Every structured error has an actionable `hint`; existing-subtitles errors name `--overwrite`, and connection/model errors name the settings to check. Successful results are self-contained, so they omit noisy next-step lists. Check suggestions remain the established per-finding commands. |
| 10 | Consistent help and version fast path | **Partly met; stated gap** | The single command has consistent `--help`, now including `--axi`, `--min`, and generation `--json`; there are no subcommands. A `--version` fast path is not implemented because this CLI has no version flag and already uses `-v` for verbose logging. Adding version flags and changing that surface is outside this task. |

## Remaining gaps

- **Session integrations (principle 7):** none are added. They require a separately approved, explicit opt-in design for user configuration and lifecycle capture.
- **No-argument dashboard (principle 8):** not added. A media-processing command cannot choose an input safely on the user's behalf, and legacy usage behavior is retained.
- **Version fast path (principle 10):** not added. `--help` is complete, but version flags are a separate CLI feature; `-v` must remain verbose.
- **Existing-output idempotence wording (principle 6):** the AXI guideline prefers an already-satisfied mutation to be a no-op, while this tool's documented safety guard refuses replacement without `--overwrite`. That guard and exit 3 are intentional and preserved.
