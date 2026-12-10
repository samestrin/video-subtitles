# Verification and testing

A verification script using synthetic FFmpeg audio/video generation is provided to verify all core components without requiring external media files.

## Run the verification script

```bash
python verify_video_subtitles.py
```

This tests:

1. FFmpeg presence and compatibility.
2. Synthetic 5-second beep/silence video end-to-end transcription and format checks.
3. Spoken audio video testing word-level alignment, line wrapping (<= 2 lines, <= 42 chars/line), and MP4 container soft-embedding.
4. Batch directory processing across multiple files.
5. French to English translation, on a remote server when `VIDEO_SUBTITLES_TEST_API_URL` is set and reachable, otherwise with the local model.

The script removes its temporary files when it ends, whether the tests pass or fail.

## Run the unit tests

The full suite, with the coverage gate CI uses (97% of lines, set in `pyproject.toml`):

```bash
uv sync --extra service
uv run pytest --cov=video_subtitles --cov=video_subtitles_service --cov-report=term-missing
```

The core tests on their own:

```bash
python -m unittest test_video_subtitles.py -v
```

They verify timecode formatting, word chunking, text wrapping, VTT escaping, MP4/MKV/WebM container embedding, collision guards, directory filtering, model loading, CUDA fallback, skip/overwrite behavior, CLI validation, SRT/VTT parsing, and two-pass translation (reply checks, retries, batch splits, the loop gate, and source reuse).

To also test against a live remote server, set `VIDEO_SUBTITLES_TEST_API_URL` in `.env` (or export it in your shell):

```bash
VIDEO_SUBTITLES_TEST_API_URL=http://gpu-server:8000
```

Both the unit tests and `verify_video_subtitles.py` use this variable. Without it, the remote tests are skipped.

To test translation against a live chat API, set `VIDEO_SUBTITLES_TEST_LLM_URL` and `VIDEO_SUBTITLES_TEST_LLM_MODEL` (and `VIDEO_SUBTITLES_LLM_API_KEY` if the API needs a key).

## Run the web tests

See [Web demo](web-demo.md) for local setup and the web test commands. The recorded service responses are also checked by `video_subtitles_service/tests/test_web_fixtures.py`, which fails if one no longer matches the API or is missing from `manifest.json`. `web/tests/unit/samples.test.js` fails when a sample clip is missing its licence or source URL.

## Documentation checks

Some pages here are checked against the code, so they cannot drift:

- `test_docs_check_readme.py`: the example reports in [check.md](check.md) are what `--check` prints, and the usage block in [usage.md](usage.md) matches the parser.
- `test_docs_existing_subtitles.py`: the refusal lines in [existing-subtitles.md](existing-subtitles.md) match the code.
- `test_docs_engines_example.py`: [engines.md](engines.md) shows `engines.example.yaml` and its real `--show-engines` report.
- `test_web_docs.py`: [web-demo.md](web-demo.md) and [hosting.md](hosting.md) name every setting, limit and command they must.
