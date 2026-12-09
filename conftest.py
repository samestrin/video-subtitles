"""
conftest.py - Keeps the test suite offline: no test may download the music tagger's weights.

Hole repair is on by default, so any test that runs the CLI or build_cues with repair on would
otherwise reach load_music_tagger. Tests that need music spans pass a fake tagger, or patch
detect_music_spans. The real-model test in test_music_spans.py loads the weights from the
local cache itself and is skipped when they are missing.
"""

import pytest

import video_subtitles


@pytest.fixture(autouse=True)
def _no_music_tagger_download(request, monkeypatch):
    # Tests of the loader itself fake the download and opt out with real_tagger_loader = True
    if getattr(request.cls, "real_tagger_loader", False):
        return

    def refuse(*args, **kwargs):
        raise RuntimeError("tests do not download the music tagger")

    monkeypatch.setattr(video_subtitles, "load_music_tagger", refuse)


@pytest.fixture(autouse=True)
def _terminal_output_for_legacy_cli_tests(request, monkeypatch):
    if request.module.__name__ != "test_axi":
        monkeypatch.setattr(video_subtitles, "_stdout_is_terminal", lambda: True)
