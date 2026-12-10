"""
video_subtitles_service/tests/test_web_languages.py - the web page's language list still matches the tool's.

web/src/languages.js feeds the page's language and translate-to selectors. It
is generated from video_subtitles.WHISPER_LANGUAGES, and the service refuses a
translate_to code outside that dict (unsupported_language), so a drifted list
would offer languages the service rejects or hide ones it accepts. The check
compares the two maps exactly, in both directions; it is tested on the real
file and on planted bad copies.
"""

import json
import re
from pathlib import Path

import pytest

from video_subtitles import WHISPER_LANGUAGES

REPO_ROOT = Path(__file__).resolve().parents[2]
LANGUAGES_JS = REPO_ROOT / "web" / "src" / "languages.js"


def parse_languages(js_path: Path) -> dict:
    """The code -> name object exported by languages.js."""
    text = js_path.read_text(encoding="utf-8")
    match = re.search(r"export const LANGUAGES = (\{.*\});", text, re.DOTALL)
    assert match, f"{js_path.name} does not export a LANGUAGES object"
    return json.loads(match.group(1))


def check_languages(js_path: Path) -> dict:
    names = {code: name for code, (name, _tag) in WHISPER_LANGUAGES.items()}
    page = parse_languages(js_path)
    missing = sorted(set(names) - set(page))
    extra = sorted(set(page) - set(names))
    renamed = sorted(code for code in set(names) & set(page) if names[code] != page[code])
    assert not missing, f"languages.js is missing codes: {missing}"
    assert not extra, f"languages.js has codes the service does not know: {extra}"
    assert not renamed, f"languages.js names differ from WHISPER_LANGUAGES for: {renamed}"
    return page


def test_real_languages_js_matches_whisper_languages():
    page = check_languages(LANGUAGES_JS)
    assert len(page) == len(WHISPER_LANGUAGES)


def write_js(tmp_path: Path, names: dict) -> Path:
    js = tmp_path / "languages.js"
    js.write_text(f"export const LANGUAGES = {json.dumps(names)};\n", encoding="utf-8")
    return js


def test_a_missing_code_is_caught(tmp_path):
    names = {code: name for code, (name, _tag) in WHISPER_LANGUAGES.items()}
    del names["fr"]
    with pytest.raises(AssertionError, match="missing codes"):
        check_languages(write_js(tmp_path, names))


def test_an_extra_code_is_caught(tmp_path):
    names = {code: name for code, (name, _tag) in WHISPER_LANGUAGES.items()}
    names["xx"] = "not-a-language"
    with pytest.raises(AssertionError, match="does not know"):
        check_languages(write_js(tmp_path, names))


def test_a_renamed_language_is_caught(tmp_path):
    names = {code: name for code, (name, _tag) in WHISPER_LANGUAGES.items()}
    names["fr"] = "francais"
    with pytest.raises(AssertionError, match="names differ"):
        check_languages(write_js(tmp_path, names))


def test_a_file_without_the_export_is_caught(tmp_path):
    js = tmp_path / "languages.js"
    js.write_text("export const OTHER = {};\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="does not export"):
        check_languages(js)