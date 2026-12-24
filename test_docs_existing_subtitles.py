"""Regression checks for the "Existing subtitles" documentation (review follow-up).

The refusal lines in docs/existing-subtitles.md (moved from the README, review follow-up) must match
what the code prints byte for byte, so this test builds the expected lines with the real message
functions instead of repeating them. The batch summary is taken from a real batch run of main()
over videos whose subtitles already exist (review follow-up).
"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import video_subtitles


REPO_ROOT = Path(__file__).resolve().parent
PAGE = REPO_ROOT / "docs" / "existing-subtitles.md"
PAGE_HEADING = "# Existing subtitles\n"

# The summary line main() prints at the end of a batch run, for the two refused videos in
# the page's example. The line is checked against a real run's output, so the docs cannot
# drift from the code alone.
BATCH_SUMMARY = "Refused 2 video(s) with existing subtitles (use --overwrite to recreate):"

REQUIRED_HELP = {
    "the refusal and exit code 3": "exit code 3",
    "the embedded-track case": "subtitle track",
    "the --embed consequence": "all source subtitle tracks",
}

KNOWN_GOOD_CHANGELOG = (
    "# Changelog\n\n## [Unreleased]\n\n### Added\n\n"
    "- Docs: the README gains an Existing subtitles section.\n"
)


def run_batch_with_existing_subtitles() -> str:
    """Run a real batch over two videos whose subtitles already exist.

    Returns the output main() prints: one refusal line per existing file and the
    batch summary at the end. Model loading, transcription and embedding are
    faked: the guard refuses both videos before any work starts.
    """
    with tempfile.TemporaryDirectory(prefix="docs_existing_") as tmp:
        root = Path(tmp)
        for stem in ("a", "b"):
            (root / f"{stem}.mkv").write_text("dummy", encoding="utf-8")
            (root / f"{stem}.srt").write_text("hand edited", encoding="utf-8")
        output = io.StringIO()
        with mock.patch.object(
            video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")
        ), mock.patch.object(
            video_subtitles, "transcribe_video_file"
        ), mock.patch.object(
            video_subtitles, "embed_subtitles_into_container"
        ), contextlib.redirect_stdout(output):
            code = video_subtitles.main([str(root), "--language", "en"])
        if code != 3:
            raise AssertionError(f"the batch run returned exit code {code}, not the refusal code 3")
        return output.getvalue()


def existing_subtitles_message() -> str:
    """The exact refusal line for an existing sidecar file, as the page's example shows it."""
    return video_subtitles.existing_subtitles_message("en", Path("video.en.srt"))


def embedded_track_message() -> str:
    """The exact refusal line for an embedded track, as the page's example shows it."""
    return video_subtitles.embedded_track_message("en", 2, 3, Path("video.mkv"))


def required_items() -> dict:
    """The page items that must be there, each with the text that has to appear."""
    return {
        "the refusal message for an existing subtitle file": existing_subtitles_message(),
        "the refusal message for an embedded track": embedded_track_message(),
        "what --overwrite does": "recreates the subtitles",
        "the batch summary": BATCH_SUMMARY,
        "the exit code": "exit code is **3**",
        "the --embed --overwrite note": "--embed --overwrite",
    }


def existing_subtitles_section(page: str) -> str:
    """Return the Existing subtitles page body, or an empty string if it has another title."""
    if not page.startswith(PAGE_HEADING):
        return ""
    return page[len(PAGE_HEADING):]


def check_existing_subtitles_docs(page: str, changelog: str) -> list:
    """Return missing or inaccurate documentation (an empty list means OK)."""
    section = existing_subtitles_section(page)
    if not section:
        return ["docs/existing-subtitles.md is not the Existing subtitles page"]
    problems = [
        f"Existing subtitles section is missing {description}"
        for description, text in required_items().items()
        if text not in section
    ]
    if "Existing subtitles" not in changelog or "README" not in changelog:
        problems.append(
            "CHANGELOG.md does not record the README Existing subtitles documentation"
        )
    return problems


def overwrite_help_text() -> str:
    """Return the parser's help string for --overwrite."""
    for action in video_subtitles.build_parser()._actions:
        if "--overwrite" in action.option_strings:
            return action.help or ""
    raise AssertionError("the parser has no --overwrite option")


def check_overwrite_help(help_text: str) -> list:
    """Return what the --overwrite help string fails to explain (empty means OK)."""
    return [
        f"--overwrite help is missing {description}"
        for description, text in REQUIRED_HELP.items()
        if text not in help_text
    ]


def known_good_page() -> str:
    """A small page that documents every required item."""
    return (
        f"{PAGE_HEADING}\n"
        "A video is refused when a subtitle file already exists:\n\n"
        "```text\n"
        f"{existing_subtitles_message()}\n"
        "```\n\n"
        "or when it already has a subtitle track in the run's language:\n\n"
        "```text\n"
        f"{embedded_track_message()}\n"
        "```\n\n"
        "`--overwrite` recreates the subtitles. In batch mode the run ends with:\n\n"
        "```text\n"
        f"{BATCH_SUMMARY}\n"
        "```\n\n"
        "The exit code is **3** when a video was refused. With --embed --overwrite the new\n"
        "video keeps only the new subtitle track.\n\n"
        "## Next section\n"
    )


class TestExistingSubtitlesDocs(unittest.TestCase):
    def test_real_documents_cover_existing_subtitles(self):
        self.assertEqual(
            check_existing_subtitles_docs(
                PAGE.read_text(encoding="utf-8"),
                (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
            ),
            [],
        )

    def test_known_good_documents_pass(self):
        self.assertEqual(
            check_existing_subtitles_docs(known_good_page(), KNOWN_GOOD_CHANGELOG), []
        )

    def test_a_page_with_another_title_fails(self):
        # The real pre-change README had Examples flowing straight into the next top-level
        # section, with no Existing subtitles heading anywhere.
        original_readme = (
            "# Video Subtitles Generator (`video_subtitles.py`)\n\n"
            "### 6. Batch Directory Mode\n\n"
            "```bash\npython video_subtitles.py /path/to/videos/\n```\n\n"
            "---\n\n"
            "## Choosing a Speech-to-Text Setup\n"
        )
        self.assertEqual(
            check_existing_subtitles_docs(original_readme, KNOWN_GOOD_CHANGELOG),
            ["docs/existing-subtitles.md is not the Existing subtitles page"],
        )

    def test_each_required_documentation_item_is_checked(self):
        for description, text in required_items().items():
            with self.subTest(item=description):
                bad_readme = known_good_page().replace(text, "", 1)
                self.assertIn(
                    f"Existing subtitles section is missing {description}",
                    check_existing_subtitles_docs(bad_readme, KNOWN_GOOD_CHANGELOG),
                )

    def test_message_with_a_plain_hyphen_instead_of_a_dash_fails(self):
        # A plausible hand-typed version of the real line: the em dash replaced by a
        # hyphen and the file check phrased by hand. The real output must not match it.
        wrong_message = (
            'subtitles for "en" already exist: video.en.srt '
            "- use --overwrite to recreate subtitles in en"
        )
        self.assertNotEqual(wrong_message, existing_subtitles_message())
        bad_readme = known_good_page().replace(existing_subtitles_message(), wrong_message)
        self.assertIn(
            "Existing subtitles section is missing the refusal message for an existing subtitle file",
            check_existing_subtitles_docs(bad_readme, KNOWN_GOOD_CHANGELOG),
        )

    def test_batch_summary_matches_the_code(self):
        # The docs line must be the line a real batch run prints, byte for byte.
        output = run_batch_with_existing_subtitles()
        summary_lines = [line for line in output.splitlines() if line.startswith("Refused ")]
        self.assertEqual(summary_lines, [BATCH_SUMMARY])
        self.assertIn(
            BATCH_SUMMARY,
            PAGE.read_text(encoding="utf-8"),
        )

    def test_missing_changelog_entry_fails(self):
        self.assertEqual(
            check_existing_subtitles_docs(known_good_page(), "# Changelog\n\n## [Unreleased]\n"),
            ["CHANGELOG.md does not record the README Existing subtitles documentation"],
        )


class TestOverwriteHelp(unittest.TestCase):
    def test_overwrite_help_covers_files_and_embedded_tracks(self):
        self.assertEqual(check_overwrite_help(overwrite_help_text()), [])

    def test_help_that_only_covers_sidecar_files_fails(self):
        # The real pre-change help string: it says nothing about embedded tracks.
        old_help = (
            "Reprocess videos whose requested outputs already exist "
            "(by default those videos are refused, exit code 3)."
        )
        self.assertEqual(
            check_overwrite_help(old_help),
            [
                "--overwrite help is missing the embedded-track case",
                "--overwrite help is missing the --embed consequence",
            ],
        )


if __name__ == "__main__":
    unittest.main()