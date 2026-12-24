"""Regression checks for the epic-17 rows of the docs/usage.md option table.

The --overwrite row quotes the embedded-track refusal label, and the --api-timeout row
documents how the timeout bounds a remote transcription request, so the row must carry the
label the code itself builds (subtitle_track_label) and must say the remote request runs
under one overall deadline. The label is built from the code, so a message change in
video_subtitles.py fails here instead of silently leaving the docs behind (epic 17 T4).
"""

import unittest
from pathlib import Path

from video_subtitles import subtitle_track_label

REPO_ROOT = Path(__file__).resolve().parent
USAGE_PAGE = REPO_ROOT / "docs" / "usage.md"

DEADLINE_PHRASE = "one overall deadline"


def option_row(page: str, option: str) -> str:
    """The option-table row for `option`, or "" when the table has no such row."""
    prefix = f"| `{option}` |"
    for line in page.splitlines():
        if line.startswith(prefix):
            return line
    return ""


def check_usage_rows(usage: str) -> list:
    """Return missing or stale documentation (an empty list means OK)."""
    problems = []
    overwrite = option_row(usage, "--overwrite")
    if not overwrite:
        problems.append("docs/usage.md option table has no --overwrite row")
    elif subtitle_track_label(2, 3) not in overwrite:
        problems.append(
            "--overwrite row does not quote the embedded-track label "
            f"{subtitle_track_label(2, 3)!r}"
        )
    api_timeout = option_row(usage, "--api-timeout")
    if not api_timeout:
        problems.append("docs/usage.md option table has no --api-timeout row")
    elif DEADLINE_PHRASE not in api_timeout:
        problems.append(
            f"--api-timeout row does not say the remote call runs under {DEADLINE_PHRASE!r}"
        )
    return problems


def known_good_usage() -> str:
    """A minimal option table that documents both rows."""
    return (
        "# Command-line reference\n\n"
        "| Argument | Description | Default |\n|---|---|---|\n"
        "| `--overwrite` | Reprocess videos whose outputs exist; an embedded track is "
        f"named as `embedded {subtitle_track_label(2, 3)} in <file>`. | `False` |\n"
        "| `--api-timeout` | Timeout in seconds for remote API requests; a remote "
        f"transcription request runs under {DEADLINE_PHRASE}. | `600.0` |\n"
    )


class TestUsageDocs(unittest.TestCase):
    def test_real_documents_cover_the_epic_17_rows(self):
        self.assertEqual(
            check_usage_rows(USAGE_PAGE.read_text(encoding="utf-8")), []
        )

    def test_known_good_documents_pass(self):
        self.assertEqual(check_usage_rows(known_good_usage()), [])

    def test_each_row_is_checked(self):
        no_overwrite = known_good_usage().replace(
            option_row(known_good_usage(), "--overwrite") + "\n", "", 1
        )
        no_api_timeout = known_good_usage().replace(
            option_row(known_good_usage(), "--api-timeout") + "\n", "", 1
        )
        self.assertEqual(
            check_usage_rows(no_overwrite),
            ["docs/usage.md option table has no --overwrite row"],
        )
        self.assertEqual(
            check_usage_rows(no_api_timeout),
            ["docs/usage.md option table has no --api-timeout row"],
        )

    def test_the_old_overwrite_row_fails(self):
        # The real pre-change row: it quoted the old bare `embedded track #<n>` form,
        # which says neither what the number counts nor the ffprobe stream index.
        stale = known_good_usage().replace(
            option_row(known_good_usage(), "--overwrite"),
            "| `--overwrite` | Reprocess videos whose outputs exist; an embedded "
            "track is named as `embedded track #<n> in <file>`. | `False` |",
        )
        self.assertEqual(
            check_usage_rows(stale),
            [
                "--overwrite row does not quote the embedded-track label "
                f"{subtitle_track_label(2, 3)!r}"
            ],
        )

    def test_a_hand_typed_label_fails(self):
        # A plausible hand-typed version of the real label: "stream index" without the
        # "ffprobe" prefix. The code's output must not match it.
        hand_typed = subtitle_track_label(2, 3).replace(
            "ffprobe stream index", "stream index"
        )
        self.assertNotEqual(hand_typed, subtitle_track_label(2, 3))
        bad = known_good_usage().replace(subtitle_track_label(2, 3), hand_typed, 1)
        self.assertIn(
            "--overwrite row does not quote the embedded-track label",
            " ".join(check_usage_rows(bad)),
        )

    def test_the_old_api_timeout_row_fails(self):
        # The real pre-change row: it named no deadline shape for the remote call.
        stale = known_good_usage().replace(
            option_row(known_good_usage(), "--api-timeout"),
            "| `--api-timeout` | Timeout in seconds for remote API requests and "
            "FFmpeg jobs. | `600.0` |",
        )
        self.assertEqual(
            check_usage_rows(stale),
            [f"--api-timeout row does not say the remote call runs under {DEADLINE_PHRASE!r}"],
        )


if __name__ == "__main__":
    unittest.main()