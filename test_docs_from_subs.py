"""Regression checks for the "--from-subs" documentation (epic 09 T5).

The README must name --from-subs with a usage-table row and a short note, and
docs/translation.md must carry the section with the candidate order, both warnings, the failure
message and the image-track line. The expected strings are built from the code's own message
functions (from_subs_warning, no_usable_subtitles_message, image_track_message), so renaming a
message in the code fails here instead of silently leaving the docs behind. The checker also looks
for the --from-subs row in the docs/usage.md option table, the from-subs note on the files[].engine
row in docs/axi.md, the --from-subs line in docs/existing-subtitles.md and the CHANGELOG entry.
"""

import re
import unittest
from pathlib import Path

from video_subtitles import (
    from_subs_warning,
    image_track_message,
    no_usable_subtitles_message,
    subtitle_track_label,
)

REPO_ROOT = Path(__file__).resolve().parent
README = REPO_ROOT / "README.md"
TRANSLATION_PAGE = REPO_ROOT / "docs" / "translation.md"
USAGE_PAGE = REPO_ROOT / "docs" / "usage.md"
AXI_PAGE = REPO_ROOT / "docs" / "axi.md"
EXISTING_PAGE = REPO_ROOT / "docs" / "existing-subtitles.md"
CHANGELOG = REPO_ROOT / "CHANGELOG.md"

SECTION_HEADING = "## Translate existing subtitles"


def required_messages() -> dict:
    """The exact messages the section must quote, each built from the code's own function."""
    return {
        "the translation-of-a-translation warning": from_subs_warning(
            "ko", "sv", "/videos/ep.sv.srt"
        ),
        "the translation-of-a-translation warning for a track": from_subs_warning(
            "ko", "sv", subtitle_track_label(2, 3)
        ),
        "the not-in-the-list warning": from_subs_warning(
            "ko", "sv", "/videos/ep.sv.srt", listed=False
        ),
        "the spoken-language-unknown warning": from_subs_warning(
            None, "sv", "/videos/ep.sv.srt"
        ),
        "the no-usable-subtitles failure message": no_usable_subtitles_message(
            Path("/videos/ep.mkv"), ["ko", "sv"], [Path("/videos"), Path("/videos/out")]
        ),
        "the image-track line": image_track_message("sv", 2, 3, "hdmv_pgs_subtitle"),
    }


def from_subs_section(text: str) -> str:
    """The --from-subs section of the page, or "" when the page has no such heading."""
    match = re.search(re.escape(SECTION_HEADING) + r"\n(.*?)(?=\n## |\Z)", text, re.S)
    return match.group(1) if match else ""


def fences_of(text: str) -> list:
    """Every line that opens a code fence (a line whose first non-space text is ```)."""
    return [line for line in text.splitlines() if line.lstrip().startswith("```")]


RELEASE = "0.5.0"


def release_section(changelog: str) -> str:
    """The CHANGELOG text under the RELEASE heading, up to the next release heading."""
    match = re.search(r"## \[" + re.escape(RELEASE) + r"\][^\n]*\n(.*?)(?=\n## |\Z)", changelog, re.S)
    return match.group(1) if match else ""


def check_from_subs_docs(
    readme: str,
    translation: str,
    usage: str,
    axi: str,
    existing: str,
    changelog: str,
) -> list:
    """Return missing or inaccurate documentation (an empty list means OK)."""
    problems = []
    body = from_subs_section(translation)
    if not body:
        problems.append(f"docs/translation.md is missing the {SECTION_HEADING!r} section")
        return problems
    for description, message in required_messages().items():
        if message not in body:
            problems.append(f"docs/translation.md --from-subs section is missing {description}")
    if "--from-subs" not in readme:
        problems.append("the README does not name --from-subs")
    if not any(line.startswith("|") and "--from-subs" in line for line in readme.splitlines()):
        problems.append("the README usage table has no --from-subs row")
    if "docs/translation.md#translate-existing-subtitles" not in readme:
        problems.append("the README does not link the --from-subs section of docs/translation.md")
    # docs/usage.md: the option table must carry a --from-subs row
    if not any(line.startswith("|") and "`--from-subs`" in line for line in usage.splitlines()):
        problems.append("docs/usage.md option table has no --from-subs row")
    # docs/axi.md: the files[].engine row must name from-subs
    engine_rows = [line for line in axi.splitlines() if line.startswith("|") and "files[].engine" in line]
    if not engine_rows or "from-subs" not in engine_rows[0]:
        problems.append("docs/axi.md does not say the files[].engine row can be from-subs")
    # Code fences must be well-formed: a closing fence only closes the block when ``` is
    # alone on its line, so a fence with trailing text swallows the rest of the page.
    fences = [
        line for line in translation.splitlines() if line.lstrip().startswith("```")
    ]
    for index, line in enumerate(fences):
        if index % 2 == 1 and line.strip() != "```":
            problems.append(
                "docs/translation.md has a closing code fence with trailing text; "
                "a closing fence must be ``` alone on its line"
            )
            break
    # docs/existing-subtitles.md must mention the flag
    if "--from-subs" not in existing:
        problems.append("docs/existing-subtitles.md does not name --from-subs")
    entry = release_section(changelog)
    if "--from-subs" not in entry or "docs/translation.md" not in entry:
        problems.append(
            f"CHANGELOG.md does not record the --from-subs documentation under {RELEASE}"
        )
    return problems


def known_good_translation_page() -> str:
    """A minimal page body that documents every required item."""
    messages = required_messages()
    return (
        "# Two-pass translation\n\n"
        f"{SECTION_HEADING}\n\n"
        "`--from-subs` translates subtitles that already exist.\n\n"
        "### The candidate order\n\n1. Sidecar files. 2. Embedded text tracks.\n\n"
        "### The warnings\n\n"
        f"```text\n{messages['the translation-of-a-translation warning']}\n```\n\n"
        f"```text\n{messages['the translation-of-a-translation warning for a track']}\n```\n\n"
        f"```text\n{messages['the not-in-the-list warning']}\n```\n\n"
        f"```text\n{messages['the spoken-language-unknown warning']}\n```\n\n"
        "### When nothing is found\n\n"
        f"```text\n{messages['the no-usable-subtitles failure message']}\n```\n\n"
        "### Image tracks\n\n"
        f"```text\n{messages['the image-track line']}\n```\n"
    )


KNOWN_GOOD_README = (
    "# Video Subtitles Generator\n\n"
    "| Command | What it does |\n|---|---|\n"
    "| `python video_subtitles.py VIDEO --from-subs auto --translate-to en` | Translates. |\n\n"
    "See [Two-pass translation](docs/translation.md#translate-existing-subtitles).\n"
)

KNOWN_GOOD_USAGE = (
    "# Command-line reference\n\n"
    "| Argument | Description | Default |\n|---|---|---|\n"
    "| `--from-subs` | Translate existing subtitles. | None |\n"
)

KNOWN_GOOD_AXI = (
    "# AXI output mode\n\n"
    "| Field | Type | Meaning |\n|---|---|---|\n"
    '| `files[].engine` | string | The engine, or `from-subs` for existing subtitles. |\n'
)

KNOWN_GOOD_EXISTING = (
    "# Existing subtitles\n\n"
    "`--from-subs` reads existing files as a translation source.\n"
)

KNOWN_GOOD_CHANGELOG = (
    "# Changelog\n\n## [Unreleased]\n\n## [0.5.0] - 2026-12-15\n\n### Added\n\n"
    "- Docs: the --from-subs section in docs/translation.md.\n\n"
    "## [0.4.0] - 2026-12-08\n"
)

KNOWN_GOOD_DOCS = (
    KNOWN_GOOD_README,
    known_good_translation_page(),
    KNOWN_GOOD_USAGE,
    KNOWN_GOOD_AXI,
    KNOWN_GOOD_EXISTING,
    KNOWN_GOOD_CHANGELOG,
)


class TestFromSubsDocs(unittest.TestCase):
    def test_real_documents_cover_from_subs(self):
        self.assertEqual(
            check_from_subs_docs(
                README.read_text(encoding="utf-8"),
                TRANSLATION_PAGE.read_text(encoding="utf-8"),
                USAGE_PAGE.read_text(encoding="utf-8"),
                AXI_PAGE.read_text(encoding="utf-8"),
                EXISTING_PAGE.read_text(encoding="utf-8"),
                CHANGELOG.read_text(encoding="utf-8"),
            ),
            [],
        )

    def test_known_good_documents_pass(self):
        self.assertEqual(check_from_subs_docs(*KNOWN_GOOD_DOCS), [])

    def test_a_page_with_another_heading_fails(self):
        problems = check_from_subs_docs(
            *KNOWN_GOOD_DOCS[:1],
            "# Two-pass translation\n\n## Language check\n",
            *KNOWN_GOOD_DOCS[2:],
        )
        self.assertEqual(
            problems, [f"docs/translation.md is missing the {SECTION_HEADING!r} section"]
        )

    def test_each_required_message_is_checked(self):
        for description, message in required_messages().items():
            with self.subTest(item=description):
                bad_page = known_good_translation_page().replace(message, "", 1)
                self.assertIn(
                    f"docs/translation.md --from-subs section is missing {description}",
                    check_from_subs_docs(
                        *KNOWN_GOOD_DOCS[:1], bad_page, *KNOWN_GOOD_DOCS[2:]
                    ),
                )

    def test_message_with_a_hand_typed_punctuation_fails(self):
        # A plausible hand-typed version of the real warning: the parentheses replaced by a
        # comma. The real output must not match it.
        real = from_subs_warning("ko", "sv", "/videos/ep.sv.srt")
        wrong = real.replace(" (a translation", ", a translation")
        self.assertNotEqual(wrong, real)
        bad_page = known_good_translation_page().replace(real, wrong, 1)
        self.assertIn(
            "docs/translation.md --from-subs section is missing the translation-of-a-translation warning",
            check_from_subs_docs(*KNOWN_GOOD_DOCS[:1], bad_page, *KNOWN_GOOD_DOCS[2:]),
        )

    def test_readme_must_name_from_subs_with_a_row_and_a_link(self):
        no_name = KNOWN_GOOD_README.replace("--from-subs", "--subtitles", 1)
        no_row = KNOWN_GOOD_README.replace(
            "| `python video_subtitles.py VIDEO --from-subs auto --translate-to en` | Translates. |\n", ""
        )
        no_link = KNOWN_GOOD_README.replace(
            "docs/translation.md#translate-existing-subtitles", "docs/translation.md", 1
        )
        for bad_readme in (no_name, no_row, no_link):
            with self.subTest(readme=bad_readme[:60]):
                self.assertNotEqual(
                    check_from_subs_docs(bad_readme, *KNOWN_GOOD_DOCS[1:]), []
                )

    def test_usage_table_row_is_checked(self):
        no_row = KNOWN_GOOD_USAGE.replace(
            "| `--from-subs` | Translate existing subtitles. | None |\n", ""
        )
        self.assertIn(
            "docs/usage.md option table has no --from-subs row",
            check_from_subs_docs(*KNOWN_GOOD_DOCS[:2], no_row, *KNOWN_GOOD_DOCS[3:]),
        )

    def test_axi_engine_row_is_checked(self):
        bad_axi = KNOWN_GOOD_AXI.replace(
            "| `files[].engine` | string | The engine, or `from-subs` for existing subtitles. |\n",
            "| `files[].engine` | string | The selected model name. |\n",
        )
        self.assertIn(
            "docs/axi.md does not say the files[].engine row can be from-subs",
            check_from_subs_docs(*KNOWN_GOOD_DOCS[:3], bad_axi, *KNOWN_GOOD_DOCS[4:]),
        )

    def test_closing_fence_with_trailing_text_fails(self):
        # The real bug this check guards: the closing fence of a block had the next
        # sentence on the same line, so GitHub rendered everything after it as code.
        bad_page = known_good_translation_page().replace(
            "```\n\n### When nothing is found", "``` ### When nothing is found"
        )
        self.assertEqual(len(fences_of(bad_page)), len(fences_of(known_good_translation_page())))
        self.assertIn(
            "docs/translation.md has a closing code fence with trailing text; "
            "a closing fence must be ``` alone on its line",
            check_from_subs_docs(*KNOWN_GOOD_DOCS[:1], bad_page, *KNOWN_GOOD_DOCS[2:]),
        )

    def test_existing_subtitles_page_is_checked(self):
        no_line = KNOWN_GOOD_EXISTING.replace(
            "`--from-subs` reads existing files as a translation source.\n", ""
        )
        self.assertIn(
            "docs/existing-subtitles.md does not name --from-subs",
            check_from_subs_docs(*KNOWN_GOOD_DOCS[:4], no_line, *KNOWN_GOOD_DOCS[5:]),
        )

    def test_changelog_entry_outside_the_release_fails(self):
        unreleased_only = (
            "# Changelog\n\n## [Unreleased]\n\n"
            "- Docs: the --from-subs section in docs/translation.md.\n\n"
            "## [0.5.0] - 2026-12-15\n\n### Added\n\n- Something else.\n\n"
            "## [0.4.0] - 2026-12-08\n\n"
            "- Docs: the --from-subs section in docs/translation.md.\n"
        )
        self.assertEqual(
            check_from_subs_docs(*KNOWN_GOOD_DOCS[:5], unreleased_only),
            [f"CHANGELOG.md does not record the --from-subs documentation under {RELEASE}"],
        )


if __name__ == "__main__":
    unittest.main()