"""Regression checks for the "--recommend" documentation (epic 10 T6).

docs/engines.md must describe --recommend with the exact messages the code prints and the exact
--json keys the code defines, and the README must name it with a usage-table row and a link. The
expected strings are built from the code constants and the documented key lists are compared with
RECOMMEND_JSON_KEYS, so renaming a message or a key in the code fails here instead of silently
leaving the docs behind.
"""

import contextlib
import io
import re
import shlex
import tempfile
import unittest
from pathlib import Path

from video_subtitles import (
    NO_ENGINE_PASSED_MESSAGE,
    NO_SPEECH_MESSAGE,
    RECOMMEND_ENGINE_OPTIONS_MESSAGE,
    RECOMMEND_JSON_KEYS,
    RECOMMEND_NEEDS_TWO_ENGINES,
    RECOMMEND_REFUSED,
    build_parser,
    recommend_usage_error,
)

REPO_ROOT = Path(__file__).resolve().parent
PAGE = REPO_ROOT / "docs" / "engines.md"
README = REPO_ROOT / "README.md"
USAGE = REPO_ROOT / "docs" / "usage.md"
CHANGELOG = REPO_ROOT / "CHANGELOG.md"

SECTION_HEADING = "## Find the best engine: `--recommend`"
JSON_KEYS_MARKER = "The `--json` keys of the report, in order:"
ENGINE_KEYS_MARKER = "Each entry of `engines` has these keys, in order:"


def required_messages() -> dict:
    """The exact messages the page must quote, each built from the code's own constant."""
    return {
        "the no-speech message": NO_SPEECH_MESSAGE.format(video="music.mp4"),
        "the needs-two-engines message": RECOMMEND_NEEDS_TWO_ENGINES,
        "the no-engine-passed message": NO_ENGINE_PASSED_MESSAGE.format(video="music.mp4"),
        "the --model/--api-url refusal message": RECOMMEND_ENGINE_OPTIONS_MESSAGE,
    }


def recommend_section(text: str) -> str:
    """The --recommend section of the page, or "" when the page has no such heading."""
    match = re.search(re.escape(SECTION_HEADING) + r"\n(.*?)(?=\n## |\Z)", text, re.S)
    return match.group(1) if match else ""


def documented_keys(text: str, marker: str):
    """The comma-separated key list documented on the line after the marker, or None."""
    match = re.search(re.escape(marker) + r"\n([^\n]+)", text)
    return [key.strip() for key in match.group(1).split(",")] if match else None


RELEASE = "0.5.0"


def release_section(changelog: str) -> str:
    """The CHANGELOG text under the RELEASE heading, up to the next release heading."""
    match = re.search(r"## \[" + re.escape(RELEASE) + r"\][^\n]*\n(.*?)(?=\n## |\Z)", changelog, re.S)
    return match.group(1) if match else ""


def check_recommend_docs(page: str, readme: str, changelog: str) -> list:
    """Return missing or inaccurate documentation (an empty list means OK)."""
    problems = []
    body = recommend_section(page)
    if not body:
        problems.append(f"docs/engines.md is missing the {SECTION_HEADING!r} section")
        return problems
    for description, message in required_messages().items():
        if message not in body:
            problems.append(f"docs/engines.md --recommend section is missing {description}")
    if documented_keys(page, JSON_KEYS_MARKER) != list(RECOMMEND_JSON_KEYS):
        problems.append(
            "docs/engines.md does not document exactly the RECOMMEND_JSON_KEYS report keys, in order"
        )
    if documented_keys(page, ENGINE_KEYS_MARKER) != list(RECOMMEND_JSON_KEYS["engines"]):
        problems.append(
            "docs/engines.md does not document exactly the RECOMMEND_JSON_KEYS engine keys, in order"
        )
    if "--recommend" not in readme:
        problems.append("the README does not name --recommend")
    if not any(line.startswith("|") and "--recommend" in line for line in readme.splitlines()):
        problems.append("the README usage table has no --recommend row")
    if "docs/engines.md" not in readme:
        problems.append("the README does not link docs/engines.md")
    entry = release_section(changelog)
    if "--recommend" not in entry or "docs/engines.md" not in entry:
        problems.append(
            f"CHANGELOG.md does not record the --recommend documentation under {RELEASE}"
        )
    return problems


def known_good_page() -> str:
    """A minimal page body that documents every required item."""
    messages = required_messages()
    return (
        f"# Choose the engine per language\n\n{SECTION_HEADING}\n\n"
        f"`--recommend VIDEO` runs every engine on sample clips and prints the ranking.\n\n"
        f"```text\n{messages['the no-speech message']}\n```\n\n"
        f"```text\n{messages['the needs-two-engines message']}\n```\n\n"
        f"```text\n{messages['the no-engine-passed message']}\n```\n\n"
        f"```text\n{messages['the --model/--api-url refusal message']}\n```\n\n"
        f"{JSON_KEYS_MARKER}\n"
        f"{', '.join(RECOMMEND_JSON_KEYS)}\n\n"
        f"{ENGINE_KEYS_MARKER}\n"
        f"{', '.join(RECOMMEND_JSON_KEYS['engines'])}\n"
    )


KNOWN_GOOD_README = (
    "# Video Subtitles Generator\n\n"
    "| Command | What it does |\n|---|---|\n"
    "| `python video_subtitles.py --recommend VIDEO` | Ranks the engines. |\n\n"
    "See [Choose the engine per language](docs/engines.md).\n"
)

KNOWN_GOOD_CHANGELOG = (
    "# Changelog\n\n## [Unreleased]\n\n## [0.5.0] - 2026-12-15\n\n### Added\n\n"
    "- Docs: the \"Find the best engine: `--recommend`\" section in `docs/engines.md`.\n\n"
    "## [0.4.0] - 2026-12-08\n"
)


class TestRecommendDocs(unittest.TestCase):
    def test_real_documents_cover_recommend(self):
        self.assertEqual(
            check_recommend_docs(
                PAGE.read_text(encoding="utf-8"),
                README.read_text(encoding="utf-8"),
                CHANGELOG.read_text(encoding="utf-8"),
            ),
            [],
        )

    def test_known_good_documents_pass(self):
        self.assertEqual(
            check_recommend_docs(known_good_page(), KNOWN_GOOD_README, KNOWN_GOOD_CHANGELOG), []
        )

    def test_a_page_with_another_heading_fails(self):
        self.assertEqual(
            check_recommend_docs(
                "# Choose the engine per language\n\n## The file and its precedence\n",
                KNOWN_GOOD_README,
                KNOWN_GOOD_CHANGELOG,
            ),
            [f"docs/engines.md is missing the {SECTION_HEADING!r} section"],
        )

    def test_each_required_message_is_checked(self):
        for description, message in required_messages().items():
            with self.subTest(item=description):
                bad_page = known_good_page().replace(message, "", 1)
                self.assertIn(
                    f"docs/engines.md --recommend section is missing {description}",
                    check_recommend_docs(bad_page, KNOWN_GOOD_README, KNOWN_GOOD_CHANGELOG),
                )

    def test_message_with_a_hand_typed_punctuation_fails(self):
        # A plausible hand-typed version of the real no-speech line: the semicolon replaced by a
        # hyphen. The real output must not match it.
        wrong_message = "no speech found in music.mp4 - nothing to compare"
        self.assertNotEqual(wrong_message, NO_SPEECH_MESSAGE.format(video="music.mp4"))
        bad_page = known_good_page().replace(
            NO_SPEECH_MESSAGE.format(video="music.mp4"), wrong_message
        )
        self.assertIn(
            "docs/engines.md --recommend section is missing the no-speech message",
            check_recommend_docs(bad_page, KNOWN_GOOD_README, KNOWN_GOOD_CHANGELOG),
        )

    def test_json_keys_must_match_the_code(self):
        # The documented keys must be exactly RECOMMEND_JSON_KEYS, in the code's order.
        report_keys_problem = (
            "docs/engines.md does not document exactly the RECOMMEND_JSON_KEYS report keys, in order"
        )
        engine_keys_problem = (
            "docs/engines.md does not document exactly the RECOMMEND_JSON_KEYS engine keys, in order"
        )
        cases = (
            # A renamed engine key: only the engine list changes.
            (known_good_page().replace("reference_wer", "ref_wer", 1), engine_keys_problem),
            # Report keys in a different order: order is part of the documented contract.
            (
                known_good_page().replace(
                    "language, language_source", "language_source, language", 1
                ),
                report_keys_problem,
            ),
        )
        for bad_page, expected in cases:
            with self.subTest(expected=expected):
                self.assertIn(
                    expected, check_recommend_docs(bad_page, KNOWN_GOOD_README, KNOWN_GOOD_CHANGELOG)
                )

    def test_readme_must_name_recommend_with_a_row_and_a_link(self):
        no_name = KNOWN_GOOD_README.replace("--recommend", "--rank", 1)
        no_row = KNOWN_GOOD_README.replace(
            "| `python video_subtitles.py --recommend VIDEO` | Ranks the engines. |\n", ""
        )
        no_link = KNOWN_GOOD_README.replace("docs/engines.md", "engines.md", 1)
        for bad_readme in (no_name, no_row, no_link):
            with self.subTest(readme=bad_readme[:60]):
                self.assertNotEqual(
                    check_recommend_docs(known_good_page(), bad_readme, KNOWN_GOOD_CHANGELOG), []
                )

    def test_changelog_entry_outside_the_release_fails(self):
        unreleased_only = (
            "# Changelog\n\n## [Unreleased]\n\n"
            "- Docs: the --recommend section in docs/engines.md.\n\n"
            "## [0.5.0] - 2026-12-15\n\n### Added\n\n- Something else.\n\n"
            "## [0.4.0] - 2026-12-08\n\n"
            "- Docs: the --recommend section in docs/engines.md.\n"
        )
        self.assertEqual(
            check_recommend_docs(known_good_page(), KNOWN_GOOD_README, unreleased_only),
            [f"CHANGELOG.md does not record the --recommend documentation under {RELEASE}"],
        )


def refused_flags() -> list:
    """The option string of each dest in RECOMMEND_REFUSED, as the usage error names it."""
    names = {a.dest: max(a.option_strings, key=len) for a in build_parser()._actions if a.option_strings}
    return sorted(names[dest] for dest in RECOMMEND_REFUSED)


def usage_recommend_row(usage: str) -> str:
    """The --recommend row of the docs/usage.md option table, or ""."""
    match = re.search(r"^\| `--recommend VIDEO` \|.*$", usage, re.M)
    return match.group(0) if match else ""


def missing_refused_flags(text: str) -> list:
    """The refused options the text does not name in backticks."""
    return [flag for flag in refused_flags() if f"`{flag}`" not in text]


class TestRefusedOptionsAreDocumented(unittest.TestCase):
    """Every option --recommend refuses is named in docs/engines.md and the docs/usage.md row."""

    def test_real_documents_name_every_refused_option(self):
        self.assertEqual(missing_refused_flags(recommend_section(PAGE.read_text(encoding="utf-8"))), [])
        self.assertEqual(missing_refused_flags(usage_recommend_row(USAGE.read_text(encoding="utf-8"))), [])

    def test_a_list_missing_an_option_is_caught(self):
        listed = ", ".join(f"`{flag}`" for flag in refused_flags())
        self.assertEqual(missing_refused_flags(listed), [])
        self.assertEqual(missing_refused_flags(listed.replace("`--against`", "")), ["--against"])
        self.assertEqual(missing_refused_flags(""), refused_flags())


# A documented command line that runs --recommend: the program, then up to the end of the line,
# code span or table cell
RECOMMEND_COMMAND = re.compile(r"(?:video_subtitles\.py|video-subtitles)\b[^`|\n]*--recommend\b[^`|\n]*")


def recommend_commands(text: str) -> list:
    """The arguments (after the program name) of each --recommend command line in the text."""
    return [match.group(0).split(None, 1)[1].strip() for match in RECOMMEND_COMMAND.finditer(text)]


def documented_recommend_commands() -> list:
    """(where, arguments) of every --recommend example in the README, the docs pages and --help."""
    sources = [(path.relative_to(REPO_ROOT).as_posix(), path.read_text(encoding="utf-8"))
               for path in [README, *sorted((REPO_ROOT / "docs").glob("*.md"))]]
    sources.append(("--help", build_parser().format_help()))
    return [(where, command) for where, text in sources for command in recommend_commands(text)]


def recommend_command_error(arguments: str, video: Path) -> str:
    """
    The usage error the real parser gives the documented arguments, or "" when they are valid.
    The value of --recommend is replaced by an existing file, so a placeholder like VIDEO parses.
    """
    argv = shlex.split(arguments)
    position = argv.index("--recommend") + 1
    if position < len(argv) and not argv[position].startswith("-"):
        argv[position] = str(video)
    parser = build_parser()
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            args = parser.parse_args(argv)
    except SystemExit:
        return stderr.getvalue().strip() or "usage error"
    return recommend_usage_error(parser, args, argv) or ""


class TestDocumentedRecommendCommandsParse(unittest.TestCase):
    """Every documented --recommend example is a valid command line for the real parser."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.video = Path(folder.name) / "ep.mp4"
        self.video.write_bytes(b"")

    def test_every_documented_example_parses(self):
        commands = documented_recommend_commands()
        self.assertTrue(any(where == "README.md" for where, _ in commands), commands)
        self.assertTrue(any(where == "docs/engines.md" for where, _ in commands), commands)
        for where, command in commands:
            with self.subTest(where=where, command=command):
                self.assertEqual(recommend_command_error(command, self.video), "")

    def test_the_video_before_recommend_is_caught(self):
        # The form the README and docs/engines.md showed before the v0.5.0 gate run 4
        self.assertEqual(recommend_commands("`python video_subtitles.py VIDEO --recommend`"), ["VIDEO --recommend"])
        self.assertNotEqual(recommend_command_error("VIDEO --recommend", self.video), "")
        self.assertNotEqual(recommend_command_error("VIDEO --recommend VIDEO", self.video), "")

    def test_good_examples_pass(self):
        for text in (
            "`python video_subtitles.py --recommend VIDEO`",
            "python video_subtitles.py --recommend /path/to/french_show.mp4\n",
            "| `video-subtitles --recommend ep.mkv --sample-clips 5 --engines small,large` | ranks |",
        ):
            with self.subTest(text=text):
                (command,) = recommend_commands(text)
                self.assertEqual(recommend_command_error(command, self.video), "")


if __name__ == "__main__":
    unittest.main()