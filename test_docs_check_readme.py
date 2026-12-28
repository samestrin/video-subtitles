"""Regression checks for the "Check your subtitles" documentation (epic 07 T6, review follow-up).

The page moved from the README to docs/check.md, and the CLI usage block to docs/usage.md
(review follow-up). The example reports on the page are the real output of `--check` on committed fixtures, so
this test runs each documented command and compares its output byte for byte. The list of
checks the page must explain is read from the engine's own settings table, so a finding type
added without documentation fails here. The list of options --check allows is read from the
engine's own CHECK_OPTIONS table, so an option added without a docs/check.md mention fails
here too. The CLI usage block must list the same options as the parser's help.

Epic 13 (EST-12732) gave `--check` a folder input, so `test_no_check_doc_lists_a_directory_
as_unsupported_input` greps docs/check.md, docs/check-report.md and the README's `--check`
codes note for "or a directory": no doc may list a directory as an unsupported `--check`
input again.
"""

from pathlib import Path
import contextlib
import io
import os
import re
import shlex
import unittest
from unittest import mock

import video_subtitles
from test_subtitle_check import no_network


REPO_ROOT = Path(__file__).resolve().parent
CHECK_PAGE = REPO_ROOT / "docs" / "check.md"
USAGE_PAGE = REPO_ROOT / "docs" / "usage.md"
REPORT_PAGE = REPO_ROOT / "docs" / "check-report.md"
README_PAGE = REPO_ROOT / "README.md"
PAGE_HEADING = "# Check your subtitles\n"
CLI_USAGE_HEADING = "\n## CLI usage\n"

# The commands whose real reports the page shows. They run on committed fixtures, from the
# repository root, with no model and no network call.
EXAMPLE_COMMANDS = (
    "python video_subtitles.py fixtures/check/loop.srt --check --language en",
    "python video_subtitles.py fixtures/check/good.srt --check --language en",
)

EXIT_CODES = {
    "the exit code 0 for a clean report": "The exit code is **0**",
    "the exit code 1 for findings": "**1** when it completes with at least one",
    "the exit code 2 for a usage error": "**2** for a usage error",
    "the exit code 2 for an unreadable video": "a video that exists but cannot be read",
}

LOOP_STEPS = {
    "step 1 (check)": "1. **Check**",
    "step 2 (change settings)": "2. **Change one setting.**",
    "step 3 (run)": "3. **Run**",
    "step 4 (check again)": "4. **Check again.**",
}


def check_section(page: str) -> str:
    """Return the Check your subtitles page body, or an empty string if it has another title."""
    if not page.startswith(PAGE_HEADING):
        return ""
    return page[len(PAGE_HEADING):]


def fenced_blocks(text: str) -> list:
    """Every fenced code block in text, as (language, body) pairs, in order."""
    return re.findall(r"```([a-z]*)\n(.*?)```", text, re.S)


def documented_examples(section: str) -> list:
    """The (command, expected output) pairs: each bash block followed by its text report."""
    blocks = fenced_blocks(section)
    examples = []
    for index, (language, body) in enumerate(blocks[:-1]):
        next_language, next_body = blocks[index + 1]
        if language == "bash" and next_language == "text":
            command = body.strip().splitlines()[-1].strip()
            examples.append((command, next_body))
    return examples


def run_command(command: str):
    """Run a documented `python video_subtitles.py ...` command from the repo root.

    Returns (exit code, stdout). The network, a model load and a health check all fail the test,
    because checking must never use them.
    """
    prefix, _, rest = command.partition("python video_subtitles.py")
    if prefix.strip() or not rest.strip():
        raise AssertionError(f"not a video_subtitles.py command: {command}")
    argv = shlex.split(rest)
    out = io.StringIO()
    previous = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), no_network(), \
                unittest.mock.patch.object(__import__("sys"), "argv", ["video_subtitles.py"]):
            try:
                code = video_subtitles.main(argv)
            except SystemExit as e:
                code = e.code
    finally:
        os.chdir(previous)
    return code, out.getvalue()


def finding_checks() -> list:
    """Every finding type the engine emits, from its settings table (one entry per type)."""
    return sorted(video_subtitles.SETTINGS_BY_CHECK)


def check_option_flags() -> dict:
    """The text docs/check.md must mention for every entry of the engine's CHECK_OPTIONS.

    Each dest maps to its longest flag spelling in the parser's public flag table; the input
    PATH is the positional argument. A CHECK_OPTIONS entry with neither a parser flag nor the
    input name fails here, so an option added without documentation cannot pass silently.
    """
    flags = {}
    for dest in sorted(video_subtitles.CHECK_OPTIONS):
        action = video_subtitles.PUBLIC_FLAG_TABLE.get(dest)
        if action is not None:
            flags[dest] = max(action.option_strings, key=len)
        elif dest == "input":
            flags[dest] = "PATH"
        else:
            raise AssertionError(f"CHECK_OPTIONS entry {dest!r} has no parser flag to pin")
    return flags


def required_items() -> dict:
    """The page items that must be there, each with the text that has to appear."""
    items = {
        "what --check promises": (
            "calls no speech-to-text or translation model, makes no network request and "
            "writes no subtitle or project files"
        ),
        "the read-only options rule": "Only read-only options can be combined with `--check`",
        "the skipped checks": "says `skipped: <why>` instead of failing",
        "the runnable suggestion label": "`try:` is a command you can run as printed",
        "the template suggestion label": "`try (template):`",
        "the video placeholder": "a quoted, labelled placeholder (here `'<your-video-file>'`",
        "the try-again loop heading": "## The try-again loop",
        "the --overwrite rule": "always carries `--overwrite`",
        "the --json report": "`--json` prints the same report as one JSON object",
        "the report documentation link": "(check-report.md)",
    }
    items.update(EXIT_CODES)
    items.update(LOOP_STEPS)
    items["the per-finding no-suggestion rule"] = "get no suggestion, because no setting fixes them"
    items["the Parakeet alternative-engine label"] = "`alternative engine (Parakeet)`"
    items["the fill-gaps-url rule"] = "a supplied `--api-url` is never reused as it"
    items["the supplied-key rule"] = "never copied into a retry"
    for check in finding_checks():
        items[f"the `{check}` check"] = f"`{check}`"
    return items


ALLOWED_OPTIONS_MARKER = "Only read-only options can be combined with `--check`"


def allowed_options_paragraph(section: str) -> str:
    """The allowed-options paragraph of the section, or an empty string when it has none."""
    for paragraph in section.split("\n\n"):
        if ALLOWED_OPTIONS_MARKER in paragraph:
            return paragraph
    return ""


def allowed_options_list_text(paragraph: str):
    """The flag-list text of the allowed-options paragraph (after "plus"), or None.

    The list runs from "plus" up to the sentence period that ends it, so flags quoted
    elsewhere in the paragraph (the closing TOON note, for example) are not list members.
    """
    if not paragraph:
        return None
    match = re.search(r"\bplus (.*?)\.", paragraph, re.S)
    return match.group(1) if match else None


def check_option_list(section: str) -> list:
    """Problems with the allowed-options list, compared as sets of flag tokens.

    Scoped to the allowed-options paragraph, not the whole section, and compared as a set of
    backticked flag tokens, not substrings: a flag quoted elsewhere on the page (a retry
    suggestion), or hidden inside a longer flag (`--fill-gaps` inside `--fill-gaps-url`) or
    another sentence (`--axi` in the TOON note), must not keep the pin green when the flag
    leaves or joins the documented list. The bare PATH token is checked separately for the
    input dest. Kept apart from required_items so the flag texts, which repeat flags the
    paragraphs also quote, cannot confuse the per-item removal test.
    """
    expected = {flag for dest, flag in check_option_flags().items() if dest != "input"}
    paragraph = allowed_options_paragraph(section)
    list_text = allowed_options_list_text(paragraph)
    if list_text is None:
        return [
            f"the allowed-options list of the Check your subtitles section is missing the "
            f"`{flag}` --check option"
            for flag in sorted(expected)
        ]
    documented = set(re.findall(r"`(--[a-z0-9-]+)`", list_text))
    problems = [
        f"the allowed-options list of the Check your subtitles section is missing the "
        f"`{flag}` --check option"
        for flag in sorted(expected - documented)
    ]
    problems.extend(
        f"the allowed-options list of the Check your subtitles section lists `{flag}`, "
        "which CHECK_OPTIONS does not allow"
        for flag in sorted(documented - expected)
    )
    if "PATH" not in paragraph:
        problems.append(
            "the allowed-options list of the Check your subtitles section is missing the "
            "PATH input"
        )
    return problems


def check_documented_examples(section: str) -> list:
    """Return problems with the example reports (an empty list means they match the code)."""
    examples = documented_examples(section)
    problems = []
    commands = [command for command, _ in examples]
    for command in EXAMPLE_COMMANDS:
        if command not in commands:
            problems.append(f"docs/check.md does not show the report of '{command}'")
    for command, expected in examples:
        try:
            code, actual = run_command(command)
        except AssertionError as e:
            problems.append(str(e))
            continue
        if actual != expected:
            problems.append(
                f"the docs/check.md report for '{command}' is not what --check prints "
                f"(exit code {code})"
            )
    return problems


def check_check_docs(page: str, changelog: str) -> list:
    """Return missing or inaccurate documentation (an empty list means OK)."""
    section = check_section(page)
    if not section:
        return ["docs/check.md is not the Check your subtitles page"]
    problems = [
        f"Check your subtitles section is missing {description}"
        for description, text in required_items().items()
        if text not in section
    ]
    problems.extend(check_option_list(section))
    problems.extend(check_documented_examples(section))
    if "Check your subtitles" not in changelog or "README" not in changelog:
        problems.append(
            "CHANGELOG.md does not record the README Check your subtitles documentation"
        )
    return problems


def known_good_page() -> str:
    """A small page that documents every required item and shows the real reports."""
    examples = "".join(
        f"```bash\n{command}\n```\n\n```text\n{run_command(command)[1]}```\n\n"
        for command in EXAMPLE_COMMANDS
    )
    items = [
        text
        for key, text in required_items().items()
        if key != "the read-only options rule"
    ]
    flags = sorted(
        flag for dest, flag in check_option_flags().items() if dest != "input"
    )
    allowed_options = (
        ALLOWED_OPTIONS_MARKER
        + ": the input PATH itself, plus "
        + ", ".join(f"`{flag}`" for flag in flags)
        + ". An option that would write files is a usage error."
    )
    return (
        PAGE_HEADING
        + "\n"
        + "\n\n".join(items + [allowed_options])
        + "\n\n"
        + examples
        + "## Next section\n"
    )


KNOWN_GOOD_CHANGELOG = (
    "# Changelog\n\n## [Unreleased]\n\n### Added\n\n"
    "- Docs: the README gains a Check your subtitles section.\n"
)


def cli_usage_block(readme: str) -> str:
    """The CLI usage code block, or an empty string when the page has none."""
    if CLI_USAGE_HEADING not in readme:
        return ""
    after = readme.split(CLI_USAGE_HEADING, 1)[1]
    match = re.search(r"```text\n(.*?)```", after, re.S)
    return match.group(1) if match else ""


def normalized_usage(text: str) -> str:
    """The usage text with line wrapping and spacing collapsed, so Python versions compare equal."""
    return " ".join(text.split())


def check_cli_usage(readme: str) -> list:
    """Return problems with the CLI usage block and option table (empty means OK)."""
    problems = []
    block = cli_usage_block(readme)
    if not block:
        return ["docs/usage.md has no CLI usage block"]
    with unittest.mock.patch.object(__import__("sys"), "argv", ["video_subtitles.py"]):
        expected_usage = video_subtitles.build_parser().format_usage()
    if normalized_usage(block) != normalized_usage(expected_usage):
        problems.append("the docs/usage.md CLI usage block does not match the parser's usage")
    for flag in ("--check", "--against TRANSLATED", "--json"):
        if flag not in block:
            problems.append(f"the docs/usage.md CLI usage block is missing {flag}")
    options = readme.split("\n### Options\n", 1)[-1].split("\n## ", 1)[0]
    for flag in ("`--check`", "`--against`", "`--json`"):
        if flag not in options:
            problems.append(f"the docs/usage.md Options table is missing {flag}")
    return problems


class TestCheckDocs(unittest.TestCase):
    def test_real_documents_cover_the_check(self):
        self.assertEqual(
            check_check_docs(
                CHECK_PAGE.read_text(encoding="utf-8"),
                (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
            ),
            [],
        )

    def test_known_good_documents_pass(self):
        self.assertEqual(check_check_docs(known_good_page(), KNOWN_GOOD_CHANGELOG), [])

    def test_a_page_with_another_title_fails(self):
        # The real pre-change README had no Check your subtitles heading anywhere.
        original_readme = (
            "# Video Subtitles Generator (`video_subtitles.py`)\n\n"
            "## Existing subtitles\n\n"
            "By default the tool never overwrites subtitles that are already there.\n\n"
            "---\n\n"
            "## Choosing a Speech-to-Text Setup\n"
        )
        self.assertEqual(
            check_check_docs(original_readme, KNOWN_GOOD_CHANGELOG),
            ["docs/check.md is not the Check your subtitles page"],
        )

    def test_each_required_documentation_item_is_checked(self):
        for description, text in required_items().items():
            with self.subTest(item=description):
                bad_readme = known_good_page().replace(text, "", 1)
                self.assertIn(
                    f"Check your subtitles section is missing {description}",
                    check_check_docs(bad_readme, KNOWN_GOOD_CHANGELOG),
                )

    def test_every_finding_type_is_explained(self):
        # The engine's settings table has one entry per finding type the engine can emit.
        self.assertIn("repeated_cues", finding_checks())
        bad_readme = known_good_page().replace("`language_drift`", "", 1)
        self.assertIn(
            "Check your subtitles section is missing the `language_drift` check",
            check_check_docs(bad_readme, KNOWN_GOOD_CHANGELOG),
        )

    def test_a_flag_added_to_check_options_without_a_docs_mention_fails(self):
        # The pin for the allowed-options list: adding a dest to CHECK_OPTIONS whose flag the
        # page does not mention must fail the docs check, so the list never drifts from the code.
        real_page = CHECK_PAGE.read_text(encoding="utf-8")
        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertEqual(check_check_docs(real_page, changelog), [])
        with mock.patch.object(
            video_subtitles, "CHECK_OPTIONS", video_subtitles.CHECK_OPTIONS | {"device"}
        ):
            problems = check_check_docs(real_page, changelog)
        self.assertIn(
            "the allowed-options list of the Check your subtitles section is missing the "
            "`--device` --check option",
            problems,
        )

    def test_a_flag_quoted_elsewhere_but_absent_from_the_allowed_options_list_fails(self):
        # Reviewer regression (EST-12535): the pin is scoped to the allowed-options paragraph.
        # `--beam-size` is already quoted on the page (the loop example and the settings-to-try
        # paragraph), so a section-wide "flag appears anywhere" check would pass a flag that
        # was added to CHECK_OPTIONS without ever joining the documented list. It must fail.
        real_page = CHECK_PAGE.read_text(encoding="utf-8")
        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertEqual(check_check_docs(real_page, changelog), [])
        self.assertIn("--beam-size", real_page)  # mentioned elsewhere, not in the list
        self.assertNotIn("--beam-size", allowed_options_paragraph(check_section(real_page)))
        with mock.patch.object(
            video_subtitles, "CHECK_OPTIONS", video_subtitles.CHECK_OPTIONS | {"beam_size"}
        ):
            problems = check_check_docs(real_page, changelog)
        self.assertIn(
            "the allowed-options list of the Check your subtitles section is missing the "
            "`--beam-size` --check option",
            problems,
        )

    def test_a_flag_dropped_from_the_list_but_hidden_in_a_longer_flag_fails(self):
        # Reviewer regression (EST-12535, second round): `--fill-gaps` is a substring of
        # `--fill-gaps-url` and `--fill-gaps-model`, and the settings-to-try paragraph also
        # quotes `--fill-gaps`, so a substring pin stayed green when the standalone flag
        # left the documented list. The set comparison must catch it.
        real_page = CHECK_PAGE.read_text(encoding="utf-8")
        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertEqual(check_check_docs(real_page, changelog), [])
        paragraph = allowed_options_paragraph(check_section(real_page))
        bad_paragraph = paragraph.replace("`--fill-gaps`, ", "", 1)
        self.assertNotEqual(bad_paragraph, paragraph)
        self.assertIn("`--fill-gaps-url`", bad_paragraph)  # the longer flags stay
        self.assertIn("`--fill-gaps-model`", bad_paragraph)
        self.assertIn("`--fill-gaps`", real_page)  # still quoted elsewhere on the page
        problems = check_check_docs(real_page.replace(paragraph, bad_paragraph, 1), changelog)
        self.assertIn(
            "the allowed-options list of the Check your subtitles section is missing the "
            "`--fill-gaps` --check option",
            problems,
        )

    def test_a_flag_dropped_from_the_list_but_quoted_in_another_sentence_fails(self):
        # Reviewer regression (EST-12535, second round): the closing sentence of the same
        # paragraph ("`--axi` gives the same report as TOON") kept the `--axi` substring
        # present after the flag left the list. The list text ends at its sentence period,
        # so the trailing sentence cannot stand in for a list member.
        real_page = CHECK_PAGE.read_text(encoding="utf-8")
        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertEqual(check_check_docs(real_page, changelog), [])
        paragraph = allowed_options_paragraph(check_section(real_page))
        bad_paragraph = paragraph.replace("`--axi`, ", "", 1)
        self.assertNotEqual(bad_paragraph, paragraph)
        self.assertIn("`--axi` gives the same report as TOON", bad_paragraph)
        problems = check_check_docs(real_page.replace(paragraph, bad_paragraph, 1), changelog)
        self.assertIn(
            "the allowed-options list of the Check your subtitles section is missing the "
            "`--axi` --check option",
            problems,
        )

    def test_a_flag_added_to_the_list_without_a_check_options_dest_fails(self):
        # The other direction of the set comparison: a flag documented as allowed without
        # being in CHECK_OPTIONS is drift too, and must be reported as extra.
        real_page = CHECK_PAGE.read_text(encoding="utf-8")
        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertEqual(check_check_docs(real_page, changelog), [])
        paragraph = allowed_options_paragraph(check_section(real_page))
        bad_paragraph = paragraph.replace("plus ", "plus `--device`, ", 1)
        self.assertNotEqual(bad_paragraph, paragraph)
        problems = check_check_docs(real_page.replace(paragraph, bad_paragraph, 1), changelog)
        self.assertIn(
            "the allowed-options list of the Check your subtitles section lists "
            "`--device`, which CHECK_OPTIONS does not allow",
            problems,
        )

    def test_the_path_input_dropped_from_the_allowed_options_paragraph_fails(self):
        # PATH is the input dest, not a flag, so the set comparison skips it and only the
        # separate PATH check can report it missing.
        real_page = CHECK_PAGE.read_text(encoding="utf-8")
        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertEqual(check_check_docs(real_page, changelog), [])
        paragraph = allowed_options_paragraph(check_section(real_page))
        bad_paragraph = paragraph.replace("the input PATH itself, ", "", 1)
        self.assertNotEqual(bad_paragraph, paragraph)
        self.assertNotIn("PATH", bad_paragraph)
        problems = check_check_docs(real_page.replace(paragraph, bad_paragraph, 1), changelog)
        self.assertIn(
            "the allowed-options list of the Check your subtitles section is missing the "
            "PATH input",
            problems,
        )

    def test_a_check_option_with_no_parser_flag_fails_loudly(self):
        # A CHECK_OPTIONS entry the parser cannot give a flag for is a bug, not a silent pass.
        with mock.patch.object(
            video_subtitles, "CHECK_OPTIONS", video_subtitles.CHECK_OPTIONS | {"mystery_option"}
        ):
            with self.assertRaises(AssertionError):
                check_option_flags()

    def test_a_hand_typed_example_report_fails(self):
        # A plausible hand-typed version of the real report: the loop text reworded. The README
        # must carry what --check prints, not a copy that reads better.
        command = EXAMPLE_COMMANDS[0]
        real_output = run_command(command)[1]
        wrong_output = real_output.replace(
            'cues 3-14 repeat "Thank you for watching."',
            "cues 3-14 repeat the same line",
        )
        self.assertNotEqual(wrong_output, real_output)
        bad_readme = known_good_page().replace(real_output, wrong_output, 1)
        self.assertIn(
            f"the docs/check.md report for '{command}' is not what --check prints (exit code 1)",
            check_check_docs(bad_readme, KNOWN_GOOD_CHANGELOG),
        )

    def test_a_missing_example_report_fails(self):
        command = EXAMPLE_COMMANDS[0]
        example = f"```bash\n{command}\n```\n\n```text\n{run_command(command)[1]}```\n\n"
        good_readme = known_good_page()
        self.assertIn(example, good_readme)
        problems = check_check_docs(
            good_readme.replace(example, "", 1), KNOWN_GOOD_CHANGELOG
        )
        self.assertIn(f"docs/check.md does not show the report of '{command}'", problems)

    def test_missing_changelog_entry_fails(self):
        self.assertEqual(
            check_check_docs(known_good_page(), "# Changelog\n\n## [Unreleased]\n"),
            ["CHANGELOG.md does not record the README Check your subtitles documentation"],
        )


class TestCliUsageDocs(unittest.TestCase):
    def test_real_readme_usage_matches_the_parser(self):
        self.assertEqual(
            check_cli_usage(USAGE_PAGE.read_text(encoding="utf-8")), []
        )

    def test_usage_block_without_the_check_flags_fails(self):
        # The real pre-change README usage block listed neither --check, --against nor --json.
        readme = USAGE_PAGE.read_text(encoding="utf-8")
        block = cli_usage_block(readme)
        old_block = block.replace(" [--check]", "").replace(" [--against TRANSLATED]", "").replace(" [--json]", "")
        self.assertNotEqual(old_block, block)
        bad_readme = readme.replace(block, old_block, 1)
        problems = check_cli_usage(bad_readme)
        self.assertIn("the docs/usage.md CLI usage block does not match the parser's usage", problems)
        self.assertIn("the docs/usage.md CLI usage block is missing --check", problems)
        self.assertIn("the docs/usage.md CLI usage block is missing --json", problems)

    def test_known_good_usage_block_passes(self):
        self.assertEqual(check_cli_usage(self.known_good_usage_page()), [])

    def known_good_usage_page(self):
        with unittest.mock.patch.object(__import__("sys"), "argv", ["video_subtitles.py"]):
            usage = video_subtitles.build_parser().format_usage()
        return (
            "# Project\n\n## CLI usage\n\n```text\n"
            + usage
            + "```\n\n### Options\n\n| `--check` | `--against` | `--json` |\n\n## Next\n"
        )

    def test_a_page_without_the_cli_usage_heading_fails(self):
        readme = self.known_good_usage_page().replace("## CLI usage", "## Usage", 1)
        self.assertEqual(cli_usage_block(readme), "")
        self.assertEqual(check_cli_usage(readme), ["docs/usage.md has no CLI usage block"])

    def test_a_cli_usage_heading_without_a_text_block_fails(self):
        readme = self.known_good_usage_page().replace("```text\n", "```\n", 1)
        self.assertEqual(cli_usage_block(readme), "")
        self.assertEqual(check_cli_usage(readme), ["docs/usage.md has no CLI usage block"])

    def test_each_flag_missing_from_the_options_table_fails(self):
        for flag in ("--check", "--against", "--json"):
            with self.subTest(flag=flag):
                readme = self.known_good_usage_page().replace(f"| `{flag}` ", "| ", 1)
                self.assertEqual(
                    check_cli_usage(readme),
                    [f"the docs/usage.md Options table is missing `{flag}`"],
                )


README_CHECK_CODES_MARKER = "`--check` has its own codes:"


def readme_check_codes_note(readme: str) -> str:
    """The README's `--check` codes note (marker line through the end of its paragraph), or "" absent.

    This is the region that carries the `--check` unsupported-input claims, so it is what
    the folder-input grep reads on the README side. The generation exit-code table above
    it never carries an `--check` claim, so grepping that would pass vacuously.
    """
    if README_CHECK_CODES_MARKER not in readme:
        return ""
    return (
        README_CHECK_CODES_MARKER
        + readme.split(README_CHECK_CODES_MARKER, 1)[1].split("\n\n", 1)[0]
    )


def folder_input_problems(sources: dict) -> list:
    """The names of the sources that list a directory as an unsupported `--check` input.

    The real pre-change text this must catch was docs/check.md's exit-code paragraph:
    "... unsupported or a directory ...". An empty source passes vacuously, so the callers
    must give real file text; test_the_readme_check_codes_note_exists pins the README side.
    """
    return sorted(name for name, text in sources.items() if "or a directory" in text.lower())


def real_check_input_docs() -> dict:
    """The three texts the folder-input grep reads, from the real repo files."""
    return {
        "docs/check.md": CHECK_PAGE.read_text(encoding="utf-8"),
        "docs/check-report.md": REPORT_PAGE.read_text(encoding="utf-8"),
        "README `--check` codes note": readme_check_codes_note(
            README_PAGE.read_text(encoding="utf-8")
        ),
    }


class TestFolderCheckInputDocs(unittest.TestCase):
    def test_no_check_doc_lists_a_directory_as_unsupported_input(self):
        self.assertEqual(folder_input_problems(real_check_input_docs()), [])

    def test_the_readme_check_codes_note_exists(self):
        # An absent note would make the README side of the grep vacuous.
        readme = README_PAGE.read_text(encoding="utf-8")
        self.assertIn(README_CHECK_CODES_MARKER, readme)
        note = readme_check_codes_note(readme)
        self.assertTrue(note.startswith(README_CHECK_CODES_MARKER))
        self.assertIn("`2`", note)  # the note carries the usage-error code claim

    def test_a_doc_that_lists_a_directory_fails(self):
        # The known-bad side: the real pre-change docs/check.md paragraph, and the real
        # README note with its `2` clause replaced by directory-listing wording.
        good_note = readme_check_codes_note(
            README_PAGE.read_text(encoding="utf-8")
        )
        bad_note = good_note.replace(
            "`2` for a usage error, a path it cannot read, or a folder with no videos.",
            "`2` for a usage error or a path that is unsupported or a directory.",
        )
        self.assertNotEqual(bad_note, good_note)  # the replacement really applied
        self.assertIn("or a directory", bad_note)
        bad = {
            "docs/check.md": (
                "The exit code is **0** when checking completes with no `error` or `warn` "
                "finding, and **2** for a usage error or a path that is missing, unreadable, "
                "unsupported or a directory."
            ),
            "docs/check-report.md": "One block per subtitle file.",
            "README `--check` codes note": bad_note,
        }
        self.assertEqual(
            folder_input_problems(bad),
            ["README `--check` codes note", "docs/check.md"],
        )

    def test_a_clean_page_about_directories_elsewhere_passes(self):
        # The phrase is scoped to unsupported-input claims; other folder wording must not
        # trip the grep. `--recommend` legitimately refuses a directory in docs/usage.md,
        # which this test does not read at all.
        good = dict(real_check_input_docs())
        good["docs/check.md"] = good["docs/check.md"] + "\nA folder walks the library.\n"
        self.assertEqual(folder_input_problems(good), [])


if __name__ == "__main__":
    unittest.main()