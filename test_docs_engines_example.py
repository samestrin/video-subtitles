"""Regression checks for the per-language engine documentation (epic 08 T4, EST-9804).

`engines.example.yaml` must load and validate with the real epic 08 loader, resolving the
owner's table (es -> whisper, it -> parakeet). The README's "Choose the engine per
language" section shows the file itself, so the README example must match it byte for
byte, and its `--show-engines` example must be what `describe_engines` prints — the
documentation cannot drift from the file or the code in either direction.
"""

import dataclasses
import os
from pathlib import Path
import re
import unittest
from unittest import mock

from video_subtitles import EnginesError, describe_engines, load_engines_file

REPO_ROOT = Path(__file__).resolve().parent
EXAMPLE_PATH = REPO_ROOT / "engines.example.yaml"
SECTION_HEADING = "## Choose the engine per language\n"
SHOW_ENGINES_COMMAND = "python video_subtitles.py --show-engines --engines-file engines.example.yaml"

# The owner's table from the epic 08 plan: Whisper for Spanish, Parakeet for Italian.
OWNER_TABLE = {
    "es": ["whisper", "parakeet"],
    "it": ["parakeet", "whisper"],
}

KNOWN_GOOD_CHANGELOG = (
    "# Changelog\n\n## [Unreleased]\n\n### Added\n\n"
    "- Docs: engines.example.yaml and the README's Choose the engine per language section.\n"
)


def load_example():
    """The shipped example loaded with the real T1 loader, with PARAKEET_API_KEY present."""
    with mock.patch.dict(os.environ, {"PARAKEET_API_KEY": "unused"}):
        return load_engines_file(EXAMPLE_PATH)


def show_engines_report(config):
    """What --show-engines prints for the example file run from the repository root."""
    return describe_engines(dataclasses.replace(config, source="engines.example.yaml"))


def engines_section(readme: str) -> str:
    """Return the README's Choose the engine per language section, or "" when absent."""
    if SECTION_HEADING not in readme:
        return ""
    return readme.split(SECTION_HEADING, 1)[1].split("\n## ", 1)[0]


def fenced_blocks(section: str) -> list:
    return re.findall(r"```([a-z]*)\n(.*?)```", section, re.S)


def example_yaml_block(section: str) -> str:
    for language, body in fenced_blocks(section):
        if language == "yaml":
            return body
    return ""


def show_engines_block(section: str) -> str:
    for language, body in fenced_blocks(section):
        if "--show-engines" in body:
            return body
    return ""


def required_items() -> dict:
    """The README items that must be there, each with the text that has to appear."""
    return {
        "the owner's table": "Whisper for Spanish, Parakeet for Italian",
        "the example file": "engines.example.yaml",
        "the --engines-file flag": "--engines-file",
        "the env var lookup": "$VIDEO_SUBTITLES_ENGINES",
        "the default location": "~/.config/video-subtitles/engines.yaml|json",
        "the built-in defaults": "built-in defaults",
        "the command-line override": "always wins for that run",
        "the --task translate exemption": "--task translate",
        "the --show-engines command": "$ " + SHOW_ENGINES_COMMAND,
        "the fallback on loops": "10 or more identical cues in a row",
        "the --no-engine-fallback flag": "--no-engine-fallback",
        "the keys-by-env-var rule": "api_key_env",
        "the never-a-key-in-the-file rule": "never the key itself",
    }


def check_engines_docs(readme: str, changelog: str, example_text: str, report: str) -> list:
    """Return missing or inaccurate documentation (an empty list means OK)."""
    section = engines_section(readme)
    if not section:
        return ["README.md has no Choose the engine per language section"]
    problems = []
    block = example_yaml_block(section)
    if not block:
        problems.append("the section is missing its engines.example.yaml block")
    elif block != example_text:
        problems.append("the README example does not match engines.example.yaml")
    show_block = show_engines_block(section)
    if show_block.rstrip("\n") != "$ " + SHOW_ENGINES_COMMAND + "\n" + report:
        problems.append("the README --show-engines report does not match the code's output")
    problems.extend(
        f"the section is missing {description}"
        for description, text in required_items().items()
        if text not in section
    )
    if "engines.example.yaml" not in changelog or "Choose the engine per language" not in changelog:
        problems.append(
            "CHANGELOG.md does not record the engines.example.yaml and README documentation"
        )
    return problems


def known_good_readme(example_text: str, report: str) -> str:
    """A small README that documents every required item with the real file and report."""
    items = "\n".join(f"- {text}" for text in required_items().values())
    return (
        "# Project\n\n"
        + SECTION_HEADING
        + "The engines file:\n\n```yaml\n"
        + example_text
        + "```\n\n```text\n$ "
        + SHOW_ENGINES_COMMAND
        + "\n"
        + report
        + "\n```\n\n"
        + items
        + "\n\n## Next section\n"
    )


class TestExampleEnginesFile(unittest.TestCase):
    """The shipped example must load with T1's loader and resolve the owner's table."""

    def test_example_loads_and_resolves_the_owners_table(self):
        config = load_example()
        self.assertEqual(config.languages, OWNER_TABLE)
        self.assertEqual(config.default, ["whisper"])
        self.assertEqual(config.engines["whisper"].type, "local")
        self.assertEqual(config.engines["whisper"].model, "large-v3")
        self.assertEqual(config.engines["parakeet"].type, "api")
        self.assertEqual(config.engines["parakeet"].url, "http://localhost:8000/v1")
        self.assertEqual(config.engines["parakeet"].model, "parakeet-tdt")
        self.assertEqual(config.engines["parakeet"].api_key_env, "PARAKEET_API_KEY")

    def test_example_needs_the_parakeet_api_key_env_var(self):
        # An api engine listed for a language is checked on load, so --show-engines (and any
        # run) with the example file needs the key env var set — as the README says.
        with mock.patch.dict(os.environ):
            os.environ.pop("PARAKEET_API_KEY", None)
            with self.assertRaisesRegex(
                EnginesError,
                r"api engine 'parakeet' needs its API key env var 'PARAKEET_API_KEY' to be set",
            ):
                load_engines_file(EXAMPLE_PATH)

    def test_example_file_names_no_key_values(self):
        # The shipped example must stay clean so it can be committed and shared: the key is
        # named by env var only, and no value in the file looks like a key (T1 refuses those).
        text = EXAMPLE_PATH.read_text(encoding="utf-8")
        self.assertIn("api_key_env: PARAKEET_API_KEY", text)
        for prefix in ("sk-", "gsk_"):
            self.assertNotIn(prefix, text)


class TestEnginesDocs(unittest.TestCase):
    """The README section, the example file and the --show-engines output cannot drift."""

    @classmethod
    def setUpClass(cls):
        cls.example_text = EXAMPLE_PATH.read_text(encoding="utf-8")
        cls.report = show_engines_report(load_example())

    def test_real_documents_cover_the_engines(self):
        self.assertEqual(
            check_engines_docs(
                (REPO_ROOT / "README.md").read_text(encoding="utf-8"),
                (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
                self.example_text,
                self.report,
            ),
            [],
        )

    def test_known_good_documents_pass(self):
        self.assertEqual(
            check_engines_docs(known_good_readme(self.example_text, self.report), KNOWN_GOOD_CHANGELOG, self.example_text, self.report),
            [],
        )

    def test_readme_without_the_section_fails(self):
        original_readme = "# Video Subtitles Generator\n\n## CLI Usage\n\n| `--engines-file` |\n\n---\n\n## Filling Gaps\n"
        self.assertEqual(
            check_engines_docs(original_readme, KNOWN_GOOD_CHANGELOG, self.example_text, self.report),
            ["README.md has no Choose the engine per language section"],
        )

    def test_readme_example_that_differs_from_the_file_fails(self):
        bad_readme = known_good_readme(
            self.example_text.replace("parakeet-tdt", "parakeet-v2", 1), self.report
        )
        self.assertIn(
            "the README example does not match engines.example.yaml",
            check_engines_docs(bad_readme, KNOWN_GOOD_CHANGELOG, self.example_text, self.report),
        )

    def test_readme_show_engines_report_that_differs_from_the_code_fails(self):
        # A plausible hand-typed report: the language order flipped on one line.
        bad_report = self.report.replace("it: parakeet, whisper", "it: whisper, parakeet", 1)
        bad_readme = known_good_readme(self.example_text, bad_report)
        self.assertIn(
            "the README --show-engines report does not match the code's output",
            check_engines_docs(bad_readme, KNOWN_GOOD_CHANGELOG, self.example_text, self.report),
        )
        self.assertNotEqual(bad_report, self.report)

    def test_each_required_documentation_item_is_checked(self):
        for description, text in required_items().items():
            with self.subTest(item=description):
                bad_readme = known_good_readme(self.example_text, self.report).replace(text, "")
                self.assertIn(
                    f"the section is missing {description}",
                    check_engines_docs(bad_readme, KNOWN_GOOD_CHANGELOG, self.example_text, self.report),
                )

    def test_missing_changelog_entry_fails(self):
        self.assertEqual(
            check_engines_docs(
                known_good_readme(self.example_text, self.report),
                "# Changelog\n\n## [Unreleased]\n",
                self.example_text,
                self.report,
            ),
            ["CHANGELOG.md does not record the engines.example.yaml and README documentation"],
        )


if __name__ == "__main__":
    unittest.main()
