"""
test_repo_hygiene.py - Repository hygiene checks.

Uses Python standard library unittest, like test_video_subtitles.py.
Each check takes a repo root so it can run against the real tree and
against temporary copies (missing file, bad content, known-good).
"""

from pathlib import Path
import shutil
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent

LICENSE_HOLDER = "Sam Estrin"
LICENSE_YEAR = "2026"
VISION_HEADINGS = ("Purpose", "Audience", "Out of scope")


def check_license(root: Path) -> list:
    """Return a list of problems with the MIT LICENSE at ``root`` (empty = OK)."""
    problems = []
    path = Path(root) / "LICENSE"
    if not path.is_file():
        return ["LICENSE is missing"]
    text = path.read_text(encoding="utf-8")
    if not text.startswith("MIT License"):
        problems.append('LICENSE must start with "MIT License"')
    if LICENSE_HOLDER not in text:
        problems.append(f"LICENSE must name the holder {LICENSE_HOLDER!r}")
    if LICENSE_YEAR not in text:
        problems.append(f"LICENSE must name the year {LICENSE_YEAR}")
    return problems


def check_vision(root: Path) -> list:
    """Return a list of problems with VISION.md at ``root`` (empty = OK)."""
    path = Path(root) / "VISION.md"
    if not path.is_file():
        return ["VISION.md is missing"]
    text = path.read_text(encoding="utf-8")
    headings = {
        line.lstrip("#").strip()
        for line in text.splitlines()
        if line.startswith("#")
    }
    return [
        f"VISION.md is missing the heading {heading!r}"
        for heading in VISION_HEADINGS
        if heading not in headings
    ]


def copy_repo(destination: Path) -> Path:
    """Copy the repo's files (not git internals or caches) to ``destination``."""
    shutil.copytree(
        REPO_ROOT,
        destination,
        ignore=shutil.ignore_patterns(
            ".git", ".paperclip", "__pycache__", ".venv", "*.egg-info",
            "build", "dist", ".pytest_cache", ".ruff_cache", ".env",
        ),
    )
    return destination


class TestRepoFiles(unittest.TestCase):
    """The real tree must carry the licence and the vision."""

    def test_license_is_mit_and_names_holder(self):
        self.assertEqual(check_license(REPO_ROOT), [])

    def test_vision_has_required_headings(self):
        self.assertEqual(check_vision(REPO_ROOT), [])


class TestChecksCatchBadCopies(unittest.TestCase):
    """Each check must fail on a temp copy that lacks or corrupts the file."""

    def test_license_check_fails_on_copy_without_license(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = copy_repo(Path(tmp) / "repo")
            (copy / "LICENSE").unlink()
            problems = check_license(copy)
            self.assertTrue(problems)
            self.assertIn("LICENSE is missing", problems)

    def test_vision_check_fails_on_copy_without_vision(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = copy_repo(Path(tmp) / "repo")
            (copy / "VISION.md").unlink()
            problems = check_vision(copy)
            self.assertTrue(problems)
            self.assertIn("VISION.md is missing", problems)

    def test_license_check_fails_on_wrong_first_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = copy_repo(Path(tmp) / "repo")
            path = copy / "LICENSE"
            path.write_text(
                "Apache License\n" + path.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            self.assertTrue(check_license(copy))

    def test_license_check_fails_on_wrong_holder(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = copy_repo(Path(tmp) / "repo")
            path = copy / "LICENSE"
            path.write_text(
                path.read_text(encoding="utf-8").replace(
                    LICENSE_HOLDER, "Someone Else"
                ),
                encoding="utf-8",
            )
            self.assertTrue(check_license(copy))

    def test_vision_check_fails_on_missing_heading(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = copy_repo(Path(tmp) / "repo")
            path = copy / "VISION.md"
            path.write_text(
                path.read_text(encoding="utf-8").replace(
                    "## Out of scope", "## Something else"
                ),
                encoding="utf-8",
            )
            problems = check_vision(copy)
            self.assertTrue(problems)
            self.assertIn("VISION.md is missing the heading 'Out of scope'", problems)


class TestChecksPassKnownGoodCopies(unittest.TestCase):
    """The checks must not flag good work: an untouched copy passes both."""

    def test_untouched_copy_passes_both_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = copy_repo(Path(tmp) / "repo")
            self.assertEqual(check_license(copy), [])
            self.assertEqual(check_vision(copy), [])

    def test_minimal_known_good_files_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "LICENSE").write_text(
                f"MIT License\n\nCopyright (c) {LICENSE_YEAR} {LICENSE_HOLDER}\n",
                encoding="utf-8",
            )
            (root / "VISION.md").write_text(
                "# Vision\n\n## Purpose\n\nx\n\n## Audience\n\ny\n\n"
                "## Out of scope\n\nz\n",
                encoding="utf-8",
            )
            self.assertEqual(check_license(root), [])
            self.assertEqual(check_vision(root), [])


if __name__ == "__main__":
    unittest.main()
