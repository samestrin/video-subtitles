"""
test_repo_hygiene.py - Repository hygiene checks.

Uses Python standard library unittest, like test_video_subtitles.py.
Each check takes a repo root so it can run against the real tree and
against temporary copies (missing file, bad content, known-good).
"""

from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent

LICENSE_HOLDER = "Sam Estrin"
LICENSE_YEAR = "2026"
VISION_HEADINGS = ("Purpose", "Audience", "Out of scope")
PLANNING_DIRS = (".planning", ".cadence", ".claude")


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


def check_tracked_planning_docs(root: Path) -> list:
    """Return problems for tracked files under planning dirs (empty = OK).

    A tracked path is flagged when any of its components is exactly
    ``.planning``, ``.cadence`` or ``.claude`` (so ``.planning/x.md`` and
    ``docs/.cadence/y.md`` are flagged, but ``planning/x.md`` or
    ``.planning-notes.md`` are not). If git cannot list the tracked files
    (for example ``root`` is not a git repository), that is a problem too:
    the check must not silently pass where it cannot see.
    """
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit {result.returncode}"
        return [f"cannot list tracked files in {root}: {detail}"]
    problems = []
    for path in result.stdout.split("\0"):
        if not path:
            continue
        if any(part in PLANNING_DIRS for part in PurePosixPath(path).parts):
            problems.append(f"planning doc is tracked: {path}")
    return problems


def check_gitignore_planning_entries(root: Path) -> list:
    """Return problems with .gitignore's planning-dir entries (empty = OK)."""
    path = Path(root) / ".gitignore"
    if not path.is_file():
        return [".gitignore is missing"]
    entries = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    return [
        f".gitignore is missing the entry {name + '/'!r}"
        for name in PLANNING_DIRS
        if name + "/" not in entries
    ]


def make_git_repo(root: Path, files: dict) -> Path:
    """Create a temp git repo at ``root`` with ``files`` ({path: text}) tracked.

    Files are force-added so a test can track a planning doc even when an
    ignore entry exists (the case the check must catch). No commit is
    needed: ``git ls-files`` reads the index.
    """
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    if files:
        subprocess.run(
            ["git", "-C", str(root), "add", "-f", "--", *files],
            check=True,
        )
    return root


GOOD_GITIGNORE = "".join(name + "/\n" for name in PLANNING_DIRS)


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


class TestPlanningDocsStayOut(unittest.TestCase):
    """No planning folder is tracked, and .gitignore keeps it that way."""

    def test_real_tree_tracks_no_planning_docs(self):
        self.assertEqual(check_tracked_planning_docs(REPO_ROOT), [])

    def test_real_tree_gitignore_covers_planning_dirs(self):
        self.assertEqual(check_gitignore_planning_entries(REPO_ROOT), [])

    def test_check_fails_on_tracked_planning_file(self):
        for name in PLANNING_DIRS:
            with self.subTest(dir=name):
                with tempfile.TemporaryDirectory() as tmp:
                    repo = make_git_repo(
                        Path(tmp) / "repo",
                        {"README.md": "x\n", f"{name}/x.md": "plan\n"},
                    )
                    problems = check_tracked_planning_docs(repo)
                    self.assertTrue(problems)
                    self.assertIn(
                        f"planning doc is tracked: {name}/x.md", problems
                    )

    def test_check_fails_on_nested_planning_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_git_repo(
                Path(tmp) / "repo",
                {"docs/.cadence/notes.md": "notes\n"},
            )
            self.assertIn(
                "planning doc is tracked: docs/.cadence/notes.md",
                check_tracked_planning_docs(repo),
            )

    def test_check_fails_on_tracked_planning_path_with_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_git_repo(
                Path(tmp) / "repo",
                {".planning/my plan.md": "plan\n"},
            )
            self.assertIn(
                "planning doc is tracked: .planning/my plan.md",
                check_tracked_planning_docs(repo),
            )

    def test_check_fails_when_not_a_git_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            problems = check_tracked_planning_docs(Path(tmp))
            self.assertTrue(problems)
            self.assertIn("cannot list tracked files", problems[0])

    def test_gitignore_check_fails_when_entries_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(
                check_gitignore_planning_entries(root),
                [".gitignore is missing"],
            )
            for name in PLANNING_DIRS:
                with self.subTest(missing=name):
                    entries = "".join(
                        other + "/\n"
                        for other in PLANNING_DIRS
                        if other != name
                    )
                    (root / ".gitignore").write_text(entries, encoding="utf-8")
                    self.assertEqual(
                        check_gitignore_planning_entries(root),
                        [f".gitignore is missing the entry {name + '/'!r}"],
                    )

    def test_known_good_clean_repo_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_git_repo(
                Path(tmp) / "repo",
                {
                    "README.md": "x\n",
                    "tool.py": "print('x')\n",
                    ".gitignore": GOOD_GITIGNORE,
                },
            )
            self.assertEqual(check_tracked_planning_docs(repo), [])
            self.assertEqual(check_gitignore_planning_entries(repo), [])

    def test_known_good_ignored_untracked_planning_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_git_repo(
                Path(tmp) / "repo",
                {"README.md": "x\n", ".gitignore": GOOD_GITIGNORE},
            )
            for name in PLANNING_DIRS:
                path = repo / name / "x.md"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("local plan\n", encoding="utf-8")
            self.assertEqual(check_tracked_planning_docs(repo), [])
            self.assertEqual(check_gitignore_planning_entries(repo), [])

    def test_known_good_lookalike_paths_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_git_repo(
                Path(tmp) / "repo",
                {
                    "planning/notes.md": "public notes\n",
                    "docs/.planning-notes.md": "not a planning dir\n",
                    "my.claude.md": "look-alike\n",
                    ".gitignore": GOOD_GITIGNORE,
                },
            )
            self.assertEqual(check_tracked_planning_docs(repo), [])
            self.assertEqual(check_gitignore_planning_entries(repo), [])


if __name__ == "__main__":
    unittest.main()
