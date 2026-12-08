"""
test_repo_hygiene.py - Repository hygiene checks.

Uses Python standard library unittest, like test_video_subtitles.py.
Each check takes a repo root so it can run against the real tree and
against temporary copies (missing file, bad content, known-good).
"""

from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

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


# Keep a Changelog version headings, e.g. `## [0.2.0] - 2026-11-25`.
# `[Unreleased]` and link definitions do not match.
VERSION_HEADING = re.compile(r"^## \[(\d+\.\d+\.\d+)\]")


def check_changelog_version(root: Path) -> list:
    """Return problems when the newest CHANGELOG version heading differs
    from the pyproject.toml version (empty = OK).

    The newest version is the first version heading in the file (Keep a
    Changelog lists newest first); older headings are history and are not
    compared. Missing files or no version heading at all are problems too:
    the check must not silently pass where it cannot see.
    """
    changelog = Path(root) / "CHANGELOG.md"
    pyproject = Path(root) / "pyproject.toml"
    problems = []
    if not changelog.is_file():
        problems.append("CHANGELOG.md is missing")
    if not pyproject.is_file():
        problems.append("pyproject.toml is missing")
    if problems:
        return problems
    version = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    headings = []
    for line in changelog.read_text(encoding="utf-8").splitlines():
        match = VERSION_HEADING.match(line)
        if match:
            headings.append(match.group(1))
    if not headings:
        return ["CHANGELOG.md has no version heading"]
    if headings[0] != version:
        problems.append(
            f"newest CHANGELOG version heading {headings[0]!r} "
            f"does not equal pyproject.toml version {version!r}"
        )
    return problems


# Files that must never ship in the sdist. `.env.example` is the deliberate
# exception: it is the tracked template with no secrets.
SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore")
SECRET_NAMES = {
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
    ".netrc", ".npmrc", ".pypirc", ".htpasswd",
    "credentials", "credentials.json", "secrets.json",
    "secrets.yaml", "secrets.yml",
}


def check_sdist_members(members: list) -> list:
    """Return problems for sdist member paths (empty = OK).

    A member is flagged when its basename is `.env` (or `.env.<something>`
    other than `.env.example`), when any path component is exactly `.git`
    (so `.gitignore` and `.github/...` are fine), or when its basename looks
    like a secret-bearing file (private keys, keystores, credential files).
    """
    problems = []
    for member in members:
        parts = PurePosixPath(member).parts
        name = parts[-1] if parts else ""
        if name.startswith(".env") and name != ".env.example":
            problems.append(f"sdist contains an environment file: {member}")
        if ".git" in parts:
            problems.append(f"sdist contains git internals: {member}")
        if name in SECRET_NAMES or name.endswith(SECRET_SUFFIXES):
            problems.append(f"sdist contains a secret-bearing file: {member}")
    return problems


def build_sdist_members(root: Path, outdir: Path) -> list:
    """Build the sdist of the tree at ``root`` and return its member paths.

    Raises AssertionError when the build fails or does not produce exactly
    one .tar.gz, so a broken build cannot silently pass the content check.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [sys.executable, "-m", "build", "--sdist", "--outdir", str(outdir), str(root)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"python -m build --sdist failed in {root}:\n{result.stdout}\n{result.stderr}"
        )
    archives = sorted(outdir.glob("*.tar.gz"))
    if len(archives) != 1:
        raise AssertionError(f"expected exactly one sdist in {outdir}, got {archives}")
    with tarfile.open(archives[0], "r:gz") as tar:
        return tar.getnames()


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


def git_ignores(root: Path, path: str) -> bool:
    """True when .gitignore at ``root`` ignores ``path`` (which need not exist)."""
    result = subprocess.run(
        ["git", "-C", str(root), "check-ignore", "--no-index", "-q", path],
        capture_output=True,
    )
    if result.returncode not in (0, 1):
        raise AssertionError(f"git check-ignore failed: {result.stderr!r}")
    return result.returncode == 0


class TestWebIgnores(unittest.TestCase):
    """npm and Playwright output stays out; web fixture media goes in (epic 03 T1)."""

    def test_node_modules_ignored(self):
        self.assertTrue(git_ignores(REPO_ROOT, "web/node_modules/vitest/package.json"))
        self.assertTrue(git_ignores(REPO_ROOT, "node_modules/x.js"))

    def test_playwright_output_ignored(self):
        self.assertTrue(git_ignores(REPO_ROOT, "web/test-results/smoke/trace.zip"))
        self.assertTrue(git_ignores(REPO_ROOT, "web/playwright-report/index.html"))

    def test_vendored_copies_ignored(self):
        # web/scripts/vendor.js recreates web/vendor/ from node_modules on npm ci (epic 03 T3).
        self.assertTrue(git_ignores(REPO_ROOT, "web/vendor/ffmpeg-core/ffmpeg-core.wasm"))
        self.assertFalse(git_ignores(REPO_ROOT, "web/src/audio.js"))

    def test_fixture_media_is_not_ignored(self):
        self.assertFalse(git_ignores(REPO_ROOT, "web/tests/fixtures/media/clip.mp4"))
        self.assertFalse(git_ignores(REPO_ROOT, "web/tests/fixtures/clip.mp4"))

    def test_other_media_still_ignored(self):
        self.assertTrue(git_ignores(REPO_ROOT, "clip.mp4"))
        self.assertTrue(git_ignores(REPO_ROOT, "web/clip.mp4"))


class TestChangelogVersionAgrees(unittest.TestCase):
    """The newest CHANGELOG version heading must equal the package version."""

    def test_real_tree_versions_agree(self):
        self.assertEqual(check_changelog_version(REPO_ROOT), [])

    def test_fails_on_copy_with_mismatched_heading(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = copy_repo(Path(tmp) / "repo")
            path = copy / "CHANGELOG.md"
            path.write_text(
                path.read_text(encoding="utf-8").replace("## [0.4.0]", "## [0.5.0]", 1),
                encoding="utf-8",
            )
            problems = check_changelog_version(copy)
            self.assertTrue(problems)
            self.assertIn(
                "newest CHANGELOG version heading '0.5.0' "
                "does not equal pyproject.toml version '0.4.0'",
                problems,
            )

    def test_fails_on_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = copy_repo(Path(tmp) / "repo")
            (copy / "CHANGELOG.md").unlink()
            self.assertEqual(check_changelog_version(copy), ["CHANGELOG.md is missing"])
            (copy / "pyproject.toml").unlink()
            self.assertEqual(
                check_changelog_version(copy),
                ["CHANGELOG.md is missing", "pyproject.toml is missing"],
            )

    def test_fails_when_no_version_heading(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = copy_repo(Path(tmp) / "repo")
            (copy / "CHANGELOG.md").write_text(
                "# Changelog\n\n## [Unreleased]\n\n- stuff\n", encoding="utf-8"
            )
            self.assertEqual(
                check_changelog_version(copy), ["CHANGELOG.md has no version heading"]
            )

    def test_untouched_copy_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = copy_repo(Path(tmp) / "repo")
            self.assertEqual(check_changelog_version(copy), [])

    def test_known_good_minimal_files_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "x"\nversion = "1.2.3"\n', encoding="utf-8"
            )
            (root / "CHANGELOG.md").write_text(
                "# Changelog\n\n## [Unreleased]\n\n"
                "## [1.2.3] - 2026-01-02\n\n- new\n\n"
                "## [1.0.0] - 2025-01-01\n\n- old\n\n"
                "[Unreleased]: https://example.com/compare/v1.2.3...HEAD\n"
                "[1.2.3]: https://example.com/compare/v1.0.0...v1.2.3\n",
                encoding="utf-8",
            )
            # Newest heading matches; the older 1.0.0 heading is history.
            self.assertEqual(check_changelog_version(root), [])


class TestSdistMembers(unittest.TestCase):
    """The member check must catch secrets and pass known-good archives."""

    def test_check_fails_on_env_file(self):
        problems = check_sdist_members(["video-subtitles-0.2.0/.env"])
        self.assertEqual(
            problems, ["sdist contains an environment file: video-subtitles-0.2.0/.env"]
        )

    def test_check_fails_on_env_variant(self):
        self.assertTrue(check_sdist_members(["pkg/.env.local"]))
        self.assertTrue(check_sdist_members(["pkg/nested/.env.production"]))

    def test_check_fails_on_git_internals(self):
        for member in ("pkg/.git/config", "pkg/.git/objects/ab/cdef", "pkg/sub/.git/HEAD"):
            with self.subTest(member=member):
                self.assertEqual(
                    check_sdist_members([member]),
                    [f"sdist contains git internals: {member}"],
                )

    def test_check_fails_on_secret_bearing_files(self):
        for member in (
            "pkg/server.key", "pkg/tls.pem", "pkg/id_rsa", "pkg/id_ed25519",
            "pkg/store.p12", "pkg/.netrc", "pkg/.pypirc", "pkg/credentials.json",
        ):
            with self.subTest(member=member):
                self.assertEqual(
                    check_sdist_members([member]),
                    [f"sdist contains a secret-bearing file: {member}"],
                )

    def test_check_passes_known_good_members(self):
        good = [
            "video-subtitles-0.2.0",
            "video-subtitles-0.2.0/PKG-INFO",
            "video-subtitles-0.2.0/pyproject.toml",
            "video-subtitles-0.2.0/video_subtitles.py",
            "video-subtitles-0.2.0/requirements.txt",
            "video-subtitles-0.2.0/README.md",
            "video-subtitles-0.2.0/LICENSE",
            "video-subtitles-0.2.0/.env.example",
            "video-subtitles-0.2.0/.gitignore",
            "video-subtitles-0.2.0/.github/workflows/ci.yml",
            "video-subtitles-0.2.0/environment_notes.md",
        ]
        self.assertEqual(check_sdist_members(good), [])


class TestBuiltSdist(unittest.TestCase):
    """Build the real sdist: it must pass, and a `.env` pulled in must fail."""

    def test_built_sdist_passes_and_members_are_printed(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = copy_repo(Path(tmp) / "repo")
            members = build_sdist_members(copy, Path(tmp) / "dist")
            print("\nsdist members:\n" + "\n".join(members))
            self.assertTrue(members, "sdist has no members?")
            self.assertEqual(check_sdist_members(members), [])

    def test_built_sdist_fails_on_copy_with_env_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = copy_repo(Path(tmp) / "repo")
            (copy / ".env").write_text(
                "VIDEO_SUBTITLES_API_KEY=not-a-real-key\n", encoding="utf-8"
            )
            # A misconfigured MANIFEST.in is how a .env gets into an sdist;
            # setuptools would not include it on its own.
            (copy / "MANIFEST.in").write_text("include .env\n", encoding="utf-8")
            members = build_sdist_members(copy, Path(tmp) / "dist")
            print("\nsdist members (bad copy):\n" + "\n".join(members))
            problems = check_sdist_members(members)
            self.assertTrue(problems)
            self.assertTrue(
                any(p.endswith("/.env") and "environment file" in p for p in problems),
                problems,
            )


if __name__ == "__main__":
    unittest.main()
