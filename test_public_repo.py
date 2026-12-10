"""
test_public_repo.py - Checks that keep the repository fit to be public (review follow-up).

- No tracked file names a private host. The credentials tests are the one exception:
  they use example LAN hosts to prove that LAN URLs are rejected.
- Every relative link in README.md and docs/ points at a file (and heading) that
  exists, and the README links every page in docs/, so the material moved out of
  the README stays reachable.

Each check takes a repo root so it runs on the real tree and on small temp repos.
"""

from pathlib import Path
import re
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent

# Written with escapes and classes so this file never matches itself.
PRIVATE_HOST = re.compile(
    r"gauntlet\.lan|\bai-j[r]\b|\.estr\.i[n]\b|\b[\w-]+\.lan\b|\b192\.168\.\d+\.\d+\b"
)
# Test fixtures that must name LAN hosts to prove they are rejected.
PRIVATE_HOST_ALLOWED = {"video_subtitles_service/tests/test_credentials.py"}

LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
FENCE = re.compile(r"^\s*```")


def tracked_text_files(root: Path) -> list:
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise AssertionError(f"cannot list tracked files in {root}: {result.stderr.strip()}")
    return [path for path in result.stdout.split("\0") if path]


def check_private_hosts(root: Path) -> list:
    """Return one problem per tracked line that names a private host (empty = OK)."""
    problems = []
    for rel in tracked_text_files(root):
        if rel in PRIVATE_HOST_ALLOWED:
            continue
        path = Path(root) / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary files: media samples, fonts
        for number, line in enumerate(text.splitlines(), 1):
            match = PRIVATE_HOST.search(line)
            if match:
                problems.append(f"{rel}:{number} names a private host: {match.group(0)}")
    return problems


def slug(heading: str) -> str:
    """The anchor GitHub gives a heading: lower case, punctuation dropped, spaces to hyphens."""
    text = heading.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def prose_lines(text: str) -> list:
    """The lines of a markdown file outside fenced code blocks."""
    lines, in_fence = [], False
    for line in text.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            lines.append(line)
    return lines


def anchors(text: str) -> set:
    return {
        slug(line.lstrip("#"))
        for line in prose_lines(text)
        if re.match(r"^#{1,6} ", line)
    }


def links(text: str) -> list:
    found = []
    for line in prose_lines(text):
        found.extend(LINK.findall(line))
    return found


def markdown_pages(root: Path) -> list:
    root = Path(root)
    return [root / "README.md"] + sorted((root / "docs").glob("*.md"))


def check_doc_links(root: Path) -> list:
    """Return broken relative links in README.md and docs/*.md (empty = OK)."""
    root = Path(root)
    problems = []
    for page in markdown_pages(root):
        if not page.is_file():
            problems.append(f"{page.relative_to(root)} is missing")
            continue
        for target in links(page.read_text(encoding="utf-8")):
            if re.match(r"^[a-z]+:", target):
                continue  # http(s), mailto
            file_part, _, anchor = target.partition("#")
            dest = (page.parent / file_part).resolve() if file_part else page
            name = f"{page.relative_to(root)}: link {target}"
            if not dest.exists():
                problems.append(f"{name} points at a missing file")
            elif anchor and dest.suffix == ".md" and anchor not in anchors(dest.read_text(encoding="utf-8")):
                problems.append(f"{name} points at a missing heading")
    return problems


def check_readme_links_every_doc(root: Path) -> list:
    """Return the docs/*.md pages the README does not link (empty = OK)."""
    root = Path(root)
    linked = {target.partition("#")[0] for target in links((root / "README.md").read_text(encoding="utf-8"))}
    return [
        f"README.md does not link docs/{page.name}"
        for page in sorted((root / "docs").glob("*.md"))
        if f"docs/{page.name}" not in linked
    ]


def check_badges(readme: str) -> list:
    """README standard v2: the badges sit on one line, at most 4 of them (empty = OK)."""
    lines = [line for line in prose_lines(readme) if line.startswith("[![")]
    problems = []
    if len(lines) > 1:
        problems.append(f"badges span {len(lines)} lines; put them on one line")
    count = sum(line.count("[![") for line in lines)
    if count > 4:
        problems.append(f"{count} badges; the standard allows at most 4")
    return problems


def make_repo(root: Path, files: dict) -> Path:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "-f", "--", *files], check=True)
    return root


class TestRealTree(unittest.TestCase):
    def test_no_private_hosts(self):
        self.assertEqual(check_private_hosts(REPO_ROOT), [])

    def test_doc_links_resolve(self):
        self.assertEqual(check_doc_links(REPO_ROOT), [])

    def test_readme_links_every_doc(self):
        self.assertEqual(check_readme_links_every_doc(REPO_ROOT), [])

    def test_badges(self):
        self.assertEqual(check_badges((REPO_ROOT / "README.md").read_text(encoding="utf-8")), [])


class TestBadgeCheck(unittest.TestCase):
    CI = "[![CI](https://github.com/samestrin/video-subtitles/actions/workflows/ci.yml/badge.svg)](https://github.com/samestrin/video-subtitles/actions/workflows/ci.yml)"
    RELEASE = "[![Release](https://img.shields.io/github/v/release/samestrin/video-subtitles)](https://github.com/samestrin/video-subtitles/releases)"
    LICENSE = "[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)"

    def test_passes_badges_on_one_line(self):
        self.assertEqual(check_badges(f"# x\n\n{self.CI} {self.RELEASE} {self.LICENSE}\n"), [])

    def test_catches_the_first_draft_badges_on_three_lines(self):
        # The badge block PR #57 first pushed.
        readme = f"# x\n\n{self.CI}\n{self.RELEASE}\n{self.LICENSE}\n"
        self.assertEqual(check_badges(readme), ["badges span 3 lines; put them on one line"])

    def test_catches_more_than_four_badges(self):
        line = " ".join([self.CI, self.RELEASE, self.LICENSE, self.CI, self.RELEASE])
        self.assertEqual(check_badges(f"# x\n\n{line}\n"), ["5 badges; the standard allows at most 4"])


class TestPrivateHostCheck(unittest.TestCase):
    def test_catches_the_old_actionlint_comment(self):
        # The real line .github/actionlint.yaml carried before review follow-up.
        line = (
            "# actionlint: the custom label of the gauntlet" + ".lan self-hosted runners "
            "(private repos run CI there).\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp), {".github/actionlint.yaml": line})
            self.assertEqual(
                check_private_hosts(root),
                [".github/actionlint.yaml:1 names a private host: gauntlet" + ".lan"],
            )

    def test_catches_other_private_hosts(self):
        for host in ("ai-j" + "r", "svc.estr" + ".in", "nas" + ".lan", "192.168" + ".1.2"):
            with self.subTest(host=host), tempfile.TemporaryDirectory() as tmp:
                root = make_repo(Path(tmp), {"notes.md": f"see {host} for details\n"})
                self.assertEqual(len(check_private_hosts(root)), 1)

    def test_passes_known_good_lines(self):
        # Real lines from the tree: a rejected-suffix list and the public example hosts.
        good = (
            "or a name ending `.lan`, `.local` or `.internal` stops the service.\n"
            '    if host == "localhost" or host.endswith((".lan", ".local", ".internal")):\n'
            "python video_subtitles.py VIDEO --api-url http://gpu-server:8000\n"
            "DEMO_HOST_URL=https://subtitles.example.com python3 scripts/check_demo.py\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp), {"README.md": good})
            self.assertEqual(check_private_hosts(root), [])

    def test_credentials_fixtures_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(
                Path(tmp), {"video_subtitles_service/tests/test_credentials.py": '    "https://nas' + '.lan/v1",\n'}
            )
            self.assertEqual(check_private_hosts(root), [])


class TestDocLinkChecks(unittest.TestCase):
    def write(self, root: Path, files: dict) -> Path:
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return root

    def test_known_good_pages_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.write(Path(tmp), {
                "README.md": "# x\n\nSee [a](docs/a.md#the-try-again-loop-check-run) and [lic](LICENSE).\n",
                "LICENSE": "MIT\n",
                "docs/a.md": "# A\n\n## The try-again loop: check, run\n\n[back](../README.md) [b](#a)\n",
            })
            self.assertEqual(check_doc_links(root), [])
            self.assertEqual(check_readme_links_every_doc(root), [])

    def test_catches_an_in_page_anchor_left_behind_by_the_move(self):
        # The real link docs/engines.md carried right after it moved out of the README:
        # the heading it points at stayed on another page.
        with tempfile.TemporaryDirectory() as tmp:
            root = self.write(Path(tmp), {
                "README.md": "# x\n\n[e](docs/engines.md)\n",
                "docs/engines.md": "# Choose\n\n([see the table above](#results-from-real-shows))\n",
            })
            self.assertEqual(
                check_doc_links(root),
                ["docs/engines.md: link #results-from-real-shows points at a missing heading"],
            )

    def test_catches_a_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.write(Path(tmp), {"README.md": "# x\n\n[gone](docs/gone.md)\n"})
            self.assertEqual(check_doc_links(root), ["README.md: link docs/gone.md points at a missing file"])

    def test_ignores_headings_and_links_in_code_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.write(Path(tmp), {
                "README.md": "# x\n\n```yaml\n# not a heading\n[no](nowhere.md)\n```\n",
            })
            self.assertEqual(check_doc_links(root), [])

    def test_catches_a_page_the_readme_does_not_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.write(Path(tmp), {"README.md": "# x\n", "docs/orphan.md": "# Orphan\n"})
            self.assertEqual(check_readme_links_every_doc(root), ["README.md does not link docs/orphan.md"])


if __name__ == "__main__":
    unittest.main()
