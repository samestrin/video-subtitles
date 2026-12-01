"""Regression checks for the user-facing web demo and hosting documentation."""

from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parent
PRIVACY = (
    "Your video stays in your browser. Only the audio track is sent to make "
    "the subtitles, and it is deleted when the job ends."
)


def web_demo_section(readme: str) -> str:
    """Return the README's Web demo section, or an empty string if absent."""
    heading = "## Web demo\n"
    if heading not in readme:
        return ""
    return readme.split(heading, 1)[1].split("\n## ", 1)[0]


def hosting_section(readme: str) -> str:
    """Return the README's Hosting the demo section, or an empty string if absent."""
    heading = "## Hosting the demo\n"
    if heading not in readme:
        return ""
    return readme.split(heading, 1)[1].split("\n## ", 1)[0]


REQUIRED = {
    "the exact privacy statement": PRIVACY,
    "the local server command": "npm run serve",
    "the local page URL": "http://127.0.0.1:4173",
    "the dependency installation command": "npm ci --include=dev",
    "the browser installation command": "npx playwright install chromium firefox",
    "the unit test command": "npm run test:unit",
    "the browser test command": "npm run test:e2e",
    "the demo-code duration cap": "180 seconds",
    "the visitor-key duration cap": "900 seconds",
}

HOSTING_REQUIRED = {
    "the concurrency setting": "MAX_CONCURRENT_JOBS",
    "the gateway setting": "DEMO_GATEWAY_URL",
    "the temp dir setting": "VIDEO_SUBTITLES_SERVICE_TMPDIR",
    "the concurrency refusal": "429",
    "the retry header": "Retry-After",
    "the audio size cap": "25 MB",
    "the demo-code duration cap": "180 seconds",
    "the visitor-key duration cap": "900 seconds",
    "the GHCR image": "ghcr.io/samestrin/video-subtitles",
    "the operator check script": "scripts/check_demo.py",
    "the host URL variable": "DEMO_HOST_URL",
    "the demo code variable": "DEMO_CODE",
    "the used-up code wording": "This demo code is used up or expired",
}

KNOWN_GOOD_README = f"""# Project

## Web demo

{PRIVACY}

```bash
cd web
npm ci --include=dev
npm run serve
```

Open http://127.0.0.1:4173. Caps: 180 seconds with a demo code and
900 seconds with a visitor key.

```bash
npx playwright install chromium firefox
npm run test:unit
npm run test:e2e
```

## Hosting the demo

Settings: MAX_CONCURRENT_JOBS, DEMO_GATEWAY_URL, VIDEO_SUBTITLES_SERVICE_TMPDIR.
Over the cap the service answers 429 with a Retry-After. Caps: 25 MB,
180 seconds with a demo code, 900 seconds with a visitor key.

Image: ghcr.io/samestrin/video-subtitles.

```bash
DEMO_HOST_URL=https://demo.example DEMO_CODE=code python3 scripts/check_demo.py
```

Answers PASS, FAIL or SKIP; a used-up code says `This demo code is used up or expired`.

## Next section
"""
KNOWN_GOOD_CHANGELOG = (
    "# Changelog\n\n"
    "- README gains a Web demo section.\n\n"
    "- README gains a Hosting the demo section.\n"
)


def check_web_docs(readme: str, changelog: str) -> list[str]:
    """Return missing or inaccurate required documentation (empty means OK)."""
    problems = check_web_demo_docs(readme, changelog)
    problems += check_hosting_docs(readme, changelog)
    return problems


def check_web_demo_docs(readme: str, changelog: str) -> list[str]:
    """Return problems for the user-facing Web demo documentation."""
    section = web_demo_section(readme)
    problems = []
    if not section:
        return ["README.md has no Web demo section"]
    for description, text in REQUIRED.items():
        if text not in section:
            problems.append(f"Web demo section is missing {description}")
    if "Web demo" not in changelog or "README" not in changelog:
        problems.append("CHANGELOG.md does not record the README Web demo documentation")
    return problems


def check_hosting_docs(readme: str, changelog: str) -> list[str]:
    """Return problems for the Hosting the demo documentation."""
    section = hosting_section(readme)
    if not section:
        return ["README.md has no Hosting the demo section"]
    problems = []
    for description, text in HOSTING_REQUIRED.items():
        if text not in section:
            problems.append(f"Hosting the demo section is missing {description}")
    if "Hosting the demo" not in changelog or "README" not in changelog:
        problems.append("CHANGELOG.md does not record the README Hosting the demo documentation")
    return problems


class TestWebDocs(unittest.TestCase):
    def test_real_documents_cover_the_web_demo(self):
        self.assertEqual(
            check_web_docs(
                (REPO_ROOT / "README.md").read_text(encoding="utf-8"),
                (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
            ),
            [],
        )

    def test_known_good_documents_pass(self):
        self.assertEqual(
            check_web_docs(KNOWN_GOOD_README, KNOWN_GOOD_CHANGELOG), []
        )

    def test_original_readme_without_web_demo_section_fails(self):
        # The real pre-change README had neither a Web demo nor a Hosting heading.
        original_readme = (
            "# Video Subtitles Generator (`video_subtitles.py`)\n\n"
            "A standalone, production-ready Python CLI tool\n\n"
            "## Features\n"
        )
        self.assertEqual(
            check_web_docs(original_readme, KNOWN_GOOD_CHANGELOG),
            [
                "README.md has no Web demo section",
                "README.md has no Hosting the demo section",
            ],
        )

    def test_known_good_readme_without_hosting_section_fails(self):
        self.assertEqual(
            check_web_docs(
                KNOWN_GOOD_README.split("\n## Hosting the demo\n", 1)[0] + "\n",
                KNOWN_GOOD_CHANGELOG,
            ),
            ["README.md has no Hosting the demo section"],
        )

    def test_each_required_documentation_item_is_checked(self):
        for description, text in REQUIRED.items():
            with self.subTest(item=description):
                bad_readme = KNOWN_GOOD_README.replace(text, "", 1)
                self.assertIn(
                    f"Web demo section is missing {description}",
                    check_web_docs(bad_readme, KNOWN_GOOD_CHANGELOG),
                )

    def test_each_required_hosting_item_is_checked(self):
        for description, text in HOSTING_REQUIRED.items():
            with self.subTest(item=description):
                # Remove every occurrence: shared tokens (the duration caps)
                # also appear in the Web demo section, earlier in the file.
                bad_readme = KNOWN_GOOD_README.replace(text, "")
                self.assertIn(
                    f"Hosting the demo section is missing {description}",
                    check_web_docs(bad_readme, KNOWN_GOOD_CHANGELOG),
                )

    def test_missing_changelog_entry_fails(self):
        self.assertEqual(
            check_web_docs(KNOWN_GOOD_README, "# Changelog\n\n## Unreleased\n"),
            [
                "CHANGELOG.md does not record the README Web demo documentation",
                "CHANGELOG.md does not record the README Hosting the demo documentation",
            ],
        )


if __name__ == "__main__":
    unittest.main()
