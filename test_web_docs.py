"""Regression checks for the user-facing web demo and hosting documentation.

Both moved from the README to docs/web-demo.md and docs/hosting.md (review follow-up).
"""

from pathlib import Path
import re
import unittest


REPO_ROOT = Path(__file__).resolve().parent
PRIVACY = (
    "Your video stays in your browser. Only the audio track is sent to make "
    "the subtitles, and it is deleted when the job ends."
)


WEB_DEMO_PAGE = REPO_ROOT / "docs" / "web-demo.md"
HOSTING_PAGE = REPO_ROOT / "docs" / "hosting.md"
README_PAGE = REPO_ROOT / "README.md"

REAL_KEY_HEADING = "### Run the real-key test against the hosted demo\n"
REAL_KEY_SPEC = "web/tests/e2e/real-key.spec.js"
REAL_KEY_SPEC_PAGE = REPO_ROOT / REAL_KEY_SPEC
REAL_KEY_REQUIRED = {
    "the spec file path": REAL_KEY_SPEC,
    "the key variable": "VISITOR_KEY",
    "the service variable": "SERVICE_URL",
    "the run command": "npx playwright test real-key",
    "the no-echo key read": "read -rs VISITOR_KEY && export VISITOR_KEY",
    "the unset instruction": "unset VISITOR_KEY SERVICE_URL",
}
REAL_KEY_SPEC_REQUIRED = {
    "the no-echo key read": REAL_KEY_REQUIRED["the no-echo key read"],
    "the local run command": "SERVICE_URL=http://127.0.0.1:8000 npx playwright test real-key --project chromium",
    "the unset instruction": REAL_KEY_REQUIRED["the unset instruction"],
}


def page_body(page: str, heading: str) -> str:
    """Return the page body under its title, or an empty string if it has another title."""
    if not page.startswith(heading):
        return ""
    return page[len(heading):]


def web_demo_section(page: str) -> str:
    """Return the Web demo page body, or an empty string if it has another title."""
    return page_body(page, "# Web demo\n")


def hosting_section(page: str) -> str:
    """Return the Hosting the demo page body, or an empty string if it has another title."""
    return page_body(page, "# Hosting the demo\n")


def readme_real_key_section(readme: str) -> str:
    """Return the README's real-key test section, or an empty string if it has no such heading."""
    if REAL_KEY_HEADING not in readme:
        return ""
    body = readme.split(REAL_KEY_HEADING, 1)[1]
    end = re.search(r"^#{1,3} ", body, re.M)
    return body[: end.start()] if end else body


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

KNOWN_GOOD_WEB_DEMO = f"""# Web demo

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
"""
KNOWN_GOOD_HOSTING = """# Hosting the demo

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
KNOWN_GOOD_README_REAL_KEY = """# Repo

## Development

""" + REAL_KEY_HEADING + """
`""" + REAL_KEY_SPEC + """` has one more opt-in run: with a real visitor key,
it runs the bundled `sonnet-18-en` sample against a running service.

```bash
cd web
read -rs VISITOR_KEY && export VISITOR_KEY
SERVICE_URL=https://demo.example.com npx playwright test real-key --project chromium
unset VISITOR_KEY SERVICE_URL
```

## Changelog
"""

KNOWN_GOOD_CHANGELOG = (
    "# Changelog\n\n"
    "- README gains a Web demo section.\n\n"
    "- README gains a Hosting the demo section.\n"
)
KNOWN_GOOD_REAL_KEY_SPEC = "\n".join(
    f"// {text}" for text in REAL_KEY_SPEC_REQUIRED.values()
) + "\n"


def check_real_key_spec_instructions(spec: str) -> list[str]:
    """Return problems for the spec header's manual real-key instructions."""
    header = spec.split("import ", 1)[0]
    problems = []
    for description, text in REAL_KEY_SPEC_REQUIRED.items():
        if text not in header:
            problems.append(f"real-key spec is missing {description}")
    if re.search(r"^//\s*VISITOR_KEY=", header, re.M):
        problems.append("real-key spec still uses an inline visitor-key assignment")
    return problems


def check_readme_real_key_docs(readme: str) -> list[str]:
    """Return problems for the README's real-key test section (empty means OK)."""
    section = readme_real_key_section(readme)
    if not section:
        return ["README has no 'Run the real-key test against the hosted demo' section"]
    problems = []
    for description, text in REAL_KEY_REQUIRED.items():
        if text not in section:
            problems.append(f"README real-key section is missing {description}")
    # The section's spec path is pinned against the file on disk.
    for path in re.findall(r"web/tests/e2e/[\w.-]+\.spec\.js", section):
        if not (REPO_ROOT / path).is_file():
            problems.append(f"{path} named by the README does not exist in the repo")
    return problems


def check_web_docs(web_demo: str, hosting: str, changelog: str) -> list[str]:
    """Return missing or inaccurate required documentation (empty means OK)."""
    problems = check_web_demo_docs(web_demo, changelog)
    problems += check_hosting_docs(hosting, changelog)
    return problems


def check_web_demo_docs(page: str, changelog: str) -> list[str]:
    """Return problems for the user-facing Web demo documentation."""
    section = web_demo_section(page)
    problems = []
    if not section:
        return ["docs/web-demo.md is not the Web demo page"]
    for description, text in REQUIRED.items():
        if text not in section:
            problems.append(f"Web demo section is missing {description}")
    if "Web demo" not in changelog or "README" not in changelog:
        problems.append("CHANGELOG.md does not record the README Web demo documentation")
    return problems


def check_hosting_docs(page: str, changelog: str) -> list[str]:
    """Return problems for the Hosting the demo documentation."""
    section = hosting_section(page)
    if not section:
        return ["docs/hosting.md is not the Hosting the demo page"]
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
                WEB_DEMO_PAGE.read_text(encoding="utf-8"),
                HOSTING_PAGE.read_text(encoding="utf-8"),
                (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
            ),
            [],
        )

    def test_known_good_documents_pass(self):
        self.assertEqual(
            check_web_docs(KNOWN_GOOD_WEB_DEMO, KNOWN_GOOD_HOSTING, KNOWN_GOOD_CHANGELOG), []
        )

    def test_original_readme_in_place_of_the_pages_fails(self):
        # The real pre-change README had neither a Web demo nor a Hosting heading.
        original_readme = (
            "# Video Subtitles Generator (`video_subtitles.py`)\n\n"
            "A standalone, production-ready Python CLI tool\n\n"
            "## Features\n"
        )
        self.assertEqual(
            check_web_docs(original_readme, original_readme, KNOWN_GOOD_CHANGELOG),
            [
                "docs/web-demo.md is not the Web demo page",
                "docs/hosting.md is not the Hosting the demo page",
            ],
        )

    def test_hosting_content_as_a_readme_section_fails(self):
        # The pre-move layout: the hosting text under a level-2 heading of a bigger file.
        readme_layout = "# Project\n\n" + KNOWN_GOOD_HOSTING.replace("# Hosting", "## Hosting", 1)
        self.assertEqual(
            check_web_docs(KNOWN_GOOD_WEB_DEMO, readme_layout, KNOWN_GOOD_CHANGELOG),
            ["docs/hosting.md is not the Hosting the demo page"],
        )

    def test_each_required_documentation_item_is_checked(self):
        for description, text in REQUIRED.items():
            with self.subTest(item=description):
                bad_page = KNOWN_GOOD_WEB_DEMO.replace(text, "", 1)
                self.assertIn(
                    f"Web demo section is missing {description}",
                    check_web_docs(bad_page, KNOWN_GOOD_HOSTING, KNOWN_GOOD_CHANGELOG),
                )

    def test_each_required_hosting_item_is_checked(self):
        for description, text in HOSTING_REQUIRED.items():
            with self.subTest(item=description):
                bad_page = KNOWN_GOOD_HOSTING.replace(text, "")
                self.assertIn(
                    f"Hosting the demo section is missing {description}",
                    check_web_docs(KNOWN_GOOD_WEB_DEMO, bad_page, KNOWN_GOOD_CHANGELOG),
                )

    def test_real_key_spec_uses_no_echo_instructions(self):
        self.assertEqual(
            check_real_key_spec_instructions(REAL_KEY_SPEC_PAGE.read_text(encoding="utf-8")), []
        )

    def test_known_good_real_key_spec_instructions_pass(self):
        self.assertEqual(check_real_key_spec_instructions(KNOWN_GOOD_REAL_KEY_SPEC), [])

    def test_inline_real_key_spec_instruction_fails(self):
        bad_spec = KNOWN_GOOD_REAL_KEY_SPEC.replace(
            REAL_KEY_SPEC_REQUIRED["the no-echo key read"],
            "VISITOR_KEY=<your key> SERVICE_URL=http://127.0.0.1:8000",
        )
        self.assertIn(
            "real-key spec still uses an inline visitor-key assignment",
            check_real_key_spec_instructions(bad_spec),
        )

    def test_readme_real_key_section_pins_the_spec_on_disk(self):
        # The real README's section names the spec, and the path exists in the repo.
        self.assertEqual(
            check_readme_real_key_docs(README_PAGE.read_text(encoding="utf-8")), []
        )

    def test_known_good_readme_real_key_section_passes(self):
        self.assertEqual(check_readme_real_key_docs(KNOWN_GOOD_README_REAL_KEY), [])

    def test_readme_without_the_real_key_section_fails(self):
        self.assertEqual(
            check_readme_real_key_docs("# Repo\n\n## Development\n"),
            ["README has no 'Run the real-key test against the hosted demo' section"],
        )

    def test_readme_with_a_wrong_spec_path_fails(self):
        # The section names a spec that is not the file on disk.
        bad_readme = KNOWN_GOOD_README_REAL_KEY.replace(
            REAL_KEY_SPEC, "web/tests/e2e/real-keys.spec.js"
        )
        self.assertEqual(
            check_readme_real_key_docs(bad_readme),
            [
                "README real-key section is missing the spec file path",
                "web/tests/e2e/real-keys.spec.js named by the README does not exist in the repo",
            ],
        )

    def test_each_required_readme_real_key_item_is_checked(self):
        for description, text in REAL_KEY_REQUIRED.items():
            with self.subTest(item=description):
                bad_readme = KNOWN_GOOD_README_REAL_KEY.replace(text, "")
                self.assertIn(
                    f"README real-key section is missing {description}",
                    check_readme_real_key_docs(bad_readme),
                )

    def test_missing_changelog_entry_fails(self):
        self.assertEqual(
            check_web_docs(KNOWN_GOOD_WEB_DEMO, KNOWN_GOOD_HOSTING, "# Changelog\n\n## Unreleased\n"),
            [
                "CHANGELOG.md does not record the README Web demo documentation",
                "CHANGELOG.md does not record the README Hosting the demo documentation",
            ],
        )


if __name__ == "__main__":
    unittest.main()
