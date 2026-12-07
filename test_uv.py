"""
test_uv.py - The repo installs with uv, not pip (EST-10761).

pyproject.toml is the one dependency source, uv.lock is committed and current,
CI and release run through a pinned setup-uv, and each Dockerfile copies uv
from a pinned image and runs `uv sync --locked --no-dev`. Each check takes the
text it reads, so it runs against the real tree and against known-bad and
known-good samples.
"""

import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path

import yaml

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parent
DOCKERFILES = ("Dockerfile", "servers/parakeet/Dockerfile")
WORKFLOWS = (".github/workflows/ci.yml", ".github/workflows/release.yml")

# The pins requirements.txt carried before it was folded into pyproject.toml,
# plus the av<19 pin from EST-11072 (faster-whisper 1.2.1 passes the
# metadata_errors argument that PyAV 19 removed).
RUNTIME_DEPENDENCIES = [
    "faster-whisper==1.2.1",
    "av>=11,<19",
    "ctranslate2==4.8.2",
    "tqdm==4.70.1",
    "httpx>=0.27.0",
    "pyyaml==6.0.3",
    'lingua-language-detector==2.0.2; python_version < "3.10"',
    'lingua-language-detector==2.1.1; python_version >= "3.10"',
]
# The tools CI used to `pip install` next to the project.
DEV_TOOLS = {"pytest", "pytest-cov", "ruff", "pyyaml", "tomli", "build"}

PIP_INSTALL = re.compile(r"pip3? install")
UV_IMAGE_COPY = re.compile(r"^COPY --from=ghcr\.io/astral-sh/uv:(\d+\.\d+\.\d+)(@sha256:[0-9a-f]{64})? ", re.M)
SETUP_UV = re.compile(r"^astral-sh/setup-uv@[0-9a-f]{40}$")


def requirement_name(requirement):
    return re.split(r"[\s<>=!~;\[]", requirement, maxsplit=1)[0].lower()


def check_dockerfile(text):
    """Problems with one Dockerfile's install steps (empty = OK)."""
    problems = []
    if PIP_INSTALL.search(text):
        problems.append("runs pip install")
    if not UV_IMAGE_COPY.search(text):
        problems.append("does not copy uv from a pinned ghcr.io/astral-sh/uv:<x.y.z> image")
    if not re.search(r"\buv sync --locked\b[^\n]*--no-dev", text):
        problems.append("does not run `uv sync --locked --no-dev`")
    return problems


def check_workflow(text):
    """Problems with a workflow's Python setup (empty = OK)."""
    problems = []
    if PIP_INSTALL.search(text):
        problems.append("runs pip install")
    workflow = yaml.safe_load(text)
    for name, job in workflow.get("jobs", {}).items():
        steps = job.get("steps", [])
        runs = "\n".join(step.get("run", "") for step in steps)
        if "uv " not in runs:
            continue
        uses = [step.get("uses", "") for step in steps]
        if not any(SETUP_UV.match(ref) for ref in uses):
            problems.append(f"job {name} runs uv without astral-sh/setup-uv pinned to a SHA")
        for step in steps:
            if SETUP_UV.match(step.get("uses", "")):
                version = str(step.get("with", {}).get("version", ""))
                if not re.fullmatch(r"\d+\.\d+\.\d+", version):
                    problems.append(f"job {name} does not pin the uv version")
    return problems


def tracked_pip_installs(root):
    """`git grep` for pip installs outside .planning and CHANGELOG.md."""
    result = subprocess.run(
        ["git", "-C", str(root), "grep", "-nE", r"pip3? install", "--",
         ":!.planning", ":!CHANGELOG.md", ":!test_uv.py"],
        capture_output=True, text=True,
    )
    if result.returncode not in (0, 1):
        raise AssertionError(f"git grep failed: {result.stderr}")
    return result.stdout.splitlines()


class TestPyprojectIsTheOneSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    def test_runtime_dependencies_keep_the_same_pins(self):
        project = self.config["project"]
        self.assertNotIn("dependencies", project.get("dynamic", []))
        self.assertEqual(project["dependencies"], RUNTIME_DEPENDENCIES)
        self.assertNotIn("dynamic", self.config["tool"].get("setuptools", {}))

    def test_dev_group_holds_the_test_tools(self):
        dev = self.config["dependency-groups"]["dev"]
        self.assertEqual({requirement_name(r) for r in dev}, DEV_TOOLS)

    def test_service_extra_unchanged(self):
        self.assertEqual(
            self.config["project"]["optional-dependencies"]["service"],
            ["fastapi>=0.110", "python-multipart>=0.0.18", "uvicorn>=0.29"],
        )

    def test_no_requirements_files(self):
        self.assertEqual(sorted(p.name for p in REPO_ROOT.glob("requirements*.txt")), [])


class TestLockFiles(unittest.TestCase):
    def test_lock_files_committed(self):
        for path in ("uv.lock", "servers/parakeet/uv.lock"):
            self.assertTrue((REPO_ROOT / path).is_file(), f"{path} is missing")

    @unittest.skipIf(shutil.which("uv") is None, "uv is not on PATH")
    def test_lock_files_match_pyproject(self):
        # setup-uv exports UV_PYTHON (3.9 on that CI leg); the Parakeet project only
        # accepts 3.12, so each lock is checked against its own requires-python.
        env = {k: v for k, v in os.environ.items() if k != "UV_PYTHON"}
        for project in (REPO_ROOT, REPO_ROOT / "servers" / "parakeet"):
            result = subprocess.run(
                ["uv", "lock", "--check", "--offline", "--directory", str(project)],
                capture_output=True, text=True, timeout=300, env=env,
            )
            self.assertEqual(result.returncode, 0, f"{project}: {result.stderr}")


class TestDockerfiles(unittest.TestCase):
    def test_real_dockerfiles_install_with_uv(self):
        for name in DOCKERFILES:
            with self.subTest(dockerfile=name):
                text = (REPO_ROOT / name).read_text(encoding="utf-8")
                self.assertEqual(check_dockerfile(text), [])

    def test_check_rejects_pip_and_unpinned_uv(self):
        old = 'FROM python:3.12-slim\nRUN pip install --no-cache-dir ".[service]"\n'
        self.assertEqual(check_dockerfile(old), [
            "runs pip install",
            "does not copy uv from a pinned ghcr.io/astral-sh/uv:<x.y.z> image",
            "does not run `uv sync --locked --no-dev`",
        ])
        latest = ("COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/\n"
                  "RUN uv sync --locked --no-dev\n")
        self.assertEqual(check_dockerfile(latest),
                         ["does not copy uv from a pinned ghcr.io/astral-sh/uv:<x.y.z> image"])
        unlocked = "COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/\nRUN uv sync --no-dev\n"
        self.assertEqual(check_dockerfile(unlocked), ["does not run `uv sync --locked --no-dev`"])

    def test_check_passes_known_good(self):
        good = ("COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/\n"
                "RUN uv sync --locked --no-dev --extra service\n")
        self.assertEqual(check_dockerfile(good), [])


class TestWorkflows(unittest.TestCase):
    def test_real_workflows_use_pinned_setup_uv(self):
        for name in WORKFLOWS:
            with self.subTest(workflow=name):
                text = (REPO_ROOT / name).read_text(encoding="utf-8")
                self.assertEqual(check_workflow(text), [])

    def test_check_rejects_pip_and_missing_setup_uv(self):
        bad = ("jobs:\n  test:\n    steps:\n"
               "      - run: pip install build\n"
               "      - run: uv build\n")
        self.assertEqual(check_workflow(bad), [
            "runs pip install",
            "job test runs uv without astral-sh/setup-uv pinned to a SHA",
        ])
        tag_only = ("jobs:\n  test:\n    steps:\n"
                    "      - uses: astral-sh/setup-uv@v7\n"
                    "      - run: uv build\n")
        self.assertEqual(check_workflow(tag_only),
                         ["job test runs uv without astral-sh/setup-uv pinned to a SHA"])
        no_version = ("jobs:\n  test:\n    steps:\n"
                      "      - uses: astral-sh/setup-uv@" + "a" * 40 + "\n"
                      "      - run: uv build\n")
        self.assertEqual(check_workflow(no_version), ["job test does not pin the uv version"])

    def test_check_passes_known_good(self):
        good = ("jobs:\n  test:\n    steps:\n"
                "      - uses: astral-sh/setup-uv@" + "a" * 40 + "\n"
                "        with:\n          version: \"0.13.13\"\n"
                "      - run: uv sync --locked\n")
        self.assertEqual(check_workflow(good), [])


class TestNoPipInstallLeft(unittest.TestCase):
    def test_git_grep_finds_no_pip_install(self):
        self.assertEqual(tracked_pip_installs(REPO_ROOT), [])

    def test_pattern_matches_pip_and_pip3(self):
        self.assertTrue(PIP_INSTALL.search("pip3 install httpx"))
        self.assertTrue(PIP_INSTALL.search("python -m pip install --upgrade pip"))
        self.assertFalse(PIP_INSTALL.search("uv pip compile"))
        self.assertFalse(PIP_INSTALL.search("uv sync --locked"))


if __name__ == "__main__":
    unittest.main()
