"""
test_uv.py - The repo installs with uv, not pip (review follow-up).

pyproject.toml is the one dependency source, uv.lock is committed and current,
CI and release run through a pinned setup-uv, and each Dockerfile copies uv
from a pinned image and runs `uv sync --locked --no-dev`. The Dockerfile and
workflow checks parse their input first (Dockerfile instructions, YAML jobs
and steps, shell commands) and assert on the parsed commands, so a comment or
dead text cannot satisfy them and a behavior-preserving reformat still passes.
Each check runs against the real tree and against known-bad and known-good
samples (review follow-up).
"""

import os
import re
import shlex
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
# plus the av<19 pin from review follow-up (faster-whisper 1.2.1 passes the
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

# A COPY --from flag that takes uv from a pinned ghcr.io/astral-sh/uv image:
# an x.y.z tag, optionally locked to a sha256 digest.
UV_FROM = re.compile(r"^--from=ghcr\.io/astral-sh/uv:(\d+\.\d+\.\d+)(@sha256:[0-9a-f]{64})?$")
SETUP_UV = re.compile(r"^astral-sh/setup-uv@[0-9a-f]{40}$")


def requirement_name(requirement):
    return re.split(r"[\s<>=!~;\[]", requirement, maxsplit=1)[0].lower()


def logical_lines(text):
    """The significant lines of a script or Dockerfile.

    Blank lines and comments are dropped and backslash continuations are
    joined into one line, so what comes out is what would actually run.
    """
    pending = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if pending:
            line = f"{pending} {line}"
        if line.endswith("\\"):
            pending = line[:-1].rstrip()
        else:
            pending = ""
            yield line
    if pending:
        yield pending


def shell_commands(script):
    """The commands a shell script runs, as shlex-tokenized argv lists.

    The script is split into logical lines and each line into its `&&`- and
    `;`-separated commands, so the result is what the script executes, not
    text that merely resembles a command.
    """
    commands = []
    for line in logical_lines(script):
        for piece in re.split(r"&&|;", line):
            piece = piece.strip()
            if piece:
                commands.append(shlex.split(piece))
    return commands


def dockerfile_instructions(text):
    """The (verb, arguments) instructions of a Dockerfile.

    Comments are dropped and continuations are joined, so an instruction only
    counts when the Dockerfile really runs it.
    """
    instructions = []
    for line in logical_lines(text):
        verb, _, rest = line.partition(" ")
        instructions.append((verb, rest))
    return instructions


def workflow_commands(job):
    """Every command a workflow job's run steps execute, as argv lists."""
    return [
        argv
        for step in job.get("steps", [])
        for argv in shell_commands(step.get("run") or "")
    ]


def runs_pip_install(argv):
    """True when one command's argv invokes `pip install` (also `python -m pip`)."""
    return any(
        word in ("pip", "pip3") and argv[index + 1] == "install"
        for index, word in enumerate(argv[:-1])
    )


def check_dockerfile(text):
    """Problems with one Dockerfile's install steps (empty = OK)."""
    instructions = dockerfile_instructions(text)
    run_argv = [
        argv
        for verb, rest in instructions
        if verb == "RUN"
        for argv in shell_commands(rest)
    ]
    problems = []
    if any(runs_pip_install(argv) for argv in run_argv):
        problems.append("runs pip install")
    if not any(
        UV_FROM.match(token)
        for verb, rest in instructions
        if verb == "COPY"
        for token in shlex.split(rest)
    ):
        problems.append("does not copy uv from a pinned ghcr.io/astral-sh/uv:<x.y.z> image")
    if not any(
        argv[:2] == ["uv", "sync"] and "--locked" in argv and "--no-dev" in argv
        for argv in run_argv
    ):
        problems.append("does not run `uv sync --locked --no-dev`")
    return problems


def check_workflow(text):
    """Problems with a workflow's Python setup (empty = OK)."""
    problems = []
    workflow = yaml.safe_load(text)
    for name, job in workflow.get("jobs", {}).items():
        commands = workflow_commands(job)
        if any(runs_pip_install(argv) for argv in commands):
            problems.append("runs pip install")
        if not any(argv and argv[0] == "uv" for argv in commands):
            continue
        steps = job.get("steps", [])
        uses = [step.get("uses", "") for step in steps]
        if not any(SETUP_UV.match(ref) for ref in uses):
            problems.append(f"job {name} runs uv without astral-sh/setup-uv pinned to a SHA")
        for step in steps:
            if SETUP_UV.match(step.get("uses", "")):
                version = str(step.get("with", {}).get("version", ""))
                if not re.fullmatch(r"\d+\.\d+\.\d+", version):
                    problems.append(f"job {name} does not pin the uv version")
    return problems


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

    def test_a_comment_does_not_count_as_an_install(self):
        # The raw-text checks this file used before could be satisfied by a
        # comment; the parsed instructions must not be (review follow-up).
        commented = (
            "FROM python:3.12-slim\n"
            "# COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/\n"
            "# RUN uv sync --locked --no-dev\n"
        )
        self.assertEqual(check_dockerfile(commented), [
            "does not copy uv from a pinned ghcr.io/astral-sh/uv:<x.y.z> image",
            "does not run `uv sync --locked --no-dev`",
        ])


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

    def test_a_comment_does_not_count_as_uv_usage(self):
        # A `# uv build` comment is not a command: the job below uses no uv, so
        # it needs no setup-uv, and only its pip install is a problem (review follow-up).
        commented = ("jobs:\n  test:\n    steps:\n"
                     "      - run: |\n"
                     "          # uv build\n"
                     "          pip install build\n")
        self.assertEqual(check_workflow(commented), ["runs pip install"])


class TestPipDetection(unittest.TestCase):
    def test_detects_pip_invocations_and_ignores_uv(self):
        self.assertTrue(runs_pip_install(["pip", "install", "httpx"]))
        self.assertTrue(runs_pip_install(["pip3", "install", "--upgrade", "pip"]))
        self.assertTrue(runs_pip_install(["python", "-m", "pip", "install", "build"]))
        self.assertFalse(runs_pip_install(["uv", "pip", "compile", "pyproject.toml"]))
        self.assertFalse(runs_pip_install(["uv", "sync", "--locked"]))
        self.assertFalse(runs_pip_install(["pip", "list"]))

    def test_shell_commands_drop_comments_and_join_continuations(self):
        script = (
            "set -eu\n"
            "# uv build\n"
            "uv sync --locked \\\n"
            "  --no-dev\n"
        )
        self.assertEqual(shell_commands(script), [
            ["set", "-eu"],
            ["uv", "sync", "--locked", "--no-dev"],
        ])


if __name__ == "__main__":
    unittest.main()
