"""
test_ci.py - CI workflow and lint/coverage configuration tests (epic 01 T3).

Reads pyproject.toml (coverage fail_under, ruff select) and
.github/workflows/ci.yml (triggers, matrix, permissions, pinned actions,
install/test/lint steps, and the comment about self-skipping tests).
"""

import re
import unittest
from pathlib import Path

import yaml

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parent
PYPROJECT = REPO_ROOT / "pyproject.toml"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"

RUFF_SELECT = ["E4", "E7", "E9", "F"]  # owner decision 2026-11-24

# A third-party action pinned to a full commit SHA or a major version.
PINNED_ACTION = re.compile(r"^[\w.-]+/[\w.-]+(?:/[\w./-]+)?@(?:[0-9a-f]{40}|v\d+)$")


def load_pyproject():
    if not PYPROJECT.exists():
        raise AssertionError("pyproject.toml is missing")
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def load_workflow():
    if not CI_WORKFLOW.exists():
        raise AssertionError(".github/workflows/ci.yml is missing")
    return yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))


def workflow_triggers(workflow):
    # PyYAML (YAML 1.1) parses a bare `on:` key as the boolean True.
    return workflow.get("on", workflow.get(True))


def all_steps(workflow):
    steps = []
    for job in workflow.get("jobs", {}).values():
        steps.extend(job.get("steps", []))
    return steps


def run_texts(workflow):
    return [step["run"] for step in all_steps(workflow) if "run" in step]


class TestPyprojectCiConfig(unittest.TestCase):
    """pyproject.toml carries the coverage floor and the ruff section."""

    @classmethod
    def setUpClass(cls):
        cls.config = load_pyproject()

    def test_coverage_fail_under(self):
        report = self.config["tool"]["coverage"]["report"]
        fail_under = report["fail_under"]
        self.assertIsInstance(fail_under, (int, float))
        self.assertFalse(isinstance(fail_under, bool))
        # The figure the first green CI run measured, rounded down: 97.13% on
        # 3.9 and 97.03% on 3.12 (PR #4, run 45543542884) -> floor 97, so the
        # gate passes on both matrix legs. Do not lower it silently.
        self.assertEqual(fail_under, 97)

    def test_ruff_select(self):
        ruff = self.config["tool"]["ruff"]
        self.assertEqual(ruff["lint"]["select"], RUFF_SELECT)


class TestCiWorkflow(unittest.TestCase):
    """ci.yml matches the epic's T3 criterion."""

    @classmethod
    def setUpClass(cls):
        cls.workflow = load_workflow()
        cls.raw = CI_WORKFLOW.read_text(encoding="utf-8")

    def test_triggers_on_push_and_pull_request(self):
        names = set(workflow_triggers(self.workflow))
        self.assertIn("push", names)
        self.assertIn("pull_request", names)

    def test_python_matrix_3_9_and_3_12(self):
        versions = set()
        for job in self.workflow["jobs"].values():
            matrix = job.get("strategy", {}).get("matrix", {})
            versions.update(str(v) for v in matrix.get("python-version", []))
        self.assertIn("3.9", versions)
        self.assertIn("3.12", versions)

    def test_runner_is_pinned_not_latest(self):
        # Real CI failure (run 45542250859, job test (3.9)): ubuntu-latest moved
        # to Ubuntu 26.04 and setup-python has no Python 3.9 build for it:
        # "The version '3.9' with architecture 'x64' was not found for Ubuntu 26.04."
        # Pin the runner release so a moving `latest` label cannot break the matrix.
        for name, job in self.workflow["jobs"].items():
            runs_on = str(job.get("runs-on", ""))
            self.assertNotIn("-latest", runs_on, f"job {name} uses a moving runner label")
            self.assertRegex(
                runs_on,
                r"^ubuntu-\d{2}\.\d{2}$",
                f"job {name} must pin a specific Ubuntu release (e.g. ubuntu-24.04)",
            )

    def test_permissions_contents_read(self):
        self.assertEqual(self.workflow.get("permissions"), {"contents": "read"})

    def test_every_action_is_pinned(self):
        uses = [step["uses"] for step in all_steps(self.workflow) if "uses" in step]
        self.assertTrue(uses, "workflow uses no actions at all?")
        for ref in uses:
            self.assertRegex(
                ref,
                PINNED_ACTION,
                f"action {ref} is not pinned to a full commit SHA or major version",
            )

    def test_installs_ffmpeg(self):
        self.assertTrue(
            any("ffmpeg" in run and "apt-get" in run for run in run_texts(self.workflow)),
            "no step installs ffmpeg",
        )

    def test_installs_package_editable(self):
        self.assertTrue(
            any("pip install -e ." in run for run in run_texts(self.workflow)),
            "no step runs `pip install -e .`",
        )

    def test_pytest_with_coverage(self):
        self.assertTrue(
            any("pytest" in run and "--cov" in run for run in run_texts(self.workflow)),
            "no step runs pytest with coverage",
        )

    def test_ruff_check(self):
        self.assertTrue(
            any("ruff check" in run for run in run_texts(self.workflow)),
            "no step runs `ruff check`",
        )

    def test_comment_documents_self_skipping_tests(self):
        comments = [
            line.strip() for line in self.raw.splitlines() if line.strip().startswith("#")
        ]
        self.assertTrue(
            any("VIDEO_SUBTITLES_TEST_" in c and "skip" in c.lower() for c in comments),
            "no comment says the remote-server/live-LLM tests skip themselves "
            "on unset VIDEO_SUBTITLES_TEST_* variables",
        )
        self.assertTrue(
            any("ffmpeg tests run" in c.lower() for c in comments),
            "no comment says the FFmpeg tests run",
        )


if __name__ == "__main__":
    unittest.main()
