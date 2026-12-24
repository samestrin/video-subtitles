"""
test_ci.py - CI workflow and lint/coverage configuration tests (epic 01 T3).

Reads pyproject.toml (coverage fail_under, ruff select) and
.github/workflows/ci.yml (triggers, matrix, permissions, pinned actions,
install/test/lint steps, and the comment about self-skipping tests). Run steps
are parsed into shell commands (from test_uv.py) and asserted on as commands,
not as raw text (review follow-up).
"""

import copy
import re
import shlex
import subprocess
import unittest
from pathlib import Path

import yaml

from test_uv import shell_commands, workflow_commands

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parent
PYPROJECT = REPO_ROOT / "pyproject.toml"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"
DOCKERFILE = REPO_ROOT / "Dockerfile"
RELEASE_TAG_CHECK = REPO_ROOT / "scripts" / "check_release_tag.sh"

RUFF_SELECT = ["E4", "E7", "E9", "F"]  # lint rule selection finalized 2026-11-24

# Public repo (review follow-up): GitHub-hosted runners only, no self-hosted labels.
HOSTED_RUNNER = "ubuntu-latest"

# A third-party action pinned to a full commit SHA or a major version.
PINNED_ACTION = re.compile(r"^[\w.-]+/[\w.-]+(?:/[\w./-]+)?@(?:[0-9a-f]{40}|v\d+)$")
FULL_SHA_ACTION = re.compile(r"^[\w.-]+/[\w.-]+(?:/[\w./-]+)?@[0-9a-f]{40}$")


def load_pyproject():
    if not PYPROJECT.exists():
        raise AssertionError("pyproject.toml is missing")
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def load_workflow():
    if not CI_WORKFLOW.exists():
        raise AssertionError(".github/workflows/ci.yml is missing")
    return yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))


def load_release_workflow():
    if not RELEASE_WORKFLOW.exists():
        raise AssertionError(".github/workflows/release.yml is missing")
    return yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))


def assert_hosted_runners(test, workflow):
    """Every job runs on the GitHub-hosted runner, never on a self-hosted one."""
    for name, job in workflow.get("jobs", {}).items():
        test.assertEqual(job.get("runs-on"), HOSTED_RUNNER, f"job {name} must run on {HOSTED_RUNNER}")


def assert_installs_parakeet_python(test, job):
    """The test job installs Python 3.12: test_uv.py checks servers/parakeet's lock with it."""
    test.assertTrue(
        any(argv[:4] == ["uv", "python", "install", "3.12"] for argv in workflow_commands(job)),
        "the test job must run `uv python install 3.12` (hosted runners have no system 3.12)",
    )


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


def run_commands(workflow):
    """Every command the workflow's run steps execute, as argv lists."""
    return [
        argv
        for step in all_steps(workflow)
        for argv in shell_commands(step.get("run") or "")
    ]


SHELL_KEYWORDS = {"if", "!", "then", "else", "elif", "while", "until", "do"}
GITHUB_EXPRESSION = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")


def step_commands(step):
    """The commands a run step executes, as argv lists.

    A GitHub `${{ x }}` expression stays one word (`${{x}}`), leading shell
    keywords (`if`, `!`, `then`) and inline comments are dropped and `var=$(cmd ...)` yields
    `cmd ...`, so a test can match the command itself, never comment text.
    """
    run = GITHUB_EXPRESSION.sub(lambda m: "${{" + m.group(1).replace(" ", "") + "}}", step.get("run") or "")
    commands = []
    for argv in shell_commands(run):
        # an inline comment: drop it and every word after it
        argv = next((argv[:i] for i, word in enumerate(argv) if word.startswith("#")), argv)
        while argv and argv[0] in SHELL_KEYWORDS:
            argv = argv[1:]
        if argv and re.match(r"^\w+=\$\(", argv[0]):
            argv = [argv[0].split("$(", 1)[1], *argv[1:]]
        if argv:
            commands.append(argv)
    return commands


def job_commands(job):
    """Every command a job's run steps execute, as step_commands parses them."""
    return [argv for step in job.get("steps", []) for argv in step_commands(step)]


class TestStepCommands(unittest.TestCase):
    """step_commands reads what a run step executes, not text that looks like it."""

    def test_reads_commands_behind_keywords_substitutions_and_expressions(self):
        step = {"run": (
            "c=$(docker run --detach img)\n"
            "if ! curl --fail \"http://x:${port}/healthz\"; then\n  exit 1\nfi\n"
            "docker manifest inspect ghcr.io/o/r:${{ steps.version.outputs.version }}\n"
        )}
        self.assertEqual(step_commands(step), [
            ["docker", "run", "--detach", "img)"],
            ["curl", "--fail", "http://x:${port}/healthz"],
            ["exit", "1"],
            ["fi"],
            ["docker", "manifest", "inspect", "ghcr.io/o/r:${{steps.version.outputs.version}}"],
        ])

    def test_comments_are_not_commands(self):
        self.assertEqual(step_commands({"run": "# uv run pytest\necho ok # uv run pytest\n"}), [["echo", "ok"]])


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

    def test_every_job_runs_on_a_github_hosted_runner(self):
        # The repo goes public (review follow-up): a fork's pull request must never run on a
        # self-hosted runner, so every job uses the GitHub-hosted ubuntu-latest. The old
        # Python 3.9 failure on a moving `latest` image (run 45542250859, from
        # setup-python) does not apply: setup-uv installs the matrix Python itself.
        assert_hosted_runners(self, self.workflow)

    def test_check_rejects_a_self_hosted_runner(self):
        # The labels every job used before review follow-up.
        workflow = copy.deepcopy(self.workflow)
        workflow["jobs"]["test"]["runs-on"] = ["self-hosted", "gauntlet"]
        with self.assertRaises(AssertionError):
            assert_hosted_runners(self, workflow)

    def test_test_job_installs_python_3_12_for_the_parakeet_lock(self):
        assert_installs_parakeet_python(self, self.workflow["jobs"]["test"])

    def test_check_rejects_a_test_job_without_python_3_12(self):
        # The test job of PR #57's first push: its 3.9 leg failed test_uv.py with
        # "No interpreter found for Python ==3.12.*" (run 47456394412).
        job = copy.deepcopy(self.workflow["jobs"]["test"])
        job["steps"] = [s for s in job["steps"] if "uv python install" not in s.get("run", "")]
        with self.assertRaises(AssertionError):
            assert_installs_parakeet_python(self, job)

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

    def test_syncs_the_locked_environment(self):
        # uv installs the project editable by default; --locked fails when uv.lock is stale.
        self.assertTrue(
            any(
                argv[:2] == ["uv", "sync"] and "--locked" in argv
                for argv in run_commands(self.workflow)
            ),
            "no step runs `uv sync --locked`",
        )

    def test_installs_service_extra_and_covers_it(self):
        commands = run_commands(self.workflow)
        self.assertTrue(
            any(
                argv[:2] == ["uv", "sync"] and "--extra" in argv and "service" in argv
                for argv in commands
            ),
            "CI must install the service extra so video_subtitles_service/tests/ runs",
        )
        self.assertTrue(
            any(
                argv[:3] == ["uv", "run", "pytest"] and "--cov=video_subtitles_service" in argv
                for argv in commands
            ),
            "CI must measure coverage of video_subtitles_service/",
        )

    def test_pytest_with_coverage(self):
        self.assertTrue(
            any(
                argv[:3] == ["uv", "run", "pytest"] and any(a.startswith("--cov") for a in argv)
                for argv in run_commands(self.workflow)
            ),
            "no step runs pytest with coverage",
        )

    def test_ruff_check(self):
        self.assertTrue(
            any(argv[:4] == ["uv", "run", "ruff", "check"] for argv in run_commands(self.workflow)),
            "no step runs `uv run ruff check`",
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

    def test_actionlint_step(self):
        self.assertTrue(
            any("actionlint" in run for run in run_texts(self.workflow)),
            "no step runs actionlint",
        )

    def test_build_step_produces_sdist_and_wheel(self):
        commands = run_commands(self.workflow)
        self.assertTrue(
            any(argv[:2] == ["uv", "build"] for argv in commands),
            "no step runs `uv build`",
        )
        # The build job itself verifies both files exist: `ls` exits non-zero if
        # either glob misses.
        self.assertTrue(
            any(
                argv[:1] == ["ls"]
                and any(token.startswith("dist/") and token.endswith(".tar.gz") for token in argv)
                and any(token.startswith("dist/") and token.endswith(".whl") for token in argv)
                for argv in commands
            ),
            "the build step does not verify both the sdist and the wheel exist",
        )


class TestWebJob(unittest.TestCase):
    """ci.yml's Node job runs the web tests (epic 03 T1)."""

    @classmethod
    def setUpClass(cls):
        jobs = load_workflow()["jobs"]
        cls.job = jobs.get("web")
        if cls.job is None:
            raise AssertionError("ci.yml has no `web` job")
        cls.runs = [step["run"] for step in cls.job["steps"] if "run" in step]

    def test_runs_on_a_github_hosted_runner(self):
        self.assertEqual(self.job["runs-on"], HOSTED_RUNNER)

    def test_setup_node_pinned_to_a_sha_with_npm_cache(self):
        (node,) = [s for s in self.job["steps"] if s.get("uses", "").startswith("actions/setup-node@")]
        self.assertRegex(node["uses"], r"^actions/setup-node@[0-9a-f]{40}$")
        self.assertEqual(node["with"]["cache"], "npm")
        self.assertEqual(node["with"]["cache-dependency-path"], "web/package-lock.json")

    def test_steps_run_in_web(self):
        self.assertEqual(self.job["defaults"]["run"]["working-directory"], "web")

    def test_npm_ci_and_browsers(self):
        self.assertIn("npm ci", self.runs)
        self.assertIn("npx playwright install --with-deps chromium firefox", self.runs)

    def test_runs_vitest_and_playwright(self):
        self.assertTrue(any("vitest run" in r or "npm run test:unit" in r for r in self.runs))
        self.assertTrue(any("playwright test" in r or "npm run test:e2e" in r for r in self.runs))


def dockerfile_env(text):
    """The variables the Dockerfile's ENV instructions set, the last one winning (both ENV forms)."""
    env = {}
    for line in re.sub(r"\\\n", " ", text).splitlines():
        words = shlex.split(line, comments=True)
        if not words or words[0].upper() != "ENV" or len(words) < 2:
            continue
        if "=" in words[1]:
            env.update(word.split("=", 1) for word in words[1:])
        else:
            env[words[1]] = " ".join(words[2:])
    return env


class TestImageJob(unittest.TestCase):
    """The image job builds the real Dockerfile and probes its health route."""

    def assert_builds_and_checks_health(self, job):
        commands = job_commands(job)
        self.assertTrue(any(argv[:2] == ["docker", "build"] for argv in commands), "no `docker build`")
        self.assertTrue(any(argv[:2] == ["docker", "run"] for argv in commands), "no `docker run`")
        probes = [argv for argv in commands if argv[0] == "curl" and ("--fail" in argv or "-f" in argv)]
        health = [argv for argv in probes if any(word.endswith("/healthz") for word in argv)]
        self.assertTrue(
            any("--retry-all-errors" in argv for argv in health),
            "no `curl --fail --retry-all-errors .../healthz`",
        )
        self.assertTrue(
            any(any(word.endswith(":${port}/") for word in argv) for argv in probes),
            "no `curl --fail` of the web page `/`",
        )

    def test_dockerfile_sets_the_web_root_explicitly(self):
        env = dockerfile_env(DOCKERFILE.read_text(encoding="utf-8"))
        self.assertEqual(env.get("VIDEO_SUBTITLES_WEB_ROOT"), "/app/web")

    def test_the_env_parser_reads_instructions_not_text(self):
        for layout in (
            "FROM python\nENV VIDEO_SUBTITLES_WEB_ROOT=/app/web\n",
            "FROM python\nENV PATH=\"/app/.venv/bin:$PATH\" VIDEO_SUBTITLES_WEB_ROOT=/app/web\n",
            "FROM python\nENV A=1 \\\n    VIDEO_SUBTITLES_WEB_ROOT=\"/app/web\"\n",
            "FROM python\nenv VIDEO_SUBTITLES_WEB_ROOT /app/web\n",
        ):
            with self.subTest(layout=layout):
                self.assertEqual(dockerfile_env(layout).get("VIDEO_SUBTITLES_WEB_ROOT"), "/app/web")
        for layout in (
            "FROM python\n# ENV VIDEO_SUBTITLES_WEB_ROOT=/app/web\n",
            "FROM python\nRUN echo VIDEO_SUBTITLES_WEB_ROOT=/app/web\n",
            "FROM python\nARG VIDEO_SUBTITLES_WEB_ROOT=/app/web\n",
            "FROM python\nENV VIDEO_SUBTITLES_WEB_ROOT=/app/web\nENV VIDEO_SUBTITLES_WEB_ROOT=/srv\n",
        ):
            with self.subTest(layout=layout):
                self.assertNotEqual(dockerfile_env(layout).get("VIDEO_SUBTITLES_WEB_ROOT"), "/app/web")

    def test_image_job_builds_and_checks_healthz(self):
        job = load_workflow()["jobs"].get("image")
        if job is None:
            self.fail("ci.yml has no `image` job")
        self.assert_builds_and_checks_health(job)

    def test_check_rejects_a_missing_health_probe(self):
        job = {"steps": [{"run": "docker build -t video-subtitles:test .\ndocker run -d video-subtitles:test"}]}
        with self.assertRaises(AssertionError):
            self.assert_builds_and_checks_health(job)

    def test_check_rejects_probes_that_are_only_comments(self):
        job = {"steps": [{"run": (
            "docker build -t video-subtitles:test .\n"
            "docker run -d video-subtitles:test\n"
            "# curl --fail --retry-all-errors http://127.0.0.1:${port}/healthz\n"
            "# curl --fail http://127.0.0.1:${port}/\n"
        )}]}
        with self.assertRaises(AssertionError):
            self.assert_builds_and_checks_health(job)

    def test_check_rejects_probe_that_misses_connection_reset_retries(self):
        # The first PR image job failed with curl (56) "Connection reset by peer";
        # --retry-connrefused alone does not retry that startup race.
        job = {"steps": [{"run": (
            "docker build -t video-subtitles:test .\n"
            "docker run -d video-subtitles:test\n"
            "curl --fail --retry 30 --retry-connrefused http://127.0.0.1:8000/healthz"
        )}]}
        with self.assertRaises(AssertionError):
            self.assert_builds_and_checks_health(job)


class TestReleaseWorkflow(unittest.TestCase):
    """release.yml matches the epic's T6 criterion."""

    @classmethod
    def setUpClass(cls):
        cls.workflow = load_release_workflow()

    def test_triggers_on_v_tags_only(self):
        triggers = workflow_triggers(self.workflow)
        self.assertEqual(set(triggers), {"push"})
        self.assertEqual(triggers["push"].get("tags"), ["v*"])
        self.assertNotIn("branches", triggers["push"])

    def test_workflow_permissions_are_read(self):
        self.assertEqual(self.workflow.get("permissions"), {"contents": "read"})

    def test_contents_write_only_on_the_upload_job(self):
        write_jobs = [
            name
            for name, job in self.workflow["jobs"].items()
            if job.get("permissions", {}).get("contents") == "write"
        ]
        self.assertEqual(len(write_jobs), 1, "exactly one job may get contents: write")
        upload_job = self.workflow["jobs"][write_jobs[0]]
        self.assertEqual(upload_job["permissions"], {"contents": "write"})
        runs = "\n".join(step.get("run", "") for step in upload_job["steps"])
        self.assertIn("gh release", runs, "the write job must create the GitHub release")
        # The build happens in a different, read-only job.
        self.assertNotIn("uv build", runs)

    def test_build_job_builds_sdist_and_wheel(self):
        commands = [
            argv
            for name, job in self.workflow["jobs"].items()
            if job.get("permissions", {}).get("contents") != "write"
            for argv in workflow_commands(job)
        ]
        self.assertTrue(
            any(
                argv[:2] == ["uv", "build"] and "--sdist" not in argv and "--wheel" not in argv
                for argv in commands
            ),
            "a read-only job must run `uv build` (both sdist and wheel)",
        )

    def assert_verify_checks_the_tag(self, workflow):
        commands = job_commands(workflow["jobs"]["verify"])
        self.assertIn(
            ["bash", "scripts/check_release_tag.sh"],
            commands,
            "the verify job must run scripts/check_release_tag.sh",
        )

    def test_verify_job_calls_the_tag_check_script(self):
        self.assert_verify_checks_the_tag(self.workflow)

    def test_check_rejects_verify_job_without_the_tag_check(self):
        workflow = copy.deepcopy(self.workflow)
        verify = workflow["jobs"]["verify"]
        verify["steps"] = [
            step for step in verify["steps"] if "check_release_tag.sh" not in (step.get("run") or "")
        ]
        self.assertNotEqual(verify["steps"], self.workflow["jobs"]["verify"]["steps"])
        with self.assertRaises(AssertionError):
            self.assert_verify_checks_the_tag(workflow)

    def test_verify_job_checks_the_tag_and_runs_the_tests_before_anything_is_built(self):
        jobs = self.workflow["jobs"]
        commands = job_commands(jobs["verify"])
        tag_check = commands.index(["bash", "scripts/check_release_tag.sh"])
        tests = next(i for i, argv in enumerate(commands) if argv[:3] == ["uv", "run", "pytest"])
        self.assertLess(tag_check, tests, "the tag must be checked before the tests run")
        self.assertTrue(any(argv[:3] == ["uv", "run", "pytest"] for argv in commands), "no `uv run pytest`")
        self.assertEqual(jobs["build"]["needs"], "verify")
        self.assertEqual(jobs["publish-image"]["needs"], "verify")

    def test_no_pypi_upload(self):
        for step in all_steps(self.workflow):
            self.assertNotIn("pypi", step.get("uses", "").lower())
            for argv in shell_commands(step.get("run") or ""):
                self.assertFalse(
                    any("twine" in token.lower() or "pypi" in token.lower() for token in argv),
                    f"command {argv} would upload to PyPI",
                )
                self.assertNotEqual(argv[:2], ["uv", "publish"])

    def test_every_action_is_pinned(self):
        uses = [step["uses"] for step in all_steps(self.workflow) if "uses" in step]
        self.assertTrue(uses, "workflow uses no actions at all?")
        for ref in uses:
            self.assertRegex(
                ref,
                PINNED_ACTION,
                f"action {ref} is not pinned to a full commit SHA or major version",
            )

    def test_every_job_runs_on_a_github_hosted_runner(self):
        assert_hosted_runners(self, self.workflow)

    def test_release_attaches_both_files(self):
        runs = "\n".join(run_texts(self.workflow))
        self.assertIn("gh release create", runs)
        self.assertIn("dist/", runs, "the release must attach the built dist files")

    def test_public_manifest_probe_does_not_use_registry_credentials(self):
        steps = self.workflow["jobs"]["publish-image"]["steps"]
        probes = [
            (step, argv)
            for step in steps
            for argv in step_commands(step)
            if argv[:3] == ["docker", "manifest", "inspect"]
        ]
        self.assertEqual(len(probes), 1)
        probe, argv = probes[0]
        self.assertEqual(argv[3], "ghcr.io/samestrin/video-subtitles:${{steps.version.outputs.version}}")
        self.assertEqual(probe.get("env", {}).get("DOCKER_CONFIG"), "${{ runner.temp }}/anonymous-docker-config")
        self.assertFalse(any(argv[:2] == ["docker", "login"] for argv in step_commands(probe)))


class TestReleaseTagCheck(unittest.TestCase):
    """scripts/check_release_tag.sh passes only when the tag matches pyproject.toml (epic 16 T1)."""

    def run_check(self, ref_name):
        return subprocess.run(
            ["bash", str(RELEASE_TAG_CHECK)],
            cwd=REPO_ROOT,
            env={"PATH": "/usr/bin:/bin", "GITHUB_REF_NAME": ref_name},
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_tag_of_the_current_version_passes(self):
        version = load_pyproject()["project"]["version"]
        result = self.run_check(f"v{version}")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_mismatched_tag_fails(self):
        version = load_pyproject()["project"]["version"]
        self.assertNotEqual(version, "9.9.9")
        result = self.run_check("v9.9.9")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("v9.9.9", result.stderr)
        self.assertIn(version, result.stderr)

    def test_tag_without_the_v_fails(self):
        # Only a leading v is stripped; the bare version is not a release tag.
        version = load_pyproject()["project"]["version"]
        self.assertNotEqual(self.run_check(version).returncode, 0)

    def test_missing_tag_fails(self):
        self.assertNotEqual(self.run_check("").returncode, 0)


class TestPublishImageJob(unittest.TestCase):
    """release.yml publishes the demo image with a stripped tag (epic 04 T5)."""

    @classmethod
    def setUpClass(cls):
        cls.workflow = load_release_workflow()
        cls.job = cls.workflow["jobs"].get("publish-image")
        if cls.job is None:
            raise AssertionError("release.yml has no `publish-image` job")

    def assert_publish_actions_pinned(self, job):
        uses = [step["uses"] for step in job["steps"] if "uses" in step]
        self.assertTrue(uses, "publish-image uses no actions")
        for ref in uses:
            self.assertRegex(ref, FULL_SHA_ACTION)

    def assert_packages_write_only_on_publish_job(self, workflow):
        self.assertNotEqual(workflow.get("permissions", {}).get("packages"), "write")
        write_jobs = [
            name
            for name, job in workflow["jobs"].items()
            if job.get("permissions", {}).get("packages") == "write"
        ]
        self.assertEqual(write_jobs, ["publish-image"])

    def assert_builds_and_pushes_stripped_tag(self, job):
        version_steps = [step for step in job["steps"] if step.get("id") == "version"]
        self.assertEqual(len(version_steps), 1)
        version_run = version_steps[0].get("run", "")
        self.assertIn('version="${GITHUB_REF_NAME#v}"', version_run)
        self.assertIn('echo "version=${version}" >> "$GITHUB_OUTPUT"', version_run)

        build_steps = [
            step
            for step in job["steps"]
            if step.get("uses", "").startswith("docker/build-push-action@")
        ]
        self.assertEqual(len(build_steps), 1)
        build = build_steps[0]["with"]
        self.assertEqual(build["context"], ".")
        self.assertEqual(build["file"], "Dockerfile")
        self.assertIs(build["push"], True)
        self.assertEqual(
            build["tags"],
            "ghcr.io/samestrin/video-subtitles:${{ steps.version.outputs.version }}",
        )

    def assert_buildx_setup_before_login(self, job):
        steps = job["steps"]
        setup_indexes = [
            index
            for index, step in enumerate(steps)
            if step.get("uses", "").startswith("docker/setup-buildx-action@")
        ]
        self.assertEqual(len(setup_indexes), 1, "publish-image must set up buildx exactly once")
        login_index = next(
            index
            for index, step in enumerate(steps)
            if step.get("uses", "").startswith("docker/login-action@")
        )
        self.assertLess(setup_indexes[0], login_index)

    def test_publish_job_permissions(self):
        self.assertEqual(self.job.get("permissions"), {"contents": "read", "packages": "write"})
        self.assert_packages_write_only_on_publish_job(self.workflow)

    def test_publish_job_actions_are_full_sha(self):
        self.assert_publish_actions_pinned(self.job)

    def test_publish_job_sets_up_buildx_before_login(self):
        self.assert_buildx_setup_before_login(self.job)

    def test_check_rejects_missing_buildx_setup(self):
        job = copy.deepcopy(self.job)
        job["steps"] = [
            step
            for step in job["steps"]
            if not step.get("uses", "").startswith("docker/setup-buildx-action@")
        ]
        with self.assertRaises(AssertionError):
            self.assert_buildx_setup_before_login(job)

    def test_publish_job_builds_and_pushes_stripped_tag(self):
        self.assert_builds_and_pushes_stripped_tag(self.job)

    def test_publish_job_logs_into_ghcr(self):
        login_steps = [
            step
            for step in self.job["steps"]
            if step.get("uses", "").startswith("docker/login-action@")
        ]
        self.assertEqual(len(login_steps), 1)
        self.assertEqual(
            login_steps[0]["with"],
            {
                "registry": "ghcr.io",
                "username": "${{ github.actor }}",
                "password": "${{ secrets.GITHUB_TOKEN }}",
            },
        )

    def test_check_rejects_unpinned_action(self):
        job = copy.deepcopy(self.job)
        action = next(step for step in job["steps"] if "uses" in step)
        action["uses"] = re.sub(r"@[^@]+$", "@v1", action["uses"])
        with self.assertRaises(AssertionError):
            self.assert_publish_actions_pinned(job)

    def test_check_rejects_packages_write_outside_publish_job(self):
        workflow = copy.deepcopy(self.workflow)
        build = workflow["jobs"]["build"]
        build.setdefault("permissions", {})["packages"] = "write"
        with self.assertRaises(AssertionError):
            self.assert_packages_write_only_on_publish_job(workflow)

    def test_check_rejects_tag_that_keeps_v(self):
        job = copy.deepcopy(self.job)
        version = next(step for step in job["steps"] if step.get("id") == "version")
        original = version["run"]
        version["run"] = original.replace(
            'version="${GITHUB_REF_NAME#v}"', 'version="$GITHUB_REF_NAME"'
        )
        self.assertNotEqual(version["run"], original)
        with self.assertRaises(AssertionError):
            self.assert_builds_and_pushes_stripped_tag(job)


if __name__ == "__main__":
    unittest.main()
