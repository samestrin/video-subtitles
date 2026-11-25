"""
test_packaging.py - Packaging tests for pyproject.toml (epic 01 T2).

Run these after installing the project (`pip install .` or `pip install -e .`).
The metadata tests read the installed distribution, so they check what pip
actually resolved from pyproject.toml, not just the file text.
"""

import importlib.metadata
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = None

REPO_ROOT = Path(__file__).resolve().parent
PYPROJECT = REPO_ROOT / "pyproject.toml"
DIST_NAME = "video-subtitles"


def requirement_lines():
    """Non-comment, non-empty lines of requirements.txt, in file order."""
    lines = []
    for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def installed_metadata():
    try:
        return importlib.metadata.metadata(DIST_NAME)
    except importlib.metadata.PackageNotFoundError:
        raise AssertionError(
            f"Distribution '{DIST_NAME}' is not installed. "
            "Run `pip install .` (or `pip install -e .`) before these tests."
        )


class TestInstalledDistribution(unittest.TestCase):
    """The package pip installs must carry the metadata the epic asks for."""

    def test_version_is_0_2_0(self):
        self.assertEqual(installed_metadata()["Version"], "0.2.0")

    def test_requires_python(self):
        self.assertEqual(installed_metadata()["Requires-Python"], ">=3.9")

    def test_license_is_mit(self):
        md = installed_metadata()
        # SPDX expression (setuptools>=77) lands in License-Expression;
        # the older table form lands in License. Either must say MIT.
        self.assertEqual(md.get("License-Expression") or md.get("License"), "MIT")

    def test_dependencies_come_from_requirements_txt(self):
        requires = installed_metadata().get_all("Requires-Dist") or []
        # Optional extras (`service`) carry an `extra == ...` marker; the base
        # install must still be exactly requirements.txt.
        base = [r.strip() for r in requires if "extra ==" not in r]
        self.assertEqual(
            sorted(base),
            sorted(requirement_lines()),
            "Installed dependencies must be exactly requirements.txt, no second list",
        )

    def test_service_extra_declared(self):
        extras = installed_metadata().get_all("Provides-Extra") or []
        self.assertIn("service", extras)
        requires = installed_metadata().get_all("Requires-Dist") or []
        service = [r for r in requires if 'extra == "service"' in r]
        self.assertTrue(any(r.startswith("fastapi") for r in service), service)

    def test_console_script_entry_point(self):
        eps = importlib.metadata.distribution(DIST_NAME).entry_points
        matches = [
            ep for ep in eps
            if ep.group == "console_scripts" and ep.name == "video-subtitles"
        ]
        self.assertEqual(len(matches), 1, "one video-subtitles console script")
        self.assertEqual(matches[0].value, "video_subtitles:main")


class TestConsoleScript(unittest.TestCase):
    """`video-subtitles --help` exits 0 and prints today's parser usage."""

    def _script_path(self):
        # No .resolve(): venv python is a symlink to the system interpreter,
        # and the script lives next to the venv python, not its target.
        candidate = Path(sys.executable).with_name("video-subtitles")
        if candidate.exists():
            return str(candidate)
        found = shutil.which("video-subtitles")
        self.assertIsNotNone(
            found, "video-subtitles script not found; pip install the project first"
        )
        return found

    def test_help_exits_zero_and_matches_parser_usage(self):
        result = subprocess.run(
            [self._script_path(), "--help"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        import video_subtitles

        expected_usage = video_subtitles.build_parser().format_usage()
        self.assertTrue(
            result.stdout.startswith(expected_usage),
            f"--help usage differs from the parser's:\n{result.stdout[:400]}",
        )

    def test_import_from_another_directory(self):
        with tempfile.TemporaryDirectory() as other_dir:
            result = subprocess.run(
                [sys.executable, "-c", "import video_subtitles"],
                cwd=other_dir,
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.assertEqual(result.returncode, 0, result.stderr)


SERVICE_MEMBERS = (
    "service/__init__.py", "service/main.py", "service/limits.py", "service/credentials.py",
    "service/presets.json",  # data file: the service refuses to import without it
    "video_subtitles.py",
)


class TestBuiltArtifactsCarryTheService(unittest.TestCase):
    """`uvicorn service.main:app` must work from the wheel and the sdist, not only a checkout."""

    @classmethod
    def setUpClass(cls):
        import tarfile
        import zipfile

        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        src = tmp / "src"
        shutil.copytree(
            REPO_ROOT, src,
            ignore=shutil.ignore_patterns(".git", ".paperclip", "__pycache__", ".venv", "*.egg-info",
                                          "build", "dist", ".pytest_cache", ".ruff_cache", ".env"),
        )
        out = tmp / "dist"
        result = subprocess.run(
            [sys.executable, "-m", "build", "--outdir", str(out), str(src)],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            raise AssertionError(f"python -m build failed:\n{result.stdout}\n{result.stderr}")
        (wheel,) = out.glob("*.whl")
        (sdist,) = out.glob("*.tar.gz")
        with zipfile.ZipFile(wheel) as z:
            cls.wheel_members = set(z.namelist())
        with tarfile.open(sdist) as t:
            cls.sdist_members = {m.split("/", 1)[1] for m in t.getnames() if "/" in m}

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_wheel_has_service_package(self):
        for member in SERVICE_MEMBERS:
            self.assertIn(member, self.wheel_members)

    def test_sdist_has_service_package(self):
        for member in SERVICE_MEMBERS:
            self.assertIn(member, self.sdist_members)


@unittest.skipIf(tomllib is None, "tomllib needs Python 3.11+; metadata tests cover 3.9")
class TestPyprojectShape(unittest.TestCase):
    """pyproject.toml declares the single-module layout and dynamic deps."""

    @classmethod
    def setUpClass(cls):
        if not PYPROJECT.exists():
            raise AssertionError("pyproject.toml is missing")
        cls.config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))

    def test_project_metadata(self):
        project = self.config["project"]
        self.assertEqual(project["name"], DIST_NAME)
        self.assertEqual(project["version"], "0.2.0")
        self.assertEqual(project["requires-python"], ">=3.9")
        self.assertEqual(project["license"], "MIT")

    def test_py_modules(self):
        self.assertEqual(
            self.config["tool"]["setuptools"]["py-modules"], ["video_subtitles"]
        )

    def test_dependencies_are_dynamic_from_requirements_file(self):
        project = self.config["project"]
        self.assertNotIn(
            "dependencies", project, "no static dependencies list alongside the dynamic one"
        )
        self.assertIn("dependencies", project.get("dynamic", []))
        dynamic = self.config["tool"]["setuptools"]["dynamic"]
        self.assertEqual(dynamic["dependencies"], {"file": ["requirements.txt"]})

    def test_console_script_declared(self):
        self.assertEqual(
            self.config["project"]["scripts"],
            {"video-subtitles": "video_subtitles:main"},
        )


if __name__ == "__main__":
    unittest.main()
