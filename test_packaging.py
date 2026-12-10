"""
test_packaging.py - Packaging tests for pyproject.toml (epic 01 T2).

Run these after installing the project (`uv sync`).
The metadata tests read the installed distribution, so they check what the
build backend actually produced from pyproject.toml, not just the file text.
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
try:
    import tomli
except ModuleNotFoundError:  # only the dev group installs it
    tomli = None

REPO_ROOT = Path(__file__).resolve().parent
PYPROJECT = REPO_ROOT / "pyproject.toml"
DIST_NAME = "video-subtitles"


def declared_dependencies():
    """[project].dependencies from pyproject.toml, in file order."""
    toml = tomllib or tomli
    if toml is None:
        raise AssertionError("tomli is missing on Python < 3.11; run `uv sync` first")
    return toml.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["dependencies"]


def normalized(requirement):
    """The requirement in canonical form: setuptools rewrites specifier
    order in the built metadata (``av>=11,<19`` becomes ``av<19,>=11``), so
    an exact string comparison would false-fail on an order-only change."""
    from packaging.requirements import Requirement

    return str(Requirement(requirement))


def installed_metadata():
    try:
        return importlib.metadata.metadata(DIST_NAME)
    except importlib.metadata.PackageNotFoundError:
        raise AssertionError(
            f"Distribution '{DIST_NAME}' is not installed. "
            "Run `uv sync` before these tests."
        )


class TestInstalledDistribution(unittest.TestCase):
    """The installed package must carry the metadata the epic asks for."""

    def test_version_is_0_3_0(self):
        self.assertEqual(installed_metadata()["Version"], "0.4.0")

    def test_requires_python(self):
        from packaging.specifiers import SpecifierSet
        self.assertEqual(SpecifierSet(installed_metadata()["Requires-Python"]), SpecifierSet(">=3.9,<3.14"))

    def test_license_is_mit(self):
        md = installed_metadata()
        # SPDX expression (setuptools>=77) lands in License-Expression;
        # the older table form lands in License. Either must say MIT.
        self.assertEqual(md.get("License-Expression") or md.get("License"), "MIT")

    def test_dependencies_come_from_pyproject(self):
        requires = installed_metadata().get_all("Requires-Dist") or []
        # Optional extras (`service`) carry an `extra == ...` marker; the base
        # install must still be exactly [project].dependencies.
        base = [r.strip() for r in requires if "extra ==" not in r]
        self.assertEqual(
            sorted(normalized(r) for r in base),
            sorted(normalized(r) for r in declared_dependencies()),
            "Installed dependencies must be exactly [project].dependencies, no second list",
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
            found, "video-subtitles script not found; run `uv sync` first"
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
        self.assertTrue(result.stdout.startswith("usage: video-subtitles "), result.stdout[:200])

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
    "video_subtitles_service/__init__.py", "video_subtitles_service/main.py", "video_subtitles_service/limits.py", "video_subtitles_service/credentials.py",
    "video_subtitles_service/presets.json",  # data file: the service refuses to import without it
    "video_subtitles.py",
)


class TestBuiltArtifactsCarryTheService(unittest.TestCase):
    """`uvicorn video_subtitles_service.main:app` must work from the wheel and the sdist, not only a checkout."""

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
    """pyproject.toml declares the single-module layout and static deps."""

    @classmethod
    def setUpClass(cls):
        if not PYPROJECT.exists():
            raise AssertionError("pyproject.toml is missing")
        cls.config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))

    def test_project_metadata(self):
        project = self.config["project"]
        self.assertEqual(project["name"], DIST_NAME)
        self.assertEqual(project["version"], "0.4.0")
        self.assertEqual(project["requires-python"], ">=3.9,<3.14")
        self.assertEqual(project["license"], "MIT")

    def test_py_modules(self):
        self.assertEqual(
            self.config["tool"]["setuptools"]["py-modules"], ["video_subtitles"]
        )

    def test_dependencies_are_static(self):
        # requirements.txt was folded in (review follow-up): no second dependency list.
        project = self.config["project"]
        self.assertIn("dependencies", project)
        self.assertNotIn("dependencies", project.get("dynamic", []))
        self.assertNotIn("dynamic", self.config["tool"]["setuptools"])
        self.assertFalse((REPO_ROOT / "requirements.txt").exists())

    def test_console_script_declared(self):
        self.assertEqual(
            self.config["project"]["scripts"],
            {"video-subtitles": "video_subtitles:main"},
        )


if __name__ == "__main__":
    unittest.main()
