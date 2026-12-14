from pathlib import Path
import shutil
import subprocess
import sys

from fastapi.testclient import TestClient

import video_subtitles_service.main as main


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_index_and_api_routes_share_one_app():
    with TestClient(main.app) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert index.content == (REPO_ROOT / "web" / "index.html").read_bytes()
        assert index.headers["content-type"].startswith("text/html")

        presets = client.get("/v1/presets")
        assert presets.status_code == 200
        assert "presets" in presets.json()

        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}


def test_service_imports_without_checkout_web_directory(tmp_path):
    package_root = tmp_path / "installed"
    package_root.mkdir()
    shutil.copytree(
        REPO_ROOT / "video_subtitles_service",
        package_root / "video_subtitles_service",
        ignore=shutil.ignore_patterns("tests", "__pycache__"),
    )
    shutil.copy2(REPO_ROOT / "video_subtitles.py", package_root / "video_subtitles.py")

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from fastapi.testclient import TestClient\n"
            "from video_subtitles_service.main import app\n"
            "response = TestClient(app).get('/healthz')\n"
            "assert response.status_code == 200, response.text\n",
        ],
        cwd=package_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_web_root_can_be_set_without_the_checkout_layout(tmp_path):
    package_root = tmp_path / "installed"
    package_root.mkdir()
    shutil.copytree(
        REPO_ROOT / "video_subtitles_service",
        package_root / "video_subtitles_service",
        ignore=shutil.ignore_patterns("tests", "__pycache__"),
    )
    shutil.copy2(REPO_ROOT / "video_subtitles.py", package_root / "video_subtitles.py")
    web = tmp_path / "elsewhere"
    web.mkdir()
    (web / "index.html").write_text("<html>page</html>", encoding="utf-8")
    code = (
        "from fastapi.testclient import TestClient\n"
        "import video_subtitles_service.main as m\n"
        "print(TestClient(m.app).get('/').text)\n"
    )
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "VIDEO_SUBTITLES_WEB_ROOT": str(web)}
    result = subprocess.run([sys.executable, "-c", code], cwd=package_root, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "<html>page</html>" in result.stdout
