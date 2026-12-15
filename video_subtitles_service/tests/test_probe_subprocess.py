"""
video_subtitles_service/tests/test_probe_subprocess.py - subprocess and injection audit (epic 05 T3).

Every place the service or the CLI builds an ffmpeg or ffprobe command:

| Call site                                            | Input it passes                          |
|------------------------------------------------------|------------------------------------------|
| video_subtitles.py extract_audio_track               | the video, resolved                      |
| video_subtitles.py _transcribe_clip (voice-clip cut) | the extracted WAV, resolved              |
| video_subtitles.py probe_subtitle_streams            | the video, resolved                      |
| video_subtitles.py embed_subtitles_into_container    | the video and the subtitle, resolved     |
| video_subtitles.py probe_media_duration              | the video, resolved                      |
| video_subtitles_service/limits.py probe_duration     | the upload, resolved                     |
| servers/parakeet/server.py load_audio                | a NamedTemporaryFile path (absolute)     |
| scripts/check_demo.py cut_clip                       | a sample under REPO_ROOT (absolute)      |

Each command is an argument list, never a shell string, and each input is an absolute
path, so a name that starts with `-` can never be read as an option. Every call site runs
here against fake ffmpeg and ffprobe binaries that record their argv; the fakes come
first on PATH, so the real ones (CI has them) are never needed, and every subprocess.run
call is checked to be a list without shell=True. servers/parakeet imports torch, NeMo and
soundfile at load time, so it runs with stand-ins for those three.

The service routes are walked too: no route may take a command, a path or a URL, and
the only request fields that exist (`language`, `translate_to`) never reach a command.
"""

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles

import video_subtitles as vs
import video_subtitles_service.limits as limits
import video_subtitles_service.main as main

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMAND_SOURCES = [
    REPO_ROOT / "video_subtitles.py",
    REPO_ROOT / "video_subtitles_service" / "limits.py",
    REPO_ROOT / "servers" / "parakeet" / "server.py",
    REPO_ROOT / "scripts" / "check_demo.py",
]
SERVICE_DIR = REPO_ROOT / "video_subtitles_service"

# The two hostile names from the task: an option-looking name and a shell-looking one.
HOSTILE_NAMES = ["-i evil.wav", "a;touch x.wav"]

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg and ffprobe are required")

VISITOR = {"X-Model-Key": "visitor-key", "X-Model-Preset": "openai"}

# A fake ffmpeg / ffprobe: records its argv, refuses an input that is not an existing
# file (as the real tools do), prints a duration or an empty stream list, and writes
# a small file at ffmpeg's output path (the last argument).
FAKE_TOOL = """\
import json, os, sys
argv = sys.argv[1:]
tool = os.path.basename(sys.argv[0])
with open(os.environ["FAKE_FF_LOG"], "a") as log:
    log.write(json.dumps([tool] + argv) + "\\n")
inputs = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "-i"] if tool == "ffmpeg" else argv[-1:]
for name in inputs:
    if name.startswith("-") or not os.path.isfile(name):
        sys.stderr.write(name + ": No such file or directory\\n")
        sys.exit(1)
if tool == "ffprobe":
    print('{"streams": []}' if "-select_streams" in argv else "12.5")
else:
    with open(argv[-1], "wb") as out:
        out.write(b"RIFF fake audio")
"""


class FakeTools:
    def __init__(self, work: Path, log: Path):
        self.work = work
        self.log = log

    def calls(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def side_effects(self):
        """Files the shell would have made from `a;touch x.wav`."""
        return sorted(p.name for p in self.work.iterdir() if p.name in ("x", "x.wav"))


@pytest.fixture
def fake_ff(tmp_path, monkeypatch):
    """Fake ffmpeg and ffprobe first on PATH; cwd is an empty work dir; every
    subprocess.run call must be an argument list without shell=True."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("ffmpeg", "ffprobe"):
        exe = bin_dir / tool
        exe.write_text(f"#!{sys.executable}\n{FAKE_TOOL}")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "calls.jsonl"
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_FF_LOG", str(log))
    monkeypatch.chdir(work)

    real_run = subprocess.run

    def checked_run(args, *a, **kw):
        assert isinstance(args, list), f"shell string passed to subprocess.run: {args!r}"
        assert not kw.get("shell"), "subprocess.run called with shell=True"
        return real_run(args, *a, **kw)

    monkeypatch.setattr(subprocess, "run", checked_run)
    return FakeTools(work, log)


def hostile_file(name: str) -> Path:
    """The file in the current (work) dir, named relatively: the riskiest form."""
    Path(name).write_bytes(b"RIFF not really audio")
    return Path(name)


def assert_safe(fake: FakeTools, name: str, tools=("ffmpeg", "ffprobe")):
    calls = [c for c in fake.calls() if c[0] in tools]
    assert calls, "the tool was never run"
    absolute = str((fake.work / name).resolve())
    for call in calls:
        assert name not in call, f"bare name reached argv: {call}"
        assert not any(a.startswith("-i ") or a.startswith("a;") for a in call), call
    assert any(absolute in call for call in calls), f"{absolute} missing from {calls}"
    assert fake.side_effects() == []


# ----------------------------------------------------------------------
# CLI call sites (video_subtitles.py)
# ----------------------------------------------------------------------

@pytest.mark.parametrize("name", HOSTILE_NAMES)
def test_extract_audio_track_hostile_name(fake_ff, name):
    video = hostile_file(name)
    with vs.extract_audio_track(video) as wav:
        assert wav.is_absolute()
    assert_safe(fake_ff, name)


@pytest.mark.parametrize("name", HOSTILE_NAMES)
def test_voice_clip_cut_hostile_name(fake_ff, monkeypatch, name):
    wav = hostile_file(name)
    monkeypatch.setattr(vs, "request_remote_inference", lambda **kw: {"segments": []})
    assert vs._transcribe_clip(wav, 1.0, 2.0, api_url="http://stt.test/v1") == []
    assert_safe(fake_ff, name)


@pytest.mark.parametrize("name", HOSTILE_NAMES)
def test_probe_subtitle_streams_hostile_name(fake_ff, name):
    video = hostile_file(name)
    assert vs.probe_subtitle_streams(video) == []
    assert_safe(fake_ff, name)


@pytest.mark.parametrize("name", HOSTILE_NAMES)
def test_embed_subtitles_hostile_names(fake_ff, name):
    video = hostile_file(name)
    subtitle = Path("-map 0 " + name + ".srt")
    subtitle.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n")
    out = vs.embed_subtitles_into_container(video, subtitle, output_path=Path("-y out.mkv"))
    assert out == Path("-y out.mkv") and out.is_file()
    assert_safe(fake_ff, name)
    call = fake_ff.calls()[0]
    assert str(subtitle.resolve()) in call
    assert all(not a.startswith("-y out") and not a.startswith(".-y") for a in call[1:]), call


@pytest.mark.parametrize("name", HOSTILE_NAMES)
def test_probe_media_duration_hostile_name(fake_ff, name):
    video = hostile_file(name)
    assert vs.probe_media_duration(video) == 12.5
    assert_safe(fake_ff, name)


# ----------------------------------------------------------------------
# Service call site (video_subtitles_service/limits.py)
# ----------------------------------------------------------------------

@pytest.mark.parametrize("name", HOSTILE_NAMES)
def test_limits_probe_duration_hostile_name(fake_ff, name):
    upload = hostile_file(name)
    assert limits.probe_duration(upload) == 12.5
    assert_safe(fake_ff, name)


def post_upload(monkeypatch, tmp_path, name, fields):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    monkeypatch.setenv(main.TMPDIR_ENV, str(jobs))
    monkeypatch.setattr(main, "run_job", lambda job: {"duration": round(job.duration, 3)})
    with TestClient(main.app, raise_server_exceptions=False) as client:
        return client.post(
            "/v1/subtitles",
            files={"audio": (name, b"RIFF not really audio", "audio/wav")},
            data=fields,
            headers=VISITOR,
        )


@pytest.mark.parametrize("name", HOSTILE_NAMES)
def test_upload_with_hostile_name_never_reaches_a_command(fake_ff, monkeypatch, tmp_path, name):
    """The client's filename is request data; it may not appear in any ffmpeg or
    ffprobe argv (the upload is saved as `upload.wav`)."""
    r = post_upload(monkeypatch, tmp_path, name, {"language": "en", "translate_to": "es"})
    assert r.status_code == 200, r.text
    calls = fake_ff.calls()
    assert {c[0] for c in calls} == {"ffprobe", "ffmpeg"}
    for call in calls:
        for arg in call:
            assert "evil" not in arg and "touch" not in arg, call
    assert fake_ff.side_effects() == []


@pytest.mark.parametrize("field,value", [("language", "-f lavfi;touch x"), ("translate_to", "$(touch x)")])
@pytest.mark.parametrize("name", HOSTILE_NAMES)
def test_upload_with_hostile_fields_is_refused_before_any_command(fake_ff, monkeypatch, tmp_path, name, field, value):
    """`language` and `translate_to` are checked against the known codes at intake, so
    a hostile value is refused before ffprobe or ffmpeg runs at all."""
    r = post_upload(monkeypatch, tmp_path, name, {field: value})
    assert r.status_code == 400, r.text
    assert r.json()["error"] == "unsupported_language"
    assert fake_ff.calls() == []
    assert fake_ff.side_effects() == []


# ----------------------------------------------------------------------
# scripts/check_demo.py cut_clip: read; its sample comes from REPO_ROOT, so absolute
# ----------------------------------------------------------------------

def _load_check_demo():
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_demo_t3", REPO_ROOT / "scripts" / "check_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["-i evil.webm", "a;touch x.webm"])
def test_check_demo_cut_clip_hostile_sample(fake_ff, tmp_path, name):
    check_demo = _load_check_demo()
    samples = fake_ff.work / "samples"
    samples.mkdir()
    (samples / name).write_bytes(b"not really webm")
    sample = check_demo.pick_sample(samples)
    dest = tmp_path / "dest"
    dest.mkdir()
    assert check_demo.cut_clip(sample, dest).is_file()
    call = fake_ff.calls()[0]
    assert str(samples / name) in call and name not in call
    assert fake_ff.side_effects() == []


# ----------------------------------------------------------------------
# With the real tools (CI): the hostile names are processed, nothing else happens
# ----------------------------------------------------------------------

@needs_ffmpeg
@pytest.mark.parametrize("name", HOSTILE_NAMES)
def test_real_tools_process_hostile_names(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    subprocess.run(
        ["ffmpeg", "-y", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono",
         "-t", "1", "-c:a", "pcm_u8", str((tmp_path / name).resolve())],
        check=True,
    )
    video = Path(name)
    assert vs.probe_media_duration(video) == pytest.approx(1.0, abs=0.1)
    assert limits.probe_duration(video) == pytest.approx(1.0, abs=0.1)
    with vs.extract_audio_track(video) as wav:
        assert wav.stat().st_size > 0
    assert sorted(p.name for p in tmp_path.iterdir()) == [name]


# ----------------------------------------------------------------------
# servers/parakeet load_audio: run with torch, NeMo and soundfile stubbed out
# ----------------------------------------------------------------------

def _load_parakeet_server(monkeypatch):
    """servers/parakeet/server.py with stand-ins for the GPU libraries it imports at load time."""
    import importlib.util
    import types
    from unittest import mock

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.inference_mode = mock.MagicMock()
    asr = types.ModuleType("nemo.collections.asr")
    asr.models = types.SimpleNamespace(ASRModel=mock.MagicMock())
    nemo = types.ModuleType("nemo")
    collections = types.ModuleType("nemo.collections")
    nemo.collections, collections.asr = collections, asr
    for name, module in (("torch", torch), ("soundfile", types.ModuleType("soundfile")), ("nemo", nemo),
                         ("nemo.collections", collections), ("nemo.collections.asr", asr)):
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("parakeet_server_t3", REPO_ROOT / "servers" / "parakeet" / "server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", HOSTILE_NAMES)
def test_parakeet_decodes_a_temp_file_never_the_client_name(fake_ff, monkeypatch, name):
    """The upload is saved to a NamedTemporaryFile and only that absolute path reaches ffmpeg."""
    server = _load_parakeet_server(monkeypatch)
    with TestClient(server.app) as client:
        r = client.post("/v1/audio/transcriptions", files={"file": (name, b"RIFF not really audio", "audio/wav")},
                        data={"response_format": "verbose_json"})
    assert r.status_code == 200, r.text
    assert r.json()["segments"] == []  # the fake ffmpeg decodes to no samples
    calls = fake_ff.calls()
    assert [c[0] for c in calls] == ["ffmpeg"]
    source = calls[0][calls[0].index("-i") + 1]
    assert Path(source).is_absolute() and Path(source).parent == Path(tempfile.gettempdir())
    for arg in calls[0]:
        assert "evil" not in arg and "touch" not in arg, calls[0]
    assert fake_ff.side_effects() == []


def test_the_service_package_starts_only_the_duration_probe(fake_ff, monkeypatch, tmp_path):
    """A full upload runs ffprobe from limits.probe_duration and ffmpeg from the CLI's
    extract_audio_track; no other module of the service package starts a command."""
    callers = []
    checked_run, real_popen = subprocess.run, subprocess.Popen

    def recording_run(args, *a, **kw):
        callers.append((sys._getframe(1).f_globals["__name__"], Path(args[0]).name))
        return checked_run(args, *a, **kw)

    class RecordingPopen(real_popen):
        def __init__(self, args, *a, **kw):
            caller = sys._getframe(1).f_globals["__name__"]
            if caller != "subprocess":  # subprocess.run starts its own Popen
                callers.append((caller, Path(args[0]).name))
            super().__init__(args, *a, **kw)

    monkeypatch.setattr(subprocess, "run", recording_run)
    monkeypatch.setattr(subprocess, "Popen", RecordingPopen)
    r = post_upload(monkeypatch, tmp_path, "talk.wav", {"language": "en", "translate_to": "es"})
    assert r.status_code == 200, r.text
    service = sorted({c for c in callers if c[0].startswith("video_subtitles_service")})
    assert service == [("video_subtitles_service.limits", "ffprobe")]
    assert ("video_subtitles", "ffmpeg") in callers


# ----------------------------------------------------------------------
# Route walk: no route takes a command, a path or a URL
# ----------------------------------------------------------------------

FORBIDDEN_FIELD = re.compile(
    r"(^|_)(cmd|command|commands|args?|argv|exec|shell|script|path|paths|file_?path|filename|dir|"
    r"directory|url|urls|uri|href|link|host|endpoint|base_?url)($|_)"
)
EXPECTED_ROUTES = {("/healthz", "GET"), ("/v1/presets", "GET"), ("/v1/subtitles", "POST")}


def _params(dependant):
    """Every parameter of a route and of its dependencies, at any depth."""
    yield from (dependant.path_params + dependant.query_params + dependant.header_params
                + dependant.cookie_params + dependant.body_params)
    for sub in dependant.dependencies:
        yield from _params(sub)


def route_fields(app: FastAPI):
    """(route path, field name) for every parameter and declared body property of every API route."""
    openapi = app.openapi()
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        for p in _params(route.dependant):
            yield route.path, p.alias or p.name
            yield route.path, p.name
        for op in openapi["paths"].get(route.path, {}).values():
            content = (op.get("requestBody") or {}).get("content", {})
            for media in content.values():
                schema = media.get("schema", {})
                if "$ref" in schema:
                    schema = openapi["components"]["schemas"][schema["$ref"].rsplit("/", 1)[-1]]
                for prop in schema.get("properties", {}):
                    yield route.path, prop


def forbidden_fields(app: FastAPI):
    return sorted({(path, name) for path, name in route_fields(app)
                   if FORBIDDEN_FIELD.search(name.lower().replace("-", "_"))})


def test_route_walk_finds_no_command_path_or_url_field():
    assert forbidden_fields(main.app) == []


def test_route_walk_catches_a_command_path_or_url_field():
    """The walk itself must flag such a route (and pass the real ones above)."""
    from pydantic import BaseModel

    class Run(BaseModel):
        command: str
        args: list

    bad = FastAPI()

    @bad.get("/fetch")
    def fetch(url: str, out_path: str = ""):
        return {}

    @bad.post("/run")
    def run(body: Run):
        return {}

    @bad.get("/files/{file_path:path}")
    def files(file_path: str):
        return {}

    assert forbidden_fields(bad) == [
        ("/fetch", "out_path"), ("/fetch", "url"), ("/files/{file_path:path}", "file_path"),
        ("/run", "args"), ("/run", "command"),
    ]


def test_service_has_only_the_known_routes():
    """A new route must come through this audit: /healthz, /v1/presets, /v1/subtitles,
    FastAPI's own docs, and the static web mount."""
    api = {(r.path, m) for r in main.app.routes if isinstance(r, APIRoute) for m in r.methods}
    assert api == EXPECTED_ROUTES
    docs = {r.path for r in main.app.routes if not isinstance(r, (APIRoute, Mount))}
    assert docs <= {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
    mounts = [r for r in main.app.routes if isinstance(r, Mount)]
    assert all(m.path == "" and isinstance(m.app, StaticFiles) for m in mounts)


class RecordingFields(dict):
    """The multipart fields of a job, noting every key the job reads."""

    def __init__(self, fields):
        super().__init__(fields)
        self.read = set()

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)


def test_subtitles_reads_only_declared_form_fields(fake_ff, monkeypatch, tmp_path):
    """The job reads exactly the declared multipart fields, so the walk above sees them all;
    undeclared fields a client sends are carried but never read."""
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    monkeypatch.setenv(main.TMPDIR_ENV, str(jobs))
    real_run_job, seen = main.run_job, []

    def recording_run_job(job):
        job.fields = RecordingFields(job.fields)
        seen.append(job.fields)
        return real_run_job(job)

    monkeypatch.setattr(main, "run_job", recording_run_job)
    monkeypatch.setattr(main, "build_cues", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stt down")))
    sent = {"language": "en", "translate_to": "es", "command": "touch x", "model": "large", "path": "/etc/passwd"}
    with TestClient(main.app, raise_server_exceptions=False) as client:
        client.post("/v1/subtitles", files={"audio": ("talk.wav", b"RIFF not really audio", "audio/wav")},
                    data=sent, headers=VISITOR)
    [fields] = seen
    assert set(fields) == set(sent)
    declared = set(main.REQUEST_BODY["content"]["multipart/form-data"]["schema"]["properties"])
    assert fields.read == {"language", "translate_to"}
    assert fields.read <= declared
    assert fake_ff.side_effects() == []
