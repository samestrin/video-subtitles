"""
video_subtitles_service/tests/test_main.py - service skeleton tests (epic 02 T2).

Covers the upload intake of POST /v1/subtitles: the streaming size cap, the
ffprobe duration cap, the request-scoped temp dir and the catch-all error
handler. Audio fixtures are made with ffmpeg (CI installs it).
"""

import asyncio
import json
import shutil
import subprocess
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import video_subtitles_service.limits as limits
import video_subtitles_service.main as main
from video_subtitles_service.limits import (
    AUDIO_SIZE_CAP,
    BODY_SIZE_CAP,
    DEMO_DURATION_CAP,
    VISITOR_DURATION_CAP,
)

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg and ffprobe are required")

DEMO = {"X-Demo-Code": "demo-code"}
VISITOR = {"X-Model-Key": "visitor-key", "X-Model-Preset": "openai"}
# Raw ASGI header form of VISITOR: /v1/subtitles refuses a request without credentials (T3).
VISITOR_RAW = {k.lower(): v for k, v in VISITOR.items()}
GENERIC_500 = "Something went wrong on our side. Please try again."


def test_limit_error_in_a_route_is_its_fixed_code_and_body(client, job_root):
    """No audio part: the LimitError raised inside the route is the documented JSON, not a 500."""
    r = client.post("/v1/subtitles", files={"other": ("x.txt", b"x")}, headers=VISITOR)
    assert r.status_code == 422
    assert r.headers["content-type"] == "application/json"
    assert r.json() == {
        "error": "missing_audio",
        "message": "Send the audio as a multipart file field named audio.",
    }
    assert all_files(job_root) == []


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

@pytest.fixture
def job_root(tmp_path, monkeypatch):
    """Every request temp dir is created under this directory."""
    root = tmp_path / "jobs"
    root.mkdir()
    monkeypatch.setenv(main.TMPDIR_ENV, str(root))
    return root


@pytest.fixture(autouse=True)
def intake_only(monkeypatch):
    """These tests cover the intake; the real job (T4) would call the preset's
    STT provider over the network, so it is replaced by T2's placeholder.
    video_subtitles_service/tests/test_subtitles.py runs the real job against a fake server."""
    monkeypatch.setattr(main, "run_job", lambda job: {"duration": round(job.duration, 3)})


@pytest.fixture
def client(job_root):
    with TestClient(main.app, raise_server_exceptions=False) as c:
        yield c


def make_tone(path: Path, seconds: float) -> Path:
    """Write a silent mono 8 kHz file; the codec follows the suffix."""
    codec = {".wav": ["-c:a", "pcm_u8"], ".flac": ["-c:a", "flac"], ".mp3": ["-c:a", "libmp3lame", "-b:a", "8k"]}
    subprocess.run(
        ["ffmpeg", "-y", "-nostdin", "-v", "error", "-f", "lavfi",
         "-i", "anullsrc=r=8000:cl=mono", "-t", str(seconds), *codec[path.suffix], str(path)],
        check=True,
    )
    return path


def make_wav_of_size(path: Path, size: int) -> Path:
    """A valid 8-bit mono WAV (200 kHz, so about 125 s) of exactly `size` bytes."""
    frames = size - 44
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(200_000)
        w.writeframes(b"\x80" * frames)
    assert path.stat().st_size == size, path.stat().st_size
    return path


@pytest.fixture(scope="module")
def audio_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("audio")


@pytest.fixture(scope="module")
def short_wav(audio_dir):
    if not HAVE_FFMPEG:
        pytest.skip("ffmpeg and ffprobe are required")
    return make_tone(audio_dir / "short.wav", 2)


def post_audio(client, path: Path, headers=None, name="audio", **data):
    with open(path, "rb") as f:
        return client.post(
            "/v1/subtitles",
            files={name: (path.name, f, "application/octet-stream")},
            data=data or None,
            headers=headers or {},
        )


def all_files(root: Path):
    return sorted(p for p in root.rglob("*"))


# ----------------------------------------------------------------------
# Health
# ----------------------------------------------------------------------

def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


# ----------------------------------------------------------------------
# Size cap: ASGI-level byte counter, never reads the whole body first
# ----------------------------------------------------------------------

def _run_asgi(headers, chunks):
    """Drive the app directly; returns (status, body, chunks pulled)."""
    pulled = 0
    sent = []
    it = iter(chunks)

    async def receive():
        nonlocal pulled
        try:
            chunk = next(it)
        except StopIteration:
            return {"type": "http.request", "body": b"", "more_body": False}
        pulled += 1
        return {"type": "http.request", "body": chunk, "more_body": True}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/subtitles",
        "raw_path": b"/v1/subtitles",
        "query_string": b"",
        "root_path": "",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": ("test", 1),
        "server": ("test", 80),
    }
    asyncio.run(main.app(scope, receive, send))
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, json.loads(body), pulled


def test_content_length_over_cap_rejected_without_reading(job_root):
    def never():
        raise AssertionError("body was read")
        yield  # pragma: no cover

    status, body, pulled = _run_asgi(
        {"content-type": "multipart/form-data; boundary=xyz", "content-length": str(BODY_SIZE_CAP + 1)},
        never(),
    )
    assert status == 413
    assert pulled == 0
    assert "25 MB" in body["message"]
    assert all_files(job_root) == []


def test_streamed_body_over_cap_rejected_before_fully_read(job_root):
    """No Content-Length: the counter stops the upload part-way through."""
    boundary = "xyz"
    head = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"a.wav\"\r\n"
        "Content-Type: audio/wav\r\n\r\n"
    ).encode()
    mb = 1_000_000
    total_chunks = 60  # 60 MB on offer

    def chunks():
        yield head
        for _ in range(total_chunks):
            yield b"\0" * mb

    status, body, pulled = _run_asgi(
        {"content-type": f"multipart/form-data; boundary={boundary}", **VISITOR_RAW}, chunks()
    )
    assert status == 413
    assert "25,000,000 bytes" in body["message"]
    assert pulled <= 1 + 26  # stopped at the cap, not at the end of the body
    assert pulled < 1 + total_chunks
    assert all_files(job_root) == []


def test_body_over_cap_with_audio_under_cap_rejected_by_the_counter(job_root):
    """The byte counter, not the audio-part cap: audio 20 MB, then 8 MB after the closing boundary.

    The multipart parser ignores bytes after the closing boundary, so only the
    ASGI counter can stop this body.
    """
    boundary = "xyz"
    mb = 1_000_000

    def chunks():
        yield (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"a.wav\"\r\n\r\n"
        ).encode()
        for _ in range(20):
            yield b"\0" * mb
        yield f"\r\n--{boundary}--\r\n".encode()
        for _ in range(8):
            yield b"p" * mb

    status, body, pulled = _run_asgi(
        {"content-type": f"multipart/form-data; boundary={boundary}", **VISITOR_RAW}, chunks()
    )
    assert status == 413
    assert body["error"] == "audio_too_large"
    assert pulled < 1 + 20 + 1 + 8  # stopped before the end of the body
    assert all_files(job_root) == []


def test_counter_middleware_alone_stops_a_reader(job_root):
    """BodySizeLimitMiddleware on its own, in front of an app that reads everything."""
    reads = []

    async def reader(scope, receive, send):
        while True:
            message = await receive()
            reads.append(len(message.get("body", b"")))
            if not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"read it all"})

    guarded = limits.BodySizeLimitMiddleware(reader, max_body=10)
    chunks = iter([b"12345", b"67890", b"X", b"never"])

    async def receive():
        try:
            return {"type": "http.request", "body": next(chunks), "more_body": True}
        except StopIteration:
            return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):  # pragma: no cover - the counter raises first
        raise AssertionError("the guarded app finished reading")

    with pytest.raises(limits.LimitError) as info:
        asyncio.run(guarded({"type": "http", "headers": []}, receive, send))
    assert info.value.status == 413
    assert reads == [5, 5]  # the 11th byte raised before the app saw it
    assert next(chunks) == b"never"


def test_lying_content_length_still_counted(job_root):
    """A small Content-Length does not let a large body through."""
    boundary = "xyz"
    head = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"a.wav\"\r\n\r\n"
    ).encode()

    def chunks():
        yield head
        for _ in range(40):
            yield b"a" * 1_000_000

    status, body, pulled = _run_asgi(
        {"content-type": f"multipart/form-data; boundary={boundary}", "content-length": "100", **VISITOR_RAW},
        chunks(),
    )
    assert status == 413
    assert body["error"] == "audio_too_large"
    assert pulled <= 1 + 26
    assert all_files(job_root) == []


def test_truncated_multipart_is_400(client, job_root):
    body = b'--zz\r\nContent-Disposition: form-data; name="audio"; filename="a.wav"\r\n\r\npartial audio'
    r = client.post(
        "/v1/subtitles", content=body, headers={"content-type": "multipart/form-data; boundary=zz", **VISITOR}
    )
    assert r.status_code == 400
    assert r.json()["error"] == "bad_request"
    assert all_files(job_root) == []


def test_bad_content_length_is_400(job_root):
    status, body, _ = _run_asgi({"content-type": "multipart/form-data; boundary=x", "content-length": "lots"}, iter(()))
    assert status == 400
    assert body["error"] == "bad_request"


@needs_ffmpeg
def test_audio_part_just_under_cap_accepted(client, job_root, audio_dir):
    path = make_wav_of_size(audio_dir / "under.wav", AUDIO_SIZE_CAP - 1)
    assert path.stat().st_size == 24_999_999
    r = post_audio(client, path, VISITOR)
    assert r.status_code == 200, r.text
    assert all_files(job_root) == []


def test_audio_part_just_over_cap_is_plain_413(client, job_root, audio_dir):
    path = audio_dir / "over.bin"
    path.write_bytes(b"\0" * (AUDIO_SIZE_CAP + 1))
    assert path.stat().st_size == 25_000_001
    r = post_audio(client, path, VISITOR)
    assert r.status_code == 413
    assert r.json()["error"] == "audio_too_large"
    assert "25 MB" in r.json()["message"] and "25,000,000 bytes" in r.json()["message"]
    assert all_files(job_root) == []


# ----------------------------------------------------------------------
# Duration cap read with ffprobe, for any format
# ----------------------------------------------------------------------

@needs_ffmpeg
@pytest.mark.parametrize("suffix", [".wav", ".flac", ".mp3"])
def test_demo_code_over_180_s_is_422(client, job_root, audio_dir, suffix):
    path = make_tone(audio_dir / f"long181{suffix}", 181)
    r = post_audio(client, path, DEMO)
    assert r.status_code == 422, r.text
    assert r.json()["error"] == "audio_too_long"
    assert f"{int(DEMO_DURATION_CAP)} s" in r.json()["message"]
    assert all_files(job_root) == []


@needs_ffmpeg
@pytest.mark.parametrize("suffix", [".wav", ".flac", ".mp3"])
def test_visitor_key_899_s_accepted(client, job_root, audio_dir, suffix):
    path = make_tone(audio_dir / f"long899{suffix}", 899)
    r = post_audio(client, path, VISITOR)
    assert r.status_code == 200, r.text
    assert 898 < r.json()["duration"] <= VISITOR_DURATION_CAP
    assert all_files(job_root) == []


@needs_ffmpeg
def test_visitor_key_over_900_s_is_422(client, audio_dir):
    path = make_tone(audio_dir / "long901.flac", 901)
    r = post_audio(client, path, VISITOR)
    assert r.status_code == 422
    assert "900 s" in r.json()["message"]


@needs_ffmpeg
def test_no_credentials_is_refused_before_the_duration_check(client, job_root, audio_dir):
    """T2 gave a request without credentials the demo cap; since T3 it is a 401 before any read."""
    path = make_tone(audio_dir / "long181.flac", 181)
    r = post_audio(client, path)
    assert r.status_code == 401
    assert r.json()["error"] == "missing_credentials"
    assert all_files(job_root) == []


@needs_ffmpeg
def test_unreadable_audio_is_422(client, job_root, audio_dir):
    path = audio_dir / "junk.mp3"
    path.write_bytes(b"not audio at all" * 100)
    r = post_audio(client, path, VISITOR)
    assert r.status_code == 422
    assert r.json()["error"] == "audio_unreadable"
    assert all_files(job_root) == []


def test_ffprobe_timeout_is_unreadable(monkeypatch, tmp_path):
    def slow(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], limits.FFPROBE_TIMEOUT)

    monkeypatch.setattr(limits.subprocess, "run", slow)
    monkeypatch.setattr(limits.shutil, "which", lambda name: "/usr/bin/ffprobe")
    with pytest.raises(limits.LimitError) as info:
        limits.probe_duration(tmp_path / "a.wav")
    assert info.value.code == "audio_unreadable"


def test_missing_ffprobe_is_a_server_error(client, job_root, monkeypatch):
    monkeypatch.setattr(limits.shutil, "which", lambda name: None)
    r = client.post("/v1/subtitles", files={"audio": ("a.wav", b"abc")}, headers=VISITOR)
    assert r.status_code == 500
    assert r.json()["message"] == GENERIC_500
    assert all_files(job_root) == []


# ----------------------------------------------------------------------
# Form shape
# ----------------------------------------------------------------------

def test_missing_audio_part_is_422(client, job_root):
    r = client.post("/v1/subtitles", data={"language": "en"}, files={"other": ("x.txt", b"x")}, headers=VISITOR)
    assert r.status_code == 422
    assert r.json()["error"] == "missing_audio"
    assert all_files(job_root) == []


def test_not_multipart_is_400(client, job_root):
    r = client.post("/v1/subtitles", content=b"{}", headers={"content-type": "application/json", **VISITOR})
    assert r.status_code == 400
    assert r.json()["error"] == "bad_request"
    assert all_files(job_root) == []


def test_malformed_multipart_is_400(client, job_root):
    r = client.post(
        "/v1/subtitles",
        content=b"garbage without boundary lines",
        headers={"content-type": "multipart/form-data; boundary=zz", **VISITOR},
    )
    assert r.status_code == 400
    assert all_files(job_root) == []


def test_two_audio_parts_is_400(client, job_root):
    r = client.post(
        "/v1/subtitles",
        files=[("audio", ("a.wav", b"1")), ("audio", ("b.wav", b"2"))],
        headers=VISITOR,
    )
    assert r.status_code == 400
    assert all_files(job_root) == []


def test_oversize_text_field_is_400(client, job_root):
    r = client.post(
        "/v1/subtitles", data={"language": "x" * 5000}, files={"audio": ("a.wav", b"1")}, headers=VISITOR
    )
    assert r.status_code == 400
    assert all_files(job_root) == []


@needs_ffmpeg
def test_job_receives_upload_fields_and_wav(client, job_root, short_wav, monkeypatch):
    seen = {}

    def spy(job):
        seen["job"] = job
        seen["listing"] = sorted(p.name for p in job.audio_path.parent.iterdir())
        seen["wav_ok"] = job.wav_path.is_file() and job.wav_path.parent == job.audio_path.parent
        with wave.open(str(job.wav_path)) as w:
            seen["wav_fmt"] = (w.getnchannels(), w.getframerate(), w.getsampwidth())
        return {"duration": job.duration}

    monkeypatch.setattr(main, "run_job", spy)
    r = post_audio(client, short_wav, VISITOR, language="en", translate_to="es")
    assert r.status_code == 200, r.text
    job = seen["job"]
    assert job.fields == {"language": "en", "translate_to": "es"}
    assert job.filename == "short.wav"
    assert job.audio_path.suffix == ".wav"
    assert job.duration_cap == VISITOR_DURATION_CAP
    # The upload and the voice-detection WAV both live in the request temp dir.
    assert len(seen["listing"]) == 2
    assert seen["wav_ok"]
    assert seen["wav_fmt"] == (1, 16000, 2)
    assert all_files(job_root) == []


def test_upload_filename_never_used_as_a_path(client, job_root, monkeypatch):
    monkeypatch.setattr(main, "probe_duration", lambda p: 1.0)
    seen = {}

    def spy(job):
        seen["path"] = job.audio_path
        return {"duration": 1.0}

    monkeypatch.setattr(main, "prepare_wav", lambda stack, job_dir, path: path)
    monkeypatch.setattr(main, "run_job", spy)
    # A `..` name is refused at the intake (test_probe_inputs.py); a plain directory path is not.
    r = client.post("/v1/subtitles", files={"audio": ("evil dir/evil name.$$$", b"abc")}, headers=VISITOR)
    assert r.status_code == 200, r.text
    assert seen["path"].name == "upload"
    assert seen["path"].parent.parent == job_root


# ----------------------------------------------------------------------
# Catch-all error handler and temp-dir cleanup
# ----------------------------------------------------------------------

@needs_ffmpeg
def test_unexpected_exception_returns_fixed_wording(client, job_root, short_wav, monkeypatch):
    secret = "sk-planted-secret /etc/passwd Traceback"
    listing = []

    def boom(job):
        listing.extend(all_files(job_root))
        raise ValueError(secret)

    monkeypatch.setattr(main, "run_job", boom)
    r = post_audio(client, short_wav, VISITOR)
    assert r.status_code == 500
    assert r.json() == {"error": "internal_error", "message": GENERIC_500}
    assert secret not in r.text and "ValueError" not in r.text
    assert listing  # the files existed while the job ran
    assert all_files(job_root) == []


def test_extract_failure_is_422_without_ffmpeg_text(client, job_root, monkeypatch):
    monkeypatch.setattr(main, "probe_duration", lambda p: 1.0)

    def bad_extract(path, temp_dir=None):
        raise RuntimeError("ffmpeg stderr: secret detail")

    monkeypatch.setattr(main, "extract_audio_track", bad_extract)
    r = client.post("/v1/subtitles", files={"audio": ("a.wav", b"abc")}, headers=VISITOR)
    assert r.status_code == 422
    assert r.json()["error"] == "audio_unreadable"
    assert "secret" not in r.text
    assert all_files(job_root) == []


@needs_ffmpeg
def test_temp_files_exist_during_job_and_gone_after_success(client, job_root, short_wav, monkeypatch):
    during = []

    def spy(job):
        during.extend(p for p in all_files(job_root) if p.is_file())
        return {"duration": job.duration}

    monkeypatch.setattr(main, "run_job", spy)
    r = post_audio(client, short_wav, VISITOR)
    assert r.status_code == 200
    assert len(during) == 2
    assert all_files(job_root) == []


@needs_ffmpeg
def test_no_file_left_after_20_mixed_requests(client, job_root, audio_dir, short_wav, monkeypatch):
    long_demo = make_tone(audio_dir / "mixed181.mp3", 181)
    big = audio_dir / "mixed-big.bin"
    big.write_bytes(b"\0" * (AUDIO_SIZE_CAP + 1))
    junk = audio_dir / "mixed-junk.flac"
    junk.write_bytes(b"junk" * 50)
    real_run_job = main.run_job

    def maybe_boom(job):
        if job.fields.get("probe") == "boom":  # a field the service ignores; language is checked
            raise RuntimeError("kaboom")
        return real_run_job(job)

    monkeypatch.setattr(main, "run_job", maybe_boom)
    cases = [
        (lambda: post_audio(client, short_wav, VISITOR), 200),
        (lambda: post_audio(client, long_demo, DEMO), 422),
        (lambda: post_audio(client, big, VISITOR), 413),
        (lambda: post_audio(client, junk, VISITOR), 422),
        (lambda: post_audio(client, short_wav, VISITOR, probe="boom"), 500),
    ]
    statuses = []
    for i in range(20):
        send, expected = cases[i % len(cases)]
        r = send()
        statuses.append(r.status_code)
        assert r.status_code == expected, (i, r.text)
    assert sorted(set(statuses)) == [200, 413, 422, 500]
    assert all_files(job_root) == []
