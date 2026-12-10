"""
video_subtitles_service/tests/test_check_demo.py - the operator check script (epic 04 T6).

scripts/check_demo.py is run through main() against a fake host: a local HTTP
server answering POST /v1/subtitles with a canned status and body (the same
answers the service gives), while the 5-second clip is really cut from the
committed web/samples/ file with ffmpeg. The fake host records the X-Demo-Code
header and the multipart upload, so the tests can prove the code was sent and
that it never comes back out.
"""

import importlib.util
import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from video_subtitles_service.errors import ERROR_MESSAGES

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_demo.py"
SAMPLES = REPO_ROOT / "web" / "samples"

HAVE_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg is required")

USED_UP_MESSAGE = ERROR_MESSAGES["demo_code_used_up"]
PLANTED = "sk-demo-PLANTED-4321-never-in-output"

PASS_REPLY = {
    "language": "en",
    "cues": [{"start": 0.0, "end": 1.0, "text": "five seconds of speech"}],
    "srt": "", "vtt": "",
}


def load_script():
    """Import scripts/check_demo.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("check_demo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_demo = load_script()


# ----------------------------------------------------------------------
# The fake host
# ----------------------------------------------------------------------

class FakeHost:
    """A local stand-in for the deployed host.

    Answers POST /v1/subtitles with a canned status and body (raw_body, when
    given, is sent verbatim instead of the JSON reply) and records every
    request: the X-Demo-Code header and the multipart `audio` part, parsed the
    same way as video_subtitles_service/tests/fake_stt.py parses uploads.
    """

    def __init__(self, status=200, reply=None, raw_body=None):
        self.status = status
        self.reply = reply if reply is not None else PASS_REPLY
        self.raw_body = raw_body
        self.requests = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                seen = {"path": self.path, "demo_code": self.headers.get("X-Demo-Code")}
                ctype = self.headers.get("Content-Type", "")
                if ctype.startswith("multipart/"):
                    head = f"Content-Type: {ctype}\r\n\r\n".encode()
                    message = BytesParser(policy=HTTP).parsebytes(head + raw)
                    for part in message.iter_parts():
                        if part.get_filename() is not None:
                            seen["filename"] = part.get_filename()
                            seen["part_content_type"] = part.get_content_type()
                            seen["audio"] = part.get_payload(decode=True)
                server.requests.append(seen)
                payload = (server.raw_body if server.raw_body is not None
                           else json.dumps(server.reply).encode())
                if isinstance(payload, str):
                    payload = payload.encode()
                try:
                    self.send_response(server.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except OSError:
                    pass  # the client gave up

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


# ----------------------------------------------------------------------
# Running the script
# ----------------------------------------------------------------------

@pytest.fixture
def run(monkeypatch, capsys):
    """main() with the environment set, returning (exit code, all output)."""
    def run(host=None, code=PLANTED, host_url=None):
        monkeypatch.setenv(check_demo.HOST_ENV, host_url or (host.url if host else "http://127.0.0.1:9"))
        if code is None:
            monkeypatch.delenv(check_demo.CODE_ENV, raising=False)
        else:
            monkeypatch.setenv(check_demo.CODE_ENV, code)
        code_value = check_demo.main()
        captured = capsys.readouterr()
        return code_value, captured.out + captured.err
    return run


# ----------------------------------------------------------------------
# Done-when cases
# ----------------------------------------------------------------------

def test_unset_code_is_skipped(run):
    """An unset code is reported as skipped, and nothing is sent."""
    with FakeHost() as host:
        exit_code, output = run(host=host, code=None)
    assert exit_code == 0
    assert "SKIP" in output
    assert check_demo.CODE_ENV in output
    assert host.requests == []


def test_unset_host_is_skipped(monkeypatch, capsys):
    """A code but no host URL is a skip too: there is nothing to check against."""
    monkeypatch.setenv(check_demo.CODE_ENV, PLANTED)
    monkeypatch.delenv(check_demo.HOST_ENV, raising=False)
    exit_code = check_demo.main()
    output = capsys.readouterr()
    output = output.out + output.err
    assert exit_code == 0
    assert "SKIP" in output
    assert check_demo.HOST_ENV in output
    assert PLANTED not in output


@needs_ffmpeg
def test_passing_call_is_pass(run):
    """A 200 with cues is a pass, and the clip really was uploaded."""
    with FakeHost(status=200, reply=PASS_REPLY) as host:
        exit_code, output = run(host=host)
    assert exit_code == 0
    assert "PASS" in output
    assert "1 cue" in output
    assert PLANTED not in output
    (request,) = host.requests
    assert request["path"].endswith("/v1/subtitles")
    assert request["demo_code"] == PLANTED  # the code was sent...
    assert request["filename"].endswith(".webm")
    assert request["part_content_type"] == "audio/webm"
    assert len(request["audio"]) > 1000  # ...and never printed


@needs_ffmpeg
def test_failing_call_is_failure(run):
    """A plain upstream failure (502 stt_failed) is a failure."""
    with FakeHost(status=502, reply={"error": "stt_failed", "message": "x"}) as host:
        exit_code, output = run(host=host)
    assert exit_code == 1
    assert "FAIL" in output
    assert "502" in output
    assert "stt_failed" in output
    assert PLANTED not in output


@needs_ffmpeg
def test_unreachable_host_is_failure(run):
    """A host that cannot be reached is a failure, not a crash."""
    exit_code, output = run(host_url="http://127.0.0.1:9")  # nothing listens there
    assert exit_code == 1
    assert "FAIL" in output


@needs_ffmpeg
def test_used_up_error_reports_the_t3_wording(run):
    """The used-up answer is reported with the service's fixed wording."""
    reply = {"error": "demo_code_used_up", "message": USED_UP_MESSAGE}
    with FakeHost(status=401, reply=reply) as host:
        exit_code, output = run(host=host)
    assert exit_code == 1
    assert "FAIL" in output
    assert USED_UP_MESSAGE in output
    assert PLANTED not in output


@needs_ffmpeg
def test_planted_code_never_appears_in_output(run):
    """The code is sent but never printed, even when the answer carries it.

    The fake host answers a used-up code whose message field echoes the code:
    the script must report its own fixed wording instead of the body's text.
    """
    leaky = {"error": "demo_code_used_up", "message": f"leaked {PLANTED} in the body"}
    with FakeHost(status=401, reply=leaky) as host:
        exit_code, output = run(host=host)
    assert exit_code == 1
    assert host.requests and host.requests[0]["demo_code"] == PLANTED
    assert PLANTED not in output
    assert USED_UP_MESSAGE in output  # the wording comes from the table, not the body


@needs_ffmpeg
def test_body_fields_cannot_smuggle_the_code_out(run):
    """A wrong host could put the code in the error or language field; neither is echoed."""
    with FakeHost(status=500, reply={"error": PLANTED, "message": "x"}) as host:
        exit_code, output = run(host=host)
    assert exit_code == 1
    assert host.requests[0]["demo_code"] == PLANTED
    assert PLANTED not in output

    smuggled = dict(PASS_REPLY, language=f"en {PLANTED}")
    with FakeHost(status=200, reply=smuggled) as host:
        exit_code, output = run(host=host)
    assert exit_code == 0
    assert host.requests[0]["demo_code"] == PLANTED
    assert PLANTED not in output


@needs_ffmpeg
def test_answer_without_cues_is_failure(run):
    """A 200 with no cues is not a pass: the clip has speech."""
    with FakeHost(status=200, reply=dict(PASS_REPLY, cues=[])) as host:
        exit_code, output = run(host=host)
    assert exit_code == 1
    assert "FAIL" in output
    assert "no cues" in output


@needs_ffmpeg
def test_200_with_non_json_body_is_failure(run):
    """A 200 that is not subtitles JSON is a failure, and the body is not echoed."""
    with FakeHost(status=200, raw_body=b"<html>not json</html>") as host:
        exit_code, output = run(host=host)
    assert exit_code == 1
    assert "FAIL" in output
    assert "not with subtitles JSON" in output
    assert "<html>" not in output
    assert PLANTED not in output


@needs_ffmpeg
def test_error_body_that_is_not_json_is_failure(run):
    """A failing answer whose body is not JSON reports the status and nothing else."""
    with FakeHost(status=502, raw_body=b"<html>Bad Gateway</html>") as host:
        exit_code, output = run(host=host)
    assert exit_code == 1
    assert "FAIL" in output
    assert "502" in output
    assert "Bad Gateway" not in output
    assert "<html>" not in output
    assert PLANTED not in output


@needs_ffmpeg
def test_http_error_body_unreadable_reports_status_only(run, monkeypatch):
    """An HTTP error whose body cannot be read reports the status, not the body."""
    error = urllib.error.HTTPError(
        "http://127.0.0.1:9/v1/subtitles", 503, "Service Unavailable", None, None)

    def unreadable():
        raise OSError("the body is gone")

    error.read = unreadable

    def raise_error(*args, **kwargs):
        raise error

    monkeypatch.setattr(check_demo.urllib.request, "urlopen", raise_error)
    exit_code, output = run()
    assert exit_code == 1
    assert "FAIL" in output
    assert "the host answered 503" in output
    assert "Service Unavailable" not in output
    assert PLANTED not in output


def test_missing_ffmpeg_is_skipped(run, monkeypatch):
    """No ffmpeg on PATH is a skip, and nothing is sent to the host."""
    monkeypatch.setattr(check_demo.shutil, "which", lambda _name: None)
    with FakeHost() as host:
        exit_code, output = run(host=host)
    assert exit_code == 0
    assert "SKIP" in output
    assert "ffmpeg" in output
    assert host.requests == []
    assert PLANTED not in output


@needs_ffmpeg
def test_no_webm_sample_is_failure(run, monkeypatch):
    """No .webm sample in web/samples is a failure, and nothing is sent."""
    monkeypatch.setattr(check_demo, "SAMPLES_DIR", "web/samples/no-such-subdir")
    with FakeHost() as host:
        exit_code, output = run(host=host)
    assert exit_code == 1
    assert "FAIL" in output
    assert "web/samples" in output
    assert host.requests == []
    assert PLANTED not in output


@needs_ffmpeg
def test_ffmpeg_clip_failure_is_failure(run, monkeypatch):
    """An ffmpeg that cannot cut the clip is a failure, and nothing is sent."""
    def broken_cut(sample, dest_dir, seconds=check_demo.CLIP_SECONDS):
        raise subprocess.CalledProcessError(1, ["ffmpeg"])

    monkeypatch.setattr(check_demo, "cut_clip", broken_cut)
    with FakeHost() as host:
        exit_code, output = run(host=host)
    assert exit_code == 1
    assert "FAIL" in output
    assert "clip" in output
    assert host.requests == []
    assert PLANTED not in output


# ----------------------------------------------------------------------
# The clip
# ----------------------------------------------------------------------

@needs_ffmpeg
def test_clip_is_five_seconds(tmp_path):
    """The cut clip is at most five seconds and audio-only."""
    sample = check_demo.pick_sample(SAMPLES)
    assert sample is not None
    clip = check_demo.cut_clip(sample, tmp_path)
    assert clip.exists() and clip.stat().st_size > 1000
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
         "default=noprint_wrappers=1:nokey=1", str(clip)],
        capture_output=True, text=True, timeout=30, check=True,
    )
    assert 0 < float(probe.stdout) <= 5.5
    streams = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of",
         "default=noprint_wrappers=1:nokey=1", str(clip)],
        capture_output=True, text=True, timeout=30, check=True,
    )
    assert streams.stdout.split() == ["audio"]


def test_pick_sample_is_deterministic():
    """The same sample every run, so the operator's table compares like with like."""
    assert check_demo.pick_sample(SAMPLES) == check_demo.pick_sample(SAMPLES)
