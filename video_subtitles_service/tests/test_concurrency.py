"""
video_subtitles_service/tests/test_concurrency.py - the MAX_CONCURRENT_JOBS cap (epic 04 T1).

The cap is a positive integer (default 2) read by video_subtitles_service/settings.py; a bad or
unset value falls back to the default. When that many jobs are running, a new
request is refused with 429 and a Retry-After header, and a job's slot is
freed when it finishes — after success and after failure alike.
"""

import threading
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import video_subtitles_service.main as main
from video_subtitles_service.errors import ERROR_MESSAGES
from video_subtitles_service.settings import DEFAULT_MAX_CONCURRENT_JOBS, max_concurrent_jobs
from video_subtitles_service.tests.fake_stt import FakeSTT

DEMO = {"X-Demo-Code": "sk-demo-PLANTED-0123456789"}
STT_REPLY = {
    "duration": 2.0,
    "language": "french",
    "text": "Bonjour tout le monde.",
    "segments": [
        {"start": 0.0, "end": 0.6, "text": "Bonjour tout le monde.", "words": [
            {"word": " Bonjour", "start": 0.0, "end": 0.2, "probability": 0.9},
            {"word": " tout", "start": 0.2, "end": 0.3, "probability": 0.9},
            {"word": " le", "start": 0.3, "end": 0.4, "probability": 0.9},
            {"word": " monde.", "start": 0.4, "end": 0.6, "probability": 0.9},
        ]},
    ],
}


def write_silence(path: Path, seconds: float = 2.0) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))
    return path


@pytest.fixture
def job_root(tmp_path, monkeypatch):
    root = tmp_path / "jobs"
    root.mkdir()
    monkeypatch.setenv(main.TMPDIR_ENV, str(root))
    return root


@pytest.fixture
def client(job_root, monkeypatch):
    """No ffprobe or ffmpeg: a fixed duration and a silent WAV for voice detection."""
    monkeypatch.setattr(main, "probe_duration", lambda path: 2.0)
    monkeypatch.setattr(main, "prepare_wav",
                        lambda stack, job_dir, path: write_silence(job_dir / "voice.wav"))
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def audio(tmp_path):
    return write_silence(tmp_path / "clip.wav")


def use(monkeypatch, fake):
    monkeypatch.setenv("DEMO_GATEWAY_URL", fake.url)


def post(client, audio_path: Path, headers=DEMO):
    with open(audio_path, "rb") as f:
        return client.post("/v1/subtitles", files={"audio": (audio_path.name, f, "audio/wav")},
                           headers=headers)


# ----------------------------------------------------------------------
# The setting itself
# ----------------------------------------------------------------------

def test_unset_falls_back_to_the_default(monkeypatch):
    monkeypatch.delenv("MAX_CONCURRENT_JOBS", raising=False)
    assert max_concurrent_jobs() == DEFAULT_MAX_CONCURRENT_JOBS == 2


@pytest.mark.parametrize("bad", ["", "  ", "abc", "1.5", "0", "-3", "+"])
def test_a_bad_value_falls_back_to_the_default_never_unlimited(monkeypatch, bad):
    monkeypatch.setenv("MAX_CONCURRENT_JOBS", bad)
    assert max_concurrent_jobs() == DEFAULT_MAX_CONCURRENT_JOBS


def test_a_positive_integer_is_used(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_JOBS", "4")
    assert max_concurrent_jobs() == 4


# ----------------------------------------------------------------------
# The cap at the route
# ----------------------------------------------------------------------

def test_third_job_gets_429_with_retry_after_and_the_first_two_finish(client, audio, monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_JOBS", "2")
    entered, release = threading.Semaphore(0), threading.Event()

    def blocking_probe(path):
        entered.release()
        release.wait(timeout=10)
        return 2.0

    monkeypatch.setattr(main, "probe_duration", blocking_probe)

    results = {}
    with FakeSTT(STT_REPLY) as fake:
        use(monkeypatch, fake)

        def run(i):
            results[i] = post(client, audio)

        first = threading.Thread(target=run, args=(0,))
        second = threading.Thread(target=run, args=(1,))
        first.start()
        second.start()
        # Both running jobs hold a slot (blocked in the pipeline).
        assert entered.acquire(timeout=5)
        assert entered.acquire(timeout=5)

        # A third job, while the two are running, is refused before any model call.
        refused = post(client, audio)
        assert refused.status_code == 429
        assert refused.headers["retry-after"] == str(main.RETRY_AFTER_SECONDS)
        assert refused.json() == {"error": "too_many_jobs", "message": ERROR_MESSAGES["too_many_jobs"]}

        release.set()
        first.join(timeout=10)
        second.join(timeout=10)

    assert not first.is_alive() and not second.is_alive()
    assert sorted(r.status_code for r in results.values()) == [200, 200]


def test_slot_is_freed_after_a_job_fails(client, audio, monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_JOBS", "2")
    real_build_cues = main.build_cues

    def explode(wav_path, **kwargs):
        raise RuntimeError("upstream boom")

    monkeypatch.setattr(main, "build_cues", explode)
    # The failed job takes a slot and releases it in the `finally`, so the counter
    # is back to zero afterwards and later jobs are not refused.
    assert post(client, audio).status_code == 502  # stt_failed
    assert main._running_jobs == 0

    # With the slot back, a normal job still runs (not 429).
    monkeypatch.setattr(main, "build_cues", real_build_cues)
    with FakeSTT(STT_REPLY) as fake:
        use(monkeypatch, fake)
        assert post(client, audio).status_code == 200
    assert main._running_jobs == 0


def test_slot_is_freed_when_job_directory_creation_fails(client, audio, monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_JOBS", "2")

    def explode(**kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(main.tempfile, "mkdtemp", explode)
    failing_client = TestClient(main.app, raise_server_exceptions=False)

    for _ in range(2):
        assert post(failing_client, audio).status_code == 500
        assert main._running_jobs == 0
