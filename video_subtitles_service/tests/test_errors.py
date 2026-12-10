"""Exact response wording for the plain service errors (epic 02 T6)."""

import wave

import pytest
from fastapi.testclient import TestClient

import video_subtitles_service.main as main
from video_subtitles_service.errors import ERROR_MESSAGES
from video_subtitles_service.limits import AUDIO_SIZE_CAP, BODY_SIZE_CAP, DEMO_DURATION_CAP
from video_subtitles_service.tests.fake_stt import FakeSTT

DEMO = {"X-Demo-Code": "demo-code"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    job_root = tmp_path / "jobs"
    job_root.mkdir()
    monkeypatch.setenv(main.TMPDIR_ENV, str(job_root))
    with TestClient(main.app, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def audio_dir(tmp_path, monkeypatch):
    """Keep real provider error mapping while making upload intake cheap."""
    monkeypatch.setattr(main, "probe_duration", lambda path: 2.0)

    def silence(stack, job_dir, path):
        wav_path = job_dir / "voice.wav"
        with wave.open(str(wav_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\0\0" * 16000)
        return wav_path

    monkeypatch.setattr(main, "prepare_wav", silence)
    return tmp_path


def provider_error(client, audio_dir, monkeypatch, status):
    with FakeSTT(status=status, body="upstream details must not be returned") as fake:
        monkeypatch.setenv("DEMO_GATEWAY_URL", fake.url)
        return client.post(
            "/v1/subtitles",
            files={"audio": ("clip.wav", b"audio", "audio/wav")},
            headers=DEMO,
        )


def assert_stt_wording(response):
    assert response.json() == {"error": "stt_failed", "message": ERROR_MESSAGES["stt_failed"]}


def test_rejected_key_uses_only_table_wording(client, audio_dir, monkeypatch):
    response = provider_error(client, audio_dir, monkeypatch, status=401)
    assert response.status_code == 502
    assert_stt_wording(response)


def test_used_up_demo_code_uses_only_table_wording(client, audio_dir, monkeypatch):
    response = provider_error(client, audio_dir, monkeypatch, status=403)
    assert response.status_code == 502
    assert_stt_wording(response)


def test_provider_rate_limit_uses_only_table_wording(client, audio_dir, monkeypatch):
    response = provider_error(client, audio_dir, monkeypatch, status=429)
    assert response.status_code == 502
    assert_stt_wording(response)


def test_stt_failure_uses_only_table_wording(client, audio_dir, monkeypatch):
    response = provider_error(client, audio_dir, monkeypatch, status=500)
    assert response.status_code == 502
    assert_stt_wording(response)


def test_audio_size_cap_uses_only_table_wording(client):
    response = client.post(
        "/v1/subtitles",
        content=b"x" * (BODY_SIZE_CAP + 1),
        headers={"content-type": "multipart/form-data; boundary=x", **DEMO},
    )
    assert response.status_code == 413
    assert response.json() == {
        "error": "audio_too_large",
        "message": ERROR_MESSAGES["audio_too_large"].format(limit="25 MB", bytes=f"{AUDIO_SIZE_CAP:,}"),
    }


def test_audio_duration_cap_uses_only_table_wording(client, monkeypatch):
    monkeypatch.setattr(main, "probe_duration", lambda path: DEMO_DURATION_CAP + 1)
    response = client.post(
        "/v1/subtitles",
        files={"audio": ("clip.wav", b"audio", "audio/wav")},
        headers=DEMO,
    )
    assert response.status_code == 422
    assert response.json() == {
        "error": "audio_too_long",
        "message": ERROR_MESSAGES["audio_too_long"].format(seconds=int(DEMO_DURATION_CAP)),
    }
