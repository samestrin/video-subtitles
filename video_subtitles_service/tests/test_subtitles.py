"""
video_subtitles_service/tests/test_subtitles.py - POST /v1/subtitles end to end (epic 02 T4).

The route runs build_cues against a fake OpenAI-compatible STT server on a
local port (the demo gateway URL points at it), renders SRT and VTT, and maps
upstream failures to fixed codes. ffprobe and ffmpeg are stubbed: the upload
is a 16 kHz mono WAV made here, so these tests also run without ffmpeg.
"""

import logging
import re
import time
import wave
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import video_subtitles_service.credentials as credentials
import video_subtitles_service.main as main
from video_subtitles_service.tests.fake_stt import FakeSTT
from video_subtitles import InferenceError, TranslationError

KEY = "sk-demo-PLANTED-0123456789"
DEMO = {"X-Demo-Code": KEY}
STAGE_IDS = ["audio_extracted", "transcribed", "speech_found", "cues_built",
             "lines_wrapped", "repetition_check", "translated"]

STT_REPLY = {
    "duration": 2.0,
    "language": "french",
    "text": "Bonjour tout le monde. Encore une fois",
    "segments": [
        {"start": 0.0, "end": 0.6, "text": " Bonjour tout le monde.", "words": [
            {"word": " Bonjour", "start": 0.0, "end": 0.2, "probability": 0.9},
            {"word": " tout", "start": 0.2, "end": 0.3, "probability": 0.9},
            {"word": " le", "start": 0.3, "end": 0.4, "probability": 0.9},
            {"word": " monde.", "start": 0.4, "end": 0.6, "probability": 0.9},
        ]},
        {"start": 1.0, "end": 1.6, "text": " Encore une fois", "words": [
            {"word": " Encore", "start": 1.0, "end": 1.2, "probability": 0.9},
            {"word": " une", "start": 1.2, "end": 1.4, "probability": 0.9},
            {"word": " fois", "start": 1.4, "end": 1.6, "probability": 0.9},
        ]},
    ],
}


# ----------------------------------------------------------------------
# Fixtures and helpers
# ----------------------------------------------------------------------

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
    """No ffprobe or ffmpeg: a fixed duration, and a silent 16 kHz WAV for voice detection."""
    monkeypatch.setattr(main, "probe_duration", lambda path: 2.0)
    monkeypatch.setattr(main, "prepare_wav",
                        lambda stack, job_dir, path: write_silence(job_dir / "voice.wav"))
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def audio(tmp_path):
    return write_silence(tmp_path / "clip.wav")


def use(monkeypatch, fake):
    """Send the demo code's model calls to the fake."""
    monkeypatch.setenv("DEMO_GATEWAY_URL", fake.url)


def post(client, audio_path: Path, headers=DEMO, **data):
    with open(audio_path, "rb") as f:
        return client.post("/v1/subtitles", files={"audio": (audio_path.name, f, "audio/wav")},
                           data=data or None, headers=headers)


def parse_srt(text: str):
    """(index, start, end, text) per block, times in seconds."""
    def secs(tc):
        h, m, rest = tc.split(":")
        s, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

    cues = []
    for block in text.strip().split("\n\n"):
        index, times, *lines = block.split("\n")
        start, end = re.fullmatch(r"(\S+) --> (\S+)", times).groups()
        cues.append((int(index), secs(start), secs(end), "\n".join(lines)))
    return cues


# ----------------------------------------------------------------------
# Success
# ----------------------------------------------------------------------

@pytest.mark.parametrize("translate_to", [None, ""])
def test_original_language_only_when_translate_to_empty(client, job_root, audio, monkeypatch, translate_to):
    with FakeSTT(STT_REPLY) as fake:
        use(monkeypatch, fake)
        data = {} if translate_to is None else {"translate_to": translate_to}
        r = post(client, audio, **data)
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"language", "cues", "translation", "srt", "vtt", "translated_srt",
                         "translated_vtt", "translation_error", "duration", "stages"}
    assert body["language"] == "fr"
    assert [c["text"] for c in body["cues"]] == ["Bonjour tout le monde.", "Encore une fois"]
    assert all(set(c) == {"start", "end", "text"} for c in body["cues"])
    assert body["translation"] is None
    assert body["translated_srt"] is None and body["translated_vtt"] is None
    assert body["translation_error"] is None
    assert body["duration"] == 2.0
    assert list(job_root.iterdir()) == []


def test_stt_receives_the_upload_model_and_language(client, audio, monkeypatch):
    with FakeSTT(STT_REPLY) as fake:
        use(monkeypatch, fake)
        r = post(client, audio, language="fr")
    assert r.status_code == 200, r.text
    [seen] = fake.requests
    assert seen["path"] == "/v1/audio/transcriptions"
    assert seen["data"] == audio.read_bytes()  # the original upload, not the voice-detection WAV
    assert seen["content_type"] == "audio/wav"
    assert seen["fields"]["model"] == ["demo-stt"]
    assert seen["fields"]["language"] == ["fr"]
    assert seen["authorization"] == f"Bearer {KEY}"  # the key did reach the provider


def test_srt_parses_back_to_the_same_cues(client, audio, monkeypatch):
    with FakeSTT(STT_REPLY) as fake:
        use(monkeypatch, fake)
        body = post(client, audio).json()
    parsed = parse_srt(body["srt"])
    assert [(s, e, t) for _, s, e, t in parsed] == [(c["start"], c["end"], c["text"]) for c in body["cues"]]
    assert [i for i, *_ in parsed] == [1, 2]
    assert body["vtt"].startswith("WEBVTT\n\n")
    assert body["vtt"].count(" --> ") == len(body["cues"])


def test_stages_list_all_seven_ids_in_order(client, audio, monkeypatch):
    with FakeSTT(STT_REPLY) as fake:
        use(monkeypatch, fake)
        stages = post(client, audio).json()["stages"]
    assert [s["id"] for s in stages] == STAGE_IDS
    by_id = {s["id"]: s for s in stages}
    assert by_id["translated"]["status"] == "skipped"
    for s in stages:
        assert s["status"] in ("ran", "skipped")
        assert isinstance(s["ms"], int) and s["ms"] >= 0
        assert set(s) <= {"id", "status", "count", "ms"}
    for sid in STAGE_IDS[:-1]:
        assert by_id[sid]["status"] == "ran", sid
    assert by_id["transcribed"]["count"] == 7  # words in the reply
    assert by_id["speech_found"]["count"] == 0  # the WAV is silent
    assert by_id["cues_built"]["count"] == 2
    assert by_id["lines_wrapped"]["count"] == 2
    assert by_id["repetition_check"]["count"] == 0


def test_cues_built_counts_cues_not_segments(client, audio, monkeypatch):
    """One long segment is chunked into several cues; cues_built counts the cues."""
    words = [{"word": f" mot{i}", "start": i * 0.1, "end": i * 0.1 + 0.1, "probability": 0.9} for i in range(40)]
    reply = {"duration": 4.0, "language": "fr", "text": "".join(w["word"] for w in words),
             "segments": [{"start": 0.0, "end": 4.0, "text": "".join(w["word"] for w in words), "words": words}]}
    with FakeSTT(reply) as fake:
        use(monkeypatch, fake)
        body = post(client, audio).json()
    by_id = {s["id"]: s for s in body["stages"]}
    assert len(body["cues"]) > 1
    assert by_id["cues_built"]["count"] == len(body["cues"])
    assert by_id["lines_wrapped"]["count"] == len(body["cues"])


def test_speech_found_is_skipped_when_voice_detection_fails(client, audio, monkeypatch):
    def broken(path):
        raise ValueError("no detector")

    monkeypatch.setattr("video_subtitles.detect_speech_regions", broken)
    with FakeSTT(STT_REPLY) as fake:
        use(monkeypatch, fake)
        r = post(client, audio)
    assert r.status_code == 200, r.text
    speech = {s["id"]: s for s in r.json()["stages"]}["speech_found"]
    assert speech["status"] == "skipped" and "count" not in speech


def test_response_has_no_key(client, audio, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    with FakeSTT(STT_REPLY) as fake:
        use(monkeypatch, fake)
        r = post(client, audio)
    assert r.status_code == 200
    assert KEY not in r.text
    assert all(KEY not in v for v in r.headers.values())
    assert KEY not in caplog.text


def test_stt_timeout_is_120_s(client, audio, monkeypatch):
    seen = {}

    def spy(wav_path, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr(main, "build_cues", spy)
    post(client, audio)
    assert seen["api_timeout"] == 120.0
    assert seen["api_url"] == main.os.environ["DEMO_GATEWAY_URL"]
    assert seen["remote_model"] == "demo-stt"


# ----------------------------------------------------------------------
# Upstream failures: fixed codes, no upstream text
# ----------------------------------------------------------------------

def test_stalled_stt_server_ends_in_a_plain_timeout(client, job_root, audio, monkeypatch):
    monkeypatch.setattr(main, "STT_TIMEOUT", 1.0)
    with FakeSTT(STT_REPLY, stall=30) as fake:
        use(monkeypatch, fake)
        began = time.monotonic()
        r = post(client, audio)
        elapsed = time.monotonic() - began
    assert r.status_code == 504
    assert r.json() == {"error": "stt_timeout", "message": main.STT_TIMEOUT_MESSAGE}
    assert elapsed < 1.0 + 5  # the limit, plus the stubbed pipeline around it
    assert "timed out" not in r.text and "127.0.0.1" not in r.text
    assert list(job_root.iterdir()) == []


@pytest.mark.parametrize("status, upstream", [
    (400, "request rejected"),
    (401, "authentication failed"),
    (429, "rate limit reached"),
    (500, "internal gateway failure"),
])
def test_upstream_error_body_never_reaches_the_client(
        client, job_root, audio, monkeypatch, caplog, status, upstream):
    caplog.set_level(logging.DEBUG)
    planted = f'{{"error": "UPSTREAM-BODY-PLANTED {upstream} {KEY}"}}'
    with FakeSTT(status=status, body=planted) as fake:
        use(monkeypatch, fake)
        r = post(client, audio)
    assert r.status_code == 502
    assert r.json() == {"error": "stt_failed", "message": main.STT_FAILED_MESSAGE}
    assert "UPSTREAM-BODY-PLANTED" not in r.text and KEY not in r.text
    assert "UPSTREAM-BODY-PLANTED" not in caplog.text and KEY not in caplog.text
    assert list(job_root.iterdir()) == []


@pytest.mark.parametrize("status, body", [
    (400, '{"error":{"message":"Budget has been exceeded! Current cost: 0.02, Max budget: 0.01",'
          '"type":"budget_exceeded","code":400}}'),
    (401, '{"error":{"message":"Authentication Error, Expired Key",'
          '"type":"auth_error","code":401}}'),
    (401, '{"error":{"message":"Authentication Error, Invalid Key",'
          '"type":"auth_error","code":401}}'),
])
def test_used_up_or_expired_demo_code_has_a_fixed_error(
        client, job_root, audio, monkeypatch, caplog, status, body):
    caplog.set_level(logging.DEBUG)
    with FakeSTT(status=status, body=body) as fake:
        use(monkeypatch, fake)
        r = post(client, audio)
    assert r.status_code == 401
    assert r.json() == {
        "error": "demo_code_used_up",
        "message": "This demo code is used up or expired",
    }
    assert body not in r.text and KEY not in r.text
    assert body not in caplog.text and KEY not in caplog.text
    assert list(job_root.iterdir()) == []


def test_visitor_key_401_with_a_key_error_body_stays_stt_failed(client, audio, monkeypatch):
    body = '{"error":{"message":"Authentication Error, Expired Key","type":"auth_error","code":401}}'
    with FakeSTT(status=401, body=body) as fake:
        visitor_preset = replace(credentials.PRESETS["openai"], base_url=fake.url)
        monkeypatch.setattr(credentials, "PRESETS", {**credentials.PRESETS, "openai": visitor_preset})
        r = post(client, audio, headers={"X-Model-Key": "visitor-key", "X-Model-Preset": "openai"})
    assert r.status_code == 502
    assert r.json() == {"error": "stt_failed", "message": main.STT_FAILED_MESSAGE}
    assert body not in r.text


def test_unreachable_stt_server_is_stt_failed(client, audio, monkeypatch):
    fake = FakeSTT(STT_REPLY)
    fake.httpd.server_close()  # the port is closed: connection refused
    use(monkeypatch, fake)
    r = post(client, audio)
    assert r.status_code == 502
    assert r.json()["error"] == "stt_failed"
    assert "127.0.0.1" not in r.text


@pytest.mark.parametrize("exc, status, code", [
    (InferenceError("gpu fell over SECRET"), 502, "stt_failed"),
    (InferenceError("local Invalid Key state SECRET"), 502, "stt_failed"),
    (TranslationError("chat said SECRET"), 502, "translation_failed"),
    (TranslationError("local Invalid Key state SECRET"), 502, "translation_failed"),
    (RuntimeError("upstream said SECRET"), 502, "stt_failed"),
])
def test_pipeline_errors_map_to_plain_codes(client, job_root, audio, monkeypatch, caplog, exc, status, code):
    caplog.set_level(logging.DEBUG)

    def raise_it(wav_path, **kwargs):
        raise exc

    monkeypatch.setattr(main, "build_cues", raise_it)
    r = post(client, audio)
    assert r.status_code == status
    assert r.json()["error"] == code
    assert "SECRET" not in r.text and "SECRET" not in caplog.text
    assert list(job_root.iterdir()) == []


def test_unexpected_pipeline_error_is_still_the_generic_500(client, audio, monkeypatch):
    def raise_it(wav_path, **kwargs):
        raise ValueError("SECRET")

    monkeypatch.setattr(main, "build_cues", raise_it)
    r = post(client, audio)
    assert r.status_code == 500
    assert r.json() == {"error": "internal_error", "message": main.GENERIC_ERROR}


# ----------------------------------------------------------------------
# STT and log hygiene (epic 12 T1)
# ----------------------------------------------------------------------

def test_non_json_stt_reply_is_stt_failed(client, job_root, audio, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    with FakeSTT(status=200, body="not json NOT-JSON-PLANTED") as fake:
        use(monkeypatch, fake)
        r = post(client, audio)
    assert r.status_code == 502
    assert r.json() == {"error": "stt_failed", "message": main.STT_FAILED_MESSAGE}
    assert "NOT-JSON-PLANTED" not in r.text and "NOT-JSON-PLANTED" not in caplog.text
    assert list(job_root.iterdir()) == []


def segment(start: float, end: float, text: str) -> dict:
    return {"start": start, "end": end, "text": f" {text}"}


# An identical-cue run (Whisper repeating one line over noise), then a word loop
# whose phrase is split across cues in different ways.
IDENTICAL = "Merci beaucoup PLANTEDRUN"
WORD_LOOP = ["zebramango kiwiplant zebramango kiwiplant", "kiwiplant zebramango kiwiplant",
             "zebramango kiwiplant zebramango", "kiwiplant zebramango kiwiplant zebramango"]
LOOP_REPLY = {
    "duration": 60.0,
    "language": "french",
    "text": "",
    "segments": [segment(2.0 * i, 2.0 * i + 1.5, IDENTICAL) for i in range(5)]
    + [segment(20.0 + 2.0 * i, 21.5 + 2.0 * i, WORD_LOOP[i % 4]) for i in range(8)],
}


def test_loop_warnings_log_no_cue_text(client, audio, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    with FakeSTT(LOOP_REPLY) as fake:
        use(monkeypatch, fake)
        r = post(client, audio)
    assert r.status_code == 200, r.text
    loops = [rec.getMessage() for rec in caplog.records if "transcription loop" in rec.getMessage()]
    assert len(loops) == 2, caplog.text  # the identical-run and the word-loop warning both fired
    assert "identical cue text" in loops[0] and "one short phrase" in loops[1]
    for word in ("PLANTEDRUN", "Merci", "zebramango", "kiwiplant"):
        assert word.lower() not in caplog.text.lower()
