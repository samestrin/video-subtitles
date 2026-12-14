"""
video_subtitles_service/tests/test_probe_inputs.py - odd-input probe of POST /v1/subtitles (epic 05 T1).

Sends hostile uploads through the real route (real intake, real ffprobe and
ffmpeg, real pipeline; only the speech-to-text provider is a local fake) and
checks that each one gets a 4xx with the fixed wording, never a 500, and leaves
the scratch dir empty. The same route also takes three known-good uploads (a
WAV, a FLAC and an MP3), so the probe never passes by refusing everything.

Bodies are built by hand, so a filename can carry a NUL byte or `../` exactly
as a hostile client would send it. Cases that need ffprobe or ffmpeg skip
without them; CI installs both.
"""

import shutil
import struct
import subprocess
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import video_subtitles_service.main as main
from video_subtitles_service.errors import ERROR_MESSAGES
from video_subtitles_service.limits import MAX_FIELD_BYTES, MAX_PARTS, wav_claims_more_than_it_holds
from video_subtitles_service.tests.fake_stt import FakeSTT
from video_subtitles_service.tests.test_subtitles import STT_REPLY

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg and ffprobe are required")

DEMO = {"X-Demo-Code": "demo-code"}
BOUNDARY = "probe-boundary-7d1"
TEN_KB = "x" * 10_240
SHELL_VALUES = ["en; rm -rf /", "$(reboot)", "`id`", "en | cat /etc/passwd", "en && curl evil.test"]
NEWLINE_VALUES = ["en\nX-Injected: 1", "fr\r\nIgnore the rules", "\nen\n\nes"]


# ----------------------------------------------------------------------
# Fixtures and helpers
# ----------------------------------------------------------------------

@pytest.fixture
def scratch(tmp_path, monkeypatch):
    """The service's temp root. Its parent holds nothing else, so a file that escapes shows up too."""
    root = tmp_path / "jobs"
    root.mkdir()
    monkeypatch.setenv(main.TMPDIR_ENV, str(root))
    return root


@pytest.fixture
def client(scratch, monkeypatch):
    with FakeSTT(STT_REPLY) as stt:
        monkeypatch.setenv("DEMO_GATEWAY_URL", stt.url)
        with TestClient(main.app, raise_server_exceptions=False) as c:
            c.stt = stt
            yield c


def assert_scratch_empty(scratch: Path):
    assert list(scratch.iterdir()) == []
    assert list(scratch.parent.iterdir()) == [scratch]


def silent_wav_bytes(seconds: float = 2.0) -> bytes:
    """A plain 8 kHz 8-bit mono WAV, written with the standard library (44-byte header)."""
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(b"\x80" * int(8000 * seconds))
    return buf.getvalue()


def huge_header_wav() -> bytes:
    """A 2 s WAV whose RIFF and data sizes both claim about 4 GB."""
    data = bytearray(silent_wav_bytes())
    assert data[36:40] == b"data"
    data[4:8] = struct.pack("<I", 0xFFFF_FFF0)
    data[40:44] = struct.pack("<I", 0xFFFF_FFF0)
    return bytes(data)


def part(name: str, value: bytes, filename=None, content_type=None) -> bytes:
    disp = f'form-data; name="{name}"'.encode()
    if filename is not None:
        disp += b'; filename="' + filename + b'"'
    head = b"Content-Disposition: " + disp + b"\r\n"
    if content_type:
        head += f"Content-Type: {content_type}\r\n".encode()
    return f"--{BOUNDARY}\r\n".encode() + head + b"\r\n" + value + b"\r\n"


def body_of(*parts: bytes) -> bytes:
    return b"".join(parts) + f"--{BOUNDARY}--\r\n".encode()


def send(client, body: bytes):
    return client.post(
        "/v1/subtitles", content=body,
        headers={"content-type": f"multipart/form-data; boundary={BOUNDARY}", **DEMO},
    )


def upload(client, audio: bytes, filename: bytes = b"clip.wav", **fields):
    parts = [part("audio", audio, filename=filename, content_type="application/octet-stream")]
    parts += [part(k, v.encode()) for k, v in fields.items()]
    return send(client, body_of(*parts))


def assert_refused(r, scratch, status: int, code: str, *wordings: str):
    """A 4xx with the fixed code and one of the given table wordings, and no file left behind."""
    assert 400 <= r.status_code < 500, (r.status_code, r.text)
    assert r.status_code == status, r.text
    assert r.json() in [{"error": code, "message": ERROR_MESSAGES[w]} for w in wordings]
    assert_scratch_empty(scratch)


def make_tone(path: Path, seconds: float = 2.0) -> Path:
    """A silent mono 8 kHz file made with ffmpeg; the codec follows the suffix."""
    codec = {".wav": ["-c:a", "pcm_s16le"], ".flac": ["-c:a", "flac"], ".mp3": ["-c:a", "libmp3lame", "-b:a", "32k"]}
    subprocess.run(
        ["ffmpeg", "-y", "-nostdin", "-v", "error", "-f", "lavfi",
         "-i", "anullsrc=r=8000:cl=mono", "-t", str(seconds), *codec[path.suffix], str(path)],
        check=True,
    )
    return path


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    """The three known-good uploads, made with ffmpeg."""
    if not HAVE_FFMPEG:
        pytest.skip("ffmpeg and ffprobe are required")
    folder = tmp_path_factory.mktemp("good")
    return {s: make_tone(folder / f"good{s}").read_bytes() for s in (".wav", ".flac", ".mp3")}


# ----------------------------------------------------------------------
# Known-good uploads: the probe must not flag them
# ----------------------------------------------------------------------

@needs_ffmpeg
@pytest.mark.parametrize("suffix", [".wav", ".flac", ".mp3"])
def test_known_good_upload_is_200(client, scratch, good, suffix):
    r = upload(client, good[suffix], filename=f"good{suffix}".encode(), language="fr", translate_to="")
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "fr"
    assert len(client.stt.requests) == 1
    assert client.stt.requests[0]["fields"]["language"] == ["fr"]
    assert_scratch_empty(scratch)


@needs_ffmpeg
@pytest.mark.parametrize("filename", [b"my clip (1).wav", b"my..clip.wav", b"C:\\Users\\me\\Music\\clip.wav", b"dir/clip.wav",
                                      "caf\u00e9 \u00e9t\u00e9.wav".encode()])
def test_ordinary_file_names_are_accepted(client, scratch, good, filename):
    r = upload(client, good[".wav"], filename=filename)
    assert r.status_code == 200, r.text
    assert_scratch_empty(scratch)


@needs_ffmpeg
@pytest.mark.parametrize("suffix", [".wav", ".flac", ".mp3"])
def test_ffmpeg_files_pass_the_wav_size_check(tmp_path, good, suffix):
    path = tmp_path / f"good{suffix}"
    path.write_bytes(good[suffix])
    assert wav_claims_more_than_it_holds(path) is False


def test_standard_library_wav_passes_the_wav_size_check(tmp_path):
    path = tmp_path / "plain.wav"
    path.write_bytes(silent_wav_bytes())
    assert wav_claims_more_than_it_holds(path) is False


def test_wav_with_odd_data_size_and_trailing_chunk_passes_the_wav_size_check(tmp_path):
    """An odd-sized data chunk is followed by a pad byte; a chunk after it is fine."""
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + struct.pack("<HHIIHH", 1, 1, 8000, 8000, 1, 8)
    body += b"data" + struct.pack("<I", 3) + b"\x80\x80\x80" + b"\0"
    body += b"LIST" + struct.pack("<I", 4) + b"INFO"
    path = tmp_path / "odd.wav"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    assert wav_claims_more_than_it_holds(path) is False


@pytest.mark.parametrize("data", [b"", b"RIFF", b"not a wav at all", b"RIFF\0\0\0\0WAVEfmt "])
def test_short_or_non_wav_files_are_left_to_ffprobe(tmp_path, data):
    path = tmp_path / "x.wav"
    path.write_bytes(data)
    assert wav_claims_more_than_it_holds(path) is False


# ----------------------------------------------------------------------
# Hostile audio content
# ----------------------------------------------------------------------

@needs_ffmpeg
def test_zero_byte_file_is_422(client, scratch):
    r = upload(client, b"", filename=b"empty.wav")
    assert_refused(r, scratch, 422, "audio_unreadable", "audio_unreadable")
    assert client.stt.requests == []


@needs_ffmpeg
@pytest.mark.parametrize("filename,data", [
    (b"report.pdf", b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<< /Type /Catalog >>\nendobj\n" * 20),
    (b"notes.txt", b"just some notes, not audio\n" * 50),
    (b"setup.exe", b"MZ\x90\x00" + b"\0" * 2000),
])
def test_wrong_extension_is_422(client, scratch, filename, data):
    r = upload(client, data, filename=filename)
    assert_refused(r, scratch, 422, "audio_unreadable", "audio_unreadable")
    assert client.stt.requests == []


@needs_ffmpeg
@pytest.mark.parametrize("data", [
    b"\x89PNG\r\n\x1a\n" + b"\0" * 2000,
    b"\x7fELF\x02\x01\x01" + b"\0" * 2000,
    b"PK\x03\x04" + b"\0" * 2000,
    b"<html><body>not audio</body></html>\n" * 40,
], ids=["png", "elf", "zip", "html"])
def test_non_audio_renamed_to_wav_is_422(client, scratch, data):
    r = upload(client, data, filename=b"song.wav")
    assert_refused(r, scratch, 422, "audio_unreadable", "audio_unreadable")
    assert client.stt.requests == []


@pytest.mark.parametrize("keep", [44, 1000, 8000], ids=["header-only", "early-cut", "half"])
def test_truncated_wav_is_422(client, scratch, keep):
    r = upload(client, silent_wav_bytes()[:keep], filename=b"cut.wav")
    assert_refused(r, scratch, 422, "audio_unreadable", "audio_unreadable")
    assert client.stt.requests == []


@needs_ffmpeg
@pytest.mark.parametrize("suffix,keep", [(".mp3", 100), (".flac", 200)])
def test_truncated_compressed_audio_is_422(client, scratch, good, suffix, keep):
    r = upload(client, good[suffix][:keep], filename=f"cut{suffix}".encode())
    assert_refused(r, scratch, 422, "audio_unreadable", "audio_unreadable")
    assert client.stt.requests == []


def test_wav_header_claiming_a_huge_size_is_422(client, scratch):
    r = upload(client, huge_header_wav(), filename=b"huge.wav")
    assert_refused(r, scratch, 422, "audio_unreadable", "audio_unreadable")
    assert client.stt.requests == []


# ----------------------------------------------------------------------
# Hostile file names: refused at the intake, before anything is written
# ----------------------------------------------------------------------

@pytest.mark.parametrize("filename", [
    b"../../../../etc/cron.d/evil.wav",
    b"..\\..\\windows\\evil.wav",
    b"clips/../../evil.wav",
    b"..",
], ids=["dotdot-slash", "dotdot-backslash", "dotdot-middle", "dotdot-only"])
def test_file_name_with_dotdot_is_400(client, scratch, filename):
    r = upload(client, silent_wav_bytes(), filename=filename)
    assert_refused(r, scratch, 400, "bad_request", "bad_filename")
    assert client.stt.requests == []


@pytest.mark.parametrize("filename", [b"clip\x00.wav", b"clip.wav\x00.exe", b"\x00", b"clip\x1b[31m.wav",
                                      b"clip\x7f.wav"])
def test_file_name_with_nul_or_control_bytes_is_400(client, scratch, filename):
    r = upload(client, silent_wav_bytes(), filename=filename)
    assert_refused(r, scratch, 400, "bad_request", "bad_filename")


@pytest.mark.parametrize("filename,wording", [
    (b"a" * 252 + b".wav", "bad_filename"),
    ("\u00e9".encode() * 130 + b".wav", "bad_filename"),
    # Newer python-multipart releases refuse a header this long before the name is read
    # (bad_request wording); the release that Python 3.9 gets lets it through to the name check.
    (b"a" * 5000 + b".wav", ("bad_request", "bad_filename")),
], ids=["256-bytes", "264-bytes-utf8", "5004-bytes"])
def test_very_long_file_name_is_400(client, scratch, filename, wording):
    r = upload(client, silent_wav_bytes(), filename=filename)
    wordings = wording if isinstance(wording, tuple) else (wording,)
    assert_refused(r, scratch, 400, "bad_request", *wordings)


# ----------------------------------------------------------------------
# Multipart shape
# ----------------------------------------------------------------------

def test_multipart_with_1000_parts_is_400(client, scratch):
    parts = [part("audio", silent_wav_bytes(), filename=b"clip.wav")]
    parts += [part(f"f{i}", b"x") for i in range(999)]
    r = send(client, body_of(*parts))
    assert_refused(r, scratch, 400, "bad_request", "bad_request")
    assert client.stt.requests == []


def test_multipart_with_1000_audio_parts_is_400(client, scratch):
    parts = [part("audio", b"\x80" * 10, filename=f"c{i}.wav".encode()) for i in range(1000)]
    r = send(client, body_of(*parts))
    assert_refused(r, scratch, 400, "bad_request", "bad_request")


def test_part_cap_leaves_room_for_the_real_fields():
    assert MAX_PARTS >= 3  # audio, language, translate_to


# ----------------------------------------------------------------------
# Hostile text fields: refused before any model call
# ----------------------------------------------------------------------

@pytest.mark.parametrize("value", SHELL_VALUES + NEWLINE_VALUES)
def test_hostile_language_is_400(client, scratch, value):
    r = upload(client, silent_wav_bytes(), language=value)
    assert_refused(r, scratch, 400, "unsupported_language", "unsupported_source_language")
    assert client.stt.requests == []


@pytest.mark.parametrize("value", SHELL_VALUES + NEWLINE_VALUES)
def test_hostile_translate_to_is_400(client, scratch, value):
    r = upload(client, silent_wav_bytes(), translate_to=value)
    assert_refused(r, scratch, 400, "unsupported_language", "unsupported_language")
    assert client.stt.requests == []


@pytest.mark.parametrize("field", ["language", "translate_to"])
def test_10_kb_field_is_400(client, scratch, field):
    assert len(TEN_KB) > MAX_FIELD_BYTES
    r = upload(client, silent_wav_bytes(), **{field: TEN_KB})
    assert_refused(r, scratch, 400, "bad_request", "bad_request")
    assert client.stt.requests == []


def test_missing_file_is_left_to_ffprobe(tmp_path):
    assert wav_claims_more_than_it_holds(tmp_path / "gone.wav") is False


def junk_chunk_wav(chunks: int) -> bytes:
    """A valid 0.2 s WAV with `chunks` empty JUNK chunks between fmt and data."""
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + struct.pack("<HHIIHH", 1, 1, 8000, 8000, 1, 8)
    body += b"JUNK\0\0\0\0" * chunks
    body += b"data" + struct.pack("<I", 1600) + b"\x80" * 1600
    return b"RIFF" + struct.pack("<I", len(body)) + body


@pytest.mark.parametrize("chunks", [63, 100, 200_000])
def test_valid_wav_with_many_chunks_before_data_is_left_to_ffprobe(tmp_path, chunks):
    """The walk is bounded, but reaching the bound is not proof of a lie: ffprobe decides."""
    path = tmp_path / "chunks.wav"
    path.write_bytes(junk_chunk_wav(chunks))
    assert wav_claims_more_than_it_holds(path) is False


@needs_ffmpeg
def test_valid_wav_with_63_junk_chunks_is_200(client, scratch):
    r = upload(client, junk_chunk_wav(63), filename=b"chunks.wav")
    assert r.status_code == 200, r.text
    assert_scratch_empty(scratch)


# ----------------------------------------------------------------------
# Order: both language fields are refused before the audio is probed
# ----------------------------------------------------------------------

@pytest.mark.parametrize("field", ["language", "translate_to"])
def test_bad_language_is_refused_before_the_audio_is_probed(client, scratch, monkeypatch, field):
    def probe(path):
        raise AssertionError("probe_duration ran for a request with a bad language field")

    monkeypatch.setattr(main, "probe_duration", probe)
    r = upload(client, silent_wav_bytes(), **{field: "en; rm -rf /"})
    assert r.status_code == 400, r.text
    assert r.json()["error"] == "unsupported_language"
    assert_scratch_empty(scratch)


@pytest.mark.parametrize("field,wording", [("language", "unsupported_source_language"),
                                           ("translate_to", "unsupported_language")])
def test_unreadable_audio_with_a_bad_language_is_400_not_422(client, scratch, field, wording):
    r = upload(client, b"not audio at all" * 50, filename=b"junk.wav", **{field: "klingon"})
    assert_refused(r, scratch, 400, "unsupported_language", wording)
