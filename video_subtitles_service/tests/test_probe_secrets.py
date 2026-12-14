"""
video_subtitles_service/tests/test_probe_secrets.py - key and path leakage probe (epic 05 T2).

Two parts:

- A planted key goes in every credential header (X-Demo-Code, and X-Model-Key
  with each visitor preset), and each provider failure runs through the real
  route, build_cues and translate_cues against the local fakes
  (video_subtitles_service/tests/fake_stt.py and fake_chat.py): an invalid key,
  401 and 500 with the key echoed in the body, a timeout and malformed JSON,
  for speech-to-text and for chat. No 6-character piece of the key may show in
  the response, a log line, stdout or stderr, or a file under the scratch dir.
- The tracked repo files, and every path the Dockerfile COPYs from the build
  context, are scanned for `sk-` and `gsk_` shaped strings. No docker step: the
  built image is not scanned (decision 2026-12-07).

ffprobe and ffmpeg are stubbed as in test_subtitles.py, so this runs without them.
"""

import logging
import re
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import video_subtitles_service.credentials as credentials
import video_subtitles_service.main as main
import video_subtitles_service.translate as translate
from video_subtitles_service.tests.fake_chat import FakeChat
from video_subtitles_service.tests.fake_stt import FakeSTT
from video_subtitles_service.tests.test_subtitles import STT_REPLY, write_silence

REPO_ROOT = Path(__file__).resolve().parents[2]

# Key-shaped on purpose (mixed case and digits), so the repo scan would flag it
# without the PLANTED marker.
KEY = "sk-PLANTED-q7Xv2LmR9tW4zN8pH3cJ6dKs"
FRAGMENT = 6  # the shortest piece of the key that counts as a leak
TIMEOUT = 1.0  # seconds, for the stalled-provider cases


# ----------------------------------------------------------------------
# Leak checks
# ----------------------------------------------------------------------

def fragments(secret: str, n: int = FRAGMENT) -> set:
    """Every n-character piece of the secret."""
    return {secret[i:i + n] for i in range(len(secret) - n + 1)}


def leaked(text: str, secret: str = KEY) -> list:
    """The pieces of the secret found in text, sorted; empty when none is."""
    return sorted(f for f in fragments(secret) if f in text)


def test_leak_check_catches_any_six_character_piece():
    assert leaked(f"upstream said {KEY}")
    assert leaked("token " + KEY[:FRAGMENT]) == [KEY[:FRAGMENT]]
    assert leaked("..." + KEY[-FRAGMENT:]) == [KEY[-FRAGMENT:]]
    assert leaked("Bearer ***" + KEY[9:15] + "***")


def test_leak_check_passes_text_without_the_key():
    assert leaked("") == []
    assert leaked(KEY[:FRAGMENT - 1] + " " + KEY[FRAGMENT:2 * FRAGMENT - 1]) == []  # 5-character pieces only
    assert leaked('{"error": "stt_failed", "message": "Speech-to-text failed"}') == []
    assert leaked("sk-***redacted***") == []


def scratch_leaks(root: Path) -> list:
    """(path, pieces) for every file under root whose name or bytes hold a piece of the key."""
    found = []
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        text = rel if not path.is_file() else rel + "\n" + path.read_bytes().decode("latin-1")
        hit = leaked(text)
        if hit:
            found.append((rel, hit))
    return found


def test_scratch_check_finds_the_key_in_a_name_or_in_bytes(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "clean.txt").write_text("nothing here")
    assert scratch_leaks(tmp_path) == []
    (tmp_path / "a" / "dump.bin").write_bytes(b"\x00\xff" + KEY[3:12].encode())
    (tmp_path / f"job-{KEY[-8:]}").mkdir()
    assert [rel for rel, _ in scratch_leaks(tmp_path)] == ["a/dump.bin", f"job-{KEY[-8:]}"]


def log_text(caplog, capfd) -> str:
    """Every log line, the raw record arguments, tracebacks, and stdout/stderr."""
    out = capfd.readouterr()
    parts = [caplog.text, out.out, out.err]
    for rec in caplog.records:
        parts += [rec.getMessage(), str(rec.args), rec.exc_text or ""]
    return "\n".join(parts)


# ----------------------------------------------------------------------
# Every credential header, every provider failure, the real pipeline
# ----------------------------------------------------------------------

# name: (headers, visitor preset whose base_url is pointed at the fake, or None for the gateway)
CREDENTIAL_HEADERS = {
    "demo_code": ({"X-Demo-Code": KEY}, None),
    "openai_key": ({"X-Model-Key": KEY, "X-Model-Preset": "openai"}, "openai"),
    "groq_key": ({"X-Model-Key": KEY, "X-Model-Preset": "groq"}, "groq"),
}

INVALID_KEY = f'{{"error":{{"message":"Authentication Error, Invalid Key {KEY}","type":"auth_error","code":401}}}}'
# OpenAI's own form: the key masked except its ends, which build_cues' full-key redaction misses.
MASKED = KEY[:10] + "*" * 20 + KEY[-6:]
REJECTED_401 = f'{{"error":{{"message":"Incorrect API key provided: {MASKED}","code":"invalid_api_key"}}}}'
FAILED_500 = f'{{"error":"internal failure while serving Bearer {KEY}"}}'
MALFORMED_STT = f'{{"text": "{KEY}", "segments": [{{"start": 0.0, "end'
MALFORMED_CHAT = f'{{"choices": [{{"message": {{"content": "{{\\"translations\\": [\\"{KEY}'

# name: (stage, status, body, stalls)
FAILURES = {
    "stt_invalid_key": ("stt", 401, INVALID_KEY, False),
    "stt_401": ("stt", 401, REJECTED_401, False),
    "stt_500": ("stt", 500, FAILED_500, False),
    "stt_timeout": ("stt", 200, FAILED_500, True),
    "stt_malformed_json": ("stt", 200, MALFORMED_STT, False),
    "stt_json_without_segments": ("stt", 200, f'{{"error": "{KEY}"}}', False),
    "chat_invalid_key": ("chat", 401, INVALID_KEY, False),
    "chat_401": ("chat", 401, REJECTED_401, False),
    "chat_500": ("chat", 500, FAILED_500, False),
    "chat_timeout": ("chat", 200, FAILED_500, True),
    "chat_malformed_json": ("chat", 200, MALFORMED_CHAT, False),
}


def expected(failure: str, credential: str):
    """(status, error code) the route answers; for a 200, (200, translation_error)."""
    demo = credential == "demo_code"
    if failure in ("stt_invalid_key", "chat_invalid_key") and demo:
        return 401, "demo_code_used_up"  # the gateway's invalid-key answer, demo codes only
    if failure == "stt_timeout":
        return 504, "stt_timeout"
    if failure == "stt_malformed_json":
        return 500, "internal_error"
    if failure == "stt_json_without_segments":
        return 200, None  # read as a transcript with no speech: zero cues, nothing to translate
    if failure.startswith("stt_"):
        return 502, "stt_failed"
    if failure == "chat_timeout":
        return 200, "translation_timeout"
    return 200, "translation_failed"


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    """The request temp dirs and Python's default temp dir both live here."""
    root = tmp_path / "scratch"
    (root / "jobs").mkdir(parents=True)
    (root / "tmp").mkdir()
    monkeypatch.setenv(main.TMPDIR_ENV, str(root / "jobs"))
    monkeypatch.setenv("TMPDIR", str(root / "tmp"))
    monkeypatch.setattr(tempfile, "tempdir", str(root / "tmp"))
    return root


@pytest.fixture
def client(scratch, monkeypatch):
    """No ffprobe or ffmpeg: a fixed duration, and a silent 16 kHz WAV made inside the job dir."""
    monkeypatch.setattr(main, "probe_duration", lambda path: 2.0)
    monkeypatch.setattr(main, "prepare_wav", lambda stack, job_dir, path: write_silence(job_dir / "voice.wav"))
    monkeypatch.setattr(main, "STT_TIMEOUT", TIMEOUT)
    monkeypatch.setattr(translate, "CHAT_TIMEOUT", TIMEOUT)
    with TestClient(main.app) as c:
        yield c


def provider(stage: str, status: int, body: str, stalls: bool):
    stall = 30 if stalls else 0.0
    if stage == "stt":
        return FakeSTT(status=status, body=body, stall=stall)
    return FakeChat(STT_REPLY, respond=lambda cues, n: (status, body), stall=stall)


def point_at(monkeypatch, fake, preset):
    if preset is None:
        monkeypatch.setenv("DEMO_GATEWAY_URL", fake.url)
    else:
        moved = replace(credentials.PRESETS[preset], base_url=fake.url)
        monkeypatch.setattr(credentials, "PRESETS", {**credentials.PRESETS, preset: moved})


@pytest.mark.parametrize("credential", sorted(CREDENTIAL_HEADERS))
@pytest.mark.parametrize("failure", sorted(FAILURES))
def test_planted_key_never_leaves_on_a_provider_failure(
        failure, credential, client, scratch, tmp_path, monkeypatch, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    headers, preset = CREDENTIAL_HEADERS[credential]
    stage, status, body, stalls = FAILURES[failure]
    audio = write_silence(tmp_path / "clip.wav")
    data = {"translate_to": "en"} if stage == "chat" else None

    with provider(stage, status, body, stalls) as fake:
        point_at(monkeypatch, fake, preset)
        with open(audio, "rb") as f:
            r = client.post("/v1/subtitles", files={"audio": ("clip.wav", f, "audio/wav")},
                            data=data, headers=headers)

    # The key went all the way to the provider, through the real pipeline.
    assert fake.requests, "the provider was never called"
    assert all(req["authorization"] == f"Bearer {KEY}" for req in fake.requests)

    want_status, want_error = expected(failure, credential)
    assert r.status_code == want_status, r.text
    reply = r.json()
    assert (reply["translation_error"] if want_status == 200 else reply["error"]) == want_error

    # Nothing of the key, the provider's address or the scratch paths in the response.
    response = r.text + "\n" + "\n".join(f"{k}: {v}" for k, v in r.headers.items())
    assert leaked(response) == []
    for path_piece in ("127.0.0.1", str(scratch), "vs-job-", "voice.wav"):
        assert path_piece not in response
    assert leaked(log_text(caplog, capfd)) == []
    assert scratch_leaks(scratch) == []
    assert list((scratch / "jobs").iterdir()) == []


def test_probe_fails_when_a_route_echoes_the_provider_body(client, scratch, tmp_path, monkeypatch):
    """The probe itself, the bad way: a route that passed the upstream text on is caught."""
    def echo_upstream(exc, creds):
        return main.LimitError(502, "stt_failed", str(exc))

    monkeypatch.setattr(main, "pipeline_error", echo_upstream)
    audio = write_silence(tmp_path / "clip.wav")
    with FakeSTT(status=401, body=REJECTED_401) as fake:
        point_at(monkeypatch, fake, None)
        with open(audio, "rb") as f:
            r = client.post("/v1/subtitles", files={"audio": ("clip.wav", f, "audio/wav")},
                            headers={"X-Demo-Code": KEY})
    assert r.status_code == 502
    assert leaked(r.text)  # build_cues redacts the full key, not the provider's masked form


# ----------------------------------------------------------------------
# Repo and Docker build-context scan for sk- / gsk_ shaped strings
# ----------------------------------------------------------------------

# A prefix not glued to a word ("risk-", "task-" do not count), then 20+ key characters.
KEY_SHAPE = re.compile(rb"(?<![A-Za-z0-9])(?:sk-|gsk_)[A-Za-z0-9_-]{20,}")
# Test fixtures plant keys on purpose and say so in the key itself.
PLACEHOLDER = re.compile(rb"planted|fake", re.IGNORECASE)


def looks_like_a_key(match: bytes) -> bool:
    """Random-looking: a digit, or both cases. Hyphenated lowercase words are prose."""
    body = match.split(b"-", 1)[1] if match.startswith(b"sk-") else match[4:]
    has_digit = re.search(rb"[0-9]", body) is not None
    mixed_case = re.search(rb"[a-z]", body) is not None and re.search(rb"[A-Z]", body) is not None
    return (has_digit or mixed_case) and not PLACEHOLDER.search(match)


def dockerfile_copy_sources(dockerfile: Path) -> list:
    """The build-context paths of every COPY in the Dockerfile; COPY --from copies from a stage."""
    sources = []
    for line in dockerfile.read_text(encoding="utf-8").splitlines():
        words = line.split()
        if not words or words[0].upper() != "COPY" or any(w.startswith("--from") for w in words):
            continue
        args = [w for w in words[1:] if not w.startswith("--")]
        sources += [a.rstrip("/") for a in args[:-1]]
    return sources


def tracked_files(root: Path) -> list:
    result = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return [p for p in result.stdout.split("\0") if p]


def files_to_scan(root: Path) -> list:
    """Tracked files, plus every file on disk under a Dockerfile COPY source (untracked ones too)."""
    files = {p for p in tracked_files(root) if (root / p).is_file()}
    for source in dockerfile_copy_sources(root / "Dockerfile"):
        path = root / source
        assert path.exists(), f"the Dockerfile COPYs {source}, which is missing"
        if path.is_dir():
            files |= {str(p.relative_to(root)) for p in path.rglob("*") if p.is_file()}
        else:
            files.add(source)
    return sorted(files)


def key_shaped_strings(root: Path) -> list:
    """(path, string) for every sk- / gsk_ shaped string that is not a marked placeholder."""
    found = []
    for rel in files_to_scan(root):
        for m in KEY_SHAPE.finditer((root / rel).read_bytes()):
            if looks_like_a_key(m.group()):
                found.append((rel, m.group().decode("latin-1")))
    return found


DOCKERFILE = """\
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY app ./app
COPY --from=builder /src/vendor ./vendor
"""

# Real-looking keys, built here so this file holds no key-shaped literal.
OPENAI_KEY = "sk-" + "Ab3x" * 12
PROJECT_KEY = "sk-proj-" + "Q9_wZ-" * 10
GROQ_KEY = "gsk_" + "Zx9y" * 13


def make_tree(root: Path, files: dict, untracked: dict = None) -> Path:
    """A small git repo with a Dockerfile; `untracked` files are written but not added."""
    root.mkdir()
    for rel, text in {"Dockerfile": DOCKERFILE, "pyproject.toml": "", "README.md": "",
                      "app/__init__.py": "", **files}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    for rel, text in (untracked or {}).items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


@pytest.mark.parametrize("name, files, untracked, where, key", [
    ("tracked_sk", {"app/settings.py": f'API_KEY = "{OPENAI_KEY}"\n'}, None, "app/settings.py", OPENAI_KEY),
    ("tracked_doc", {"docs/setup.md": f"export OPENAI_API_KEY={PROJECT_KEY}\n"}, None, "docs/setup.md",
     PROJECT_KEY),
    ("tracked_gsk", {"README.md": f"Use `{GROQ_KEY}`.\n"}, None, "README.md", GROQ_KEY),
    ("copied_untracked", {}, {"app/local_secrets.py": f"KEY = '{OPENAI_KEY}'\n"}, "app/local_secrets.py",
     OPENAI_KEY),
])
def test_scan_catches_a_planted_key(tmp_path, name, files, untracked, where, key):
    root = make_tree(tmp_path / name, files, untracked)
    assert key_shaped_strings(root) == [(where, key)]


GOOD_TREES = {
    "prose": {
        "README.md": "Keys start with `sk-` (OpenAI) or `gsk_` (Groq). Paste yours in the key panel.\n",
        "docs/risk.md": "risk-assessment-2026-q4-report-final-v2 and task-runner-0123456789abcdefghij\n",
        "app/__init__.py": "PREFIXES = ('sk-', 'gsk_')\n",
    },
    "test_fixtures": {
        "app/tests.py": ('KEY = "sk-PLANTED-q7Xv2LmR9tW4zN8pH3cJ6dKs"\n'
                         'CODE = "sk-planted-FAKE-demo-code-42d8"\n'
                         'GROQ = "gsk_FAKE0123456789abcdefghijk"\n'
                         'SHORT = ["sk-test-1", "gsk_1", "sk-live-123"]\n'
                         'ENV = "sk-server-env-key-must-not-be-used"\n'),
    },
    "lockfiles_and_ignored": {
        "uv.lock": 'hash = "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"\n',
        "web/package-lock.json": '"integrity": "sha512-Ab3xAb3xAb3x+Ab3xAb3x/Ab3xAb3xAb3x=="\n',
    },
}


@pytest.mark.parametrize("name", sorted(GOOD_TREES))
def test_scan_passes_a_known_good_tree(tmp_path, name):
    # A local .env, neither tracked nor COPYed (.dockerignore drops .env*), is not flagged.
    root = make_tree(tmp_path / name, GOOD_TREES[name], {".env": f"OPENAI_API_KEY={OPENAI_KEY}\n"})
    assert key_shaped_strings(root) == []


def test_copy_sources_skip_stage_copies(tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(DOCKERFILE + "COPY --chown=app:app web/src/ ./web/src/\n")
    assert dockerfile_copy_sources(dockerfile) == ["pyproject.toml", "README.md", "app", "web/src"]


def test_real_dockerfile_copies_are_all_scanned():
    sources = dockerfile_copy_sources(REPO_ROOT / "Dockerfile")
    # The build-context files of the plan's list (uv.lock replaced requirements.txt).
    assert {"pyproject.toml", "uv.lock", "README.md", "LICENSE", "video_subtitles.py",
            "video_subtitles_service", "web/index.html", "web/THIRD_PARTY.md", "web/src",
            "web/samples"} <= set(sources)
    scanned = set(files_to_scan(REPO_ROOT))
    assert {"video_subtitles.py", "uv.lock", "web/index.html", "Dockerfile"} <= scanned
    assert any(p.startswith("web/samples/") for p in scanned)
    assert any(p.startswith("web/src/") for p in scanned)
    assert "video_subtitles_service/tests/test_probe_secrets.py" in scanned


def test_real_tree_has_no_key_shaped_string():
    assert key_shaped_strings(REPO_ROOT) == []
