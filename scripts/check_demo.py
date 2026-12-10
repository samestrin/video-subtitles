#!/usr/bin/env python3
"""scripts/check_demo.py - the operator check for the public demo host (epic 04 T6).

Run from a repo checkout with ffmpeg on PATH:

    DEMO_HOST_URL=https://subtitles.example.com DEMO_CODE=<code> python3 scripts/check_demo.py

The host URL and the demo code come from the environment. The script cuts a
5-second clip from a file in web/samples/ with ffmpeg, POSTs it to
/v1/subtitles as the `audio` multipart field with the X-Demo-Code header, and
prints one line: PASS, FAIL or SKIP. The exit code is 0 for PASS and SKIP and
1 for FAIL, so an operator's script can branch on it.

The demo code is never printed, and neither is any response body: a failure
reports the HTTP status and the response's `error` code only, and the used-up
wording is the service's own fixed message, not the body's text. A response
whose `error` is `demo_code_used_up` (what POST /v1/subtitles answers for a
spent, expired or revoked demo code) is reported as exactly that.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    # The service's wording table, when the package is not installed.
    sys.path.insert(0, str(REPO_ROOT))

from video_subtitles_service.errors import ERROR_CODES, ERROR_MESSAGES  # noqa: E402  (path set above)

HOST_ENV = "DEMO_HOST_URL"
CODE_ENV = "DEMO_CODE"
SUBTITLES_PATH = "/v1/subtitles"
AUDIO_FIELD = "audio"
CLIP_SECONDS = 5
SAMPLES_DIR = "web/samples"
CLIP_NAME = "check-demo-clip.webm"
CLIP_CONTENT_TYPE = "audio/webm"
# The service's own speech-to-text timeout is 120 s; leave room for the pipeline.
REQUEST_TIMEOUT = 180
FFMPEG_TIMEOUT = 60

USED_UP_CODE = "demo_code_used_up"
USED_UP_MESSAGE = ERROR_MESSAGES[USED_UP_CODE]

# What may be echoed from a response body: nothing, except a `language` value
# this short and plain, and an `error` code the service itself can answer (the
# wording table's keys). A wrong or hostile host could otherwise smuggle the
# demo code back out through those fields.
SAFE_LANGUAGE = re.compile(r"[A-Za-z0-9_-]{1,16}")

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"


def pick_sample(samples_dir: Path) -> Optional[Path]:
    """The first WebM sample, sorted: the same clip every run."""
    if not samples_dir.is_dir():
        return None
    samples = sorted(samples_dir.glob("*.webm"))
    return samples[0] if samples else None


def cut_clip(sample: Path, dest_dir: Path, seconds: float = CLIP_SECONDS) -> Path:
    """The first `seconds` of the sample's audio, as audio-only WebM."""
    dest = dest_dir / CLIP_NAME
    subprocess.run(
        ["ffmpeg", "-y", "-nostdin", "-loglevel", "error", "-t", str(seconds),
         "-i", str(sample), "-vn", "-c:a", "copy", str(dest)],
        check=True, capture_output=True, timeout=FFMPEG_TIMEOUT,
    )
    return dest


def multipart(clip: Path) -> Tuple[bytes, str]:
    """The upload as POST /v1/subtitles expects it: one `audio` file part."""
    boundary = "check-demo-" + uuid.uuid4().hex
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{AUDIO_FIELD}"; filename="{clip.name}"\r\n'
        f"Content-Type: {CLIP_CONTENT_TYPE}\r\n\r\n"
    ).encode()
    tail = f"\r\n--{boundary}--\r\n".encode()
    return head + clip.read_bytes() + tail, f"multipart/form-data; boundary={boundary}"


def verdict(status: int, raw: bytes) -> Tuple[str, str]:
    """One (word, detail) pair for an answered request.

    Only the status, the response's `error` code and the fixed wording table
    are used: no response text is ever returned to the caller.
    """
    if status == 200:
        try:
            payload = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            return FAIL, "the host answered 200 but not with subtitles JSON"
        cues = payload.get("cues") if isinstance(payload, dict) else None
        count = len(cues) if isinstance(cues, list) else -1
        if count < 1:
            return FAIL, "the host answered 200 but with no cues"
        language = payload.get("language")
        language = language if isinstance(language, str) and SAFE_LANGUAGE.fullmatch(language) else "unknown"
        return PASS, f"the host answered 200 with {count} cue{'s' if count != 1 else ''} (language {language})"
    error = ""
    try:
        payload = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        payload = None
    if isinstance(payload, dict) and payload.get("error") in ERROR_CODES:
        error = payload["error"]
    if error == USED_UP_CODE:
        return FAIL, USED_UP_MESSAGE
    detail = f"the host answered {status}"
    if error:
        detail += f" ({error})"
    return FAIL, detail


def send(host_url: str, code: str, clip: Path) -> Tuple[str, str]:
    """POST the clip with the demo code; returns (word, detail), never the code."""
    body, content_type = multipart(clip)
    request = urllib.request.Request(
        host_url.rstrip("/") + SUBTITLES_PATH, data=body, method="POST",
        headers={"Content-Type": content_type, "X-Demo-Code": code},
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            return verdict(response.status, response.read())
    except urllib.error.HTTPError as exc:
        try:
            return verdict(exc.code, exc.read())
        except OSError:
            return FAIL, f"the host answered {exc.code}"  # the body is unreadable: report nothing from it
    except (urllib.error.URLError, OSError) as exc:
        # Type name only: the message can carry the URL or a system detail.
        return FAIL, f"could not reach the host ({type(exc).__name__})"


def main() -> int:
    host_url = (os.environ.get(HOST_ENV) or "").strip()
    code = (os.environ.get(CODE_ENV) or "").strip()
    if not code:
        print(f"SKIP: {CODE_ENV} is not set")
        return 0
    if not host_url:
        print(f"SKIP: {HOST_ENV} is not set")
        return 0
    if shutil.which("ffmpeg") is None:
        print("SKIP: ffmpeg is not on PATH")
        return 0
    sample = pick_sample(REPO_ROOT / SAMPLES_DIR)
    if sample is None:
        print(f"FAIL: no .webm sample in {SAMPLES_DIR}")
        return 1
    with tempfile.TemporaryDirectory(prefix="check-demo-") as tmp:
        try:
            clip = cut_clip(sample, Path(tmp))
        except subprocess.SubprocessError:
            print("FAIL: ffmpeg could not cut the 5-second sample clip")
            return 1
        word, detail = send(host_url, code, clip)
    print(f"{word}: {detail}")
    return 0 if word == PASS else 1


if __name__ == "__main__":
    sys.exit(main())
