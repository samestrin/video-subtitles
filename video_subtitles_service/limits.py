"""
video_subtitles_service/limits.py - upload limits for the subtitle service.

- BodySizeLimitMiddleware: an ASGI byte counter. It refuses a request whose
  Content-Length is over the body cap without reading it, and counts the bytes
  as they arrive so a missing or lying Content-Length cannot get past it.
- save_upload: streams the multipart body straight into the request temp dir,
  counting the audio part against the 25 MB cap as it is written.
- probe_duration: reads the duration with ffprobe, for any format it supports,
  after refusing a WAV whose header claims more audio than was uploaded.
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from python_multipart.multipart import MultipartParseError, MultipartParser, parse_options_header
from video_subtitles_service.errors import ERROR_MESSAGES
from starlette.requests import Request
from starlette.responses import JSONResponse

AUDIO_SIZE_CAP = 25_000_000
# Room for the multipart boundaries, part headers and the small text fields.
MULTIPART_ALLOWANCE = 64 * 1024
BODY_SIZE_CAP = AUDIO_SIZE_CAP + MULTIPART_ALLOWANCE
MAX_FIELD_BYTES = 1024
# The web client sends three parts (audio, language, translate_to); the rest is headroom.
MAX_PARTS = 16
MAX_FILENAME_BYTES = 255
MAX_WAV_CHUNKS = 64  # chunks read before the data chunk

DEMO_DURATION_CAP = 180.0
VISITOR_DURATION_CAP = 900.0
FFPROBE_TIMEOUT = 30.0

AUDIO_FIELD = "audio"


class ServiceError(Exception):
    """A service error with a fixed code and fixed wording."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(code)
        self.status = status
        self.code = code
        self.message = message

    def response(self) -> JSONResponse:
        return JSONResponse({"error": self.code, "message": self.message}, status_code=self.status)


class LimitError(ServiceError):
    """A client-side error with a fixed code and fixed wording."""


def audio_too_large() -> LimitError:
    return LimitError(
        413, "audio_too_large",
        ERROR_MESSAGES["audio_too_large"].format(limit="25 MB", bytes=f"{AUDIO_SIZE_CAP:,}"),
    )


def audio_too_long(cap: float) -> LimitError:
    return LimitError(
        422, "audio_too_long",
        ERROR_MESSAGES["audio_too_long"].format(seconds=int(cap)),
    )


def audio_unreadable() -> LimitError:
    return LimitError(422, "audio_unreadable", ERROR_MESSAGES["audio_unreadable"])


def missing_audio() -> LimitError:
    return LimitError(422, "missing_audio", ERROR_MESSAGES["missing_audio"])


def bad_request() -> LimitError:
    return LimitError(400, "bad_request", ERROR_MESSAGES["bad_request"])


def bad_filename() -> LimitError:
    return LimitError(400, "bad_request", ERROR_MESSAGES["bad_filename"])


# ----------------------------------------------------------------------
# ASGI byte counter
# ----------------------------------------------------------------------

class BodySizeLimitMiddleware:
    """Rejects request bodies over `max_body` bytes before they are fully read."""

    def __init__(self, app, max_body: int = BODY_SIZE_CAP):
        self.app = app
        self.max_body = max_body

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        length = None
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                length = value
        if length is not None:
            try:
                declared = int(length)
            except ValueError:
                await bad_request().response()(scope, receive, send)
                return
            if declared > self.max_body:
                await audio_too_large().response()(scope, receive, send)
                return

        received = 0

        async def counted_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body:
                    raise audio_too_large()
            return message

        await self.app(scope, counted_receive, send)


# ----------------------------------------------------------------------
# Streaming multipart intake
# ----------------------------------------------------------------------

@dataclass
class Upload:
    path: Path
    filename: str
    content_type: str
    fields: Dict[str, str] = field(default_factory=dict)


_SAFE_SUFFIX = re.compile(r"^\.[A-Za-z0-9]{1,8}$")


def _safe_suffix(filename: str) -> str:
    """Keep only a plain extension from the client's name; the name itself is never a path."""
    suffix = Path(filename.replace("\\", "/")).suffix
    return suffix.lower() if _SAFE_SUFFIX.match(suffix) else ""


def _hostile_filename(filename: str) -> bool:
    """A control character (NUL included), a `..` component or over 255 bytes: no file picker sends that."""
    if len(filename.encode("utf-8")) > MAX_FILENAME_BYTES:
        return True
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in filename):
        return True
    return ".." in filename.replace("\\", "/").split("/")


async def save_upload(request: Request, dest_dir: Path) -> Upload:
    """Stream the multipart body into dest_dir, enforcing the audio size cap as bytes arrive."""
    ctype, params = parse_options_header(request.headers.get("content-type", ""))
    boundary = params.get(b"boundary")
    if ctype != b"multipart/form-data" or not boundary:
        raise bad_request()

    state = {"headers": {}, "field": b"", "value": b"", "name": None, "text": None, "file": None,
             "size": 0, "ended": False, "parts": 0}
    upload: Optional[Upload] = None
    fields: Dict[str, str] = {}
    open_files: List = []

    def on_part_begin():
        state["parts"] += 1
        if state["parts"] > MAX_PARTS:
            raise bad_request()
        state.update(headers={}, name=None, text=None, file=None, size=0)

    def on_header_field(data, start, end):
        state["field"] += data[start:end]

    def on_header_value(data, start, end):
        state["value"] += data[start:end]

    def on_header_end():
        state["headers"][state["field"].lower()] = state["value"]
        state["field"] = b""
        state["value"] = b""

    def on_headers_finished():
        nonlocal upload
        _, disp = parse_options_header(state["headers"].get(b"content-disposition", b""))
        name = disp.get(b"name", b"").decode("utf-8", "replace")
        state["name"] = name
        if name == AUDIO_FIELD:
            if upload is not None:
                raise bad_request()
            filename = disp.get(b"filename", b"").decode("utf-8", "replace")
            if _hostile_filename(filename):
                raise bad_filename()
            path = dest_dir / ("upload" + _safe_suffix(filename))
            f = open(path, "wb")
            open_files.append(f)
            state["file"] = f
            upload = Upload(
                path=path,
                filename=Path(filename.replace("\\", "/")).name,
                content_type=state["headers"].get(b"content-type", b"").decode("latin-1"),
            )
        else:
            state["text"] = bytearray()

    def on_part_data(data, start, end):
        chunk = data[start:end]
        if state["file"] is not None:
            state["size"] += len(chunk)
            if state["size"] > AUDIO_SIZE_CAP:
                raise audio_too_large()
            state["file"].write(chunk)
        else:
            state["text"] += chunk
            if len(state["text"]) > MAX_FIELD_BYTES:
                raise bad_request()

    def on_part_end():
        if state["file"] is not None:
            state["file"].close()
        elif state["name"]:
            fields[state["name"]] = state["text"].decode("utf-8", "replace")

    def on_end():
        state["ended"] = True

    parser = MultipartParser(boundary, {
        "on_part_begin": on_part_begin,
        "on_header_field": on_header_field,
        "on_header_value": on_header_value,
        "on_header_end": on_header_end,
        "on_headers_finished": on_headers_finished,
        "on_part_data": on_part_data,
        "on_part_end": on_part_end,
        "on_end": on_end,
    })
    try:
        async for chunk in request.stream():
            if chunk:
                parser.write(chunk)
        parser.finalize()
    except MultipartParseError as exc:
        raise bad_request() from exc
    finally:
        for f in open_files:
            f.close()

    if not state["ended"]:
        raise bad_request()  # the body stopped before the closing boundary
    if upload is None:
        raise missing_audio()
    upload.fields = fields
    return upload


# ----------------------------------------------------------------------
# Duration
# ----------------------------------------------------------------------

def duration_cap_for(kind: str) -> float:
    """900 s for a visitor's own key (credential kind `model_key`), otherwise the stricter demo cap."""
    return VISITOR_DURATION_CAP if kind == "model_key" else DEMO_DURATION_CAP


def wav_claims_more_than_it_holds(path: Path) -> bool:
    """True for a RIFF/WAVE file whose data chunk claims more bytes than the file holds.

    That is a truncated upload or a header that lies about its size; ffprobe
    reads either one quietly from what is there. A WAV streamed with an
    unknown size (0xFFFFFFFF) is refused too. Anything that is not RIFF/WAVE, has
    no data chunk, or has over 64 chunks before its data (the walk gives up) is
    left to ffprobe.
    """
    try:
        size = path.stat().st_size
    except OSError:
        return False
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return False
        pos = 12
        for _ in range(MAX_WAV_CHUNKS):
            if pos + 8 > size:
                return False
            f.seek(pos)
            chunk_id, chunk_size = struct.unpack("<4sI", f.read(8))
            if chunk_id == b"data":
                return chunk_size > size - pos - 8
            pos += 8 + chunk_size + (chunk_size & 1)
    return False  # too many chunks to walk: not proof of a lie, so ffprobe decides


def probe_duration(path: Path) -> float:
    """Duration in seconds read with ffprobe; any unreadable file is a plain 422."""
    if wav_claims_more_than_it_holds(path):
        raise audio_unreadable()
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe is not installed")
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path.resolve())],
            capture_output=True, text=True, timeout=FFPROBE_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        raise audio_unreadable() from exc
    try:
        duration = float(proc.stdout.strip())
    except ValueError:
        duration = -1.0
    if proc.returncode != 0 or not duration > 0:
        raise audio_unreadable()
    return duration
