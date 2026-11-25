"""
service/main.py - the subtitle API service (FastAPI).

Every upload lives in its own request temp dir (tempfile.mkdtemp, under
$VIDEO_SUBTITLES_SERVICE_TMPDIR when set), removed in a `finally` whatever
happens. Nothing is written anywhere else.

Every model route depends on `require_credentials` (service/credentials.py):
the key and the base URL come from the request headers and the presets file,
never from the server's environment.

Run with: uvicorn service.main:app
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from service.credentials import Credentials, public_presets, require_credentials
from service.limits import (
    BODY_SIZE_CAP,
    BodySizeLimitMiddleware,
    LimitError,
    audio_too_long,
    audio_unreadable,
    probe_duration,
    save_upload,
)
from video_subtitles import extract_audio_track

TMPDIR_ENV = "VIDEO_SUBTITLES_SERVICE_TMPDIR"
GENERIC_ERROR = "Something went wrong on our side. Please try again."

log = logging.getLogger("video_subtitles.service")


def generic_error_response() -> JSONResponse:
    return JSONResponse({"error": "internal_error", "message": GENERIC_ERROR}, status_code=500)


class CatchAllMiddleware:
    """Turns any unexpected exception into the fixed 500 and stops it there.

    An app-level Exception handler is not enough: Starlette's ServerErrorMiddleware
    re-raises after calling it, and the server then logs the traceback, whose text
    can carry a key or an upstream body. This logs a fixed line instead.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracked_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracked_send)
        except Exception as exc:
            # Type name and route only: never str(exc), never exc_info.
            log.error("unexpected %s in %s %s", type(exc).__name__, scope.get("method"), scope.get("path"))
            if not started:
                await generic_error_response()(scope, receive, send)


app = FastAPI(title="video-subtitles")
app.add_middleware(BodySizeLimitMiddleware, max_body=BODY_SIZE_CAP)
app.add_middleware(CatchAllMiddleware)


@app.exception_handler(LimitError)
async def limit_error_handler(request: Request, exc: LimitError) -> JSONResponse:
    return exc.response()


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's default body echoes the input, which can be a header holding a key.
    return JSONResponse({"error": "bad_request", "message": "The request is not valid."}, status_code=400)


@dataclass
class Job:
    """One upload, ready for the pipeline."""

    audio_path: Path  # the original (compressed) upload, sent to speech-to-text
    wav_path: Path  # 16 kHz mono WAV made from it, for voice detection
    filename: str
    content_type: str
    duration: float
    duration_cap: float
    credentials: Credentials  # base URL, key and models for this request's model calls
    fields: Dict[str, str] = field(default_factory=dict)


def run_job(job: Job) -> Dict[str, Any]:
    """The work done on an accepted upload. POST /v1/subtitles (T4) fills this in."""
    return {"duration": round(job.duration, 3)}


def prepare_wav(stack: contextlib.ExitStack, job_dir: Path, audio_path: Path) -> Path:
    """Make the voice-detection WAV inside the request temp dir."""
    try:
        return stack.enter_context(extract_audio_track(audio_path, temp_dir=job_dir))
    except (RuntimeError, FileNotFoundError) as exc:
        raise audio_unreadable() from exc


def _process(job_dir: Path, upload, duration: float, creds: Credentials) -> Dict[str, Any]:
    with contextlib.ExitStack() as stack:
        wav_path = prepare_wav(stack, job_dir, upload.path)
        job = Job(
            audio_path=upload.path,
            wav_path=wav_path,
            filename=upload.filename,
            content_type=upload.content_type,
            duration=duration,
            duration_cap=creds.duration_cap,
            credentials=creds,
            fields=upload.fields,
        )
        return run_job(job)


@app.get("/healthz")
async def healthz() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/presets")
async def presets() -> Dict[str, List[Dict[str, str]]]:
    """Preset ids, labels and models for the key panel; no URLs, no keys."""
    return {"presets": public_presets()}


@app.post("/v1/subtitles")
async def subtitles(request: Request, creds: Credentials = Depends(require_credentials)) -> JSONResponse:
    job_dir = Path(tempfile.mkdtemp(prefix="vs-job-", dir=os.environ.get(TMPDIR_ENV) or None))
    try:
        upload = await save_upload(request, job_dir)
        duration = await run_in_threadpool(probe_duration, upload.path)
        if duration > creds.duration_cap:
            raise audio_too_long(creds.duration_cap)
        result = await run_in_threadpool(_process, job_dir, upload, duration, creds)
        return JSONResponse(result)
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)
