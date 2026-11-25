"""
service/main.py - the subtitle API service (FastAPI).

Every upload lives in its own request temp dir (tempfile.mkdtemp, under
$VIDEO_SUBTITLES_SERVICE_TMPDIR when set), removed in a `finally` whatever
happens. Nothing is written anywhere else.

Run with: uvicorn service.main:app
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from service.limits import (
    BODY_SIZE_CAP,
    BodySizeLimitMiddleware,
    LimitError,
    audio_too_long,
    audio_unreadable,
    duration_cap_for,
    probe_duration,
    save_upload,
)
from video_subtitles import extract_audio_track

TMPDIR_ENV = "VIDEO_SUBTITLES_SERVICE_TMPDIR"
GENERIC_ERROR = "Something went wrong on our side. Please try again."

app = FastAPI(title="video-subtitles")
app.add_middleware(BodySizeLimitMiddleware, max_body=BODY_SIZE_CAP)


@app.exception_handler(LimitError)
async def limit_error_handler(request: Request, exc: LimitError) -> JSONResponse:
    return exc.response()


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    # Fixed wording only: exception text can carry paths, keys or upstream bodies.
    return JSONResponse({"error": "internal_error", "message": GENERIC_ERROR}, status_code=500)


@dataclass
class Job:
    """One upload, ready for the pipeline."""

    audio_path: Path  # the original (compressed) upload, sent to speech-to-text
    wav_path: Path  # 16 kHz mono WAV made from it, for voice detection
    filename: str
    content_type: str
    duration: float
    duration_cap: float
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


def _process(job_dir: Path, upload, duration: float, cap: float) -> Dict[str, Any]:
    with contextlib.ExitStack() as stack:
        wav_path = prepare_wav(stack, job_dir, upload.path)
        job = Job(
            audio_path=upload.path,
            wav_path=wav_path,
            filename=upload.filename,
            content_type=upload.content_type,
            duration=duration,
            duration_cap=cap,
            fields=upload.fields,
        )
        return run_job(job)


@app.get("/healthz")
async def healthz() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/subtitles")
async def subtitles(request: Request) -> JSONResponse:
    job_dir = Path(tempfile.mkdtemp(prefix="vs-job-", dir=os.environ.get(TMPDIR_ENV) or None))
    try:
        upload = await save_upload(request, job_dir)
        cap = duration_cap_for(request.headers)
        duration = await run_in_threadpool(probe_duration, upload.path)
        if duration > cap:
            raise audio_too_long(cap)
        result = await run_in_threadpool(_process, job_dir, upload, duration, cap)
        return JSONResponse(result)
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)
