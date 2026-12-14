"""
video_subtitles_service/main.py - the subtitle API service (FastAPI).

Every upload lives in its own request temp dir (tempfile.mkdtemp, under
$VIDEO_SUBTITLES_SERVICE_TMPDIR when set), removed in a `finally` whatever
happens. Nothing is written anywhere else.

Every model route depends on `require_credentials` (video_subtitles_service/credentials.py):
the key and the base URL come from the request headers and the presets file,
never from the server's environment.

Run with: uvicorn video_subtitles_service.main:app
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.staticfiles import StaticFiles

from video_subtitles_service.credentials import Credentials, demo_code_error, public_presets, require_credentials
from video_subtitles_service.errors import ERROR_MESSAGES
from video_subtitles_service.limits import (
    BODY_SIZE_CAP,
    BodySizeLimitMiddleware,
    LimitError,
    audio_too_long,
    audio_unreadable,
    probe_duration,
    save_upload,
)
from video_subtitles_service.schemas import STAGE_IDS, Cue, ErrorResponse, Stage, SubtitlesResponse, Translation
from video_subtitles_service.settings import max_concurrent_jobs
from video_subtitles_service.translate import TranslationResult, source_language, target_language, translate
from video_subtitles import (
    InferenceError,
    PipelineResult,
    SubtitleCue,
    TranslationError,
    build_cues,
    extract_audio_track,
    render_srt,
    render_vtt,
)

TMPDIR_ENV = "VIDEO_SUBTITLES_SERVICE_TMPDIR"
GENERIC_ERROR = ERROR_MESSAGES["internal_error"]
STT_TIMEOUT = 120.0  # seconds for the speech-to-text call
STT_FAILED_MESSAGE = ERROR_MESSAGES["stt_failed"]
STT_TIMEOUT_MESSAGE = ERROR_MESSAGES["stt_timeout"]
TRANSLATION_FAILED_MESSAGE = ERROR_MESSAGES["translation_failed"]
TOO_MANY_JOBS_MESSAGE = ERROR_MESSAGES["too_many_jobs"]
RETRY_AFTER_SECONDS = 1  # seconds a 429 from the concurrency cap asks the client to wait

# The multipart body, declared for the OpenAPI document only: video_subtitles_service/limits.py
# parses it by hand, so FastAPI has no signature to publish.
REQUEST_BODY = {
    "required": True,
    "content": {
        "multipart/form-data": {
            "schema": {
                "type": "object",
                "required": ["audio"],
                "properties": {
                    "audio": {"type": "string", "format": "binary",
                              "description": "The audio track; 25 MB at most."},
                    "language": {"type": "string",
                                 "description": "Optional speech-to-text language code, such as es."},
                    "translate_to": {"type": "string",
                                     "description": "Optional target language code, such as en."},
                },
            }
        }
    },
}

log = logging.getLogger("video_subtitles.service")

# How many subtitle jobs are running right now. Read and written only in the
# event loop, with no `await` between the check and the increment, so no lock
# is needed: the blocking pipeline work runs in a worker thread, not here.
_running_jobs = 0


def _try_acquire_job_slot() -> bool:
    """Take one of the `max_concurrent_jobs` slots; False when they are all busy."""
    global _running_jobs
    if _running_jobs >= max_concurrent_jobs():
        return False
    _running_jobs += 1
    return True


def _release_job_slot() -> None:
    global _running_jobs
    _running_jobs -= 1


def too_many_jobs_response() -> JSONResponse:
    return JSONResponse(
        {"error": "too_many_jobs", "message": TOO_MANY_JOBS_MESSAGE},
        status_code=429,
        headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
    )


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
    return JSONResponse({"error": "bad_request", "message": ERROR_MESSAGES["invalid_request"]}, status_code=400)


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
    extract_ms: int = 0  # time spent making wav_path


def _ms(seconds: float) -> int:
    return int(round(seconds * 1000))


def pipeline_error(exc: RuntimeError, creds: Credentials) -> LimitError:
    """A fixed code and wording for a failed model call; the upstream text is dropped.

    TranslationError and InferenceError are RuntimeErrors too, so they are matched first.
    """
    used_up = demo_code_error(exc, creds)
    if used_up is not None:
        return used_up
    if isinstance(exc, TranslationError):
        return LimitError(502, "translation_failed", TRANSLATION_FAILED_MESSAGE)
    if isinstance(exc, InferenceError):
        return LimitError(502, "stt_failed", STT_FAILED_MESSAGE)
    if isinstance(exc.__cause__, httpx.TimeoutException):
        return LimitError(504, "stt_timeout", STT_TIMEOUT_MESSAGE)
    return LimitError(502, "stt_failed", STT_FAILED_MESSAGE)


def cue_list(cues: List[SubtitleCue]) -> List[Cue]:
    # Seconds rounded to milliseconds, as in the SRT, so the JSON and the SRT carry the same times.
    return [Cue(start=round(c.start, 3), end=round(c.end, 3), text=c.text) for c in cues]


def stage_list(job: Job, result: PipelineResult, translation: Optional[TranslationResult] = None) -> List[Stage]:
    """build_cues' per-step numbers, and the translation's chat calls, as the seven ordered stages."""
    st = result.stages

    def ran(count: Optional[int], seconds: float) -> Dict[str, Any]:
        return {"status": "ran", "count": count, "ms": _ms(seconds)}

    regions = st["speech_regions"]
    by_id = {
        "audio_extracted": {"status": "ran", "ms": job.extract_ms},
        "transcribed": ran(st["transcribed"]["words"], st["transcribed"]["seconds"]),
        "speech_found": (ran(regions["found"], regions["seconds"]) if regions["found"] is not None
                         else {"status": "skipped", "ms": _ms(regions["seconds"])}),
        # build_cues times chunking and the line rules as one step (line_rules):
        # its time goes on lines_wrapped, and cues_built gets 0.
        "cues_built": ran(st["line_rules"]["cues_in"], 0.0),
        "lines_wrapped": ran(st["line_rules"]["cues_out"], st["line_rules"]["seconds"]),
        "repetition_check": ran(st["repetition_guard"]["runs"], st["repetition_guard"]["seconds"]),
        "translated": (ran(translation.chat_calls, translation.seconds) if translation is not None
                       else {"status": "skipped", "ms": 0}),
    }
    return [Stage(id=sid, **by_id[sid]) for sid in STAGE_IDS]


def run_job(job: Job) -> Dict[str, Any]:
    """Speech-to-text, the pipeline and the optional translation, rendered as SRT and VTT."""
    creds = job.credentials
    target = target_language(job.fields.get("translate_to"))  # checked before any model call
    try:
        result = build_cues(
            job.wav_path,
            stt_audio_path=job.audio_path,
            stt_content_type=job.content_type or None,
            api_url=creds.base_url,
            api_key=creds.api_key,
            remote_model=creds.stt_model,
            language=source_language(job.fields.get("language")),
            api_timeout=STT_TIMEOUT,
            show_progress=False,
        )
    except RuntimeError as exc:
        # Type name only: the message can carry the upstream body or the URL.
        log.warning("model call failed: %s", type(exc).__name__)
        raise pipeline_error(exc, creds) from None
    translation = translate(result.cues, result.language, target, creds) if target else None
    translated = translation.cues if translation is not None else None
    stages = stage_list(job, result, translation)
    response = SubtitlesResponse(
        language=result.language,
        cues=cue_list(result.cues),
        translation=Translation(language=target, cues=cue_list(translated)) if translated is not None else None,
        srt=render_srt(result.cues),
        vtt=render_vtt(result.cues),
        translated_srt=render_srt(translated) if translated is not None else None,
        translated_vtt=render_vtt(translated) if translated is not None else None,
        translation_error=translation.error if translation is not None else None,
        duration=round(job.duration, 3),
        stages=stages,
    ).model_dump(exclude={"stages"})
    response["stages"] = [s.model_dump(exclude_none=True) for s in stages]  # count is left out, not null
    return response


def prepare_wav(stack: contextlib.ExitStack, job_dir: Path, audio_path: Path) -> Path:
    """Make the voice-detection WAV inside the request temp dir."""
    try:
        return stack.enter_context(extract_audio_track(audio_path, temp_dir=job_dir))
    except (RuntimeError, FileNotFoundError) as exc:
        raise audio_unreadable() from exc


def _process(job_dir: Path, upload, duration: float, creds: Credentials) -> Dict[str, Any]:
    with contextlib.ExitStack() as stack:
        clock = time.perf_counter()
        wav_path = prepare_wav(stack, job_dir, upload.path)
        extract_ms = _ms(time.perf_counter() - clock)
        job = Job(
            audio_path=upload.path,
            wav_path=wav_path,
            filename=upload.filename,
            content_type=upload.content_type,
            duration=duration,
            duration_cap=creds.duration_cap,
            credentials=creds,
            fields=upload.fields,
            extract_ms=extract_ms,
        )
        return run_job(job)


@app.get("/healthz")
async def healthz() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/presets")
async def presets() -> Dict[str, List[Dict[str, str]]]:
    """Preset ids, labels and models for the key panel; no URLs, no keys."""
    return {"presets": public_presets()}


@app.post(
    "/v1/subtitles",
    response_model=SubtitlesResponse,
    openapi_extra={"requestBody": REQUEST_BODY},
    responses={code: {"model": ErrorResponse} for code in (400, 401, 413, 422, 429, 500, 502, 503, 504)},
)
async def subtitles(request: Request, creds: Credentials = Depends(require_credentials)) -> JSONResponse:
    if not _try_acquire_job_slot():
        return too_many_jobs_response()
    job_dir = None
    try:
        job_dir = Path(tempfile.mkdtemp(prefix="vs-job-", dir=os.environ.get(TMPDIR_ENV) or None))
        upload = await save_upload(request, job_dir)
        # Both language fields are checked before the audio is probed and before any model call.
        source_language(upload.fields.get("language"))
        target_language(upload.fields.get("translate_to"))
        duration = await run_in_threadpool(probe_duration, upload.path)
        if duration > creds.duration_cap:
            raise audio_too_long(creds.duration_cap)
        result = await run_in_threadpool(_process, job_dir, upload, duration, creds)
        return JSONResponse(result)
    finally:
        if job_dir is not None:
            shutil.rmtree(job_dir, ignore_errors=True)
        _release_job_slot()


# The image sets VIDEO_SUBTITLES_WEB_ROOT, so the page does not depend on where the package is installed
web_root = Path(os.environ.get("VIDEO_SUBTITLES_WEB_ROOT") or Path(__file__).resolve().parent.parent / "web")
if web_root.is_dir():
    app.mount("/", StaticFiles(directory=web_root, html=True), name="web")
