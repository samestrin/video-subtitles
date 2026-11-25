"""
Small OpenAI-compatible speech-to-text server for NVIDIA Parakeet TDT (NeMo).

It answers POST /v1/audio/transcriptions with the same verbose_json shape as
faster-whisper-server (segments with word timings), so video_subtitles.py can
use it through --api-url with no code change.

Long audio is cut into chunks at the quietest point near each chunk edge, so
memory stays flat for full episodes.
"""

import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

import nemo.collections.asr as nemo_asr

MODEL_NAME = os.environ.get("PARAKEET_MODEL", "nvidia/parakeet-tdt-0.6b-v3")
CHUNK_SECONDS = float(os.environ.get("PARAKEET_CHUNK_SECONDS", "120"))
CUT_SEARCH_SECONDS = 10.0
BATCH_SIZE = int(os.environ.get("PARAKEET_BATCH_SIZE", "4"))
SAMPLE_RATE = 16000

model = nemo_asr.models.ASRModel.from_pretrained(MODEL_NAME)
if torch.cuda.is_available():
    model = model.cuda()
model.eval()
# One request at a time on the GPU
gpu_lock = threading.Lock()

app = FastAPI(title="parakeet-asr")


def load_audio(path: Path) -> np.ndarray:
    """Decodes any audio or video file to 16 kHz mono float32 with FFmpeg."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
         "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise HTTPException(400, f"Could not decode audio: {proc.stderr.decode(errors='replace')[:500]}")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def chunk_bounds(audio: np.ndarray) -> List[Tuple[int, int]]:
    """Splits audio into chunks of about CHUNK_SECONDS, cutting at the quietest 100 ms
    in the last CUT_SEARCH_SECONDS of each chunk so words are not cut in half."""
    n = len(audio)
    size = int(CHUNK_SECONDS * SAMPLE_RATE)
    search = int(CUT_SEARCH_SECONDS * SAMPLE_RATE)
    frame = int(0.1 * SAMPLE_RATE)
    bounds = []
    start = 0
    while n - start > size:
        lo = start + size - search
        window = audio[lo:start + size]
        frames = len(window) // frame
        energy = (window[: frames * frame].reshape(frames, frame) ** 2).mean(axis=1)
        cut = lo + int(np.argmin(energy)) * frame + frame // 2
        bounds.append((start, cut))
        start = cut
    bounds.append((start, n))
    return bounds


def transcribe(audio: np.ndarray) -> Tuple[List[dict], List[dict]]:
    """Returns (segments, words) with times in seconds from the start of the audio."""
    bounds = chunk_bounds(audio)
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, (s, e) in enumerate(bounds):
            p = Path(tmp) / f"chunk_{i:04d}.wav"
            sf.write(p, audio[s:e], SAMPLE_RATE)
            paths.append(str(p))
        with gpu_lock, torch.inference_mode():
            hyps = model.transcribe(paths, batch_size=BATCH_SIZE, timestamps=True)
    if isinstance(hyps, tuple):  # older NeMo returns (best, all)
        hyps = hyps[0]

    segments: List[dict] = []
    all_words: List[dict] = []
    for (s, _), hyp in zip(bounds, hyps):
        offset = s / SAMPLE_RATE
        stamps = getattr(hyp, "timestamp", None) or {}
        words = [
            {"word": w["word"], "start": round(w["start"] + offset, 3),
             "end": round(w["end"] + offset, 3), "probability": 1.0}
            for w in stamps.get("word", []) if str(w.get("word", "")).strip()
        ]
        segs = stamps.get("segment", []) or []
        if not segs and words:
            segs = [{"start": words[0]["start"] - offset, "end": words[-1]["end"] - offset}]
        # Each word goes to the last segment that starts at or before it
        chunk_segments = [
            {"start": round(sg["start"] + offset, 3), "end": round(sg["end"] + offset, 3), "words": []}
            for sg in segs
        ]
        for w in words:
            target = chunk_segments[0]
            for sg in chunk_segments:
                if sg["start"] <= w["start"] + 0.01:
                    target = sg
            target["words"].append(w)
        for sg in chunk_segments:
            if sg["words"]:
                sg["text"] = " ".join(w["word"] for w in sg["words"])
                sg["start"] = min(sg["start"], sg["words"][0]["start"])
                sg["end"] = max(sg["end"], sg["words"][-1]["end"])
                segments.append(sg)
        all_words.extend(words)

    for i, sg in enumerate(segments):
        sg["id"] = i
    return segments, all_words


@app.get("/health")
def health():
    return PlainTextResponse("OK")


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "nvidia"}]}


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model_name: Optional[str] = Form(None, alias="model"),
    language: Optional[str] = Form(None),
    response_format: str = Form("json"),
):
    suffix = Path(file.filename or "audio").suffix or ".bin"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        while chunk := await file.read(1 << 20):
            tmp.write(chunk)
        tmp.flush()
        audio = load_audio(Path(tmp.name))

    duration = len(audio) / SAMPLE_RATE
    if duration == 0:
        segments, words = [], []
    else:
        segments, words = transcribe(audio)
    text = " ".join(sg["text"] for sg in segments)

    if response_format == "text":
        return PlainTextResponse(text)
    if response_format != "verbose_json":
        return {"text": text}
    # Parakeet detects the language internally but does not report it; echo the request
    return JSONResponse({
        "task": "transcribe",
        "language": language,
        "duration": round(duration, 3),
        "text": text,
        "segments": segments,
        "words": words,
    })


@app.post("/v1/audio/translations")
def translations():
    raise HTTPException(400, "Parakeet does not translate. Use --translate-to with a text LLM instead.")
