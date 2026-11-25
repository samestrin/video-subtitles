"""
service/schemas.py - the JSON that POST /v1/subtitles answers with.

`stages` is an ordered list of the seven STAGE_IDS, each `ran` or `skipped`,
with an optional count and integer milliseconds. It carries numbers only,
never transcript text.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel

STAGE_IDS = (
    "audio_extracted",
    "transcribed",  # count: words
    "speech_found",  # count: speech regions
    "cues_built",  # count: cues before line rules
    "lines_wrapped",  # count: cues after line rules
    "repetition_check",  # count: repeated runs
    "translated",  # count: chat passes
)


class Cue(BaseModel):
    start: float
    end: float
    text: str


class Stage(BaseModel):
    id: str
    status: Literal["ran", "skipped"]
    count: Optional[int] = None
    ms: int


class Translation(BaseModel):
    language: str
    cues: List[Cue]


class SubtitlesResponse(BaseModel):
    language: str
    cues: List[Cue]
    translation: Optional[Translation] = None
    srt: str
    vtt: str
    translated_srt: Optional[str] = None
    translated_vtt: Optional[str] = None
    translation_error: Optional[str] = None
    duration: float
    stages: List[Stage]


class ErrorResponse(BaseModel):
    error: str
    message: str
