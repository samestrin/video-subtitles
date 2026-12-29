#!/usr/bin/env python3
"""
video_subtitles.py - Standalone CLI tool to extract audio from video files and
generate accurate SRT/VTT subtitle files using local Whisper inference (faster-whisper).
"""

import argparse
import contextlib
import dataclasses
import functools
import difflib
import gc
import json
import logging
import math
import mimetypes
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, Generator, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

# Third-party dependencies. faster-whisper and ctranslate2 are heavy (numpy, PyAV), so they load on
# first use, and `--version` and the home view never load them. `video_subtitles.WhisperModel` and
# `video_subtitles.ctranslate2` still resolve as module attributes (see __getattr__ below).

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:
    import httpx
except ImportError:
    httpx = None


def __getattr__(name: str) -> Any:
    """Imports faster-whisper's WhisperModel or ctranslate2 on first use and caches it."""
    if name not in ("ctranslate2", "WhisperModel"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        if name == "ctranslate2":
            import ctranslate2 as dependency
        else:
            from faster_whisper import WhisperModel as dependency
    except ImportError:
        print(
            "Error: 'faster-whisper' or 'ctranslate2' is not installed.\n"
            "Install the project's dependencies with: uv sync",
            file=sys.stderr,
        )
        sys.exit(1)
    globals()[name] = dependency
    return dependency


def _dep(name: str) -> Any:
    """A lazily imported dependency by module attribute name (a test may have patched it)."""
    return getattr(sys.modules[__name__], name)



# Supported video extensions for directory / batch scanning
VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".flv",
    ".wmv",
    ".webm",
    ".m4v",
    ".ts",
    ".mts",
    ".m2ts",
    ".ogv",
}

# Whisper language codes (mostly ISO 639-1) -> (name returned by OpenAI-style APIs, ISO 639-2/B tag).
# MP4/MOV muxers require ISO 639-2 subtitle language tags and drop 2-letter codes.
WHISPER_LANGUAGES = {
    "af": ("afrikaans", "afr"),
    "am": ("amharic", "amh"),
    "ar": ("arabic", "ara"),
    "as": ("assamese", "asm"),
    "az": ("azerbaijani", "aze"),
    "ba": ("bashkir", "bak"),
    "be": ("belarusian", "bel"),
    "bg": ("bulgarian", "bul"),
    "bn": ("bengali", "ben"),
    "bo": ("tibetan", "tib"),
    "br": ("breton", "bre"),
    "bs": ("bosnian", "bos"),
    "ca": ("catalan", "cat"),
    "cs": ("czech", "cze"),
    "cy": ("welsh", "wel"),
    "da": ("danish", "dan"),
    "de": ("german", "ger"),
    "el": ("greek", "gre"),
    "en": ("english", "eng"),
    "es": ("spanish", "spa"),
    "et": ("estonian", "est"),
    "eu": ("basque", "baq"),
    "fa": ("persian", "per"),
    "fi": ("finnish", "fin"),
    "fo": ("faroese", "fao"),
    "fr": ("french", "fre"),
    "gl": ("galician", "glg"),
    "gu": ("gujarati", "guj"),
    "ha": ("hausa", "hau"),
    "haw": ("hawaiian", "haw"),
    "he": ("hebrew", "heb"),
    "hi": ("hindi", "hin"),
    "hr": ("croatian", "hrv"),
    "ht": ("haitian creole", "hat"),
    "hu": ("hungarian", "hun"),
    "hy": ("armenian", "arm"),
    "id": ("indonesian", "ind"),
    "is": ("icelandic", "ice"),
    "it": ("italian", "ita"),
    "ja": ("japanese", "jpn"),
    "jw": ("javanese", "jav"),
    "ka": ("georgian", "geo"),
    "kk": ("kazakh", "kaz"),
    "km": ("khmer", "khm"),
    "kn": ("kannada", "kan"),
    "ko": ("korean", "kor"),
    "la": ("latin", "lat"),
    "lb": ("luxembourgish", "ltz"),
    "ln": ("lingala", "lin"),
    "lo": ("lao", "lao"),
    "lt": ("lithuanian", "lit"),
    "lv": ("latvian", "lav"),
    "mg": ("malagasy", "mlg"),
    "mi": ("maori", "mao"),
    "mk": ("macedonian", "mac"),
    "ml": ("malayalam", "mal"),
    "mn": ("mongolian", "mon"),
    "mr": ("marathi", "mar"),
    "ms": ("malay", "may"),
    "mt": ("maltese", "mlt"),
    "my": ("myanmar", "bur"),
    "ne": ("nepali", "nep"),
    "nl": ("dutch", "dut"),
    "nn": ("nynorsk", "nno"),
    "no": ("norwegian", "nor"),
    "oc": ("occitan", "oci"),
    "pa": ("punjabi", "pan"),
    "pl": ("polish", "pol"),
    "ps": ("pashto", "pus"),
    "pt": ("portuguese", "por"),
    "ro": ("romanian", "rum"),
    "ru": ("russian", "rus"),
    "sa": ("sanskrit", "san"),
    "sd": ("sindhi", "snd"),
    "si": ("sinhala", "sin"),
    "sk": ("slovak", "slo"),
    "sl": ("slovenian", "slv"),
    "sn": ("shona", "sna"),
    "so": ("somali", "som"),
    "sq": ("albanian", "alb"),
    "sr": ("serbian", "srp"),
    "su": ("sundanese", "sun"),
    "sv": ("swedish", "swe"),
    "sw": ("swahili", "swa"),
    "ta": ("tamil", "tam"),
    "te": ("telugu", "tel"),
    "tg": ("tajik", "tgk"),
    "th": ("thai", "tha"),
    "tk": ("turkmen", "tuk"),
    "tl": ("tagalog", "tgl"),
    "tr": ("turkish", "tur"),
    "tt": ("tatar", "tat"),
    "uk": ("ukrainian", "ukr"),
    "ur": ("urdu", "urd"),
    "uz": ("uzbek", "uzb"),
    "vi": ("vietnamese", "vie"),
    "yi": ("yiddish", "yid"),
    "yo": ("yoruba", "yor"),
    "yue": ("cantonese", "chi"),
    "zh": ("chinese", "chi"),
}

# Container-compliant subtitle codec for soft-embedding
EMBED_SUBTITLE_CODECS = {
    ".mp4": "mov_text",
    ".m4v": "mov_text",
    ".mov": "mov_text",
    ".mkv": "srt",
    ".webm": "webvtt",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("video_subtitles")

# Exit codes: 0 success, 1 runtime failure, 2 usage error (argparse), and 3 when videos
# were refused because their final subtitle files already exist (the sidecar guard in main).
# A runtime failure in the same run takes precedence over 3.
EXIT_SUBTITLES_EXIST = 3

# Upper bound in seconds for one ffprobe call (the same value as video_subtitles_service/limits.py FFPROBE_TIMEOUT)
FFPROBE_TIMEOUT = 30.0

# Upper bound in seconds for one ffmpeg extraction of an embedded subtitle track (extract_subtitle_track)
SUBTITLE_EXTRACT_TIMEOUT = 600.0

OUTPUT_ENV = "VIDEO_SUBTITLES_OUTPUT"
OUTPUT_MODES = ("auto", "human", "axi")


def load_env_file(path: Path = Path(__file__).resolve().parent / ".env") -> None:
    """
    Loads KEY=VALUE lines from a .env file next to this script into os.environ.
    Variables already set in the environment win, so the shell can always override .env.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        os.environ.setdefault(key, value)


load_env_file()


def _safe_float(val, default: float = 0.0) -> float:
    """Safely converts a value to a finite float with a fallback default."""
    if val is None:
        return default
    try:
        result = float(val)
    except (ValueError, TypeError):
        return default
    # Remote JSON may carry NaN/Infinity, which would crash timecode formatting
    return result if math.isfinite(result) else default


class SubtitleCue:
    """Represents a single subtitle card/cue."""

    def __init__(self, index: int, start: float, end: float, lines: Sequence[str]):
        self.index = int(index)
        self.start = max(0.0, _safe_float(start, 0.0))
        self.end = max(self.start, _safe_float(end, self.start))
        self.lines = [str(line).strip() for line in lines if line and str(line).strip()]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def __repr__(self) -> str:
        return f"<SubtitleCue #{self.index} {self.start:.2f}->{self.end:.2f} lines={len(self.lines)}>"


class WordTiming:
    """Represents word-level timing from Whisper."""

    def __init__(self, word: str, start: float, end: float, probability: float = 1.0):
        self.word = str(word).strip() if word is not None else ""
        self.start = max(0.0, _safe_float(start, 0.0))
        self.end = max(self.start, _safe_float(end, self.start))
        self.probability = _safe_float(probability, 1.0)


class InferenceError(RuntimeError):
    """Raised when local Whisper inference fails, as opposed to audio extraction or file I/O."""


class TranscriptionResult:
    """Encapsulates transcription output for a video file."""

    def __init__(
        self,
        video_path: Path,
        language: str,
        language_probability: float,
        duration: float,
        cues: List[SubtitleCue],
        holes: Optional[List["CaptionHole"]] = None,
    ):
        self.video_path = video_path
        self.language = language
        self.language_probability = language_probability
        self.duration = duration
        self.cues = cues
        self.holes = holes or []


class PipelineResult:
    """
    Output of build_cues: the cues plus per-step counts and timings (stages).
    stages holds no transcript text, only numbers, so callers can show it as is.
    """

    def __init__(
        self,
        language: str,
        language_probability: float,
        duration: float,
        cues: List[SubtitleCue],
        stages: Dict[str, Dict[str, Any]],
        holes: Optional[List["CaptionHole"]] = None,
    ):
        self.language = language
        self.language_probability = language_probability
        self.duration = duration
        self.cues = cues
        self.stages = stages
        self.holes = holes or []


# ----------------------------------------------------------------------
# Environment & Dependency Validation
# ----------------------------------------------------------------------

def check_ffmpeg_installed() -> bool:
    """Verifies that ffmpeg is available on the system PATH."""
    return shutil.which("ffmpeg") is not None


def ensure_ffmpeg() -> None:
    """Raises RuntimeError if ffmpeg is missing."""
    if not check_ffmpeg_installed():
        raise RuntimeError(
            "ffmpeg binary was not found on your system PATH.\n"
            "ffmpeg is required for audio extraction and subtitle embedding.\n"
            "Please install ffmpeg (e.g. 'brew install ffmpeg' on macOS or "
            "'sudo apt install ffmpeg' on Ubuntu) and ensure it is in your PATH."
        )


# ----------------------------------------------------------------------
# Audio Extraction
# ----------------------------------------------------------------------

@contextlib.contextmanager
def extract_audio_track(
    video_path: Path,
    timeout: float = 600.0,
    temp_dir: Optional[Path] = None,
    duration: Optional[float] = None,
) -> Generator[Path, None, None]:
    """
    Extracts the primary audio track from video_path into a temporary 16kHz mono WAV file.
    Cleans up the temporary audio file automatically via context manager.
    temp_dir: where the WAV is written (the system temp dir when None).
    duration: keep only the first this many seconds (the whole track when None).
    """
    ensure_ffmpeg()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    temp_wav: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=temp_dir) as f:
            temp_wav = Path(f.name)

        cmd = [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(video_path.resolve()),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            *(["-t", f"{duration:g}"] if duration is not None else []),
            str(temp_wav),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"FFmpeg timed out extracting audio from '{video_path.name}'."
            ) from e

        if proc.returncode != 0:
            err_msg = proc.stderr.strip() or f"FFmpeg exited with code {proc.returncode}"
            raise RuntimeError(
                f"Failed to extract audio track from '{video_path.name}': {err_msg}"
            )

        if not temp_wav.exists() or temp_wav.stat().st_size == 0:
            raise RuntimeError(
                f"Audio extraction produced an empty file for '{video_path.name}'. "
                "The video might not contain an audio stream."
            )

        yield temp_wav
    finally:
        if temp_wav is not None and temp_wav.exists():
            try:
                temp_wav.unlink()
            except OSError as e:
                logger.debug(f"Failed to delete temp file {temp_wav}: {e}")


# ----------------------------------------------------------------------
# Timecode & Formatting Helpers
# ----------------------------------------------------------------------

def format_timestamp(seconds: float, decimal_sep: str = ",") -> str:
    """
    Converts seconds into standard timecode format HH:MM:SS,mmm or HH:MM:SS.mmm.
    SRT uses ',' as decimal separator, VTT uses '.'.
    """
    if seconds < 0:
        seconds = 0.0
    total_millis = int(round(seconds * 1000.0))
    millis = total_millis % 1000
    total_secs = total_millis // 1000
    secs = total_secs % 60
    total_mins = total_secs // 60
    mins = total_mins % 60
    hours = total_mins // 60
    return f"{hours:02d}:{mins:02d}:{secs:02d}{decimal_sep}{millis:03d}"


def split_long_word(word: str, max_line_len: int = 42, max_len: Optional[int] = None) -> List[str]:
    """Splits an abnormally long single token so it never exceeds max_line_len."""
    limit = max_len if max_len is not None else max_line_len
    if len(word) <= limit:
        return [word]
    return [word[i : i + limit] for i in range(0, len(word), limit)]


def join_words_clean(words: Sequence[str]) -> str:
    """
    Joins tokens while correctly attaching punctuation and contractions
    without inserting ungrammatical spaces (e.g. 'Hello, world!' instead of 'Hello , world !').
    """
    result: List[str] = []
    for w in words:
        w_str = str(w).strip()
        if not w_str:
            continue
        # Attach trailing punctuation or contraction suffix to previous word
        if result and re.match(r"^([,.:;!?\)\}\]>%]|-(?!\w)|--|['’](s|t|d|m|re|ve|ll)\b)", w_str, re.IGNORECASE):
            result[-1] = result[-1] + w_str
        else:
            result.append(w_str)
    return " ".join(result)


def can_fit_in_cue(
    words: Sequence[str], max_line_len: int = 42, max_lines: int = 2
) -> bool:
    """
    Checks if a list of words can be arranged into at most max_lines lines,
    with each line having at most max_line_len characters.
    """
    if not words:
        return True

    # Flatten any words that individually exceed max_line_len
    flattened: List[str] = []
    for w in words:
        flattened.extend(split_long_word(w, max_line_len))

    text = join_words_clean(flattened).strip()
    if not text:
        return True
    if len(text) <= max_line_len:
        return True
    if max_lines <= 1:
        return False

    if max_lines == 2:
        for i in range(1, len(flattened)):
            line1 = join_words_clean(flattened[:i])
            line2 = join_words_clean(flattened[i:])
            if len(line1) <= max_line_len and len(line2) <= max_line_len:
                return True
        return False

    wrapped = textwrap.wrap(text, width=max_line_len)
    return len(wrapped) <= max_lines


def format_cue_lines(
    words: Sequence[str], max_line_len: int = 42, max_lines: int = 2
) -> List[str]:
    """
    Arranges words into up to max_lines lines, striving for balanced lengths
    and natural punctuation breakpoints while strictly respecting max_line_len.
    """
    flattened: List[str] = []
    for w in words:
        flattened.extend(split_long_word(w, max_line_len))

    text = join_words_clean(flattened).strip()
    if not text:
        return []
    if len(text) <= max_line_len:
        return [text]

    if max_lines == 2:
        best_split: Optional[List[str]] = None
        best_score = float("inf")
        for i in range(1, len(flattened)):
            line1 = join_words_clean(flattened[:i])
            line2 = join_words_clean(flattened[i:])
            if len(line1) <= max_line_len and len(line2) <= max_line_len:
                diff = abs(len(line1) - len(line2))
                # Slight preference for breaks at punctuation
                if line1.endswith((",", ";", ":", "-", "--", ".", "?", "!", "。", "！", "？")):
                    diff -= 4
                if diff < best_score:
                    best_score = diff
                    best_split = [line1, line2]
        if best_split is not None:
            return best_split

    # Fallback to greedy textwrap
    wrapped = textwrap.wrap(text, width=max_line_len)
    return wrapped[:max_lines]


def chunk_words_into_cues(
    words: Sequence[WordTiming],
    start_index: int = 1,
    max_line_len: int = 42,
    max_lines: int = 2,
    max_cue_duration: float = 6.0,
    max_gap_duration: float = 0.8,
) -> List[SubtitleCue]:
    """
    Groups word-level timings into clean, readable subtitle cues adhering to:
    - At most max_lines (default: 2)
    - At most max_line_len per line (default: 42)
    - Natural pause splits (> max_gap_duration)
    - Maximum duration per cue (default: 6.0s)
    """
    if not words:
        return []

    # Flatten any individual word timing that exceeds max_line_len
    # so characters are never truncated or lost
    flattened_words: List[WordTiming] = []
    for wt in words:
        if len(wt.word) > max_line_len:
            sub_words = split_long_word(wt.word, max_line_len)
            sub_dur = (wt.end - wt.start) / max(1, len(sub_words))
            for i, sw in enumerate(sub_words):
                flattened_words.append(
                    WordTiming(
                        word=sw,
                        start=wt.start + i * sub_dur,
                        end=wt.start + (i + 1) * sub_dur,
                        probability=wt.probability,
                    )
                )
        else:
            flattened_words.append(wt)
    words = flattened_words

    cues: List[SubtitleCue] = []
    current_words: List[WordTiming] = []

    def commit_current_chunk() -> None:
        nonlocal current_words
        if not current_words:
            return
        lines = format_cue_lines(
            [w.word for w in current_words],
            max_line_len=max_line_len,
            max_lines=max_lines,
        )
        if lines:
            c_start = current_words[0].start
            c_end = max(c_start + 0.1, current_words[-1].end)
            if cues and c_start < cues[-1].end:
                # Clamp previous cue end time to prevent non-monotonic overlaps
                cues[-1].end = max(cues[-1].start, c_start)
            cues.append(
                SubtitleCue(
                    index=start_index + len(cues),
                    start=c_start,
                    end=c_end,
                    lines=lines,
                )
            )
        current_words = []

    for wt in words:
        if not wt.word:
            continue

        if not current_words:
            current_words.append(wt)
            continue

        prev_wt = current_words[-1]
        gap = wt.start - prev_wt.end
        duration_with_next = wt.end - current_words[0].start
        cand_words = [w.word for w in current_words] + [wt.word]
        fits = can_fit_in_cue(
            cand_words, max_line_len=max_line_len, max_lines=max_lines
        )

        # Check for sentence end punctuation with existing reasonable length
        sentence_end = (
            prev_wt.word.endswith((".", "!", "?", "。", "！", "？"))
            and len(join_words_clean([w.word for w in current_words])) >= 28
        )

        if not fits or gap > max_gap_duration or duration_with_next > max_cue_duration or sentence_end:
            commit_current_chunk()
        current_words.append(wt)

    commit_current_chunk()
    return cues


def cap_cue_durations(
    cues: Sequence[SubtitleCue],
    chars_per_sec: float = 12.0,
    pad: float = 0.8,
    min_duration: float = 1.5,
    max_duration: float = 7.0,
) -> None:
    """
    Shortens cues that stay on screen much longer than it takes to read them,
    so a line does not linger through the silence after the speaker stops.
    Never makes a cue longer.
    """
    for cue in cues:
        hold = len(cue.text) / chars_per_sec + pad
        hold = min(max_duration, max(min_duration, hold))
        cue.end = max(cue.start, min(cue.end, cue.start + hold))


def extend_short_cues(
    cues: Sequence[SubtitleCue],
    min_duration: float = 1.0,
    chars_per_sec: float = 17.0,
    max_target: float = 2.0,
    gap: float = 0.08,
) -> None:
    """
    Keeps short cues on screen long enough to read: at least min_duration, or the reading time
    at chars_per_sec, up to max_target. A cue never runs into the next cue (it stops gap seconds
    before it), and a cue is never made shorter.
    """
    for i, cue in enumerate(cues):
        target = min(max_target, max(min_duration, len(cue.text.replace("\n", " ")) / chars_per_sec))
        if cue.end - cue.start >= target:
            continue
        limit = cues[i + 1].start - gap if i + 1 < len(cues) else float("inf")
        cue.end = max(cue.end, min(cue.start + target, limit))


def _read_wav_16k(wav_path: Path) -> Any:
    """Reads a 16kHz mono 16-bit WAV as float32 samples in -1..1 (a numpy array)."""
    import wave

    import numpy as np

    sampling_rate = 16000
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getframerate() != sampling_rate or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(
                f"Expected a {sampling_rate}Hz mono 16-bit WAV, "
                f"got {wf.getframerate()}Hz {wf.getnchannels()}ch {wf.getsampwidth() * 8}-bit."
            )
        frames = wf.readframes(wf.getnframes())
    # Same normalization as faster_whisper.audio.decode_audio (int16 -> float32)
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def detect_speech_regions(wav_path: Path, min_silence_ms: int = 500) -> List[Tuple[float, float]]:
    """
    Finds where someone is talking in a 16kHz WAV, using the Silero voice detector
    that ships with faster-whisper. Returns (start, end) pairs in seconds.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    sampling_rate = 16000
    audio = _read_wav_16k(wav_path)
    options = VadOptions(min_silence_duration_ms=min_silence_ms, speech_pad_ms=100)
    return [
        (ts["start"] / sampling_rate, ts["end"] / sampling_rate)
        for ts in get_speech_timestamps(audio, options, sampling_rate=sampling_rate)
    ]


def _seg_value(seg: Any, key: str, default: Any = None) -> Any:
    """Reads a field from a remote API segment dict or a local faster-whisper segment object."""
    return seg.get(key, default) if isinstance(seg, dict) else getattr(seg, key, default)


def find_transcript_gaps(
    segments: Sequence[Any], duration: float, min_gap: float = 3.0
) -> List[Tuple[float, float]]:
    """
    Returns (start, end) spans of at least min_gap seconds that no speech covers.
    Word times are used when present, because Whisper often stretches a segment's
    end over the silence after it, which would hide a gap.
    """
    spans = []
    for s in segments:
        if not str(_seg_value(s, "text", "") or "").strip():
            continue
        words = _seg_value(s, "words") or []
        if words:
            spans.extend(
                (_safe_float(_seg_value(w, "start"), 0.0), _safe_float(_seg_value(w, "end"), 0.0))
                for w in words
            )
        else:
            spans.append((_safe_float(_seg_value(s, "start"), 0.0), _safe_float(_seg_value(s, "end"), 0.0)))
    spans.sort()
    gaps = []
    covered_to = 0.0
    for start, end in spans:
        if start - covered_to >= min_gap:
            gaps.append((covered_to, start))
        covered_to = max(covered_to, end)
    if duration - covered_to >= min_gap:
        gaps.append((covered_to, duration))
    return gaps


def _gap_segment_is_trusted(seg: Any) -> bool:
    """Drops segments Whisper itself rates as likely silence, noise, or a loop."""
    if not str(_seg_value(seg, "text", "") or "").strip():
        return False
    if _safe_float(_seg_value(seg, "no_speech_prob", 0.0), 0.0) > 0.6:
        return False
    if _safe_float(_seg_value(seg, "avg_logprob", 0.0), 0.0) < -1.0:
        return False
    return _safe_float(_seg_value(seg, "compression_ratio", 0.0), 0.0) <= 2.4


def _transcribe_clip(
    wav_path: Path,
    start: float,
    length: float,
    model: Optional["WhisperModel"] = None,
    api_url: Optional[str] = None,
    remote_model: str = "large-v3",
    language: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = 600.0,
    beam_size: Optional[int] = None,
) -> List[dict]:
    """
    Cuts length seconds from start out of wav_path and transcribes that clip alone, with
    the VAD filter off. Returns the segments Whisper trusts (see _gap_segment_is_trusted)
    as dicts, with times on the full-file clock.
    """
    with tempfile.TemporaryDirectory(prefix="clip_") as tmp:
        clip = Path(tmp) / "clip.wav"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{length:.3f}",
             "-i", str(wav_path.resolve()), str(clip)],
            check=True, capture_output=True,
        )
        if api_url:
            resp = request_remote_inference(
                api_url=api_url, wav_path=clip, model=remote_model, language=language,
                temperature=0.0, vad_filter=False, word_timestamps=True,
                timeout=timeout, api_key=api_key,
            )
            clip_segments = resp.get("segments") or []
        else:
            options: Dict[str, Any] = {"beam_size": beam_size} if beam_size else {}
            gen, _ = model.transcribe(
                str(clip), language=language, temperature=0.0,
                vad_filter=False, word_timestamps=True, **options,
            )
            clip_segments = list(gen)
    found: List[dict] = []
    for seg in clip_segments:
        if not _gap_segment_is_trusted(seg):
            continue
        words = []
        for w in _seg_value(seg, "words") or []:
            words.append({
                "word": _seg_value(w, "word", ""),
                "start": start + _safe_float(_seg_value(w, "start"), 0.0),
                "end": start + _safe_float(_seg_value(w, "end"), 0.0),
                "probability": _safe_float(_seg_value(w, "probability", 1.0), 1.0),
            })
        found.append({
            "start": start + _safe_float(_seg_value(seg, "start"), 0.0),
            "end": start + _safe_float(_seg_value(seg, "end"), 0.0),
            "text": str(_seg_value(seg, "text", "")),
            "words": words or None,
        })
    return found


def fill_transcript_gaps(
    wav_path: Path,
    segments: Sequence[Any],
    duration: float,
    model: Optional["WhisperModel"] = None,
    api_url: Optional[str] = None,
    remote_model: str = "large-v3",
    language: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = 600.0,
    min_gap: float = 3.0,
    pad: float = 0.3,
) -> List[dict]:
    """
    Transcribes the spans the main pass left empty, one short clip at a time, with
    the VAD filter off. VAD and some models (e.g. Parakeet) skip shouting or speech
    over loud music; short clips keep a Whisper loop from running past one gap.
    Returns new segments as dicts, with times on the full-file clock.
    """
    added: List[dict] = []
    gaps = find_transcript_gaps(segments, duration, min_gap=min_gap)
    if not gaps:
        return added
    logger.info(f"Filling {len(gaps)} gap(s) of {min_gap:g}s+ with no subtitles...")
    for gap_start, gap_end in gaps:
        start = max(0.0, gap_start - pad)
        added.extend(_transcribe_clip(
            wav_path, start, min(duration, gap_end + pad) - start, model=model, api_url=api_url,
            remote_model=remote_model, language=language, api_key=api_key, timeout=timeout,
        ))
    # Known Whisper hallucinations (thanks for watching, subtitle credits) over music and silence
    clean = []
    for seg in added:
        pattern = find_hallucination(seg["text"], language)
        if pattern:
            logger.info(
                f"Dropped a Whisper hallucination at {format_timestamp(_safe_float(seg.get('start'), 0.0))}: "
                f"'{seg['text'].strip()}' (matches /{pattern}/)."
            )
        else:
            clean.append(seg)
    added = clean
    # Three or more identical lines in a row is Whisper repeating itself over noise
    norm = [re.sub(r"\W+", "", s["text"]).lower() for s in added]
    kept = [
        seg for i, seg in enumerate(added)
        if sum(1 for t in norm[max(0, i - 2): i + 3] if t == norm[i]) < 3
    ]
    logger.info(f"Gap fill added {len(kept)} segment(s).")
    return kept


def trim_cues_to_speech(
    cues: Sequence[SubtitleCue],
    regions: Sequence[Tuple[float, float]],
    tail: float = 0.5,
    min_duration: float = 1.0,
    next_cue_margin: float = 0.5,
) -> None:
    """
    Ends each cue shortly after the voice under it stops, so text does not stay
    on screen through the silence before the next speaker. Never makes a cue longer.
    Cues with no detected speech under them are left alone.
    Speech that starts close to the next cue's start belongs to that cue, because
    Whisper often stretches a cue's end up to where the next speaker begins.
    """
    for i, cue in enumerate(cues):
        next_start = cues[i + 1].start if i + 1 < len(cues) else float("inf")
        speech_end = None
        for r_start, r_end in regions:
            if r_start >= cue.end or r_start >= next_start - next_cue_margin:
                break
            if r_end > cue.start:
                speech_end = r_end
        if speech_end is None:
            continue
        new_end = max(speech_end + tail, cue.start + min_duration)
        cue.end = max(cue.start, min(cue.end, new_end))


def chunk_segment_text_into_cues(
    start: float,
    end: float,
    text: str,
    start_index: int = 1,
    max_line_len: int = 42,
    max_lines: int = 2,
) -> List[SubtitleCue]:
    """
    Fallback chunker for segments without word-level timestamps.
    Interpolates timestamps linearly across text chunks.
    """
    cleaned_text = re.sub(r"\s+", " ", text).strip()
    if not cleaned_text:
        return []

    raw_words = cleaned_text.split()
    if not raw_words:
        return []

    # Flatten any word that individually exceeds max_line_len
    flattened_words: List[str] = []
    for w in raw_words:
        flattened_words.extend(split_long_word(w, max_line_len))

    chunks: List[List[str]] = []
    current_chunk: List[str] = []

    for w in flattened_words:
        if current_chunk and not can_fit_in_cue(
            current_chunk + [w], max_line_len=max_line_len, max_lines=max_lines
        ):
            chunks.append(current_chunk)
            current_chunk = [w]
        else:
            current_chunk.append(w)
    if current_chunk:
        chunks.append(current_chunk)

    if not chunks:
        return []

    # Proportional timestamp interpolation
    total_chars = sum(len(join_words_clean(c)) for c in chunks)
    seg_duration = max(0.1, end - start)

    cues: List[SubtitleCue] = []
    curr_start = start

    for idx, chunk in enumerate(chunks):
        chunk_chars = len(join_words_clean(chunk))
        chunk_dur = seg_duration * (chunk_chars / max(1, total_chars))
        curr_end = end if idx == len(chunks) - 1 else curr_start + chunk_dur
        lines = format_cue_lines(chunk, max_line_len=max_line_len, max_lines=max_lines)
        if lines:
            c_start = curr_start
            c_end = max(c_start + 0.1, curr_end)
            if cues and c_start < cues[-1].end:
                cues[-1].end = max(cues[-1].start, c_start)
            cues.append(
                SubtitleCue(
                    index=start_index + len(cues),
                    start=c_start,
                    end=c_end,
                    lines=lines,
                )
            )
        curr_start = curr_end

    return cues


# ----------------------------------------------------------------------
# Music Spans (review follow-up)
# ----------------------------------------------------------------------

# The audio tagger: Google's YAMNet (AudioSet, 521 classes) converted to ONNX, Apache-2.0,
# 16 MB, raw 16 kHz samples in. It tags an hour of audio in a few seconds on a CPU.
# Pinned to one commit and checked by hash; downloaded to the Hugging Face cache on first use.
MUSIC_TAGGER_REPO = "zeropointnine/yamnet-onnx"
MUSIC_TAGGER_REVISION = "ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf"
MUSIC_TAGGER_FILE = "yamnet.onnx"
MUSIC_TAGGER_SHA256 = "1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19"
# Class rows in YAMNet's output ('Music' and 'Singing' in yamnet_class_map.csv)
YAMNET_MUSIC = 132
YAMNET_SINGING = 24
# YAMNet scores a 0.96 s window every 0.48 s
MUSIC_FRAME_SECONDS = 0.96
MUSIC_FRAME_HOP = 0.48
# Audio goes to the tagger in pieces of this many seconds, so memory stays small on long files
MUSIC_CHUNK_SECONDS = 600.0
# A second is music when its mean music-or-singing score reaches this
MUSIC_THRESHOLD = 0.4
# Music seconds this close together are one span (a quiet bar, a drum break)
MUSIC_BRIDGE_SECONDS = 2.0
# Spans shorter than this are stings and jingles, not songs
MUSIC_MIN_SPAN = 5.0
# Singing: seconds whose 'Singing' score alone reaches this, joined across breaks of up to
# SINGING_BRIDGE_SECONDS, kept at SINGING_MIN_SPAN seconds or more. Lower than MUSIC_THRESHOLD:
# YAMNet splits a voice's score between 'Singing' and 'Speech', and a sung line is short.
SINGING_THRESHOLD = 0.3
SINGING_BRIDGE_SECONDS = 1.0
SINGING_MIN_SPAN = 1.0
# A cue is lyrics when singing covers at least this share of it
SINGING_COVER_SHARE = 0.5
# Uncaptioned stretches inside a song at least this long are transcribed again (--min-music-gap)
MUSIC_GAP_SECONDS = 3.0
# A song with no words gets one cue, this long at most, at its start
INSTRUMENTAL_CUE_SECONDS = 4.0
INSTRUMENTAL_TEXT = "♪ instrumental music ♪"

_MUSIC_TAGGERS: Dict[str, Any] = {}


class YamnetTagger:
    """Calls YAMNet through onnxruntime: tagger(samples) gives one music score (0-1) per 0.48 s frame."""

    def __init__(self, model_path: Path):
        import onnxruntime

        self.session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, audio: Any) -> Any:
        import numpy as np

        scores = self.session.run(None, {self.input_name: np.asarray(audio, dtype=np.float32)})[0]
        return scores[:, [YAMNET_MUSIC, YAMNET_SINGING]].max(axis=1)

    def singing(self, audio: Any) -> Any:
        """Like __call__, but only the 'Singing' score: music with no voice does not count."""
        import numpy as np

        scores = self.session.run(None, {self.input_name: np.asarray(audio, dtype=np.float32)})[0]
        return scores[:, YAMNET_SINGING]


class MusicTaggerNotDownloaded(RuntimeError):
    """load_music_tagger(local_files_only=True) found no YAMNet file in the local cache."""


def load_music_tagger(local_files_only: bool = False) -> YamnetTagger:
    """
    Downloads the pinned YAMNet file (once; it is cached), checks its hash and loads it, once per run.
    local_files_only: never download; raises MusicTaggerNotDownloaded when the file is not cached.
    """
    if "yamnet" not in _MUSIC_TAGGERS:
        import hashlib

        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import LocalEntryNotFoundError

        try:
            path = Path(hf_hub_download(
                MUSIC_TAGGER_REPO, MUSIC_TAGGER_FILE, revision=MUSIC_TAGGER_REVISION, local_files_only=local_files_only
            ))
        except LocalEntryNotFoundError as e:
            if not local_files_only:
                raise
            raise MusicTaggerNotDownloaded(str(e)) from e
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != MUSIC_TAGGER_SHA256:
            raise RuntimeError(f"The music tagger at {path} failed its checksum ({digest}). Delete it and run again.")
        _MUSIC_TAGGERS["yamnet"] = YamnetTagger(path)
    return _MUSIC_TAGGERS["yamnet"]


def find_music_spans(
    scores: Sequence[float],
    threshold: float = MUSIC_THRESHOLD,
    min_span: float = MUSIC_MIN_SPAN,
    bridge: float = MUSIC_BRIDGE_SECONDS,
) -> List[Tuple[float, float]]:
    """
    Turns one music score per second into (start, end) spans: seconds at or over threshold,
    joined across breaks of up to bridge seconds, kept when at least min_span seconds long.
    """
    spans: List[List[float]] = []
    for second, score in enumerate(scores):
        if score < threshold:
            continue
        if spans and second - spans[-1][1] <= bridge:
            spans[-1][1] = second + 1.0
        else:
            spans.append([float(second), second + 1.0])
    return [(a, b) for a, b in spans if b - a >= min_span]


def _second_scores(wav_path: Path, tagger: Any) -> Tuple[List[float], float]:
    """Runs tagger(samples) over a 16kHz WAV: one score per second (the mean of the frames centred in it) and the duration."""
    import numpy as np

    sampling_rate = 16000
    audio = _read_wav_16k(wav_path)
    duration = len(audio) / sampling_rate
    window = int(MUSIC_FRAME_SECONDS * sampling_rate)
    chunk = int(MUSIC_CHUNK_SECONDS * sampling_rate)
    seconds = max(1, math.ceil(duration))
    totals, counts = np.zeros(seconds), np.zeros(seconds)
    for begin in range(0, len(audio), chunk):
        piece = audio[begin:begin + chunk]
        if len(piece) < window:
            piece = np.pad(piece, (0, window - len(piece)))
        frames = np.asarray(tagger(piece), dtype=np.float64)
        centres = begin / sampling_rate + MUSIC_FRAME_HOP * np.arange(len(frames)) + MUSIC_FRAME_SECONDS / 2
        index = np.minimum(centres.astype(int), seconds - 1)
        np.add.at(totals, index, frames)
        np.add.at(counts, index, 1)
    scores = np.divide(totals, counts, out=np.zeros(seconds), where=counts > 0)
    return scores.tolist(), duration


def detect_music_spans(wav_path: Path, tagger: Any = None) -> List[Tuple[float, float]]:
    """
    Finds where music plays in a 16kHz WAV. tagger(samples) returns one music score per
    MUSIC_FRAME_HOP frame (YAMNet by default); a second's score is the mean of the frames
    centred in it. Returns (start, end) spans in seconds (see find_music_spans).
    """
    if tagger is None:
        tagger = load_music_tagger()
    scores, duration = _second_scores(wav_path, tagger)
    return [(a, min(b, duration)) for a, b in find_music_spans(scores)]


def detect_singing_spans(wav_path: Path, tagger: Any = None) -> List[Tuple[float, float]]:
    """
    Finds where a voice sings in a 16kHz WAV, by YAMNet's 'Singing' score alone (not 'Music'),
    so dialogue over a music bed is not a span. tagger.singing(samples) has the same shape as
    detect_music_spans' tagger. Returns (start, end) spans in seconds.
    """
    if tagger is None:
        tagger = load_music_tagger()
    scores, duration = _second_scores(wav_path, tagger.singing)
    return [
        (a, min(b, duration))
        for a, b in find_music_spans(scores, SINGING_THRESHOLD, SINGING_MIN_SPAN, SINGING_BRIDGE_SECONDS)
    ]


def find_music_spans_or_warn(wav_path: Path) -> Optional[List[Tuple[float, float]]]:
    """detect_music_spans, or None with a warning when the tagger cannot run (hole repair goes on without it)."""
    try:
        spans = detect_music_spans(wav_path)
    except Exception as e:
        logger.warning(f"Music detection failed, looking for caption holes without it: {e}")
        return None
    logger.info(f"Found {len(spans)} stretch(es) of music, {sum(b - a for a, b in spans):.0f} s in all.")
    return spans


def find_singing_spans_or_warn(wav_path: Path) -> Optional[List[Tuple[float, float]]]:
    """detect_singing_spans, or None with a warning when the tagger cannot run (the cue kind then decides what is lyrics)."""
    try:
        return detect_singing_spans(wav_path)
    except Exception as e:
        logger.warning(f"Singing detection failed, marking lyrics without it: {e}")
        return None


# ----------------------------------------------------------------------
# Whisper hallucinations (review follow-up)
# ----------------------------------------------------------------------

# Phrases Whisper makes up over music and silence: YouTube outros and subtitle credits from its
# training data. Matched against the whole cue text, so real dialogue that only starts the same
# way ("Grazie.", "Thanks for coming.") stays. Text is lowercased and stripped of marks and
# punctuation first. Applied only to cues that hole repair or --fill-gaps adds.
_HALLUCINATIONS: Dict[str, Tuple[str, ...]] = {
    "en": (
        r"thanks? (?:you )?(?:so much )?for watching(?: (?:this|the) video| everyone| everybody)?",
        r"thank you (?:all )?(?:so much )?for watching(?: (?:this|the) video| everyone| everybody)?",
        r"thanks? (?:to )?(?:everyone|everybody) for watching(?: (?:this|the) video)?",
        r"(?:please )?(?:like,? )?(?:and )?subscribe(?: to (?:my|the|our) channel)?",
        r"don'?t forget to (?:like and )?subscribe(?: to (?:my|the|our) channel)?",
        r"(?:subtitles?|captions?|subtitled|translated|transcribed|captioned) (?:by|created by|made by) .{1,60}",
        r"(?:subtitles?|captions?) (?:provided )?(?:by|from) the .{1,60}",
        r"(?:www\.)?amara\.org(?: community)?",
        r"subtitles? (?:by )?(?:the )?amara\.org community",
        r"see you (?:in the )?next video",
    ),
    "it": (
        r"grazie (?:a tutti )?per (?:aver guardato|la visione|l'?ascolto|aver visto)(?: (?:il|questo) video| di questo video)?",
        r"grazie (?:mille )?(?:a tutti )?per la visione(?: del video)?",
        r"grazie a tutti per (?:aver guardato|aver visto) (?:il|questo) video",
        r"iscriviti al (?:canale|mio canale)",
        r"(?:iscrivetevi|iscriviti) al canale",
        r"(?:autore dei )?sottotitoli(?: e revisione)? (?:a cura di|di|creati da|realizzati da) .{1,60}",
        r"sottotitoli (?:e revisione )?a cura di .{1,60}",
    ),
    "es": (
        r"gracias (?:a todos )?por (?:ver|mirar) (?:el|este) video",
        r"gracias por (?:ver|mirar) (?:el|este) v[ií]deo",
        r"gracias (?:a todos )?por vernos",
        r"suscr[ií]bete (?:al|a mi|a nuestro) canal",
        r"no olvides suscribirte(?: al canal)?",
        r"subt[ií]tulos (?:realizados |hechos |creados )?(?:por|de) .{1,60}",
        r"subt[ií]tulos de la comunidad de amara\.org",
        r"(?:nos vemos|hasta) (?:en el |la )?pr[oó]ximo v[ií]deo",
    ),
    "fr": (
        r"merci (?:à tous )?d'avoir regardé(?: cette| la| cet)?(?: vidéo| video)?",
        r"merci d'avoir regardé (?:cette|la) vidéo",
        r"merci pour votre (?:attention|écoute)",
        r"abonne(?:z)?[- ]vous (?:à la|à ma|à notre) chaîne",
        r"n'oubliez pas de vous abonner(?: à la chaîne)?",
        r"sous-titres?(?: réalisés?| faits?| créés?)? (?:par|de la) .{1,60}",
        r"sous-titrage (?:st'? ?501|société radio-canada|fr\w*)",
        r"sous-titres? par la communauté d'amara\.org",
    ),
    "de": (
        r"vielen dank f(?:ü|ue)r(?:s)?(?: das)?(?: eure| ihre)? (?:zuschauen|aufmerksamkeit|zusehen)",
        r"danke f(?:ü|ue)rs? (?:zuschauen|zusehen|das zuschauen)",
        r"danke(?: schön)?,? dass (?:ihr|sie) (?:zugeschaut|eingeschaltet|dabei) (?:habt|haben|wart|waren)",
        r"abonniert (?:den|meinen|unseren) kanal",
        r"vergesst nicht,? (?:den kanal )?zu abonnieren",
        r"untertitel(?:ung)? (?:von|der|im auftrag des|erstellt von) .{1,60}",
        r"untertitel der amara\.org-community",
    ),
}
_HALLUCINATION_RES: Dict[str, List[Any]] = {
    lang: [re.compile(p) for p in patterns] for lang, patterns in _HALLUCINATIONS.items()
}


def _hallucination_key(text: str) -> str:
    text = strip_lyrics(text).casefold().replace("’", "'")
    text = re.sub(r"[!?¡¿,;:\"«»“”()\[\]]", " ", text)
    text = re.sub(r"\.+(?=\s|$)", " ", text)
    return " ".join(text.split())


def find_hallucination(text: str, language: Optional[str] = None) -> Optional[str]:
    """
    The pattern of the known Whisper hallucination that text is as a whole, else None.
    language (a code like 'it' or 'pt-BR') picks its list, plus English (Whisper falls back to
    it); with no known language every list applies.
    """
    key = _hallucination_key(text)
    if not key:
        return None
    base = (language or "").split("-")[0].split("_")[0].lower()
    langs = ["en", base] if base in _HALLUCINATION_RES else (["en"] if base else list(_HALLUCINATION_RES))
    for lang in dict.fromkeys(langs):
        for pattern in _HALLUCINATION_RES[lang]:
            if pattern.fullmatch(key):
                return pattern.pattern
    return None


# ----------------------------------------------------------------------
# Caption Hole Repair (review follow-up)
# ----------------------------------------------------------------------

# Speech with no caption shorter than this is not a hole (--min-hole)
HOLE_MIN_SECONDS = 1.5
# Any stretch with no caption this long is a hole, whatever the voice detector says (--min-gap)
LONG_GAP_SECONDS = 20.0
# A cue that ends this close before uncaptioned speech "ended early"
HOLE_EARLY_END_SLACK = 0.3
# A cue that ended early is lengthened to at most this many seconds in all
HOLE_MAX_CUE_SECONDS = 10.0
# Audio kept on each side of a hole when it is transcribed again
HOLE_SLICE_PAD = 0.5
# Long gaps are transcribed in windows of at most this many seconds, so a loop stays short
LONG_GAP_WINDOW = 30.0
# Beam for the local model on a hole (the main pass defaults to 5): recall over speed
HOLE_BEAM_SIZE = 8
# Space left between a cue and the next one, as in extend_short_cues
CUE_GAP = 0.08
# Recovered cues shorter than this after fitting between their neighbours are dropped
HOLE_MIN_CUE_SECONDS = 0.3

_HOLE_KINDS = {
    "no_cue": "no caption",
    "ended_early": "caption ended early",
    "long_gap": "long gap",
    "music_gap": "gap in a song",
    "instrumental": "music with no words",
}
_HOLE_STATUSES = {
    "found": "not repaired",
    "extended": "cue extended",
    "repaired": "transcribed again",
    "empty": "still empty",
    "failed": "transcription failed",
    "instrumental": "instrumental cue added",
}
# Statuses that changed the cues
REPAIRED_STATUSES = ("extended", "repaired", "instrumental")


class CaptionHole:
    """
    A stretch with no caption. kind is 'no_cue' or 'ended_early' (speech the voice detector
    found), 'long_gap' (min_gap seconds or more with no caption), 'music_gap' (a shorter
    stretch inside music, speech=False) or 'instrumental' (music with no words at all). status
    is set by repair_caption_holes; cues holds the cues it added.
    """

    def __init__(self, start: float, end: float, kind: str, speech: bool = True):
        self.start = start
        self.end = end
        self.kind = kind
        self.speech = speech
        self.status = "found"
        self.cue: Optional[SubtitleCue] = None
        self.cues: List[SubtitleCue] = []

    @property
    def lyrics(self) -> bool:
        """Text recovered from a long gap, or from sound the voice detector did not call speech, is sung."""
        return self.kind == "long_gap" or not self.speech

    def __repr__(self) -> str:
        return f"<CaptionHole {self.kind} {self.start:.2f}->{self.end:.2f} {self.status}>"


def is_lyrics(text: str) -> bool:
    return any(marker in text for marker in LYRICS_MARKERS)


def strip_lyrics(text: str) -> str:
    for marker in LYRICS_MARKERS:
        text = text.replace(marker, " ")
    return " ".join(text.split())


def mark_lyrics(lines: Sequence[str]) -> List[str]:
    """Wraps cue lines in note marks (♪ … ♪), so the viewer sees they are sung."""
    lines = list(lines)
    if not lines or is_lyrics(" ".join(lines)):
        return lines
    if len(lines) == 1:
        return [f"♪ {lines[0]} ♪"]
    return [f"♪ {lines[0]}", *lines[1:-1], f"{lines[-1]} ♪"]


def _uncovered(start: float, end: float, cues: Sequence[SubtitleCue]) -> List[Tuple[float, float]]:
    """The parts of start-end that no cue covers. cues must be sorted by start."""
    pieces = []
    pos = start
    for cue in cues:
        if cue.end <= pos:
            continue
        if cue.start >= end:
            break
        if cue.start > pos:
            pieces.append((pos, cue.start))
        pos = cue.end
        if pos >= end:
            break
    if pos < end:
        pieces.append((pos, end))
    return pieces


def find_caption_holes(
    cues: Sequence[SubtitleCue],
    speech_regions: Optional[Sequence[Tuple[float, float]]],
    duration: float,
    min_hole: float = HOLE_MIN_SECONDS,
    min_gap: float = LONG_GAP_SECONDS,
    slack: float = HOLE_EARLY_END_SLACK,
) -> List[CaptionHole]:
    """
    Finds speech no cue covers (at least min_hole seconds), and every stretch of min_gap seconds
    or more with no cue. Speech that starts within slack seconds of a cue's end is 'ended_early'
    (hole.cue is that cue); other speech is 'no_cue'. Speech inside a long gap is left to the gap.
    """
    ordered = sorted(cues, key=lambda c: c.start)
    gaps = [CaptionHole(a, b, "long_gap") for a, b in _uncovered(0.0, duration, ordered) if b - a >= min_gap]
    holes = []
    for r_start, r_end in speech_regions or []:
        for a, b in _uncovered(r_start, r_end, ordered):
            if b - a < min_hole or any(a < g.end and b > g.start for g in gaps):
                continue
            before = [c for c in ordered if a - slack <= c.end <= a]
            hole = CaptionHole(a, b, "ended_early" if before else "no_cue")
            if before:
                hole.cue = max(before, key=lambda c: c.end)
            holes.append(hole)
    return sorted(holes + gaps, key=lambda h: h.start)


def find_music_holes(
    cues: Sequence[SubtitleCue],
    music_spans: Sequence[Tuple[float, float]],
    holes: Sequence[CaptionHole] = (),
    min_music_gap: float = MUSIC_GAP_SECONDS,
) -> List[CaptionHole]:
    """
    Finds the stretches inside music of at least min_music_gap seconds that no cue covers and
    no other hole (speech, long gap) already holds. They are 'music_gap' holes with speech=False,
    since the voice detector misses singing, so text found there is marked as lyrics.
    """
    ordered = sorted(cues, key=lambda c: c.start)
    taken = sorted(holes, key=lambda h: h.start)
    found = []
    for span_start, span_end in music_spans:
        for a, b in _uncovered(span_start, span_end, ordered):
            found.extend(
                CaptionHole(x, y, "music_gap", speech=False)
                for x, y in _uncovered(a, b, taken)
                if y - x >= min_music_gap
            )
    return found


def _instrumental_cues(
    music_spans: Sequence[Tuple[float, float]],
    cues: Sequence[SubtitleCue],
    holes: Sequence[CaptionHole],
) -> List[CaptionHole]:
    """
    One INSTRUMENTAL_TEXT cue (at most INSTRUMENTAL_CUE_SECONDS, at the start) for each music span
    that no cue touches. A span whose transcription failed gets none: it may have words.
    """
    added = []
    for start, end in music_spans:
        if any(c.start < end and c.end > start for c in cues):
            continue
        if any(h.status == "failed" and h.start < end and h.end > start for h in holes):
            continue
        hole = CaptionHole(start, end, "instrumental", speech=False)
        hole.cues = [SubtitleCue(0, start, min(end, start + INSTRUMENTAL_CUE_SECONDS), [INSTRUMENTAL_TEXT])]
        hole.status = "instrumental"
        added.append(hole)
    return added


def _covered_share(start: float, end: float, spans: Sequence[Tuple[float, float]]) -> float:
    """The share of start-end that the spans cover (spans must not overlap)."""
    if end <= start:
        return 0.0
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in spans) / (end - start)


def _cue_is_lyrics(
    cue: SubtitleCue,
    hole: CaptionHole,
    speech_regions: Optional[Sequence[Tuple[float, float]]],
    singing_spans: Optional[Sequence[Tuple[float, float]]],
) -> bool:
    """
    Text found in a gap or in music is lyrics only on evidence: YAMNet's 'Singing' score covers
    at least SINGING_COVER_SHARE of the cue, or the voice detector found no speech under it.
    Anything else is dialogue over a music bed. With neither detector's output, the kind of hole
    decides (hole.lyrics), as before.
    """
    if singing_spans is None and speech_regions is None:
        return hole.lyrics
    if singing_spans and _covered_share(cue.start, cue.end, singing_spans) >= SINGING_COVER_SHARE:
        return True
    return speech_regions is not None and _covered_share(cue.start, cue.end, speech_regions) == 0.0


def _hole_cues(
    hole: CaptionHole,
    segments: Sequence[dict],
    prev_cue: Optional[SubtitleCue],
    next_cue: Optional[SubtitleCue],
    language: Optional[str],
    max_line_len: int,
    max_lines: int,
    speech_regions: Optional[Sequence[Tuple[float, float]]] = None,
    singing_spans: Optional[Sequence[Tuple[float, float]]] = None,
) -> List[SubtitleCue]:
    """
    Turns the segments heard in a hole into cues that fit between its neighbours. Drops known
    Whisper hallucinations (find_hallucination, logged), text that repeats a neighbour (heard
    again in the padding), runs of 3+ identical cues (a loop), and, for dialogue, cues the
    language check puts in another language. Lyrics are kept in any language and marked.
    Which cues are lyrics: see _cue_is_lyrics.
    """
    low = prev_cue.end + CUE_GAP if prev_cue else 0.0
    high = next_cue.start - CUE_GAP if next_cue else float("inf")
    neighbours = {_cue_source_text(c).lower() for c in (prev_cue, next_cue) if c is not None}
    # Room for the note marks: '♪ ' and ' ♪' on a one-line cue
    width = max_line_len - 4 if hole.lyrics or singing_spans else max_line_len
    found: List[SubtitleCue] = []
    for seg in segments:
        pattern = find_hallucination(str(seg.get("text") or ""), language)
        if pattern:
            logger.info(
                f"Dropped a Whisper hallucination at {format_timestamp(_safe_float(seg.get('start'), 0.0))}: "
                f"'{str(seg.get('text') or '').strip()}' (matches /{pattern}/)."
            )
            continue
        for new in chunk_segment_text_into_cues(
            _safe_float(seg.get("start"), 0.0), _safe_float(seg.get("end"), 0.0), str(seg.get("text") or ""),
            max_line_len=width, max_lines=max_lines,
        ):
            new.start, new.end = max(new.start, low), min(new.end, high)
            if new.end - new.start < HOLE_MIN_CUE_SECONDS or _cue_source_text(new).lower() in neighbours:
                continue
            if found and new.start < found[-1].end:
                if _cue_source_text(found[-1]) == _cue_source_text(new):
                    continue  # overlapping windows heard the same words
                found[-1].end = max(found[-1].start, new.start)
            found.append(new)
    looped = {i for begin, end, _ in detect_repeated_cue_runs(found) for i in range(begin, end + 1)}
    found = [c for i, c in enumerate(found) if i not in looped]
    kept = []
    for new in found:
        if _cue_is_lyrics(new, hole, speech_regions, singing_spans):
            new.lines = mark_lyrics(new.lines)
        elif detect_language_drift([new], language).off_language:
            continue
        kept.append(new)
    return kept


def repair_caption_holes(
    cues: Sequence[SubtitleCue],
    duration: float,
    speech_regions: Optional[Sequence[Tuple[float, float]]],
    transcribe_slice: Any,
    language: Optional[str] = None,
    min_hole: float = HOLE_MIN_SECONDS,
    min_gap: float = LONG_GAP_SECONDS,
    max_line_len: int = 42,
    max_lines: int = 2,
    music_spans: Optional[Sequence[Tuple[float, float]]] = None,
    min_music_gap: float = MUSIC_GAP_SECONDS,
    singing_spans: Optional[Sequence[Tuple[float, float]]] = None,
) -> Tuple[List[SubtitleCue], List[CaptionHole]]:
    """
    Finds and repairs caption holes. A cue that ended early is lengthened to the end of the
    speech (never into the next cue, never past HOLE_MAX_CUE_SECONDS), with no model call.
    Every other hole is transcribed again with transcribe_slice(start, end), which returns
    segment dicts on the full-file clock; long gaps and gaps in music go in windows of
    LONG_GAP_WINDOW seconds. With music_spans (detect_music_spans), stretches of min_music_gap
    seconds or more inside music are holes too (find_music_holes), and music that still has no
    words gets one instrumental cue per span. Text from a long gap or a song is marked as lyrics
    only where singing_spans (detect_singing_spans) cover the cue or speech_regions find no
    speech under it; with neither, the kind of hole decides. Returns the cues (sorted, renumbered; the input cue
    objects are kept, so callers can tell old cues from new) and the holes with their status.
    """
    ordered = sorted(cues, key=lambda c: c.start)
    # Lengthen cues first, so the rest of a sentence is not taken for a long gap
    extended = [h for h in find_caption_holes(ordered, speech_regions, duration, min_hole, float("inf"))
                if h.kind == "ended_early"]
    for hole in extended:
        cue = hole.cue
        later = [c.start for c in ordered if c.start > cue.start]
        limit = min(hole.end, cue.start + HOLE_MAX_CUE_SECONDS, (min(later) - CUE_GAP) if later else float("inf"))
        if limit > cue.end + 0.01:
            cue.end = limit
            hole.status = "extended"
    # A cue already at the start of its hole could not grow; its speech is handled below
    extended = [h for h in extended if h.status == "extended"]

    others = []
    for hole in find_caption_holes(ordered, speech_regions, duration, min_hole, min_gap):
        if hole.kind == "ended_early":
            if hole.cue.end - hole.cue.start < HOLE_MAX_CUE_SECONDS - 0.01:
                continue  # the rest is shorter than the gap to the next cue
            # Speech goes on past the longest a cue may last: transcribe the rest as its own hole
            hole.kind, hole.cue = "no_cue", None
        others.append(hole)
    others = sorted(others + find_music_holes(ordered, music_spans or [], others, min_music_gap),
                    key=lambda h: h.start)
    added: List[SubtitleCue] = []
    for hole in others:
        if hole.kind in ("long_gap", "music_gap"):
            count = max(1, math.ceil((hole.end - hole.start) / LONG_GAP_WINDOW))
            step = (hole.end - hole.start) / count
            windows = [(hole.start + i * step, hole.start + (i + 1) * step) for i in range(count)]
        else:
            windows = [(hole.start, hole.end)]
        segments: List[dict] = []
        try:
            for a, b in windows:
                segments.extend(transcribe_slice(max(0.0, a - HOLE_SLICE_PAD), min(duration, b + HOLE_SLICE_PAD)))
        except Exception as e:
            logger.warning(f"Could not transcribe the hole at {format_timestamp(hole.start)}: {e}")
            hole.status = "failed"
            continue
        # Neighbours include cues added for earlier holes: a speech hole and a gap in music can touch
        placed = sorted(ordered + added, key=lambda c: c.start)
        prev_cue = next((c for c in reversed(placed) if c.start < hole.start), None)
        next_cue = next((c for c in placed if c.start >= hole.end), None)
        hole.cues = _hole_cues(
            hole, segments, prev_cue, next_cue, language, max_line_len, max_lines, speech_regions, singing_spans
        )
        hole.status = "repaired" if hole.cues else "empty"
        added.extend(hole.cues)

    instrumental = _instrumental_cues(music_spans or [], ordered + added, others)
    added.extend(c for hole in instrumental for c in hole.cues)
    result = sorted(ordered + added, key=lambda c: c.start)
    for index, cue in enumerate(result, start=1):
        cue.index = index
    return result, sorted(extended + others + instrumental, key=lambda h: h.start)


def make_slice_transcriber(
    wav_path: Path,
    model: Optional["WhisperModel"] = None,
    api_url: Optional[str] = None,
    remote_model: str = "large-v3",
    language: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = 600.0,
) -> Any:
    """
    Returns transcribe_slice(start, end) for repair_caption_holes: that part of wav_path,
    transcribed alone with the language forced, the VAD filter off and, on the local model,
    a beam of HOLE_BEAM_SIZE.
    """
    if model is None and not api_url:
        raise ValueError("Either 'model' (local) or 'api_url' (remote) must be provided.")

    def transcribe_slice(start: float, end: float) -> List[dict]:
        return _transcribe_clip(
            wav_path, start, end - start, model=model, api_url=api_url, remote_model=remote_model,
            language=language, api_key=api_key, timeout=timeout, beam_size=HOLE_BEAM_SIZE,
        )

    return transcribe_slice


def _wav_duration(wav_path: Path) -> float:
    import wave

    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def log_holes(holes: Sequence[CaptionHole], source_name: str) -> None:
    """Logs each hole with its time, kind and result. Empty long gaps and gaps in music are not listed."""
    for hole in holes:
        if hole.kind in ("long_gap", "music_gap") and hole.status == "empty":
            continue
        logger.info(
            f"Caption hole {format_timestamp(hole.start)} - {format_timestamp(hole.end)} in '{source_name}': "
            f"{_HOLE_KINDS[hole.kind]}, {_HOLE_STATUSES[hole.status]}"
            + (f" ({len(hole.cues)} cue(s) added)." if hole.cues else ".")
        )
    fixed = sum(1 for h in holes if h.status in REPAIRED_STATUSES)
    left = len(hole_report_lines(holes))
    if fixed or left:
        logger.info(f"Hole repair for '{source_name}': {fixed} repaired, {left} still empty.")


def hole_report_lines(holes: Sequence[CaptionHole]) -> List[str]:
    """One line for each speech hole that is still empty, for the sidecar report."""
    return [
        f"{format_timestamp(h.start)} --> {format_timestamp(h.end)}  {_HOLE_KINDS[h.kind]}, {_HOLE_STATUSES[h.status]}"
        for h in holes
        if h.kind in ("no_cue", "ended_early") and h.status in ("empty", "failed")
    ]


def write_hole_report(path: Path, holes: Sequence[CaptionHole]) -> None:
    """Writes the still-empty holes to path, or removes an old report when there are none."""
    lines = hole_report_lines(holes)
    if not lines:
        path.unlink(missing_ok=True)
        return
    header = "# Speech with no caption after hole repair (start --> end, kind, result)\n"
    _write_text_atomic(path, header + "\n".join(lines) + "\n")
    logger.info(f"Saved hole report: {path}")


# ----------------------------------------------------------------------
# Model Loading & Device Management
# ----------------------------------------------------------------------

def normalize_language_code(language: Optional[str]) -> Optional[str]:
    """Maps a Whisper code or full language name (as OpenAI returns, e.g. 'english') to its code."""
    if not language:
        return None
    lang = language.strip().lower()
    if lang in WHISPER_LANGUAGES:
        return lang
    for code, (name, _) in WHISPER_LANGUAGES.items():
        if name == lang:
            return code
    return language


# ---------------------------------------------------------------------------
# Engine selection by language (epic 08). A JSON or YAML file maps each
# language to an ordered list of engines: the first is used and the rest are
# fallbacks. This section only loads and validates the file and reports the
# resolved choice (`--show-engines`); `main` and `transcribe_video_file` choose
# the engine. Keys may only be named as an env var reference (`api_key_env`),
# never written into the file.
# ---------------------------------------------------------------------------

# Where the file is looked up, in order: --engines-file PATH, then this env var,
# then the default location, then the built-in behaviour below.
ENGINES_CONFIG_ENV = "VIDEO_SUBTITLES_ENGINES"
ENGINES_CONFIG_DIR = Path.home() / ".config" / "video-subtitles"

# A string value that looks like an API key: an sk-/gsk_ prefix, or at least 32
# characters of the base64/base64url alphabet with optional `=` padding.
_ENGINES_KEY_SHAPE = re.compile(r"^[A-Za-z0-9+/_-]{32,}={0,2}$")
_ENGINES_KEY_PREFIXES = ("sk-", "gsk_")


class EnginesError(Exception):
    """An engines config that cannot be read or does not validate."""


@dataclasses.dataclass(frozen=True)
class EngineSpec:
    """One named engine: a local faster-whisper model or a remote OpenAI-style API."""

    name: str
    type: str  # "local" or "api"
    model: Optional[str] = None
    url: Optional[str] = None
    api_key_env: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class EnginesConfig:
    """The resolved config: named engines, per-language choices, and the fallback list."""

    engines: Dict[str, EngineSpec]
    languages: Dict[str, List[str]]
    default: List[str]
    source: str  # the file path, or "built-in defaults"


# The behaviour with no file at all: one local faster-whisper engine used for every
# language, so a user without a config file sees nothing change.
BUILTIN_ENGINES_CONFIG = EnginesConfig(
    engines={"whisper": EngineSpec(name="whisper", type="local")},
    languages={},
    default=["whisper"],
    source="built-in defaults",
)


def _reject_key_in_url(value: str, engine_name: Optional[str] = None) -> None:
    parts = urlsplit(value)
    if parts.username is not None or parts.password is not None or parts.query:
        subject = f"engine '{engine_name}' has a 'url' that" if engine_name is not None else "url"
        raise EnginesError(
            f"{subject} must not carry a user, password or query string "
            "(an API key can ride in a URL)"
        )


def _reject_key_shaped_values(data: Any, engine_name: Optional[str] = None) -> None:
    """Refuse a planted key anywhere in the file: keys may only be named via api_key_env."""
    if isinstance(data, dict):
        for key, value in data.items():
            if key == "engines" and isinstance(value, dict):
                for name, spec in value.items():
                    _reject_key_shaped_values(spec, str(name))
                continue
            if isinstance(value, str):
                if key == "url":
                    _reject_key_in_url(value, engine_name)
                elif value.startswith(_ENGINES_KEY_PREFIXES) or _ENGINES_KEY_SHAPE.match(value):
                    raise EnginesError(
                        f"the value at '{key}' looks like an API key; keys are named by an "
                        "env var in 'api_key_env', never written into the file"
                    )
            _reject_key_shaped_values(value, engine_name)
    elif isinstance(data, list):
        for item in data:
            _reject_key_shaped_values(item, engine_name)


def _parse_engines_text(text: str, path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".json":
        parser_name = "JSON"
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise EnginesError(f"cannot read engines file '{path}': invalid {parser_name} ({e})")
    if suffix in (".yaml", ".yml"):
        parser_name = "YAML"
        try:
            import yaml

            return yaml.safe_load(text)
        except Exception as e:
            raise EnginesError(f"cannot read engines file '{path}': invalid {parser_name} ({e})")
    raise EnginesError(
        f"cannot read engines file '{path}': the extension must be .yaml, .yml or .json "
        f"(got '{path.suffix or '<none>'}')"
    )


def _parse_engine_spec(name: str, spec: Any) -> EngineSpec:
    if not isinstance(spec, dict):
        raise EnginesError(f"engine '{name}' must be a mapping with a 'type'")
    engine_type = spec.get("type")
    if engine_type not in ("local", "api"):
        raise EnginesError(
            f"engine '{name}' has an unknown engine type {engine_type!r} (expected 'local' or 'api')"
        )
    model = spec.get("model")
    url = spec.get("url")
    api_key_env = spec.get("api_key_env")
    for field, value in (("model", model), ("url", url), ("api_key_env", api_key_env)):
        if value is not None and not isinstance(value, str):
            article = "an" if field == "api_key_env" else "a"
            raise EnginesError(f"engine '{name}' has {article} '{field}' value that is not a string")
    if api_key_env is not None and not api_key_env.strip():
        raise EnginesError(f"engine '{name}' has a blank 'api_key_env'")
    if engine_type == "api" and not url:
        raise EnginesError(f"api engine '{name}' has no 'url'")
    return EngineSpec(
        name=name,
        type=engine_type,
        model=model,
        url=url,
        api_key_env=api_key_env,
    )


def parse_engines_config(data: Any, source: str) -> EnginesConfig:
    """Validate a parsed engines config (dict) and return a resolved EnginesConfig."""
    _reject_key_shaped_values(data)
    if not isinstance(data, dict):
        raise EnginesError(
            f"engines config '{source}' must be a mapping with 'engines', 'languages' and 'default' keys"
        )

    raw_engines = data.get("engines")
    if not isinstance(raw_engines, dict):
        raise EnginesError(f"engines config '{source}' has no 'engines' mapping")
    raw_languages = data.get("languages", {})
    if not isinstance(raw_languages, dict):
        raise EnginesError(f"engines config '{source}' has a 'languages' value that is not a mapping")
    raw_default = data.get("default", [])
    if not isinstance(raw_default, list):
        raise EnginesError(f"engines config '{source}' has a 'default' value that is not a list")

    engines: Dict[str, EngineSpec] = {}
    for name, spec in raw_engines.items():
        engines[name] = _parse_engine_spec(name, spec)

    languages: Dict[str, List[str]] = {}
    for code, engine_names in raw_languages.items():
        if isinstance(code, bool):
            # YAML 1.1 reads an unquoted no (Norwegian), off, yes or on as a boolean
            raise EnginesError(
                f"engines config '{source}' has a 'languages' key that YAML reads as the boolean "
                f"{str(code).lower()}; quote the language code, for example \"no\": [...] for Norwegian"
            )
        normalized = normalize_language_code(str(code)) or str(code)
        if not isinstance(engine_names, list) or not all(isinstance(n, str) for n in engine_names):
            raise EnginesError(f"languages['{code}'] must be a list of engine names")
        for n in engine_names:
            if n not in engines:
                raise EnginesError(f"unknown engine '{n}' in languages['{code}']")
        if normalized in languages:
            raise EnginesError(
                f"languages['{code}'] normalizes to '{normalized}', which is already configured"
            )
        languages[normalized] = list(engine_names)

    if not all(isinstance(n, str) for n in raw_default):
        raise EnginesError("'default' must be a list of engine names")
    default = list(raw_default)
    for n in default:
        if n not in engines:
            raise EnginesError(f"unknown engine '{n}' in 'default'")

    # An api engine that is chosen (referenced by a language or the default list) needs
    # its API key env var set, so `api_key_env` unchecked would fail at runtime instead.
    chosen = set(default)
    for names in languages.values():
        chosen.update(names)
    for name in chosen:
        spec = engines[name]
        if spec.type == "api" and spec.api_key_env and spec.api_key_env not in os.environ:
            raise EnginesError(
                f"api engine '{name}' needs its API key env var '{spec.api_key_env}' to be set"
            )

    return EnginesConfig(engines=engines, languages=languages, default=default, source=source)


def load_engines_file(path: Path) -> EnginesConfig:
    """Read and validate one engines file, choosing the parser by its extension."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise EnginesError(f"cannot read engines file '{path}': {e}")
    return parse_engines_config(_parse_engines_text(text, path), str(path))


def resolve_engines_config(explicit_path: Optional[str] = None) -> EnginesConfig:
    """Find the engines file in precedence order, or return the built-in defaults."""
    if explicit_path is not None:
        return load_engines_file(Path(explicit_path))
    env_path = os.environ.get(ENGINES_CONFIG_ENV)
    if env_path:
        return load_engines_file(Path(env_path))
    for name in ("engines.yaml", "engines.json"):
        candidate = ENGINES_CONFIG_DIR / name
        if candidate.is_file():
            return load_engines_file(candidate)
    return BUILTIN_ENGINES_CONFIG


def describe_engines(config: EnginesConfig) -> str:
    """The `--show-engines` report: the resolved choice per language and where it came from."""
    lines = [f"engines ({config.source})"]
    for code in sorted(config.languages):
        lines.append(f"  {code}: {', '.join(config.languages[code])}")
    lines.append(f"  default: {', '.join(config.default)}")
    return "\n".join(lines)


def detect_device_and_compute_type(
    device_arg: Optional[str] = None,
    compute_type_arg: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Determines optimal device and compute type.
    Auto-detects CUDA availability with automatic float16 fallback to int8/float32.
    """
    # 1. Resolve device
    if not device_arg or device_arg.lower() == "auto":
        has_cuda = False
        try:
            has_cuda = _dep("ctranslate2").get_cuda_device_count() > 0
        except Exception:
            has_cuda = False
        device = "cuda" if has_cuda else "cpu"
    else:
        device = device_arg.lower()

    # 2. Resolve compute_type
    if compute_type_arg:
        compute_type = compute_type_arg
    else:
        if device == "cuda":
            compute_type = "float16"
        else:
            compute_type = "int8"

    return device, compute_type


def load_whisper_model(
    model_size: str = "medium",
    device: Optional[str] = None,
    compute_type: Optional[str] = None,
    download_root: Optional[str] = None,
) -> Tuple["WhisperModel", str, str]:
    """
    Loads WhisperModel with automatic fallback for compute types
    (e.g. float16 -> float32/int8) and CUDA failure fallback to CPU.
    """
    target_device, target_compute = detect_device_and_compute_type(device, compute_type)

    # Establish fallback candidates
    candidates: List[str] = [target_compute]
    if target_device == "cuda":
        for fallback in ["float32", "int8_float16", "int8", "default"]:
            if fallback not in candidates:
                candidates.append(fallback)
    else:
        for fallback in ["int8", "float32", "int8_float32", "default"]:
            if fallback not in candidates:
                candidates.append(fallback)

    last_error: Optional[Exception] = None

    for ct in candidates:
        try:
            logger.info(
                f"Loading Whisper model '{model_size}' on {target_device} (compute_type: {ct})..."
            )
            model = _dep("WhisperModel")(
                model_size,
                device=target_device,
                compute_type=ct,
                download_root=download_root,
            )
            logger.info(f"Model '{model_size}' successfully initialized on {target_device} ({ct}).")
            return model, target_device, ct
        except ValueError as e:
            # Other ValueErrors (e.g. an invalid model name) will not be fixed by a fallback
            if "compute type" not in str(e):
                raise
            last_error = e
            logger.warning(
                f"Compute type '{ct}' is not supported on {target_device}: {e}. Trying fallback..."
            )
        except Exception as e:
            last_error = e
            if target_device == "cuda":
                logger.warning(
                    f"CUDA execution failed for model initialization ({e}). Falling back to CPU..."
                )
                return load_whisper_model(
                    model_size=model_size,
                    device="cpu",
                    compute_type="int8",
                    download_root=download_root,
                )
            raise

    if last_error:
        if target_device == "cuda":
            logger.warning(
                f"All CUDA compute candidates failed ({last_error}). Falling back to CPU..."
            )
            return load_whisper_model(
                model_size=model_size,
                device="cpu",
                compute_type="int8",
                download_root=download_root,
            )
        raise last_error
    raise RuntimeError(f"Unable to initialize model '{model_size}'.")


# ----------------------------------------------------------------------
# Remote API Integration (OpenAI-compatible speech-to-text server)
# ----------------------------------------------------------------------

def normalize_api_url(url: str) -> str:
    """Normalizes the base API URL to include the /v1 path."""
    url = url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def check_remote_api_health(api_url: str, timeout: float = 5.0, api_key: Optional[str] = None) -> bool:
    """Checks whether the remote faster-whisper server is reachable."""
    if httpx is None:
        raise RuntimeError(
            "httpx is required for remote API calls. Install the project's dependencies with: uv sync"
        )
    base_url = api_url.rstrip("/").removesuffix("/v1")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    try:
        resp = httpx.get(f"{base_url}/health", headers=headers, timeout=timeout)
        if resp.status_code == 200:
            return True
    except Exception:
        pass
    try:
        v1_url = normalize_api_url(api_url)
        resp = httpx.get(f"{v1_url}/models", headers=headers, timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def _redact_api_key(text: Any, api_key: Optional[str]) -> str:
    message = str(text)
    return message.replace(api_key, "<redacted>") if api_key else message


def _redacted_api_key_cause(error: Exception, api_key: Optional[str]) -> Exception:
    message = _redact_api_key(error, api_key)
    return error if message == str(error) else type(error)(message)


def request_remote_inference(
    api_url: str,
    wav_path: Path,
    model: str = "large-v3",
    task: str = "transcribe",
    language: Optional[str] = None,
    temperature: float = 0.0,
    vad_filter: bool = True,
    word_timestamps: bool = True,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    content_type: Optional[str] = "audio/wav",
) -> dict:
    """
    Sends audio to a remote OpenAI-compatible speech-to-text server for transcription or translation.
    The file goes up under its own name and content_type, so a compressed upload
    (mp3, m4a, ...) is not mislabelled as WAV. timeout bounds the whole upload and response.
    """
    if httpx is None:
        raise RuntimeError(
            "httpx is required for remote API calls. Install the project's dependencies with: uv sync"
        )

    v1_url = normalize_api_url(api_url)
    endpoint = (
        f"{v1_url}/audio/translations"
        if task == "translate"
        else f"{v1_url}/audio/transcriptions"
    )

    data: dict[str, Any] = {
        "model": model,
        "response_format": "verbose_json",
        "temperature": str(temperature),
        "vad_filter": str(vad_filter).lower(),
    }
    if language:
        data["language"] = language
    if word_timestamps and task != "translate":
        # Request both: OpenAI omits segments when only word granularity is requested
        data["timestamp_granularities[]"] = ["segment", "word"]
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None

    logger.info(
        f"Submitting '{wav_path.name}' to remote server: {endpoint} (task={task}, model={model})..."
    )
    deadline = time.monotonic() + timeout
    client = httpx.Client()
    expired = threading.Event()
    network_streams = []

    def record_network_stream(event_name, info):
        # httpx's public trace extension hands over each new connection's network stream
        if event_name == "connection.connect_tcp.complete":
            network_streams.append(info["return_value"])

    def abort_expired_request():
        expired.set()
        for stream in list(network_streams):
            sock = stream.get_extra_info("socket")
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        client.close()

    watchdog = threading.Timer(max(deadline - time.monotonic(), 0), abort_expired_request)
    watchdog.start()
    try:
        with open(wav_path, "rb") as f:
            files = {"file": (wav_path.name, f, content_type)}
            remaining = max(deadline - time.monotonic(), 0)
            with client.stream(
                "POST", endpoint, data=data, files=files, headers=headers,
                timeout=httpx.Timeout(remaining),
                extensions={"trace": record_network_stream},
            ) as resp:
                chunks = []
                for chunk in resp.iter_bytes():
                    chunks.append(chunk)
                    if time.monotonic() >= deadline:
                        raise httpx.ReadTimeout("overall request deadline exceeded", request=resp.request)
                content = b"".join(chunks)
    except (httpx.RequestError, RuntimeError) as e:
        if expired.is_set() and not isinstance(e, httpx.TimeoutException):
            e = httpx.ReadTimeout(str(e))
        if isinstance(e, httpx.TimeoutException):
            raise RuntimeError(
                f"Remote Whisper API request timed out after {timeout}s: {_redact_api_key(e, api_key)}"
            ) from _redacted_api_key_cause(e, api_key)
        if isinstance(e, httpx.RequestError):
            raise RuntimeError(
                f"Remote Whisper API network error connecting to {endpoint}: {_redact_api_key(e, api_key)}"
            ) from _redacted_api_key_cause(e, api_key)
        raise
    finally:
        watchdog.cancel()
        client.close()

    if resp.status_code != 200:
        text = content.decode(resp.encoding or "utf-8", errors="replace")
        raise RuntimeError(
            f"Remote Whisper API request failed [{resp.status_code}]: "
            f"{_redact_api_key(text, api_key)}"
        )
    try:
        return json.loads(content)
    except ValueError:
        # The body is not echoed: it may be anything the server sent
        raise RuntimeError("invalid STT reply") from None


@dataclasses.dataclass
class LoadedEngine:
    """One initialized engine, cached by name for the rest of a CLI batch."""

    spec: EngineSpec
    model: Optional["WhisperModel"] = None
    device: Optional[str] = None
    compute_type: Optional[str] = None

    @property
    def model_size(self) -> str:
        return self.spec.model or ("medium" if self.spec.type == "local" else "large-v3")

    @property
    def api_url(self) -> Optional[str]:
        return self.spec.url if self.spec.type == "api" else None

    @property
    def api_key(self) -> Optional[str]:
        if self.spec.type == "api" and self.spec.api_key_env:
            return os.environ.get(self.spec.api_key_env)
        return None


# Seconds of audio the language probe listens to
LANGUAGE_PROBE_SECONDS = 30


def detect_spoken_language(model: Any, wav_path: Path) -> Optional[str]:
    """
    The 30-second language probe (one home for EngineRuntime.select and spoken_language): the
    first LANGUAGE_PROBE_SECONDS of a 16kHz WAV through a local Whisper model's detect_language.
    Returns the normalised code; raises whatever reading the WAV or the model raises.
    """
    audio = _read_wav_16k(wav_path)[:LANGUAGE_PROBE_SECONDS * 16000]
    detected = model.detect_language(audio=audio, language_detection_segments=1)
    return normalize_language_code(detected[0])


class EngineRuntime:
    """Resolves each video's language and lazily initializes the selected engine."""

    def __init__(
        self,
        config: EnginesConfig,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        api_timeout: float = 600.0,
    ):
        self.config = config
        self.device = device
        self.compute_type = compute_type
        self.api_timeout = api_timeout
        self.cache: Dict[str, LoadedEngine] = {}
        self.current: Optional[LoadedEngine] = None
        self.current_language: Optional[str] = None
        self.current_fallback_names: List[str] = []

    def _load(self, name: str) -> LoadedEngine:
        if name in self.cache:
            return self.cache[name]
        spec = self.config.engines[name]
        if spec.type == "local":
            model, device, compute_type = load_whisper_model(
                model_size=spec.model or "medium",
                device=self.device,
                compute_type=self.compute_type,
            )
            loaded = LoadedEngine(spec=spec, model=model, device=device, compute_type=compute_type)
        else:
            api_key = os.environ.get(spec.api_key_env) if spec.api_key_env else None
            logger.info(f"Connecting to remote Whisper server at '{spec.url}'...")
            if not check_remote_api_health(spec.url, timeout=self.api_timeout, api_key=api_key):
                raise RuntimeError(
                    f"Failed to connect to remote Whisper server at '{spec.url}'. "
                    "Check the host and port, and start a speech-to-text server there that offers the OpenAI /v1/audio/transcriptions endpoint."
                )
            loaded = LoadedEngine(spec=spec)
            logger.info(
                f"Successfully connected to remote Whisper server: {spec.url} "
                f"(model: {loaded.model_size})"
            )
        self.cache[name] = loaded
        return loaded

    def load(self, name: str) -> LoadedEngine:
        """Initializes one named engine (cached until release)."""
        return self._load(name)

    def release(self, name: str) -> None:
        """Drops one engine from the cache and frees its local model, so the next one loads alone."""
        loaded = self.cache.pop(name, None)
        if loaded is None:
            return
        if self.current is loaded:
            self.current = None
        loaded.model = None
        gc.collect()

    def select(self, wav_path: Path, language: Optional[str]) -> Tuple[LoadedEngine, Optional[str]]:
        self.current = None
        self.current_fallback_names = []
        source_language = normalize_language_code(language) if language else None
        self.current_language = source_language
        if source_language is None and self.config.default:
            default_spec = self.config.engines[self.config.default[0]]
            if default_spec.type == "local":
                default_engine = self._load(default_spec.name)
                try:
                    source_language = detect_spoken_language(default_engine.model, wav_path)
                except Exception as e:
                    logger.warning(f"Language probe failed: {e}")
            if source_language is None:
                logger.info("Source language is unknown; using the default engine list.")
        elif source_language is None:
            logger.info("Source language is unknown; using the default engine list.")

        engine_names = self.config.languages.get(source_language) if source_language else None
        engine_names = engine_names or self.config.default
        if not engine_names:
            raise EnginesError(
                f"no engine configured for language {source_language!r} and the default list is empty"
            )
        engine_name = engine_names[0]
        self.current_fallback_names = list(engine_names[1:])
        loaded = self._load(engine_name)
        logger.info(
            f"engine for {source_language or 'default'}: {engine_name} (from {self.config.source})"
        )
        self.current = loaded
        self.current_language = source_language
        return loaded, source_language

    def fallback_engines(self) -> List[Any]:
        return [functools.partial(self._load, name) for name in self.current_fallback_names]

    def reload_current_on_cpu(self) -> LoadedEngine:
        if self.current is None or self.current.spec.type != "local":
            raise RuntimeError("The current engine is not a local faster-whisper engine.")
        self.current.model, self.current.device, self.current.compute_type = load_whisper_model(
            model_size=self.current.model_size,
            device="cpu",
        )
        return self.current

    def redact_error(self, error: Exception) -> Exception:
        message = str(error)
        for spec in self.config.engines.values():
            if spec.type == "api" and spec.api_key_env:
                message = _redact_api_key(message, os.environ.get(spec.api_key_env))
        if message == str(error):
            return error
        if isinstance(error, InferenceError):
            return InferenceError(message)
        return RuntimeError(message)


# ----------------------------------------------------------------------
# Transcription Core
# ----------------------------------------------------------------------

def detect_repeated_cue_runs(
    cues: List[SubtitleCue], min_run: int = 3
) -> List[Tuple[int, int, str]]:
    """
    Find runs of consecutive cues that display the same text.

    Whisper (especially translate mode with beam search) can latch onto a phrase
    during silence and repeat it for the rest of the audio, so a run of identical
    cues means the transcript has looped and the file should be re-transcribed
    with sampling decoding. Returns (start_index, end_index, text) triples with
    inclusive 0-based indices; text is whitespace-normalized so rewrapped or
    re-spaced repetitions still match.
    """
    def cue_text(cue: SubtitleCue) -> str:
        return " ".join(" ".join(cue.lines).split())

    runs: List[Tuple[int, int, str]] = []
    i = 0
    while i < len(cues):
        text = cue_text(cues[i])
        j = i
        while j + 1 < len(cues) and cue_text(cues[j + 1]) == text:
            j += 1
        if j - i + 1 >= min_run and text:
            runs.append((i, j, text))
        i = j + 1
    return runs


# A phrase of WORD_LOOP_NGRAM words said this many times in a row is a loop (review follow-up)
WORD_LOOP_MIN_REPEATS = 10
WORD_LOOP_NGRAM = (2, 6)


def detect_word_loops(
    cues: List[SubtitleCue],
    min_repeats: int = WORD_LOOP_MIN_REPEATS,
    min_cues: int = 3,
) -> List[Tuple[int, int, str]]:
    """
    Find Whisper loops that detect_repeated_cue_runs misses because the looped phrase is
    split across cues in different ways ('ein kleiner Schuh, ein kleiner Schuh,' / 'kleiner
    Schuh,' / ...). The cue texts are joined into one word stream (lowercase, no
    punctuation) and a span is flagged where a phrase of 2-6 words comes at least
    min_repeats times in a row across at least min_cues cues. Copies may be apart by up to
    the phrase's own length, but between two copies only fragments of the phrase itself
    are allowed (Whisper drops a word here and there when it splits it): any other word
    between the copies is real speech, so the loop ends there and a cue that mixes the
    phrase with other words ('good morning topic7') is never part of a span. A span of
    identical cues that hold one copy of the phrase each is left to
    detect_repeated_cue_runs, so one loop never warns twice; when the phrase repeats
    several times per cue the word-level loop is more severe than the cue-level run and
    is still flagged, with _merge_cue_spans keeping both warnings to one count. Lyrics
    cues (♪) break the stream, so a sung chorus is never a loop, and a phrase
    of one word said over and over ('ha ha') is not counted. Returns
    (start_index, end_index, phrase) triples with inclusive 0-based cue indices, like
    detect_repeated_cue_runs.
    """
    lo, hi = WORD_LOOP_NGRAM
    loops: List[Tuple[int, int, str]] = []
    # A run of identical cues is detect_repeated_cue_runs' to report; a word-loop span it
    # already covers adds a second warning for the same loop, so it is skipped when the
    # cue run tells the whole story (one phrase copy per cue). When the phrase repeats
    # several times per cue the word-level view is more severe, so it is still flagged.
    covered = [(start, end) for start, end, _ in detect_repeated_cue_runs(cues)]

    def scan(words: List[str], owner: List[int]) -> None:
        # The word range of each cue, for trimming the span to cues that are all loop
        cue_start: Dict[int, int] = {}
        cue_stop: Dict[int, int] = {}
        for pos, cue in enumerate(owner):
            cue_start.setdefault(cue, pos)
            cue_stop[cue] = pos + 1
        i = 0
        while i < len(words):
            step = 1
            for n in range(lo, hi + 1):
                if i + n * min_repeats > len(words):
                    break
                gram = words[i:i + n]
                if len(set(gram)) == 1:
                    continue
                gram_set = set(gram)
                last = i
                while True:
                    # The next copy may sit behind only fragments of the phrase (Whisper
                    # drops a word when it splits it); any other word between the copies
                    # is real speech, and the loop ends before it.
                    nxt = None
                    j = last + n
                    while j <= last + 2 * n and j + n <= len(words):
                        if words[j] not in gram_set:
                            break
                        if words[j:j + n] == gram:
                            nxt = j
                            break
                        j += 1
                    if nxt is None:
                        break
                    last = nxt
                # A loop often stops on a broken copy ('... ein kleiner Schuh, kleiner Schuh')
                end = last + n
                while end < len(words) and end < last + 2 * n and words[end] in gram_set:
                    end += 1
                # A cue that also holds words outside the phrase is not loop material,
                # so a copy that starts one ('good morning topic7') cannot extend the span
                while owner[i] < owner[end - 1] and any(
                    word not in gram_set
                    for word in words[cue_start[owner[end - 1]]:cue_stop[owner[end - 1]]]
                ):
                    end = cue_start[owner[end - 1]]
                # The span starts at the first cue that is all loop: a copy can begin on
                # the last word of the speech before it ('Wo ist mein Schuh? | ein kleiner ...')
                first = i
                while owner[first] < owner[end - 1] and (
                    (first > 0 and owner[first - 1] == owner[first])
                    or any(words[k] not in gram_set for k in range(first, end) if owner[k] == owner[first])
                ):
                    first = next(k for k in range(first, end) if owner[k] != owner[first])
                # Copies are counted from the trimmed start, so the copy that only ends a
                # mixed cue ('topic good morning') is not counted: it is not loop material
                # and must not tip the count or defeat the one-copy-per-cue suppression.
                copies = 0
                k = first
                while k + n <= end:
                    if words[k:k + n] == gram:
                        copies += 1
                        k += n
                    else:
                        k += 1
                if copies < min_repeats:
                    continue
                start, stop = owner[first], owner[end - 1]
                if stop - start + 1 >= min_cues:
                    # One phrase copy per cue inside an identical run: the cue-level run
                    # already reports that loop, so the word-level span adds nothing.
                    redundant = any(
                        a <= start and stop <= b for a, b in covered
                    ) and copies <= stop - start + 1
                    if not redundant:
                        loops.append((start, stop, " ".join(gram)))
                    step = end - i
                    break
            i += step

    words: List[str] = []
    owner: List[int] = []
    for index, cue in enumerate(cues):
        text = " ".join(cue.lines)
        if is_lyrics(text):
            scan(words, owner)
            words, owner = [], []
            continue
        for word in re.findall(r"\w+", text.casefold().replace("'", "").replace("’", "")):
            words.append(word)
            owner.append(index)
    scan(words, owner)
    return loops


def _merge_cue_spans(spans: Sequence[Tuple[int, int, str]]) -> List[Tuple[int, int]]:
    """Inclusive cue ranges with overlapping ones merged, so a loop both checks flag counts once."""
    merged: List[Tuple[int, int]] = []
    for start, end, _ in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def loop_gate_error(loops: List[Tuple[int, int, str]], cues: List[SubtitleCue], source_lang: str) -> str:
    """
    The loop gate's stop message, naming EVERY run of LOOP_GATE_MIN_RUN or more identical
    cues (review follow-up): cue range, timecodes and the repeated text, worst first, capped at
    LOOP_GATE_MAX_LISTED with a count of the rest. One loop per rescue run made the gate
    trip again on every re-run of an episode with several loops.
    """
    ordered = sorted(loops, key=lambda r: r[1] - r[0], reverse=True)
    lines = [
        f"  cues {start + 1}-{end + 1} ({end - start + 1} cues, "
        f"{format_timestamp(cues[start].start)} --> {format_timestamp(cues[end].end)}): '{text[:60]}'"
        for start, end, text in ordered[:LOOP_GATE_MAX_LISTED]
    ]
    rest = len(ordered) - LOOP_GATE_MAX_LISTED
    if rest > 0:
        lines.append(f"  ... and {rest} more loop runs")
    return (
        f"The {source_lang} subtitles loop: {len(loops)} runs of {LOOP_GATE_MIN_RUN} or more "
        "identical cues.\n" + "\n".join(lines) + "\n"
        "Translation stopped, so the loops are not translated. Check the source file."
    )


def _cues_from_segments(
    raw_segments: Sequence[Any],
    *,
    word_timestamps: bool,
    max_line_len: int,
    max_lines: int,
) -> List[SubtitleCue]:
    all_cues: List[SubtitleCue] = []
    cue_index = 1
    for seg in raw_segments:
        if isinstance(seg, dict):
            seg_start = _safe_float(seg.get("start"), 0.0)
            seg_end = max(seg_start, _safe_float(seg.get("end"), seg_start))
            seg_text = str(seg.get("text", "")).strip()
            seg_words = seg.get("words")
        else:
            seg_start = _safe_float(getattr(seg, "start", 0.0), 0.0)
            seg_end = max(seg_start, _safe_float(getattr(seg, "end", seg_start), seg_start))
            seg_text = str(getattr(seg, "text", "")).strip()
            seg_words = getattr(seg, "words", None)

        if word_timestamps and seg_words:
            word_objs = []
            marks_boundaries = any(
                str((w.get("word") if isinstance(w, dict) else getattr(w, "word", "")) or "")[:1].isspace()
                for w in seg_words
            )
            text_pos = 0
            prev_text_end: Optional[int] = None
            for w in seg_words:
                w_text = w.get("word") if isinstance(w, dict) else getattr(w, "word", "")
                w_start = _safe_float(
                    w.get("start") if isinstance(w, dict) else getattr(w, "start", 0.0),
                    0.0,
                )
                w_end = max(
                    w_start,
                    _safe_float(
                        w.get("end") if isinstance(w, dict) else getattr(w, "end", w_start),
                        w_start,
                    ),
                )
                w_prob = _safe_float(
                    w.get("probability", 1.0)
                    if isinstance(w, dict)
                    else getattr(w, "probability", 1.0),
                    1.0,
                )
                if w_text and str(w_text).strip():
                    piece = str(w_text).strip()
                    found = seg_text.find(piece, text_pos) if seg_text else -1
                    if found >= 0:
                        continues_prev = found == prev_text_end
                        text_pos = prev_text_end = found + len(piece)
                    else:
                        continues_prev = marks_boundaries and not str(w_text)[0].isspace()
                        prev_text_end = None
                    if word_objs and continues_prev:
                        prev = word_objs[-1]
                        word_objs[-1] = WordTiming(
                            prev.word + str(w_text).strip(),
                            prev.start,
                            w_end,
                            min(prev.probability, w_prob),
                        )
                        continue
                    word_objs.append(WordTiming(str(w_text), w_start, w_end, w_prob))

            if word_objs:
                new_cues = chunk_words_into_cues(
                    word_objs,
                    start_index=cue_index,
                    max_line_len=max_line_len,
                    max_lines=max_lines,
                )
                all_cues.extend(new_cues)
                cue_index = len(all_cues) + 1
                continue

        if seg_text:
            new_cues = chunk_segment_text_into_cues(
                start=seg_start,
                end=seg_end,
                text=seg_text,
                start_index=cue_index,
                max_line_len=max_line_len,
                max_lines=max_lines,
            )
            all_cues.extend(new_cues)
            cue_index = len(all_cues) + 1

    for idx, cue in enumerate(all_cues, start=1):
        cue.index = idx
    for prev_cue, next_cue in zip(all_cues, all_cues[1:]):
        if prev_cue.end > next_cue.start:
            prev_cue.end = max(prev_cue.start, next_cue.start)
    return all_cues


def _repair_looping_spans(
    cues: List[SubtitleCue],
    wav_path: Path,
    fallback_engines: Optional[Sequence[Any]],
    *,
    source_name: str,
    language: Optional[str],
    api_timeout: float,
    max_line_len: int,
    max_lines: int,
) -> Tuple[List[SubtitleCue], Optional[Dict[str, Any]]]:
    loops = detect_repeated_cue_runs(cues, min_run=LOOP_GATE_MIN_RUN)
    if not loops or not fallback_engines:
        return cues, None

    clock = time.perf_counter()
    result = list(cues)
    attempts = repaired = unresolved = 0
    offset = 0
    for original_begin, original_end, _ in loops:
        begin, end = original_begin + offset, original_end + offset
        start, finish = result[begin].start, result[end].end
        span = f"{format_timestamp(start)} --> {format_timestamp(finish)}"
        replaced = False
        for engine_or_loader in fallback_engines:
            attempts += 1
            engine_name = "next engine"
            try:
                engine = engine_or_loader() if callable(engine_or_loader) else engine_or_loader
                engine_name = engine.spec.name
                transcribe_slice = make_slice_transcriber(
                    wav_path,
                    model=engine.model,
                    api_url=engine.api_url,
                    remote_model=engine.model_size,
                    language=language,
                    api_key=engine.api_key,
                    timeout=api_timeout,
                )
                segments = transcribe_slice(start, finish)
                clean_segments = []
                for seg in segments:
                    text = str(seg.get("text") or "")
                    pattern = find_hallucination(text, language)
                    if pattern:
                        logger.info(
                            f"Dropped a Whisper hallucination at {format_timestamp(_safe_float(seg.get('start'), 0.0))}: "
                            f"'{text.strip()}' (matches /{pattern}/)."
                        )
                    else:
                        clean_segments.append(seg)
                candidate = _cues_from_segments(
                    clean_segments,
                    word_timestamps=True,
                    max_line_len=max_line_len,
                    max_lines=max_lines,
                )
                cap_cue_durations(candidate)
                extend_short_cues(candidate)
                bounded = []
                for cue in candidate:
                    cue.start = max(start, cue.start)
                    cue.end = min(finish, cue.end)
                    if cue.end > cue.start:
                        bounded.append(cue)
                candidate = bounded
            except Exception as e:
                logger.warning(
                    f"Engine fallback {engine_name} failed for '{source_name}' at {span}: {e}"
                )
                continue
            if not candidate or detect_repeated_cue_runs(candidate, min_run=LOOP_GATE_MIN_RUN):
                continue
            result[begin:end + 1] = candidate
            offset += len(candidate) - (end - begin + 1)
            repaired += 1
            replaced = True
            logger.info(
                f"Engine fallback repaired '{source_name}' at {span} with {engine_name}."
            )
            break
        if not replaced:
            unresolved += 1
            logger.warning(
                f"Engine fallback could not repair '{source_name}' at {span}; every engine still loops "
                "or failed. Keeping the original cues."
            )

    for index, cue in enumerate(result, start=1):
        cue.index = index
    return result, {
        "spans": len(loops),
        "attempts": attempts,
        "repaired": repaired,
        "unresolved": unresolved,
        "seconds": round(time.perf_counter() - clock, 3),
    }


def transcribe_video_file(
    video_path: Path,
    model: Optional["WhisperModel"] = None,
    api_url: Optional[str] = None,
    task: str = "transcribe",
    language: Optional[str] = None,
    vad_filter: bool = True,
    word_timestamps: bool = True,
    beam_size: int = 5,
    temperature: float = 0.0,
    max_line_len: int = 42,
    max_lines: int = 2,
    show_progress: bool = True,
    remote_model: str = "large-v3",
    api_timeout: float = 600.0,
    api_key: Optional[str] = None,
    engine_runtime: Optional[EngineRuntime] = None,
    fallback_engines: Optional[Sequence[Any]] = None,
    fill_gaps: bool = False,
    fill_gaps_url: Optional[str] = None,
    fill_gaps_model: str = "large-v3",
    repair_holes: bool = False,
    min_hole: float = HOLE_MIN_SECONDS,
    min_gap: float = LONG_GAP_SECONDS,
    min_music_gap: float = MUSIC_GAP_SECONDS,
) -> TranscriptionResult:
    """
    Extracts audio from video_path and performs Whisper transcription or translation,
    either locally via faster-whisper or remotely via an OpenAI-compatible speech-to-text API.
    """
    if engine_runtime is None and model is None and not api_url:
        raise ValueError("Either 'model' (local) or 'api_url' (remote) must be provided.")

    action_label = "Translation (to English)" if task == "translate" else "Transcription"
    logger.info(f"Processing audio track for '{video_path.name}' [{action_label}]...")

    with extract_audio_track(video_path, timeout=api_timeout) as wav_path:
        if engine_runtime is not None:
            engine, language = engine_runtime.select(wav_path, language)
            model = engine.model
            api_url = engine.api_url
            remote_model = engine.model_size
            api_key = engine.api_key
            if fallback_engines is None:
                fallback_engines = engine_runtime.fallback_engines()
        result = build_cues(
            wav_path,
            model=model,
            api_url=api_url,
            task=task,
            language=language,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            beam_size=beam_size,
            temperature=temperature,
            max_line_len=max_line_len,
            max_lines=max_lines,
            show_progress=show_progress,
            remote_model=remote_model,
            api_timeout=api_timeout,
            api_key=api_key,
            fallback_engines=fallback_engines,
            fill_gaps=fill_gaps,
            fill_gaps_url=fill_gaps_url,
            fill_gaps_model=fill_gaps_model,
            repair_holes=repair_holes,
            min_hole=min_hole,
            min_gap=min_gap,
            min_music_gap=min_music_gap,
            source_name=video_path.name,
        )

    return TranscriptionResult(
        video_path=video_path,
        language=result.language,
        language_probability=result.language_probability,
        duration=result.duration,
        cues=result.cues,
        holes=result.holes,
    )


def build_cues(
    wav_path: Path,
    *,
    stt_audio_path: Optional[Path] = None,
    stt_content_type: Optional[str] = None,
    model: Optional["WhisperModel"] = None,
    api_url: Optional[str] = None,
    task: str = "transcribe",
    language: Optional[str] = None,
    vad_filter: bool = True,
    word_timestamps: bool = True,
    beam_size: int = 5,
    temperature: float = 0.0,
    max_line_len: int = 42,
    max_lines: int = 2,
    show_progress: bool = True,
    remote_model: str = "large-v3",
    api_timeout: float = 600.0,
    api_key: Optional[str] = None,
    fallback_engines: Optional[Sequence[Any]] = None,
    fill_gaps: bool = False,
    fill_gaps_url: Optional[str] = None,
    fill_gaps_model: str = "large-v3",
    repair_holes: bool = False,
    min_hole: float = HOLE_MIN_SECONDS,
    min_gap: float = LONG_GAP_SECONDS,
    min_music_gap: float = MUSIC_GAP_SECONDS,
    source_name: Optional[str] = None,
) -> PipelineResult:
    """
    Turns extracted audio into timed subtitle cues: speech-to-text, optional gap
    fill, voice detection, line rules, timing rules and the repetition guard.
    Shared by the CLI (after audio extraction) and the subtitle API service.

    wav_path is the 16 kHz mono 16-bit WAV used for voice detection and gap fill.
    stt_audio_path, when given, is what goes to speech-to-text instead (e.g. the
    service's original compressed upload, which stays under the provider's size
    limit); it is sent as stt_content_type, or a type guessed from its name.
    source_name only labels log lines and the progress bar.
    repair_holes finds speech with no caption, long uncaptioned stretches and gaps inside music
    (detect_music_spans), and transcribes them again (repair_caption_holes), with the --fill-gaps
    server when one is given. fallback_engines contains LoadedEngine objects or zero-argument
    loaders, which keep backup initialization lazy until a run of LOOP_GATE_MIN_RUN cues loops.
    """
    if model is None and not api_url:
        raise ValueError("Either 'model' (local) or 'api_url' (remote) must be provided.")

    stt_path = stt_audio_path or wav_path
    if stt_audio_path is None:
        content_type = "audio/wav"
    else:
        content_type = stt_content_type or mimetypes.guess_type(stt_audio_path.name)[0]
    source_name = source_name or stt_path.name
    stages: Dict[str, Dict[str, Any]] = {}
    clock = time.perf_counter()

    raw_segments = []
    duration = 0.0
    detected_lang = language or "und"
    lang_prob = 1.0

    if api_url:
        # Remote API execution
        resp_data = request_remote_inference(
            api_url=api_url,
            wav_path=stt_path,
            model=remote_model,
            task=task,
            language=language,
            temperature=temperature,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            timeout=api_timeout,
            api_key=api_key,
            content_type=content_type,
        )
        duration = _safe_float(resp_data.get("duration", 0.0), 0.0)
        detected_lang = normalize_language_code(resp_data.get("language")) or (language or "und")
        raw_segments = resp_data.get("segments") or []
        top_words = resp_data.get("words") or []
        if word_timestamps and top_words and not any(
            isinstance(seg, dict) and seg.get("words") for seg in raw_segments
        ):
            # OpenAI returns word timings only at the top level, not per segment
            raw_segments = [
                {
                    "start": top_words[0].get("start"),
                    "end": top_words[-1].get("end"),
                    "text": resp_data.get("text", ""),
                    "words": top_words,
                }
            ]
    else:
        # Local faster-whisper execution
        try:
            segments_gen, info = model.transcribe(
                str(stt_path),
                language=language,
                task=task,
                beam_size=beam_size,
                temperature=temperature,
                vad_filter=vad_filter,
                word_timestamps=word_timestamps,
            )
        except Exception as e:
            raise InferenceError(str(e)) from e

        duration = _safe_float(info.duration if info.duration else 0.0, 0.0)
        detected_lang = info.language or "und"
        lang_prob = _safe_float(
            info.language_probability if info.language_probability else 1.0, 1.0
        )

        pbar = None
        if show_progress and tqdm is not None and duration > 0:
            action_name = "Translating" if task == "translate" else "Transcribing"
            pbar = tqdm(
                total=round(duration, 2),
                unit="s",
                desc=f"{action_name} {source_name[:22]}",
                dynamic_ncols=True,
            )

        last_pos = 0.0
        try:
            for segment in segments_gen:
                raw_segments.append(segment)
                if pbar is not None:
                    delta = max(0.0, segment.end - last_pos)
                    pbar.update(round(delta, 2))
                    last_pos = segment.end
                    snippet = segment.text.strip().replace("\n", " ")
                    if len(snippet) > 28:
                        snippet = snippet[:25] + "..."
                    pbar.set_postfix(text=snippet)

            if pbar is not None and last_pos < duration:
                pbar.update(round(duration - last_pos, 2))
        except Exception as e:
            # Segments are decoded lazily, so most GPU failures surface here
            raise InferenceError(str(e)) from e
        finally:
            if pbar is not None:
                pbar.close()

    stages["transcribed"] = {
        "segments": len(raw_segments),
        "words": sum(len(_seg_value(seg, "words") or []) for seg in raw_segments),
        "seconds": round(time.perf_counter() - clock, 3),
    }

    clock = time.perf_counter()
    segments_before_fill = len(raw_segments)
    if fill_gaps and task == "transcribe" and duration > 0:
        gap_url = fill_gaps_url or api_url
        try:
            extra = fill_transcript_gaps(
                wav_path, raw_segments, duration,
                model=None if gap_url else model, api_url=gap_url,
                remote_model=fill_gaps_model, language=language,
                api_key=api_key, timeout=api_timeout,
            )
        except Exception as e:
            logger.warning(f"Gap fill failed, keeping the main pass only: {e}")
            extra = []
        if extra:
            raw_segments = sorted(
                list(raw_segments) + extra,
                key=lambda seg: _safe_float(_seg_value(seg, "start"), 0.0),
            )

    stages["gap_fill"] = {
        "segments_added": len(raw_segments) - segments_before_fill,
        "seconds": round(time.perf_counter() - clock, 3),
    }

    # Find where people actually talk, so cues can end when the voice stops
    clock = time.perf_counter()
    speech_regions: Optional[List[Tuple[float, float]]] = None
    if vad_filter:
        try:
            speech_regions = detect_speech_regions(wav_path)
        except Exception as e:
            logger.warning(f"Voice detection failed, keeping Whisper end times: {e}")
    stages["speech_regions"] = {
        "found": None if speech_regions is None else len(speech_regions),
        "seconds": round(time.perf_counter() - clock, 3),
    }

    # Determine final subtitle language
    # When translating, output subtitle text is in English
    subtitle_lang = "en" if task == "translate" else detected_lang

    logger.info(
        f"Audio duration: {duration:.2f}s | Source Language: {detected_lang}"
        + (f" -> Output Subtitles: {subtitle_lang}" if task == "translate" else "")
    )

    # Build formatted SubtitleCues
    clock = time.perf_counter()
    all_cues = _cues_from_segments(
        raw_segments,
        word_timestamps=word_timestamps,
        max_line_len=max_line_len,
        max_lines=max_lines,
    )
    cues_in = len(all_cues)

    # Whisper often stretches a segment's end over the silence that follows it
    if speech_regions:
        trim_cues_to_speech(all_cues, speech_regions)
    cap_cue_durations(all_cues)
    # Short lines ("Sì.") can end in well under a second; keep them up long enough to read
    extend_short_cues(all_cues)
    stages["line_rules"] = {
        "segments_in": len(raw_segments),
        "cues_in": cues_in,
        "cues_out": len(all_cues),
        "seconds": round(time.perf_counter() - clock, 3),
    }

    holes: List[CaptionHole] = []
    music_spans: Optional[List[Tuple[float, float]]] = None
    if repair_holes and task == "transcribe" and duration > 0:
        clock = time.perf_counter()
        cues_before = len(all_cues)
        slice_lang = language or (detected_lang if detected_lang != "und" else None)
        slice_url = fill_gaps_url or api_url
        try:
            transcribe_slice = make_slice_transcriber(
                wav_path, model=None if slice_url else model, api_url=slice_url,
                remote_model=fill_gaps_model if fill_gaps_url else remote_model,
                language=slice_lang, api_key=api_key, timeout=api_timeout,
            )
            music_spans = find_music_spans_or_warn(wav_path)
            singing_spans = find_singing_spans_or_warn(wav_path) if music_spans is not None else None
            all_cues, holes = repair_caption_holes(
                all_cues, duration, speech_regions, transcribe_slice, language=slice_lang,
                min_hole=min_hole, min_gap=min_gap, max_line_len=max_line_len, max_lines=max_lines,
                music_spans=music_spans, min_music_gap=min_music_gap, singing_spans=singing_spans,
            )
            log_holes(holes, source_name)
        except Exception as e:
            logger.warning(f"Hole repair failed, keeping the cues without it: {e}")
        stages["hole_repair"] = {
            "music_spans": None if music_spans is None else len(music_spans),
            "holes": len(holes),
            "cues_added": len(all_cues) - cues_before,
            "seconds": round(time.perf_counter() - clock, 3),
        }

    slice_lang = language or (detected_lang if detected_lang != "und" else None)
    all_cues, fallback_stage = _repair_looping_spans(
        all_cues,
        wav_path,
        fallback_engines,
        source_name=source_name,
        language=slice_lang,
        api_timeout=api_timeout,
        max_line_len=max_line_len,
        max_lines=max_lines,
    )
    if fallback_stage is not None:
        stages["engine_fallback"] = fallback_stage

    # A run of identical cues means the model latched onto a phrase (common in
    # translate mode over silence) and repeated it; flag it for re-transcription.
    # Both warnings name cue indices only: cue text never goes to the logs.
    clock = time.perf_counter()
    repeated = detect_repeated_cue_runs(all_cues)
    if repeated:
        worst = max(repeated, key=lambda r: r[1] - r[0])
        logger.warning(
            f"Possible transcription loop in '{source_name}': "
            f"{len(repeated)} run(s) of identical cue text, worst is cues "
            f"{worst[0] + 1}-{worst[1] + 1} ({worst[1] - worst[0] + 1}x) "
            f"— re-transcribe with sampling "
            f"decoding (e.g. --beam-size 1, --temperature 0.2)."
        )
    # The same loop with the phrase split across cues in different ways (review follow-up)
    word_loops = detect_word_loops(all_cues)
    if word_loops:
        worst = max(word_loops, key=lambda r: r[1] - r[0])
        logger.warning(
            f"Possible transcription loop in '{source_name}': "
            f"{len(word_loops)} span(s) of one short phrase repeated across cues, worst is cues "
            f"{worst[0] + 1}-{worst[1] + 1} ({worst[1] - worst[0] + 1} cues) "
            f"— re-transcribe with sampling "
            f"decoding (e.g. --beam-size 1, --temperature 0.2)."
        )
    flagged = _merge_cue_spans(repeated + word_loops)
    stages["repetition_guard"] = {
        "runs": len(flagged),
        "longest": max((end - begin + 1 for begin, end in flagged), default=0),
        "seconds": round(time.perf_counter() - clock, 3),
    }

    logger.info(
        f"Processing complete: generated {len(all_cues)} subtitle cue(s) for '{source_name}'."
    )

    return PipelineResult(
        language=subtitle_lang,
        language_probability=lang_prob,
        duration=duration,
        cues=all_cues,
        stages=stages,
        holes=holes,
    )


# ----------------------------------------------------------------------
# Subtitle Rendering & Exporters
# ----------------------------------------------------------------------

def render_srt(cues: Sequence[SubtitleCue]) -> str:
    """Formats subtitle cues into standard SRT format."""
    blocks: List[str] = []
    for cue in cues:
        start_tc = format_timestamp(cue.start, decimal_sep=",")
        end_tc = format_timestamp(cue.end, decimal_sep=",")
        blocks.append(f"{cue.index}\n{start_tc} --> {end_tc}\n{cue.text}")
    return "\n\n".join(blocks) + "\n" if blocks else ""


def render_vtt(cues: Sequence[SubtitleCue]) -> str:
    """Formats subtitle cues into standard WebVTT format."""
    blocks: List[str] = []
    for cue in cues:
        start_tc = format_timestamp(cue.start, decimal_sep=".")
        end_tc = format_timestamp(cue.end, decimal_sep=".")
        # WebVTT cue text treats '&' and '<' as markup, so they must be escaped
        text = cue.text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        blocks.append(f"{cue.index}\n{start_tc} --> {end_tc}\n{text}")
    return "WEBVTT\n\n" + ("\n\n".join(blocks) + "\n" if blocks else "")


def _write_text_atomic(path: Path, content: str) -> None:
    """Writes content via a temp file and rename, so a crash never leaves a partial file behind."""
    path = path.resolve()  # write through symlinks instead of replacing them
    if path.exists():
        mode = path.stat().st_mode & 0o777
    else:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as f:
        temp_path = Path(f.name)
        f.write(content)
    try:
        # NamedTemporaryFile creates owner-only (0600) files; media servers running
        # as another user must still be able to read the subtitles
        os.chmod(temp_path, mode)
        os.replace(temp_path, path)
    except OSError:
        temp_path.unlink(missing_ok=True)
        raise


def planned_subtitle_paths(
    video_path: Path,
    output_format: str = "srt",
    output_dir: Optional[Path] = None,
    lang_tag: Optional[str] = None,
) -> dict[str, Path]:
    """
    The files export_subtitles would write for this video, without touching the disk.
    Single source of the naming, so the existing-subtitles guard checks the real paths.
    """
    target_dir = output_dir if output_dir is not None else video_path.parent
    base_name = video_path.stem + (f".{lang_tag}" if lang_tag else "")
    paths: dict[str, Path] = {}
    if output_format.lower() in ("srt", "both"):
        paths["srt"] = target_dir / f"{base_name}.srt"
    if output_format.lower() in ("vtt", "both"):
        paths["vtt"] = target_dir / f"{base_name}.vtt"
    return paths


def existing_subtitles_message(lang: str, path: Path) -> str:
    """The exact refusal line printed when a final subtitle file already exists (review follow-up)."""
    return (
        f'subtitles for "{lang}" already exist: {path} '
        f"— use --overwrite to recreate subtitles in {lang}"
    )


def subtitle_track_label(number: int, index: Any) -> str:
    """
    How messages name an embedded subtitle track: number counts the input's subtitle streams from 1
    (as players do), index is ffprobe's stream index (what `ffmpeg -map 0:<index>` takes).
    """
    where = f"ffprobe stream index {index}" if isinstance(index, int) else "no ffprobe stream index"
    return f"track #{number} (counting subtitle streams from 1; {where})"


def embedded_track_message(lang: str, number: int, index: Any, video_path: Path) -> str:
    """The exact refusal line printed when the input already has a subtitle track in lang (review follow-up)."""
    return (
        f'subtitles for "{lang}" already exist: embedded {subtitle_track_label(number, index)} in {video_path} '
        f"— use --overwrite to recreate subtitles in {lang}"
    )


# Container language tags (ISO 639-2/B from WHISPER_LANGUAGES, then 639-2/T and 639-3 forms) -> Whisper code.
# "chi" maps to "zh": the comprehension keeps the last code that shares a tag.
_TRACK_LANGUAGE_TAGS = {tag: code for code, (_, tag) in WHISPER_LANGUAGES.items()}
_TRACK_LANGUAGE_TAGS.update({
    "bod": "bo", "ces": "cs", "cym": "cy", "deu": "de", "ell": "el", "eus": "eu", "fas": "fa",
    "fra": "fr", "hye": "hy", "isl": "is", "kat": "ka", "mri": "mi", "mkd": "mk", "msa": "ms",
    "mya": "my", "nld": "nl", "ron": "ro", "slk": "sk", "sqi": "sq", "zho": "zh", "cmn": "zh",
    "nob": "no", "jv": "jw",
})
_TRACK_LANGUAGE_NAMES = {name: code for code, (name, _) in WHISPER_LANGUAGES.items()}


def _track_language_tag(tags: Dict[str, Any]) -> str:
    """The track's language tag in lower case without its region ('pt-BR' -> 'pt'), "" when it has none."""
    tags = {str(key).lower(): str(value) for key, value in tags.items()}
    return re.split(r"[-_]", tags.get("language", "").strip().lower())[0]


def subtitle_track_language(tags: Dict[str, Any]) -> Optional[str]:
    """
    Whisper code of an embedded subtitle track, from its language tag (ISO 639-1/2/3, e.g. 'en',
    'eng', 'pt-BR') or a title such as 'English' or 'English (SDH)'. None when it cannot tell.
    """
    tags = {str(key).lower(): str(value) for key, value in tags.items()}
    tag = _track_language_tag(tags)
    if tag in WHISPER_LANGUAGES:
        return tag
    if tag in _TRACK_LANGUAGE_TAGS:
        return _TRACK_LANGUAGE_TAGS[tag]
    title = tags.get("title", "").strip().lower()
    for name in (title, re.match(r"[^\W\d_]*", title).group()):
        if name in _TRACK_LANGUAGE_NAMES:
            return _TRACK_LANGUAGE_NAMES[name]
    return None


def subtitle_track_matches_language(tags: Dict[str, Any], language: Optional[str]) -> bool:
    """Whether a subtitle track matches the run language, including Cantonese's shared "chi" tag."""
    track_language = subtitle_track_language(tags)
    if track_language is None:
        return False
    if track_language == language:
        return True
    return track_language == "zh" and language == "yue" and _track_language_tag(tags) == "chi"


def probe_subtitle_streams(video_path: Path, timeout: float = FFPROBE_TIMEOUT) -> List[Dict[str, Any]]:
    """
    The input's subtitle streams as ffprobe reports them (JSON, in track order). The command is an
    argument list on the resolved absolute path, never a shell string. Raises RuntimeError when
    ffprobe is missing, fails, times out or prints something other than the expected JSON.
    """
    return _probe_streams(video_path, "s", "stream=index,codec_name:stream_tags", timeout)


# --from-subs: embedded subtitle codecs ffmpeg can write out as SRT text, and image codecs (no OCR)
TEXT_SUBTITLE_CODECS = {"subrip", "ass", "ssa", "mov_text", "webvtt", "text"}
IMAGE_SUBTITLE_CODECS = {"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle"}


def image_track_message(lang: str, number: int, index: Any, codec: str) -> str:
    """The info line for a --from-subs candidate track that holds images, not text."""
    return (
        f'the "{lang}" subtitle {subtitle_track_label(number, index)} is an image track ({codec}); '
        "it cannot be translated as text"
    )


def extract_subtitle_track(
    video_path: Path, stream_index: int, timeout: float = SUBTITLE_EXTRACT_TIMEOUT
) -> List[SubtitleCue]:
    """
    --from-subs: the cues of the input's text subtitle stream stream_index (ffprobe's absolute index),
    written by ffmpeg to a temporary .srt and read with read_source_subtitles. The command is an
    argument list on the resolved absolute path. The temporary file is deleted on every path.
    Raises RuntimeError when ffmpeg is missing, fails or times out, and ValueError or OSError when the
    extracted file cannot be parsed or read.
    """
    fd, temp_name = tempfile.mkstemp(prefix="from-subs-", suffix=".srt")
    os.close(fd)
    temp_path = Path(temp_name)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        str(video_path.resolve()),
        "-map",
        f"0:{stream_index}",
        "-c:s",
        "srt",
        str(temp_path),
    ]
    try:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"ffmpeg timed out after {timeout:g} s") from e
        except OSError as e:
            raise RuntimeError(f"ffmpeg could not run: {e}") from e
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or f"ffmpeg exited with code {proc.returncode}")
        return read_source_subtitles(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)


def probe_audio_streams(video_path: Path, timeout: float = FFPROBE_TIMEOUT) -> List[Dict[str, Any]]:
    """The input's audio streams with their tags and disposition, as probe_subtitle_streams does it."""
    return _probe_streams(video_path, "a", "stream=index:stream_tags:stream_disposition", timeout)


# Audio language tags that name no spoken language: undetermined, no linguistic content, uncoded
_NO_LANGUAGE_TAGS = {"", "und", "zxx", "mis"}


def audio_track_language(streams: List[Dict[str, Any]]) -> Optional[str]:
    """
    Whisper code of the default audio stream's language tag (disposition.default == 1, else the
    first stream). None when there is no stream, the tag is und, zxx, mis or empty, or it does not map.
    """
    if not streams:
        return None
    stream = next(
        (s for s in streams if isinstance(s.get("disposition"), dict) and s["disposition"].get("default") == 1),
        streams[0],
    )
    tags = stream.get("tags")
    tags = {str(key).lower(): str(value) for key, value in tags.items()} if isinstance(tags, dict) else {}
    tag = tags.get("language", "").strip()
    if tag.lower() in _NO_LANGUAGE_TAGS:
        return None
    return subtitle_track_language({"language": tag})


def spoken_language(
    video_path: Path,
    language: Optional[str] = None,
    model_loader: Optional[Callable[[], Any]] = None,
    timeout: float = FFPROBE_TIMEOUT,
) -> Tuple[Optional[str], str]:
    """
    The video's spoken language and where it came from: "--language" (language, when set), else
    "audio track" (the default audio stream's tag), else "detected" (the 30-second probe, only when
    model_loader is given: it returns a local Whisper model and is called only here), else
    (None, "unknown"). A failed or timed-out probe logs a warning and moves on; it never raises.
    """
    code: Optional[str] = None
    source = "unknown"
    if language:
        code, source = normalize_language_code(language), "--language"
    if code is None:
        try:
            code = audio_track_language(probe_audio_streams(video_path, timeout=timeout))
        except RuntimeError as e:
            logger.warning(f"Could not read the audio tracks of '{video_path.name}' ({e}); trying the next step.")
        if code is not None:
            source = "audio track"
    if code is None and model_loader is not None:
        try:
            with extract_audio_track(video_path, duration=LANGUAGE_PROBE_SECONDS) as wav_path:
                code = detect_spoken_language(model_loader(), wav_path)
        except Exception as e:
            logger.warning(f"Language probe failed for '{video_path.name}': {e}")
        if code is not None:
            source = "detected"
    if code is None:
        logger.info("spoken language: unknown")
        return None, "unknown"
    logger.info(f"spoken language: {code} (from {source})")
    return code, source


def parse_from_subs(value: str) -> Optional[List[str]]:
    """
    The --from-subs value: None for 'auto', else the listed languages as Whisper codes, in order and
    without repeats. Raises ValueError naming the item that is empty or not a known language.
    """
    if value.strip().lower() == "auto":
        return None
    languages: List[str] = []
    for item in value.split(","):
        code = normalize_language_code(item.strip()) if item.strip() else None
        if code not in WHISPER_LANGUAGES:
            raise ValueError(f"unknown language '{item.strip()}'" if item.strip() else "empty language in the list")
        if code not in languages:
            languages.append(code)
    return languages


def find_source_sidecars(video_path: Path, folders: Sequence[Path]) -> Dict[str, List[Path]]:
    """
    --from-subs: the existing '<stem>.<tag>.srt' and '<stem>.<tag>.vtt' files for video_path, by the
    Whisper code their tag maps to (subtitle_track_language, so 'sv' and 'swe' both count). Each
    language's files are in search order: folder, then .srt before .vtt, then tag name. Names are
    built with planned_subtitle_paths. Files with no tag or a tag that does not map are logged and left out.
    """
    found: Dict[str, List[Path]] = {}
    for folder in folders:
        try:
            names = sorted(p.name for p in folder.iterdir() if p.is_file())
        except OSError:
            continue
        tags: Dict[str, str] = {}
        for name in names:
            suffix = Path(name).suffix
            if suffix.lower() not in SUBTITLE_EXTENSIONS:
                continue
            if name == f"{video_path.stem}{suffix}":
                logger.info(f"'{name}' has no language tag; not used as a source.")
                continue
            if not name.startswith(f"{video_path.stem}."):
                continue
            tag = name[len(video_path.stem) + 1:-len(suffix)]
            language = subtitle_track_language({"language": tag})
            if language is None:
                logger.info(f"'{name}': tag '{tag}' is not a known language; not used as a source.")
            else:
                tags[tag] = language
        # Extensions match in any case ('ep.sv.SRT'); the real name on disk is kept
        by_lower = {name.lower(): name for name in reversed(names)}
        for fmt in ("srt", "vtt"):
            for tag, language in tags.items():
                planned = planned_subtitle_paths(video_path, fmt, folder, tag)[fmt]
                real = by_lower.get(planned.name.lower())
                path = folder / real if real else None
                if path is not None and path not in found.get(language, []):
                    found.setdefault(language, []).append(path)
    return found


def from_subs_warning(spoken: Optional[str], lang: str, source: Any, listed: bool = True) -> Optional[str]:
    """
    The warning for a --from-subs source in lang; None when lang is the spoken language. listed is
    False when a --from-subs list leaves the spoken language out, so its subtitles were not looked for.
    """
    if spoken is None:
        return f"spoken language unknown; translating from \"{lang}\" subtitles '{source}', which may be a translation"
    if spoken != lang and not listed:
        return (
            f"the spoken language \"{spoken}\" is not in the --from-subs list; translating from \"{lang}\" "
            f"subtitles '{source}' (a translation of a translation can lose meaning)"
        )
    if spoken != lang:
        return (
            f"no \"{spoken}\" subtitles; translating from \"{lang}\" subtitles '{source}' "
            "(a translation of a translation can lose meaning)"
        )
    return None


def no_usable_subtitles_message(video_path: Path, languages: Sequence[str], folders: Sequence[Path]) -> str:
    """The failure for a --from-subs video with no source subtitles in any candidate language."""
    looked_for = ", ".join(languages) or "any language"
    return f"no usable subtitles for {video_path}: looked for {looked_for} in {', '.join(map(str, folders))}"


def _probe_streams(video_path: Path, select: str, entries: str, timeout: float) -> List[Dict[str, Any]]:
    """ffprobe -select_streams select -show_entries entries as JSON; see probe_subtitle_streams."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        select,
        "-show_entries",
        entries,
        "-of",
        "json",
        str(video_path.resolve()),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"ffprobe timed out after {timeout:g} s") from e
    except OSError as e:
        raise RuntimeError(f"ffprobe could not run: {e}") from e
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"ffprobe exited with code {proc.returncode}")
    try:
        streams = json.loads(proc.stdout).get("streams", [])
    except (ValueError, AttributeError) as e:
        raise RuntimeError("ffprobe did not print the expected JSON") from e
    return [stream for stream in streams if isinstance(stream, dict)]


def embedded_tracks_in_language(video_path: Path, language: Optional[str]) -> List[Tuple[int, Any]]:
    """
    Embedded-track guard (review follow-up): (number, ffprobe stream index) of each of the input's
    subtitle tracks in language; the number counts subtitle tracks from 1, as players do. Never
    blocks on doubt: an untagged track, an unknown language or a failed probe only logs a warning.
    """
    try:
        streams = probe_subtitle_streams(video_path)
    except RuntimeError as e:
        logger.warning(
            f"Could not read the subtitle tracks of '{video_path.name}' ({e}); checking subtitle files only."
        )
        return []
    matches: List[Tuple[int, Any]] = []
    for number, stream in enumerate(streams, start=1):
        tags = stream.get("tags")
        track_language = subtitle_track_language(tags if isinstance(tags, dict) else {})
        label = subtitle_track_label(number, stream.get("index"))
        if track_language is None:
            logger.warning(f"'{video_path.name}': untagged subtitle {label}; cannot tell its language.")
        elif subtitle_track_matches_language(tags if isinstance(tags, dict) else {}, language):
            matches.append((number, stream.get("index")))
    if streams and language is None:
        logger.warning(
            f"'{video_path.name}' has {len(streams)} embedded subtitle track(s). Without --language, "
            "--translate-to or --task translate the run cannot tell whether one is in the spoken language."
        )
    return matches


def export_subtitles(
    result: TranscriptionResult,
    output_format: str = "srt",
    output_dir: Optional[Path] = None,
    lang_tag: Optional[str] = None,
) -> dict[str, Path]:
    """
    Writes subtitle file(s) (.srt, .vtt, or both) to disk.
    Returns mapping of format to generated file Path.
    """
    target_dir = output_dir if output_dir is not None else result.video_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    exported_files: dict[str, Path] = {}
    for fmt, path in planned_subtitle_paths(result.video_path, output_format, output_dir, lang_tag).items():
        content = render_srt(result.cues) if fmt == "srt" else render_vtt(result.cues)
        _write_text_atomic(path, content)
        exported_files[fmt] = path
        logger.info(f"Saved {fmt.upper()}: {path}")

    return exported_files


# ----------------------------------------------------------------------
# Two-Pass Translation (text LLM over an OpenAI-compatible chat API)
# ----------------------------------------------------------------------

# Cues sent in one translation request, and earlier cues sent with it as read-only context
TRANSLATION_BATCH_SIZE = 40
TRANSLATION_CONTEXT_CUES = 5
# Extra attempts for one batch before it is split in half
TRANSLATION_RETRIES = 2
# A run this long of identical source cues is a Whisper loop, not dialogue, so translation stops.
# Real dialogue repeats too (one episode of an Italian TV drama has the same line 5 times in one scene).
LOOP_GATE_MIN_RUN = 10
# The gate error lists at most this many loop runs, worst first, then counts the rest
LOOP_GATE_MAX_LISTED = 20

_TIMECODE_RE = re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{3})")


# Language gate: if more than this share of the scored source cues is in another language,
# translation stops. Parakeet picks the language per audio chunk, so Spanish can drift into English.
LANG_CHECK_THRESHOLD = 0.10
# Cues with fewer letters than this are not scored: the detector guesses wrong on "OK" or a name.
LANG_CHECK_MIN_CHARS = 20
# Languages the detector chooses between, plus the expected one: Parakeet v3's European languages
# (Maltese aside, which the detector lacks). All 75 detector languages need ~0.9 GB; these need ~0.6 GB.
LANG_CHECK_CANDIDATES = (
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu",
    "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
)
# Songs are captioned between note marks and may be in another language (review follow-up)
LYRICS_MARKERS = ("\u266a", "\u266b")


@functools.lru_cache(maxsize=1)
def _detector_languages() -> Dict[str, Any]:
    """ISO 639-1 code -> lingua Language, for every language the offline detector knows."""
    from lingua import Language

    return {lang.iso_code_639_1.name.lower(): lang for lang in Language.all()}


@functools.lru_cache(maxsize=1)
def _language_detector(expected: str) -> Any:
    """Builds the offline lingua detector once per expected language. The models ship in the wheel."""
    from lingua import LanguageDetectorBuilder

    known = _detector_languages()
    codes = sorted({expected, *LANG_CHECK_CANDIDATES} & known.keys())
    return LanguageDetectorBuilder.from_languages(*(known[c] for c in codes)).build()


class LanguageDriftReport:
    """Result of detect_language_drift. Ranges are inclusive 1-based cue numbers."""

    def __init__(self, expected_lang: str, supported: bool):
        self.expected_lang = expected_lang
        self.supported = supported
        self.scored = 0
        self.off_language = 0
        self.lyrics_skipped = 0
        self.languages: Dict[str, int] = {}
        self.ranges: List[Tuple[int, int]] = []
        self.examples: List[str] = []

    @property
    def share(self) -> float:
        return self.off_language / self.scored if self.scored else 0.0


def detect_language_drift(
    cues: Sequence[SubtitleCue],
    expected_lang: Optional[str],
    min_chars: int = LANG_CHECK_MIN_CHARS,
    max_examples: int = 3,
) -> LanguageDriftReport:
    """
    Scores each source cue with an offline language detector (lingua; no model server or network call)
    and counts the cues in another language than expected_lang. Only cues with at least min_chars
    letters are scored. Lyrics cues (marked with a note sign) are skipped, since a show can carry songs
    in another language. If the detector does not know expected_lang, nothing is scored and
    report.supported is False.
    """
    code = normalize_language_code(expected_lang) or ""
    code = {"no": "nb"}.get(code, code)
    report = LanguageDriftReport(code, code in _detector_languages())
    if not report.supported:
        return report

    detector = None
    open_range: Optional[List[int]] = None
    for number, cue in enumerate(cues, start=1):
        text = " ".join(cue.lines)
        if any(marker in text for marker in LYRICS_MARKERS):
            report.lyrics_skipped += 1
            continue
        if sum(ch.isalpha() for ch in text) < min_chars:
            continue
        # Built on the first scorable cue, so files with none never load the models
        detector = detector or _language_detector(code)
        found = detector.detect_language_of(text)
        found_code = found.iso_code_639_1.name.lower() if found is not None else code
        report.scored += 1
        if found_code == code:
            open_range = None
            continue
        report.off_language += 1
        report.languages[found_code] = report.languages.get(found_code, 0) + 1
        if len(report.examples) < max_examples:
            report.examples.append(text)
        # Unscored cues between two off-language cues do not split the range
        if open_range is None:
            open_range = [number, number]
            report.ranges.append((number, number))
        else:
            open_range[1] = number
            report.ranges[-1] = (open_range[0], number)
    return report


def language_drift_error(report: LanguageDriftReport, threshold: float = LANG_CHECK_THRESHOLD) -> Optional[str]:
    """The plain error for a report over the threshold, or None when the file may be translated."""
    if not report.supported or report.share <= threshold:
        return None
    languages = ", ".join(
        f"{language_name(lang)} ({count})"
        for lang, count in sorted(report.languages.items(), key=lambda item: -item[1])
    )
    ranges = ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in report.ranges[:10])
    if len(report.ranges) > 10:
        ranges += f" and {len(report.ranges) - 10} more"
    examples = " | ".join(f"'{line[:80]}'" for line in report.examples)
    return (
        f"The {language_name(report.expected_lang)} subtitles drift into another language: "
        f"{report.off_language} of {report.scored} scored cues ({report.share:.0%}, limit {threshold:.0%}) "
        f"are in {languages}. Cues {ranges}. Examples: {examples}. Translation stopped. "
        "Re-transcribe with a model that can be forced to one language, for example Whisper with "
        f"--language {report.expected_lang}, or pass --skip-lang-check."
    )


class TranslationError(RuntimeError):
    """Raised when the text LLM fails or returns a reply that does not match the cues sent."""


class TranslationTimeout(TranslationError):
    """Raised when the chat API does not answer within the timeout."""


def language_name(code: str) -> str:
    """Returns the English name of a language code for prompts (e.g. 'it' -> 'Italian')."""
    entry = WHISPER_LANGUAGES.get(code)
    return entry[0].title() if entry else code


def _parse_timecode(value: str) -> float:
    match = _TIMECODE_RE.fullmatch(value.strip())
    if not match:
        raise ValueError(f"Invalid timecode: {value!r}")
    hours, mins, secs, millis = (int(g) for g in match.groups())
    return hours * 3600 + mins * 60 + secs + millis / 1000.0


def parse_subtitle_file(path: Path) -> List[SubtitleCue]:
    """
    Reads an SRT or WebVTT file written by this tool (or edited by hand) back into cues.
    Cues are renumbered from 1. Blocks without a timing line (such as the WEBVTT header) are skipped.
    """
    return _parse_subtitle_text(path.read_text(encoding="utf-8-sig"), is_vtt=path.suffix.lower() == ".vtt")


# Styling that third-party subtitles carry: ASS override blocks such as {\an8} and the HTML tags SRT players honour
_SOURCE_STYLING_RE = re.compile(r"\{\\[^}]*\}|</?(?:i|b|u)>|</?font(?:\s[^>]*)?>", re.IGNORECASE)


def read_source_subtitles(path: Path) -> List[SubtitleCue]:
    """
    Reads a third-party SRT or WebVTT file used as a translation source (--from-subs).
    Unlike parse_subtitle_file, a file that is not UTF-8 is read as cp1252 with a warning,
    and styling tags are stripped from the cue text. Lines left empty by the stripping are dropped.
    """
    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        logger.warning(f"'{path}' is not UTF-8; reading it as cp1252")
        content = raw.decode("cp1252", errors="replace")

    def clean(lines: List[str]) -> List[str]:
        stripped = (_SOURCE_STYLING_RE.sub("", line).strip() for line in lines)
        return [line for line in stripped if line]

    return _parse_subtitle_text(content, is_vtt=path.suffix.lower() == ".vtt", clean=clean)


def _parse_subtitle_text(
    content: str, is_vtt: bool, clean: Optional[Callable[[List[str]], List[str]]] = None
) -> List[SubtitleCue]:
    """Splits SRT or WebVTT text into cues. `clean` sees each cue's raw lines, before WebVTT entities are unescaped."""
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    cues: List[SubtitleCue] = []
    for block in re.split(r"\n\s*\n", content):
        lines = block.strip("\n").split("\n")
        timing_idx = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing_idx is None:
            continue
        start_str, end_str = lines[timing_idx].split("-->", 1)
        # WebVTT may add cue settings after the end time (e.g. "align:start")
        end_str = end_str.strip().split()[0] if end_str.strip() else end_str
        text_lines = lines[timing_idx + 1 :]
        if clean is not None:
            text_lines = clean(text_lines)
        if is_vtt:
            text_lines = [
                line.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&") for line in text_lines
            ]
        cues.append(
            SubtitleCue(len(cues) + 1, _parse_timecode(start_str), _parse_timecode(end_str), text_lines)
        )
    return cues


def _extract_json_object(content: str) -> Any:
    """Parses the JSON object in a model reply, ignoring <think> blocks and Markdown code fences."""
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1]
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end < start:
        raise TranslationError(f"Reply has no JSON object: {content[:200]!r}")
    try:
        return json.loads(content[start : end + 1])
    except json.JSONDecodeError as e:
        raise TranslationError(f"Reply is not valid JSON ({e}): {content[:200]!r}") from e


def check_llm_api(llm_url: str, api_key: Optional[str] = None, timeout: float = 10.0) -> bool:
    """Checks that the OpenAI-compatible chat API answers on /v1/models."""
    if httpx is None:
        raise RuntimeError("httpx is required for remote API calls. Install the project's dependencies with: uv sync")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    try:
        resp = httpx.get(f"{normalize_api_url(llm_url)}/models", headers=headers, timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def request_llm_json(
    llm_url: str,
    model: str,
    system_prompt: str,
    payload: Any,
    api_key: Optional[str] = None,
    timeout: float = 600.0,
) -> Any:
    """Sends one chat completion request and returns the JSON object in the reply."""
    if httpx is None:
        raise RuntimeError("httpx is required for remote API calls. Install the project's dependencies with: uv sync")
    endpoint = f"{normalize_api_url(llm_url)}/chat/completions"
    body = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    }
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    try:
        resp = httpx.post(endpoint, json=body, headers=headers, timeout=timeout)
    except httpx.TimeoutException as e:
        raise TranslationTimeout(
            f"Chat API request to {endpoint} timed out: {_redact_api_key(e, api_key)}"
        ) from _redacted_api_key_cause(e, api_key)
    except httpx.HTTPError as e:
        raise TranslationError(
            f"Chat API request to {endpoint} failed: {_redact_api_key(e, api_key)}"
        ) from _redacted_api_key_cause(e, api_key)
    # A server can echo the key in its error body; redact before cutting, so no part of it shows
    if resp.status_code != 200:
        raise TranslationError(
            f"Chat API request failed [{resp.status_code}]: {_redact_api_key(resp.text, api_key)[:300]}"
        )
    try:
        content = resp.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise TranslationError(
            f"Chat API reply has no message content: {_redact_api_key(resp.text, api_key)[:300]}"
        ) from e
    if not isinstance(content, str):
        raise TranslationError("Chat API reply has no message content.")
    return _extract_json_object(content)


def _validated_texts(reply: Any, ids: Sequence[int], key: str = "translations") -> List[str]:
    """Returns the reply texts in order, or raises if the IDs differ from the IDs sent."""
    items = reply.get(key) if isinstance(reply, dict) else None
    if not isinstance(items, list):
        raise TranslationError(f"Reply has no '{key}' list.")
    got_ids = [item.get("id") if isinstance(item, dict) else None for item in items]
    if got_ids != list(ids):
        raise TranslationError(f"Reply IDs {got_ids} do not match the IDs sent {list(ids)}.")
    texts = []
    for item in items:
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise TranslationError(f"Reply has an empty translation for cue {item.get('id')}.")
        texts.append(" ".join(text.split()))
    return texts


def _translation_prompt(source_lang: str, target_lang: str, max_chars: int) -> str:
    return (
        f"You translate film and TV subtitles from {language_name(source_lang)} "
        f"to {language_name(target_lang)}.\n"
        'You receive JSON with "context" (earlier cues and their translations, for reference only) '
        'and "cues" (the cues to translate).\n'
        "Rules:\n"
        '- Translate every cue in "cues". Return exactly one translation for each cue, '
        "with the same id, in the same order.\n"
        "- Never merge, split, skip, or add cues. A cue can be part of a sentence that continues "
        "in the next cue. Translate only the part in that cue.\n"
        f"- Keep each translation short enough to read as a subtitle: at most {max_chars} characters.\n"
        "- Keep names as they are. Do not add notes or explanations.\n"
        'Reply with JSON only, in this form: {"translations": [{"id": 1, "text": "..."}]}'
    )


def _shorten_prompt(target_lang: str, max_chars: int) -> str:
    return (
        f"You shorten {language_name(target_lang)} subtitle translations that are too long to display.\n"
        'You receive JSON with "cues". Each cue has an id, the source text, and the current translation.\n'
        f"Rewrite each translation so it has at most {max_chars} characters and keeps the meaning.\n"
        "Return exactly one text for each cue, with the same id, in the same order.\n"
        'Reply with JSON only, in this form: {"translations": [{"id": 1, "text": "..."}]}'
    )


def _cue_source_text(cue: SubtitleCue) -> str:
    return " ".join(" ".join(cue.lines).split())


def translate_batch(
    batch: Sequence[Tuple[int, str]],
    context: Sequence[Tuple[str, str]],
    llm_options: dict,
    system_prompt: str,
    stats: Optional[Dict[str, int]] = None,
    retry_timeouts: bool = True,
) -> List[str]:
    """
    Translates (id, text) pairs. A reply whose IDs do not match is sent again; if it still fails,
    the batch is split in half. A single cue that keeps failing raises TranslationError.
    With retry_timeouts=False a TranslationTimeout is raised at once, without retry or split.
    stats["chat_calls"], when given, counts every chat request sent.
    """
    ids = [cue_id for cue_id, _ in batch]
    payload = {
        "context": [{"source": src, "translation": tr} for src, tr in context],
        "cues": [{"id": cue_id, "text": text} for cue_id, text in batch],
    }
    last_error: Optional[Exception] = None
    for attempt in range(1 + TRANSLATION_RETRIES):
        _count_chat_call(stats)
        try:
            return _validated_texts(request_llm_json(system_prompt=system_prompt, payload=payload, **llm_options), ids)
        except TranslationError as e:
            if isinstance(e, TranslationTimeout) and not retry_timeouts:
                raise
            last_error = e
            logger.warning(
                f"Translation of cues {ids[0]}-{ids[-1]} failed (attempt {attempt + 1}): {e}"
            )
    if len(batch) == 1:
        raise TranslationError(f"Cue {ids[0]} could not be translated: {last_error}")
    half = len(batch) // 2
    first = translate_batch(batch[:half], context, llm_options, system_prompt, stats, retry_timeouts)
    first_context = list(context) + [(text, tr) for (_, text), tr in zip(batch[:half], first)]
    second = translate_batch(
        batch[half:], first_context[-TRANSLATION_CONTEXT_CUES:], llm_options, system_prompt,
        stats, retry_timeouts,
    )
    return first + second


def _count_chat_call(stats: Optional[Dict[str, int]]) -> None:
    if stats is not None:
        stats["chat_calls"] = stats.get("chat_calls", 0) + 1


def fits_in_cue(text: str, max_line_len: int, max_lines: int) -> bool:
    return can_fit_in_cue(text.split(), max_line_len=max_line_len, max_lines=max_lines)


def wrap_translated_text(text: str, max_line_len: int = 42, max_lines: int = 2) -> List[str]:
    """
    Wraps translated text into cue lines. Text that does not fit in max_lines is kept on
    extra lines, because dropping words from a translation would change its meaning.
    """
    words = text.split()
    if can_fit_in_cue(words, max_line_len=max_line_len, max_lines=max_lines):
        return format_cue_lines(words, max_line_len=max_line_len, max_lines=max_lines)
    return textwrap.wrap(" ".join(words), width=max_line_len)


def in_language(text: str, code: str, detector_lang: str, min_chars: int = LANG_CHECK_MIN_CHARS) -> bool:
    """
    True when the offline detector built for detector_lang (the source language, which also knows
    LANG_CHECK_CANDIDATES) puts text in language code. Text with fewer than min_chars letters is
    never in a language here, because the detector guesses wrong on short lines.
    """
    text = strip_lyrics(text)
    known = _detector_languages()
    detector_code = {"no": "nb"}.get(detector_lang, detector_lang)
    if sum(ch.isalpha() for ch in text) < min_chars or detector_code not in known or code not in known:
        return False
    found = _language_detector(detector_code).detect_language_of(text)
    return found is not None and found.iso_code_639_1.name.lower() == code


def _keeps_source_text(text: str, source_lang: str, target_lang: str) -> bool:
    """Lyrics with no words, or already in the target language, are not sent to translation."""
    return is_lyrics(text) and (not strip_lyrics(text) or in_language(text, target_lang, source_lang))


def _translated_lines(source: SubtitleCue, text: str, max_line_len: int, max_lines: int) -> List[str]:
    """Wraps a translation; a lyrics cue keeps its note marks."""
    if not is_lyrics(source.text):
        return wrap_translated_text(text, max_line_len, max_lines)
    return mark_lyrics(wrap_translated_text(text, max_line_len - 4, max_lines))


def translate_new_cues(
    cues: Sequence[SubtitleCue],
    existing: Sequence[Optional[List[str]]],
    source_lang: str,
    target_lang: str,
    llm_url: str,
    llm_model: str,
    llm_api_key: Optional[str] = None,
    timeout: float = 600.0,
    max_line_len: int = 42,
    max_lines: int = 2,
) -> List[List[str]]:
    """
    Translates only the cues whose existing translation is None, and returns the lines for every
    cue (the existing ones untouched). Each run of new cues is one request, with up to
    TRANSLATION_CONTEXT_CUES earlier cues and their translations as context. Lyrics keep their
    note marks; lyrics already in the target language are copied, not sent.
    """
    out: List[Optional[List[str]]] = list(existing)
    llm_options = dict(llm_url=llm_url, model=llm_model, api_key=llm_api_key, timeout=timeout)
    system_prompt = _translation_prompt(source_lang, target_lang, max_line_len * max_lines)
    runs: List[List[int]] = []
    for i, cue in enumerate(cues):
        if out[i] is not None:
            continue
        if _keeps_source_text(cue.text, source_lang, target_lang):
            out[i] = list(cue.lines)
        elif runs and runs[-1][-1] == i - 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    for run in runs:
        context = [
            (_cue_source_text(cues[j]), " ".join(out[j]))
            for j in range(max(0, run[0] - TRANSLATION_CONTEXT_CUES), run[0])
            if out[j]
        ]
        batch = [(n, strip_lyrics(_cue_source_text(cues[i]))) for n, i in enumerate(run, start=1)]
        logger.info(f"Translating {len(run)} new cue(s) from {format_timestamp(cues[run[0]].start)}...")
        for i, text in zip(run, translate_batch(batch, context, llm_options, system_prompt)):
            out[i] = _translated_lines(cues[i], text, max_line_len, max_lines)
    return [lines or [] for lines in out]


def translate_cues(
    cues: Sequence[SubtitleCue],
    source_lang: str,
    target_lang: str,
    llm_url: str,
    llm_model: str,
    llm_api_key: Optional[str] = None,
    timeout: float = 600.0,
    max_line_len: int = 42,
    max_lines: int = 2,
    stats: Optional[Dict[str, int]] = None,
    retry_timeouts: bool = True,
) -> List[SubtitleCue]:
    """
    Translates cue text with a text LLM. Every output cue keeps the index and timecodes of its
    source cue, so the translated file has the same timing as the source file.
    stats["chat_calls"], when given, is set to the number of chat requests sent (also when this
    raises). With retry_timeouts=False a chat call that times out stops the translation at once.
    """
    if stats is not None:
        stats["chat_calls"] = 0
    max_chars = max_line_len * max_lines
    llm_options = dict(llm_url=llm_url, model=llm_model, api_key=llm_api_key, timeout=timeout)
    system_prompt = _translation_prompt(source_lang, target_lang, max_chars)
    sources = [_cue_source_text(cue) for cue in cues]
    # Lyrics go without their note marks, which come back on in _translated_lines
    kept = {i + 1 for i, text in enumerate(sources) if _keeps_source_text(text, source_lang, target_lang)}
    items = [(i + 1, strip_lyrics(text)) for i, text in enumerate(sources) if text and i + 1 not in kept]
    translations: dict[int, str] = {}

    total_batches = math.ceil(len(items) / TRANSLATION_BATCH_SIZE) if items else 0
    for batch_no, start in enumerate(range(0, len(items), TRANSLATION_BATCH_SIZE), start=1):
        batch = items[start : start + TRANSLATION_BATCH_SIZE]
        context = [
            (text, translations[cue_id])
            for cue_id, text in items[max(0, start - TRANSLATION_CONTEXT_CUES) : start]
        ]
        logger.info(
            f"Translating cues {batch[0][0]}-{batch[-1][0]} of {len(cues)} "
            f"(batch {batch_no}/{total_batches})..."
        )
        texts = translate_batch(batch, context, llm_options, system_prompt, stats, retry_timeouts)
        for (cue_id, _), text in zip(batch, texts):
            translations[cue_id] = text

        too_long = [
            (cue_id, text) for cue_id, text in batch
            if not fits_in_cue(translations[cue_id], max_line_len, max_lines)
        ]
        if too_long:
            ids = [cue_id for cue_id, _ in too_long]
            payload = {
                "cues": [
                    {"id": cue_id, "source": text, "text": translations[cue_id]} for cue_id, text in too_long
                ]
            }
            _count_chat_call(stats)
            try:
                reply = request_llm_json(
                    system_prompt=_shorten_prompt(target_lang, max_chars), payload=payload, **llm_options
                )
                for cue_id, text in zip(ids, _validated_texts(reply, ids)):
                    translations[cue_id] = text
            except TranslationError as e:
                logger.warning(f"Could not shorten long translations for cues {ids}: {e}")
            still_long = [i for i in ids if not fits_in_cue(translations[i], max_line_len, max_lines)]
            if still_long:
                logger.warning(
                    f"Cue(s) {still_long} use more than {max_lines} lines, so no text is dropped."
                )

    translated = [
        SubtitleCue(
            cue.index,
            cue.start,
            cue.end,
            list(cue.lines) if i in kept
            else _translated_lines(cue, translations[i], max_line_len, max_lines) if i in translations
            else [],
        )
        for i, cue in enumerate(cues, start=1)
    ]
    repeated = detect_repeated_cue_runs(translated)
    if repeated:
        worst = max(repeated, key=lambda r: r[1] - r[0])
        logger.warning(
            f"Translated cues repeat the same text: {len(repeated)} run(s), worst is cues "
            f"{worst[0] + 1}-{worst[1] + 1} ('{worst[2][:60]}')."
        )
    return translated


# ----------------------------------------------------------------------
# Container Embedding (Soft-Embedding)
# ----------------------------------------------------------------------

def embed_subtitles_into_container(
    video_path: Path,
    subtitle_path: Path,
    output_path: Optional[Path] = None,
    language: Optional[str] = None,
    timeout: float = 600.0,
) -> Optional[Path]:
    """
    Soft-embeds subtitle file into video container using FFmpeg copy:
    - MKV containers use '-c:s srt'
    - MP4 / M4V / MOV containers use '-c:s mov_text'
    - WebM containers use '-c:s webvtt'
    - Unsupported formats (.avi, .flv, .wmv, etc.) are skipped with a warning.
    - FFmpeg failures and timeouts raise RuntimeError; output_path is only written on success.
    """
    ensure_ffmpeg()

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if not subtitle_path.is_file() or subtitle_path.stat().st_size == 0:
        logger.warning(
            f"Subtitle file '{subtitle_path.name}' is empty or missing. Skipping subtitle embedding."
        )
        return None

    if output_path is None:
        # Default: <stem>_subtitled<ext> in video's directory
        out_ext = video_path.suffix if video_path.suffix else ".mp4"
        output_path = video_path.parent / f"{video_path.stem}_subtitled{out_ext}"

    if output_path.resolve() == video_path.resolve():
        raise ValueError(
            f"Output path '{output_path}' cannot be identical to input video path '{video_path}'."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Determine container-compliant subtitle codec
    ext = output_path.suffix.lower()
    sub_codec = EMBED_SUBTITLE_CODECS.get(ext)
    if sub_codec is None:
        logger.warning(
            f"Soft-embedding subtitles is not supported for container format '{ext}'. "
            "Skipping embedding (generated subtitle file(s) are preserved)."
        )
        return None

    logger.info(
        f"Soft-embedding subtitles into '{output_path.name}' (codec: {sub_codec})..."
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(video_path.resolve()),
        "-i",
        str(subtitle_path.resolve()),
        "-map",
        "0:v",
        "-map",
        "0:a?",
        "-map",
        "1:0",
        "-c",
        "copy",
        "-c:s",
        sub_codec,
        "-disposition:s:0",
        "default",
    ]
    if language:
        lang_tag = WHISPER_LANGUAGES.get(normalize_language_code(language), (None, language))[1]
        cmd.extend(["-metadata:s:s:0", f"language={lang_tag}"])
    # Write to a hidden temp file (same extension, so FFmpeg picks the same container) and
    # rename on success: an interrupted run never leaves a truncated video at output_path
    # that later runs would treat as done, and a failure never deletes a previous good file
    temp_output = output_path.resolve().parent / f".{output_path.stem}.partial{output_path.suffix}"
    cmd.append(str(temp_output))

    try:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"FFmpeg timed out while embedding subtitles into '{output_path.name}' "
                "(generated subtitle file(s) are preserved)."
            ) from e

        if proc.returncode != 0:
            err = proc.stderr.strip() or f"FFmpeg exited with code {proc.returncode}"
            raise RuntimeError(
                f"Failed to embed subtitles into '{output_path.name}': {err} "
                "(generated subtitle file(s) are preserved)."
            )
        os.replace(temp_output, output_path)
    finally:
        temp_output.unlink(missing_ok=True)

    logger.info(f"Successfully embedded subtitles into: {output_path}")
    return output_path


# ----------------------------------------------------------------------
# Batch Processing & Discovery
# ----------------------------------------------------------------------

# Folders a file system or OS keeps for itself: never walked, so never reported as unreadable
SYSTEM_FOLDERS = {"lost+found"}
WINDOWS_SYSTEM_FOLDERS = {"system volume information", "$recycle.bin"}


def is_system_folder(name: str) -> bool:
    return name in SYSTEM_FOLDERS or name.lower() in WINDOWS_SYSTEM_FOLDERS


def discover_video_files(
    input_target: Path, unreadable: Optional[List[Tuple[Path, OSError]]] = None
) -> List[Path]:
    """
    Resolves input path into a list of target video files. A folder it cannot read is never
    skipped silently: its OSError is raised, unless UNREADABLE is given, which then collects each
    unreadable subfolder with its error (the input folder itself still raises). System folders
    (SYSTEM_FOLDERS, WINDOWS_SYSTEM_FOLDERS in any case) are not walked.
    """
    if not input_target.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_target}")

    if input_target.is_file():
        if input_target.name.startswith("."):
            return []
        # The same extension rule as directory mode: a stray file is not a video
        return [input_target] if input_target.suffix.lower() in VIDEO_EXTENSIONS else []

    if input_target.is_dir():
        def walk_error(error: OSError) -> None:
            folder = Path(error.filename) if error.filename else input_target
            if folder != input_target and isinstance(error, FileNotFoundError):
                return  # a subfolder removed mid-walk holds nothing
            if unreadable is None or folder == input_target:
                raise error
            unreadable.append((folder, error))

        found = []
        # Unlike rglob, os.walk reports a folder it cannot list instead of skipping it
        for root, dirs, files in os.walk(input_target, onerror=walk_error):
            # Skip hidden files and hidden folders (e.g. .Trashes, .git), without descending into them
            dirs[:] = [d for d in dirs if not d.startswith(".") and not is_system_folder(d)]
            for name in files:
                p = Path(root) / name
                if (
                    not name.startswith(".")
                    and p.suffix.lower() in VIDEO_EXTENSIONS
                    and not p.stem.endswith("_subtitled")
                    and p.is_file()
                ):
                    found.append(p)
        if unreadable is not None:
            unreadable.sort(key=lambda item: item[0])
        return sorted(found)

    return []


def output_dir_for(video_path: Path, input_path: Path, output_dir: Optional[Path]) -> Optional[Path]:
    """
    The folder a video's subtitle files go in under --output-dir (None: next to the video). For a
    directory input the input tree is mirrored, so same-named videos in different folders don't collide.
    """
    if output_dir is None:
        return None
    if input_path.is_dir():
        return output_dir / video_path.parent.relative_to(input_path)
    return output_dir


# ----------------------------------------------------------------------
# Subtitle Quality Check (--check)
# ----------------------------------------------------------------------
# Reads finished subtitle files and reports problems, with no model call and no network.
# Each finding is a plain dict: {id, check, severity, start, end, cues, evidence}.

# A cue longer than this stays on screen past the speech it belongs to
CHECK_MAX_CUE_SECONDS = 7.0
# Characters per second (newlines read as spaces) above which a cue cannot be read in time
CHECK_MAX_CHARS_PER_SECOND = 20.0
# Shortest run of identical cues reported as a loop; runs of LOOP_GATE_MIN_RUN or more are errors
CHECK_LOOP_MIN_RUN = 3
# Timecodes have millisecond precision
CHECK_TIME_SLACK = 0.001
# A short last cue may be held a little past the media end (extend_short_cues); more is reported
CHECK_MEDIA_END_SLACK = 0.5

EXIT_USAGE = 2

# Finding severities, in report order; only error and warn make a run exit 1 (info counts as clean)
CHECK_SEVERITIES = ("error", "warn", "info")
# The --json report schema version (docs/check-report.md); bump it only on a breaking change
CHECK_JSON_VERSION = 1

SUBTITLE_EXTENSIONS = (".srt", ".vtt")

# Options --check accepts: the path, lookup-only options and settings retries are built from.
# Every other option makes or changes files and is a usage error with --check.
CHECK_OPTIONS = {
    "input", "check", "against", "json", "verbose", "axi",
    "language", "translate_to", "max_line_len", "max_lines", "min_hole",
    "api_url", "api_key", "llm_url", "llm_model", "llm_api_key",
    "fill_gaps", "fill_gaps_url", "fill_gaps_model",
    "output_dir", "output_format", "full",
}

# --check in TOON output lists at most this many findings per file unless --full is given
CHECK_TOON_FINDING_CAP = 50

MEDIA_END_CHECK = "past_media_end"
NO_MEDIA_DURATION = "skipped: no media duration"
SPEECH_HOLE_CHECK = "speech_hole"
MUSIC_HOLE_CHECK = "music_hole"
LANGUAGE_DRIFT_CHECK = "language_drift"
AUDIO_CHECKS = (SPEECH_HOLE_CHECK, MUSIC_HOLE_CHECK)
NO_AUDIO = "skipped: no audio"
MUSIC_MODEL_MISSING = "skipped: music model not downloaded"
LANGUAGE_UNKNOWN = "skipped: language unknown"


class CheckUsageError(Exception):
    """A PATH --check cannot read (missing, a folder with no videos, unsupported or unreadable): exit code 2."""

    def __init__(self, message: str, code: str = "usage"):
        super().__init__(message)
        self.code = code


class CheckAudio:
    """
    What the audio checks need from the video, read once for all its subtitle files: the length of
    its audio, where the voice detector hears speech and where the tagger hears music (None when
    that detector could not run), and the audio checks skipped with their reason.
    """

    def __init__(
        self,
        duration: Optional[float] = None,
        speech_regions: Optional[List[Tuple[float, float]]] = None,
        music_spans: Optional[List[Tuple[float, float]]] = None,
        skipped: Optional[Dict[str, str]] = None,
    ):
        self.duration = duration
        self.speech_regions = speech_regions
        self.music_spans = music_spans
        self.skipped = dict(skipped or {})


class CheckReport:
    """The findings for one subtitle file, and the checks skipped for it with their reason."""

    def __init__(
        self,
        path: Optional[Path],
        findings: List[Dict[str, Any]],
        skipped: Dict[str, str],
        source: Optional[Path] = None,
        pair: bool = False,
    ):
        self.path = path
        self.findings = findings
        self.skipped = skipped
        # A translation pair report: path is the translation, source its source file (None when unknown)
        self.pair = pair or source is not None
        self.source = source

    def to_dict(self) -> Dict[str, Any]:
        data = {"path": str(self.path), "findings": self.findings, "skipped": self.skipped}
        if self.pair:
            data["source"] = str(self.source) if self.source is not None else None
        return data


def check_finding(
    check: str, severity: str, cues: Sequence[SubtitleCue], evidence: str, key: Optional[SubtitleCue] = None
) -> Dict[str, Any]:
    """
    One finding record. The id is the check and the number of the cue with the problem (key,
    else the first cue), so it is stable between runs and unique within a file.
    """
    return {
        "id": f"{check}:{(key or cues[0]).index}",
        "check": check,
        "severity": severity,
        "start": round(min(cue.start for cue in cues), 3),
        "end": round(max(cue.end for cue in cues), 3),
        "cues": [cue.index for cue in cues],
        "evidence": evidence,
    }


def check_loops(cues: List[SubtitleCue]) -> List[Dict[str, Any]]:
    """Runs of identical cues (the transcript looped). '♪ instrumental music ♪' cues may repeat."""
    findings = []
    for start, end, text in detect_repeated_cue_runs(cues, min_run=CHECK_LOOP_MIN_RUN):
        if text == INSTRUMENTAL_TEXT:
            continue
        run = cues[start : end + 1]
        severity = "error" if len(run) >= LOOP_GATE_MIN_RUN else "warn"
        findings.append(check_finding(
            "repeated_cues", severity, run, f'cues {run[0].index}-{run[-1].index} repeat "{text[:60]}"'
        ))
    return findings


def check_timing(cues: Sequence[SubtitleCue], media_duration: Optional[float] = None) -> List[Dict[str, Any]]:
    """Overlapping, long, too fast to read and empty cues, and cues past the media end when it is known."""
    findings = []
    latest: Optional[SubtitleCue] = None  # the earlier cue that ends last
    for cue in cues:
        duration = cue.end - cue.start
        text = " ".join(line.strip() for line in cue.lines if line.strip())
        if latest is not None and cue.start < latest.end - CHECK_TIME_SLACK:
            findings.append(check_finding(
                "overlap", "warn", [latest, cue],
                f"cue {cue.index} starts at {format_timestamp(cue.start)}, "
                f"{latest.end - cue.start:.3f} s before cue {latest.index} ends",
                key=cue,
            ))
        if latest is None or cue.end > latest.end:
            latest = cue
        if duration > CHECK_MAX_CUE_SECONDS + CHECK_TIME_SLACK:
            findings.append(check_finding(
                "long_cue", "warn", [cue],
                f"cue {cue.index} is on screen for {duration:.3f} s (limit {CHECK_MAX_CUE_SECONDS:g} s)",
            ))
        if text and duration > 0 and len(text) / duration > CHECK_MAX_CHARS_PER_SECOND:
            findings.append(check_finding(
                "reading_speed", "warn", [cue],
                f"cue {cue.index} has {len(text)} characters in {duration:.3f} s "
                f"({len(text) / duration:.1f} per second, limit {CHECK_MAX_CHARS_PER_SECOND:g})",
            ))
        if not text:
            findings.append(check_finding("empty_cue", "warn", [cue], f"cue {cue.index} has no text"))
        if media_duration is not None and cue.end > media_duration + CHECK_MEDIA_END_SLACK:
            # A cue that starts after the end can never be seen; one that only ends late is cut short
            severity = "error" if cue.start >= media_duration else "warn"
            findings.append(check_finding(
                MEDIA_END_CHECK, severity, [cue],
                f"cue {cue.index} ends at {format_timestamp(cue.end)}, "
                f"after the media ends at {format_timestamp(media_duration)}",
            ))
    return findings


def span_finding(
    check: str, severity: str, start: float, end: float, cues: Sequence[SubtitleCue], evidence: str
) -> Dict[str, Any]:
    """A finding for a stretch of time (a hole) rather than for cues: the id is the check and its start."""
    return {
        "id": f"{check}:{start:.3f}s",
        "check": check,
        "severity": severity,
        "start": round(start, 3),
        "end": round(end, 3),
        "cues": [cue.index for cue in cues],
        "evidence": evidence,
    }


def _neighbours(ordered: Sequence[SubtitleCue], start: float, end: float) -> List[SubtitleCue]:
    """The cue that ends last at or before start and the first that starts at or after end, if any."""
    before = [c for c in ordered if c.end <= start + CHECK_TIME_SLACK]
    after = [c for c in ordered if c.start >= end - CHECK_TIME_SLACK]
    return ([max(before, key=lambda c: c.end)] if before else []) + after[:1]


def _between(neighbours: Sequence[SubtitleCue], start: float) -> str:
    if len(neighbours) == 2:
        return f", between cue {neighbours[0].index} and cue {neighbours[1].index}"
    if neighbours:
        side = "after" if neighbours[0].end <= start + CHECK_TIME_SLACK else "before"
        return f", {side} cue {neighbours[0].index}"
    return ""


def check_speech_holes(
    cues: Sequence[SubtitleCue],
    speech_regions: Sequence[Tuple[float, float]],
    min_hole: float = HOLE_MIN_SECONDS,
) -> Tuple[List[Dict[str, Any]], List[CaptionHole]]:
    """
    Speech the voice detector hears that no cue covers, for at least min_hole seconds
    (find_caption_holes). Long silent gaps are not reported: only speech counts. Returns the
    findings and the holes, which the music check leaves alone.
    """
    ordered = sorted(cues, key=lambda c: c.start)
    end = max([b for _, b in speech_regions] + [c.end for c in ordered] + [0.0])
    holes = find_caption_holes(ordered, speech_regions, end, min_hole, min_gap=float("inf"))
    findings = []
    for hole in holes:
        neighbours = _neighbours(ordered, hole.start, hole.end)
        length = hole.end - hole.start
        if hole.kind == "ended_early" and hole.cue is not None:
            evidence = (f"cue {hole.cue.index} ends at {format_timestamp(hole.cue.end)} "
                        f"but the speech goes on for {length:.1f} s")
        else:
            evidence = f"{length:.1f} s of speech with no caption{_between(neighbours, hole.start)}"
        findings.append(span_finding(SPEECH_HOLE_CHECK, "warn", hole.start, hole.end, neighbours, evidence))
    return findings, holes


def check_music_holes(
    cues: Sequence[SubtitleCue],
    music_spans: Sequence[Tuple[float, float]],
    holes: Sequence[CaptionHole] = (),
) -> List[Dict[str, Any]]:
    """
    Stretches of music of MUSIC_GAP_SECONDS or more that no cue covers and no speech hole holds
    (find_music_holes): lyrics that may be missing. A song with an INSTRUMENTAL_TEXT cue is captioned.
    """
    ordered = sorted(cues, key=lambda c: c.start)
    instrumental = [c for c in ordered if " ".join(c.lines) == INSTRUMENTAL_TEXT]
    spans = [(a, b) for a, b in music_spans if not any(c.start < b and c.end > a for c in instrumental)]
    findings = []
    for hole in find_music_holes(ordered, spans, holes):
        neighbours = _neighbours(ordered, hole.start, hole.end)
        evidence = (f"{hole.end - hole.start:.1f} s of music with no caption{_between(neighbours, hole.start)}; "
                    "lyrics may be missing")
        findings.append(span_finding(MUSIC_HOLE_CHECK, "warn", hole.start, hole.end, neighbours, evidence))
    return findings


def check_language(
    cues: Sequence[SubtitleCue], language: Optional[str]
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """
    Cues in another language than the file's (detect_language_drift, offline). Over
    LANG_CHECK_THRESHOLD of the scored cues is an error (translation would stop); fewer is info.
    Returns the findings, or the reason the check was skipped.
    """
    if language is None:
        return [], LANGUAGE_UNKNOWN
    if language not in WHISPER_LANGUAGES:
        return [], f"{LANGUAGE_UNKNOWN} ('{language}' is not a language code)"
    report = detect_language_drift(cues, language)
    if not report.supported:
        return [], f"skipped: the language detector cannot check '{language}'"
    if not report.off_language:
        return [], None
    drifted = [cue for a, b in report.ranges for cue in cues[a - 1 : b]]
    languages = ", ".join(
        f"{language_name(lang)} ({count})" for lang, count in sorted(report.languages.items(), key=lambda i: -i[1])
    )
    ranges = ", ".join(f"{cues[a - 1].index}-{cues[b - 1].index}" if a != b else str(cues[a - 1].index)
                       for a, b in report.ranges)
    examples = " | ".join(f"'{line[:80]}'" for line in report.examples)
    severity = "error" if report.share > LANG_CHECK_THRESHOLD else "info"
    evidence = (
        f"{report.off_language} of {report.scored} scored cues ({report.share:.0%}, limit "
        f"{LANG_CHECK_THRESHOLD:.0%}) are in {languages}, not {language_name(language)}. "
        f"Cues {ranges}. Examples: {examples}"
    )
    return [check_finding(LANGUAGE_DRIFT_CHECK, severity, drifted, evidence)], None


def check_file_language(
    path: Path, source: Optional[str], target: Optional[str], translated: bool = False
) -> Optional[str]:
    """
    The language a subtitle file should be in. The translation (the --against file, or a file
    tagged with the --translate-to code) takes target; an untagged file or one tagged with the
    source code takes source (--language). When that is not given, the file's last name tag
    ('clip.en.srt' -> 'en') if it is a known language code; else None. A file tagged with another
    known language (clip.en.srt next to a Spanish source) is neither, so it takes its tag.
    """
    stem = path.name[: -len(path.suffix)] if path.suffix else path.name
    tag = stem.rsplit(".", 1)[1].lower() if "." in stem else None
    tag = tag if tag in WHISPER_LANGUAGES else None
    if translated or (target is not None and tag == target):
        return target or tag
    if tag is None or tag == source:
        return source or tag
    return tag


def check_subtitle_cues(
    cues: List[SubtitleCue],
    media_duration: Optional[float] = None,
    media_skip: str = NO_MEDIA_DURATION,
    path: Optional[Path] = None,
    audio: Optional[CheckAudio] = None,
    language: Optional[str] = None,
    min_hole: float = HOLE_MIN_SECONDS,
) -> CheckReport:
    """
    Runs every check: on the cues, the media length when known, the video's audio (speech and
    music holes; skipped with no audio) and the file's language (skipped when unknown). Deterministic.
    """
    if audio is None:
        audio = CheckAudio(skipped={check: NO_AUDIO for check in AUDIO_CHECKS})
    skipped = {} if media_duration is not None else {MEDIA_END_CHECK: media_skip}
    findings = check_loops(cues) + check_timing(cues, media_duration)
    holes: List[CaptionHole] = []
    if audio.speech_regions is not None:
        speech_findings, holes = check_speech_holes(cues, audio.speech_regions, min_hole)
        findings += speech_findings
    if audio.music_spans is not None:
        findings += check_music_holes(cues, audio.music_spans, holes)
    skipped.update(audio.skipped)
    language_findings, language_skip = check_language(cues, language)
    findings += language_findings
    if language_skip:
        skipped[LANGUAGE_DRIFT_CHECK] = language_skip
    findings.sort(key=lambda f: (f["start"], f["cues"][0] if f["cues"] else 0, f["check"]))
    return CheckReport(path, findings, skipped)


# --- Translation pairs: a source file and its translation, compared cue by cue ---

# A translated cue whose start or end is further than this from its source cue is misaligned
# (translate_cues keeps the timecodes of the source)
CHECK_ALIGN_SLACK = 0.5
# Translated length over source length (characters) outside these bounds is reported
CHECK_MIN_LENGTH_RATIO = 0.3
CHECK_MAX_LENGTH_RATIO = 3.0
# Cue pairs where neither text has this many characters are not compared by length
CHECK_RATIO_MIN_CHARS = 20
# The same translation for this many different source lines (of LANG_CHECK_MIN_CHARS letters or more) is filler
CHECK_FILLER_MIN_SOURCES = 3

TRANSLATION_PAIR_CHECK = "translation"
LANGUAGE_UNKNOWN = "skipped: language unknown"


def _letters(text: str) -> int:
    return sum(ch.isalpha() for ch in text)


def _same_text(a: str, b: str) -> bool:
    return " ".join(a.casefold().split()) == " ".join(b.casefold().split())


def _detector_code(code: Optional[str]) -> Optional[str]:
    """The detector's code for a language, or None when it is unknown or the detector lacks it."""
    code = {"no": "nb"}.get(code or "", code)
    return code if code in _detector_languages() else None


def _overlap(a: SubtitleCue, b: SubtitleCue) -> float:
    return min(a.end, b.end) - max(a.start, b.start)


def _best_overlaps(cues: Sequence[SubtitleCue], others: Sequence[SubtitleCue]) -> List[Optional[int]]:
    """
    For each cue, the position in others of the cue it overlaps most, or None. Ties go to the closest
    timecodes, then the first. A zero-length cue matches a cue it touches.
    """
    best: List[Optional[int]] = []
    for cue in cues:
        found, most = None, None
        for i, other in enumerate(others):
            if other.start > cue.end + CHECK_TIME_SLACK:
                break
            overlap = _overlap(cue, other)
            point = min(cue.end - cue.start, other.end - other.start) <= CHECK_TIME_SLACK
            if overlap > CHECK_TIME_SLACK or (point and overlap >= -CHECK_TIME_SLACK):
                score = (round(overlap, 3), -abs(cue.start - other.start) - abs(cue.end - other.end))
                if most is None or score > most:
                    found, most = i, score
        best.append(found)
    return best


def _cue_range(cues: Sequence[SubtitleCue]) -> str:
    return f"cues {cues[0].index}-{cues[-1].index}"


def check_translation_pair(
    source: List[SubtitleCue],
    translated: List[SubtitleCue],
    source_lang: Optional[str],
    target_lang: Optional[str],
    max_line_len: int = 42,
    max_lines: int = 2,
    path: Optional[Path] = None,
    source_path: Optional[Path] = None,
) -> CheckReport:
    """
    Compares a translation with its source cue by cue, by time. Missing, merged, split and extra cues
    (any difference in cue count shows as one of these) and misaligned timecodes are found first; the
    text checks then run on the cues that pair one to one: untranslated (identical to the source, or
    still in the source language), not in the target language, length outliers and filler. Cues over
    the line limits are checked on every translated cue. Cue numbers in a finding are those of the
    translation, except for a missing cue, which has none. Lyrics are not scored for language, since a
    song may stay in another language. Deterministic; no model or network call.
    """
    source = sorted(source, key=lambda c: (c.start, c.end))
    translated = sorted(translated, key=lambda c: (c.start, c.end))
    findings: List[Dict[str, Any]] = []
    skipped: Dict[str, str] = {}
    source_code, target_code = _detector_code(source_lang), _detector_code(target_lang)
    if source_code is None:
        reason = LANGUAGE_UNKNOWN if not source_lang else f"skipped: the detector cannot check '{source_lang}'"
        skipped["untranslated"] = f"{reason}; only lines identical to the source are checked"
    if target_code is None:
        skipped["wrong_language"] = (
            LANGUAGE_UNKNOWN if not target_lang else f"skipped: the detector cannot check '{target_lang}'"
        )

    source_best = _best_overlaps(source, translated)
    translated_best = _best_overlaps(translated, source)
    sources_of: Dict[int, List[int]] = {}
    for s, t in enumerate(source_best):
        if t is not None:
            sources_of.setdefault(t, []).append(s)
    translations_of: Dict[int, List[int]] = {}
    for t, s in enumerate(translated_best):
        if s is not None:
            translations_of.setdefault(s, []).append(t)
    counts = f"(source {len(source)} cues, translation {len(translated)})"

    for s, t in enumerate(source_best):
        if t is None:
            findings.append(check_finding(
                "missing_cue", "error", [source[s]],
                f"source cue {source[s].index} has no translated cue {counts}",
            ))
    for t, group in sorted(sources_of.items()):
        if len(group) > 1:
            findings.append(check_finding(
                "merged_cues", "warn", [translated[t]],
                f"cue {translated[t].index} holds source {_cue_range([source[s] for s in group])} {counts}",
            ))
    for s, group in sorted(translations_of.items()):
        if len(group) > 1:
            findings.append(check_finding(
                "split_cue", "warn", [translated[t] for t in group],
                f"source cue {source[s].index} is split into {_cue_range([translated[t] for t in group])} {counts}",
            ))
    for t, s in enumerate(translated_best):
        if s is None:
            findings.append(check_finding(
                "extra_cue", "warn", [translated[t]],
                f"cue {translated[t].index} has no source cue {counts}",
            ))

    # Cues that pair one to one, in time order
    pairs = [
        (source[s], translated[t]) for s, t in enumerate(source_best)
        if t is not None and sources_of[t] == [s] and translations_of.get(s) == [t]
    ]
    for src, cue in pairs:
        if abs(cue.start - src.start) > CHECK_ALIGN_SLACK or abs(cue.end - src.end) > CHECK_ALIGN_SLACK:
            findings.append(check_finding(
                "misaligned", "warn", [cue],
                f"cue {cue.index} runs {format_timestamp(cue.start)} --> {format_timestamp(cue.end)}, source cue "
                f"{src.index} {format_timestamp(src.start)} --> {format_timestamp(src.end)}",
            ))

    texts = [(src, cue, " ".join(src.lines), " ".join(cue.lines)) for src, cue in pairs]
    filler: Dict[str, List[Tuple[SubtitleCue, str]]] = {}
    for src, cue, src_text, text in texts:
        if text and text != INSTRUMENTAL_TEXT and not is_lyrics(text) and _letters(src_text) >= LANG_CHECK_MIN_CHARS:
            filler.setdefault(" ".join(text.casefold().split()), []).append((cue, src_text))
    filler_cues = set()
    for group in filler.values():
        if len({" ".join(s.casefold().split()) for _, s in group}) >= CHECK_FILLER_MIN_SOURCES:
            cues = [cue for cue, _ in group]
            filler_cues.update(id(cue) for cue in cues)
            findings.append(check_finding(
                "filler", "warn", cues,
                f'{len(cues)} cues with different source lines all read "{" ".join(cues[0].lines)[:60]}"',
            ))

    for src, cue, src_text, text in texts:
        # Empty cues are reported by the empty_cue check of each file
        if not src_text or not text or id(cue) in filler_cues:
            continue
        lyrics = is_lyrics(src_text) or is_lyrics(text)
        if (
            _same_text(src_text, text) and _letters(text) >= LANG_CHECK_MIN_CHARS
            and not (target_code and in_language(text, target_code, target_code))
        ):
            findings.append(check_finding(
                "untranslated", "error", [cue], f"cue {cue.index} is identical to the source: \"{text[:60]}\""
            ))
        elif source_code and not lyrics and in_language(text, source_code, source_code):
            findings.append(check_finding(
                "untranslated", "error", [cue],
                f"cue {cue.index} is still in {language_name(source_lang or source_code)}: \"{text[:60]}\"",
            ))
        elif (
            target_code and not lyrics and _letters(text) >= LANG_CHECK_MIN_CHARS
            and not in_language(text, target_code, target_code)
        ):
            findings.append(check_finding(
                "wrong_language", "error", [cue],
                f"cue {cue.index} is not in {language_name(target_lang or target_code)}: \"{text[:60]}\"",
            ))
        elif max(len(src_text), len(text)) >= CHECK_RATIO_MIN_CHARS and not (
            CHECK_MIN_LENGTH_RATIO <= len(text) / len(src_text) <= CHECK_MAX_LENGTH_RATIO
        ):
            findings.append(check_finding(
                "length_ratio", "warn", [cue],
                f"cue {cue.index} has {len(text)} characters for {len(src_text)} in source cue {src.index} "
                f"(ratio {len(text) / len(src_text):.2f}, limits {CHECK_MIN_LENGTH_RATIO:g}-{CHECK_MAX_LENGTH_RATIO:g})",
            ))

    for cue in translated:
        text = " ".join(cue.lines)
        # translate_cues wraps lyrics 4 characters short, for the note marks
        fits = (
            fits_in_cue(strip_lyrics(text), max_line_len - 4, max_lines) if is_lyrics(text)
            else fits_in_cue(text, max_line_len, max_lines)
        )
        if text and not fits:
            findings.append(check_finding(
                "over_line_limits", "warn", [cue],
                f"cue {cue.index} does not fit in {max_lines} lines of {max_line_len} characters",
            ))

    findings.sort(key=lambda f: (f["start"], f["cues"][0], f["check"]))
    return CheckReport(path, findings, skipped, source=source_path, pair=True)


def file_language_tag(path: Path) -> Optional[str]:
    """The last tag of a subtitle file name ('clip.es.srt' -> 'es') when it is a known language code."""
    parts = path.name.split(".")
    tag = parts[-2] if len(parts) > 2 else None
    return tag if tag in WHISPER_LANGUAGES else None


def translation_pairs(
    files: Sequence[Path],
    video: Optional[Path],
    against: Optional[Path],
    source_lang: Optional[str],
    target_lang: Optional[str],
) -> List[Tuple[Optional[Path], Path, Optional[str]]]:
    """
    The (source, translation, skip reason) pairs to compare. With --against the roles are explicit:
    PATH's file is the source (for a video with several files, the one tagged --language). Otherwise a
    video's '<stem>.<source>' and '<stem>.<target>' files pair by format (a lone source file pairs
    with a target of either format), with the roles from --language
    and --translate-to; without both, the pair is not guessed and the reason says so.
    """
    if against is not None:
        own = [path for path in files if path.resolve() != against.resolve()]
        if not own:
            return [(None, against, "skipped: --against names the same file as PATH")]
        if len(own) > 1:
            own = [path for path in own if source_lang and file_language_tag(path) == source_lang]
        if len(own) != 1:
            return [(None, against, "skipped: cannot tell which subtitle file of PATH is the source; "
                                    "pass --language")]
        return [(own[0], against, None)]
    if video is None or not target_lang:
        return []
    targets = [path for path in files if file_language_tag(path) == target_lang]
    if not targets:
        return []
    if not source_lang:
        return [(None, targets[0], "skipped: source language unknown; pass --language (the roles of a pair "
                                   "are never guessed), or --against")]
    if source_lang == target_lang:
        return [(None, targets[0], f"skipped: --language and --translate-to are the same language ({target_lang})")]
    sources = {path.suffix.lower(): path for path in files if file_language_tag(path) == source_lang}
    pairs: List[Tuple[Optional[Path], Path, Optional[str]]] = []
    for target in targets:
        src = sources.get(target.suffix.lower()) or (next(iter(sources.values())) if len(sources) == 1 else None)
        if src is None:
            pairs.append((None, target, f"skipped: no source file '{video.stem}.{source_lang}' next to "
                                        f"'{target.name}'"))
        else:
            pairs.append((src, target, None))
    return pairs


def probe_media_duration(path: Path, timeout: float = FFPROBE_TIMEOUT) -> Optional[float]:
    """Media length in seconds from ffprobe's format=duration, or None when it cannot be read."""
    # Mirrors video_subtitles_service/limits.py probe_duration, which the CLI must not import
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path.resolve())],
            capture_output=True, text=True, timeout=timeout,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    try:
        duration = float(proc.stdout.strip())
    except ValueError:
        return None
    if proc.returncode != 0 or not math.isfinite(duration) or not duration > 0:
        return None
    return duration


def check_music_spans(wav_path: Path) -> Tuple[Optional[List[Tuple[float, float]]], Optional[str]]:
    """
    Where music plays in the WAV, with YAMNet from the local cache only: --check never downloads.
    Returns the spans, or None and the reason the music check is skipped.
    """
    try:
        tagger = load_music_tagger(local_files_only=True)
    except MusicTaggerNotDownloaded:
        return None, MUSIC_MODEL_MISSING
    except Exception as e:
        return None, f"skipped: music model could not run ({e})"
    try:
        return detect_music_spans(wav_path, tagger), None
    except Exception as e:
        return None, f"skipped: music detection failed ({e})"


def read_check_audio(video_path: Path) -> CheckAudio:
    """Extracts the video's audio once and finds its length, speech and music for the audio checks."""
    try:
        with extract_audio_track(video_path) as wav_path:
            audio = CheckAudio(duration=_wav_duration(wav_path))
            try:
                audio.speech_regions = detect_speech_regions(wav_path)
            except Exception as e:
                audio.skipped[SPEECH_HOLE_CHECK] = f"skipped: voice detection failed ({e})"
            audio.music_spans, music_skip = check_music_spans(wav_path)
            if music_skip:
                audio.skipped[MUSIC_HOLE_CHECK] = music_skip
            return audio
    except Exception as e:
        logger.debug(f"No audio for '{video_path.name}': {e}")
        return CheckAudio(skipped={check: f"{NO_AUDIO} ({e})" for check in AUDIO_CHECKS})


def check_media_duration(video_path: Path, audio: CheckAudio) -> Tuple[Optional[float], Optional[str]]:
    """The video's length (ffprobe, else the length of its extracted audio), or None and the skip reason."""
    duration = probe_media_duration(video_path)
    if duration is not None:
        return duration, None
    if audio.duration is not None:
        return audio.duration, None
    return None, f"{NO_MEDIA_DURATION} (ffprobe and audio extraction could not read '{video_path.name}')"


def find_check_subtitle_files(
    video_path: Path,
    output_dir: Optional[Path] = None,
    output_format: Optional[str] = None,
    tags: Sequence[str] = (),
) -> List[Path]:
    """
    The subtitle files a run on video_path wrote, by the export naming: '<stem>.<ext>' and
    '<stem>.<tag>.<ext>' for a known language code or one of tags. Without output_format the
    SRT is taken and the VTT only where no SRT exists; 'both' takes both.
    """
    target_dir = output_dir if output_dir is not None else video_path.parent
    prefix = video_path.stem + "."
    found_tags = set(tags)
    if target_dir.is_dir():
        for path in target_dir.iterdir():
            name = path.name
            if name.startswith(prefix) and path.suffix.lower() in SUBTITLE_EXTENSIONS:
                tag = name[len(prefix) : -len(path.suffix)]
                if tag in WHISPER_LANGUAGES:
                    found_tags.add(tag)
    files: List[Path] = []
    for tag in [None, *sorted(found_tags)]:
        paths = planned_subtitle_paths(video_path, output_format or "both", output_dir, tag)
        existing = [path for path in paths.values() if path.is_file()]
        files.extend(existing if output_format else existing[:1])
    return files


def load_check_cues(path: Path) -> List[SubtitleCue]:
    """Reads an SRT or VTT file for --check. Anything it cannot read is a CheckUsageError."""
    try:
        cues = parse_subtitle_file(path)
        if not cues:
            content = path.read_text(encoding="utf-8-sig").strip()
            if content and content.split(None, 1)[0] != "WEBVTT":
                raise CheckUsageError(f"'{path}' has no subtitle cues.")
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise CheckUsageError(f"Cannot read '{path}': {e}") from e
    return cues


CONSOLE_SCRIPT = "video-subtitles"


def run_as_script() -> bool:
    """True only when this very file is the program being run (python video_subtitles.py)."""
    argv0 = sys.argv[0] if sys.argv else ""
    try:
        return bool(argv0) and Path(argv0).resolve() == Path(__file__).resolve()
    except OSError:
        return False


def program_name() -> str:
    """The name to print in commands: the script file when run as one, else the console script."""
    return Path(__file__).name if run_as_script() else CONSOLE_SCRIPT


def command_prefix(prog: Optional[str] = None) -> List[str]:
    """How to start this program from a shell: a source-file run needs the interpreter."""
    prog = prog or program_name()
    return ["python", prog] if run_as_script() else [prog]


def check_targets(
    path: Path,
    output_dir: Optional[Path] = None,
    output_format: Optional[str] = None,
    tags: Sequence[str] = (),
) -> Tuple[List[Path], Optional[Path]]:
    """The subtitle files to check for PATH, and the video they belong to (None for a bare SRT/VTT)."""
    if not path.exists():
        raise CheckUsageError(f"'{path}' does not exist.")
    if path.is_dir():
        raise CheckUsageError(f"'{path}' is a directory; pass a video or an .srt/.vtt file.")
    suffix = path.suffix.lower()
    if suffix in SUBTITLE_EXTENSIONS:
        return [path], None
    if suffix in VIDEO_EXTENSIONS:
        try:
            with path.open("rb"):
                pass
        except OSError as e:
            raise CheckUsageError(f"Cannot read '{path}': {e}") from e
        try:
            files = find_check_subtitle_files(path, output_dir, output_format, tags)
        except OSError as e:
            raise CheckUsageError(f"Cannot read the subtitle folder of '{path.name}': {e}") from e
        if not files:
            looked = output_dir if output_dir is not None else path.parent
            raise CheckUsageError(f"No subtitle files for '{path.name}' in '{looked}'.")
        return files, path
    raise CheckUsageError(f"'{path}' is not a video or an .srt/.vtt file.")


def check_folder_videos(folder: Path) -> Tuple[List[Path], List[Tuple[Path, OSError]]]:
    """
    The videos --check DIR reports on: those batch generation would process, sorted by path, and
    the subfolders it could not read, each with its error.
    """
    unreadable: List[Tuple[Path, OSError]] = []
    try:
        videos = discover_video_files(folder, unreadable)
    except OSError as e:
        raise CheckUsageError(f"Cannot read '{folder}': {e}") from e
    if not videos and not unreadable:
        raise CheckUsageError(
            f"No compatible video files found at '{folder}'. "
            f"Supported extensions: {', '.join(sorted(VIDEO_EXTENSIONS))}",
            "no_videos_found",
        )
    return videos, unreadable


def supplied_options(argv: Optional[Sequence[str]]) -> set:
    """The dests of the options given on the command line (not those left at their default)."""
    probe = build_parser()
    unset = object()
    probe.set_defaults(input=unset)
    for action in option_actions(probe):
        if action.dest != "help":
            action.default = unset
    namespace = probe.parse_args(argv)
    return {dest for dest, value in vars(namespace).items() if value is not unset}


# --- Settings to try: a fixed, code-owned table from finding type to suggestions ---
#
# No model decides these. The engine table was measured on real shows (2026-11-27):
# Spanish -> Whisper; Italian -> Parakeet, because Whisper loops on Italian. Where no endpoint
# or media path is known, a command carries a quoted, labelled template and is reported as a
# template, not as runnable.

TEMPLATE_VIDEO = "<your-video-file>"
TEMPLATE_PARAKEET_URL = "<your-parakeet-url>"
TEMPLATE_WHISPER_URL = "<your-whisper-url>"
TEMPLATE_LLM_URL = "<another-llm-url>"
TEMPLATE_LLM_MODEL = "<another-llm-model>"
TEMPLATE_LANGUAGE = "<language-code>"
TEMPLATE_TARGET_LANGUAGE = "<target-language>"
TEMPLATE_API_KEY = "<your-api-key>"
TEMPLATE_LLM_API_KEY = "<your-llm-api-key>"

# A key supplied with --check is never printed: its retry flag carries a labelled template
SECRET_TEMPLATES = {"api_key": TEMPLATE_API_KEY, "llm_api_key": TEMPLATE_LLM_API_KEY}

_TEMPLATES = frozenset({
    TEMPLATE_VIDEO, TEMPLATE_PARAKEET_URL, TEMPLATE_WHISPER_URL, TEMPLATE_LLM_URL,
    TEMPLATE_LLM_MODEL, TEMPLATE_LANGUAGE, TEMPLATE_TARGET_LANGUAGE,
    TEMPLATE_API_KEY, TEMPLATE_LLM_API_KEY,
})

CHECK_ENGINE_BY_LANGUAGE = {"es": "whisper", "it": "parakeet"}
CHECK_DEFAULT_ENGINE = "whisper"


def _loop_settings(language, target, min_hole, fill_gaps_url, current):
    """
    Loops: sampling decoding, and a different engine, in the language's order. For Italian
    Parakeet comes first: a Whisper decoding tweak cannot fix a language Whisper loops on.
    Parakeet reports no detected language, so its retry forces --language.
    """
    sampling = {"beam_size": 1, "temperature": 0.2}
    engine = CHECK_ENGINE_BY_LANGUAGE.get(language or "", CHECK_DEFAULT_ENGINE)
    if engine == "parakeet":
        return [{"api_url": TEMPLATE_PARAKEET_URL, "language": language or TEMPLATE_LANGUAGE}, sampling]
    return [sampling, {"model": "large-v3"}]


def _hole_settings(language, target, min_hole, fill_gaps_url, current):
    """Holes: fill them, with a Whisper server when one is known, a lower --min-hole, no VAD."""
    return [
        {"fill_gaps": True},
        {"fill_gaps": True, "fill_gaps_url": fill_gaps_url or TEMPLATE_WHISPER_URL,
         "fill_gaps_model": "large-v3"},
        {"min_hole": max(0.1, round(min_hole / 2, 2))},
        {"no_vad": True},
    ]


def _drift_settings(language, target, min_hole, fill_gaps_url, current):
    """Language drift: force the file's language instead of detecting it."""
    return [{"language": language or TEMPLATE_LANGUAGE}]


def _llm_settings(language, target, min_hole, fill_gaps_url, current):
    """
    Translation problems: another model, or another chat server. Which other models a server
    offers cannot be known here, so the names are labelled templates.
    """
    to = {"translate_to": target or TEMPLATE_TARGET_LANGUAGE}
    return [
        {"llm_model": TEMPLATE_LLM_MODEL, **to},
        {"llm_url": TEMPLATE_LLM_URL, "llm_model": TEMPLATE_LLM_MODEL, **to},
    ]


def _no_settings(language, target, min_hole, fill_gaps_url, current):
    return []


def _smaller_line_settings(language, target, min_hole, fill_gaps_url, current):
    return [
        {"max_line_len": max(1, current["max_line_len"] - 6)},
        {"max_lines": max(1, current["max_lines"] - 1)},
    ]


def _larger_line_settings(language, target, min_hole, fill_gaps_url, current):
    return [
        {"max_line_len": current["max_line_len"] + 6},
        {"max_lines": current["max_lines"] + 1},
    ]


# Every finding type the engine emits, to its suggestions in the order to try them.
SETTINGS_BY_CHECK = {
    "repeated_cues": _loop_settings,
    "speech_hole": _hole_settings,
    "music_hole": _hole_settings,
    "language_drift": _drift_settings,
    "untranslated": _llm_settings,
    "wrong_language": _llm_settings,
    "length_ratio": _llm_settings,
    "filler": _llm_settings,
    "missing_cue": _llm_settings,
    "merged_cues": _llm_settings,
    "split_cue": _llm_settings,
    "extra_cue": _llm_settings,
    "misaligned": _llm_settings,
    "overlap": _no_settings,
    "long_cue": _smaller_line_settings,
    "reading_speed": _smaller_line_settings,
    "empty_cue": _no_settings,
    "past_media_end": _no_settings,
    "over_line_limits": _larger_line_settings,
}


def suggestions_for(
    check: str,
    language: Optional[str] = None,
    target: Optional[str] = None,
    min_hole: float = HOLE_MIN_SECONDS,
    fill_gaps_url: Optional[str] = None,
    translated: bool = False,
    in_force: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    The ordered suggested settings for one finding type: each a dict of parser dests to values,
    from the fixed table above. language is the file's language, target the translation's,
    min_hole the run's --min-hole, fill_gaps_url a known Whisper endpoint for --fill-gaps.
    translated marks a translated file: its drift came from the translation, so it gets the
    translation's settings, never --language <target>. in_force holds the supplied settings and
    effective defaults; a suggestion that changes none of them is omitted. An unknown check has
    no suggestion.
    """
    current = dict(in_force or {})
    current["min_hole"] = min_hole
    current.setdefault("max_line_len", 42)
    current.setdefault("max_lines", 2)
    current["model"] = current.get("model") or (
        "large-v3" if current.get("api_url") else "medium"
    )
    if current.get("fill_gaps_url") is None:
        current["fill_gaps_url"] = fill_gaps_url
    builder = SETTINGS_BY_CHECK.get(check)
    if translated and check == LANGUAGE_DRIFT_CHECK:
        builder = _llm_settings
    candidates = builder(language, target, min_hole, fill_gaps_url, current) if builder else []
    return [
        settings for settings in candidates
        if any(current.get(dest) != value for dest, value in settings.items())
    ]


def _is_template(value: str) -> bool:
    """Only the labelled placeholders above are templates, never a real path that looks like one."""
    return value in _TEMPLATES


def retry_command(
    settings: Dict[str, Any],
    args: argparse.Namespace,
    supplied: set,
    media: Optional[Path] = None,
    rerun: bool = False,
) -> Dict[str, Any]:
    """
    One suggested command line: the flags supplied with --check (minus --check, --against and
    --json), the suggested settings on top (a setting replaces the supplied value of the same
    flag), and always --overwrite, without which a run refuses files that exist. A supplied key
    is never copied: its flag carries a labelled template instead. media is the
    video to run on; without one the command carries a quoted, labelled template. Returns
    {"command": str, "template": bool, "label": Optional[str]}; a template command is not
    runnable as printed. With RERUN the supplied flags are those of a generation run, and its
    output-format flags --json and --min are kept.
    """
    parser = build_parser()
    flags: Dict[str, Tuple[str, Optional[str]]] = {}
    dropped = {"check", "against", "axi", "input", "full"} | (set() if rerun else {"json"})
    for dest in sorted(supplied - dropped):
        action = PUBLIC_FLAG_TABLE[dest]
        value = getattr(args, dest)
        flag = max(action.option_strings, key=len)
        if action.nargs == 0:
            if value:
                flags[dest] = (flag, None)
        elif dest in SECRET_TEMPLATES:
            flags[dest] = (flag, SECRET_TEMPLATES[dest])
        else:
            flags[dest] = (flag, str(value))
    for dest, value in settings.items():
        flag = max(PUBLIC_FLAG_TABLE[dest].option_strings, key=len)
        flags[dest] = (flag, None if value is True else str(value))
    flags["overwrite"] = ("--overwrite", None)
    positional = str(media) if media is not None else TEMPLATE_VIDEO
    # A console script is on PATH; a source-file invocation needs the same interpreter prefix.
    parts = [*command_prefix(parser.prog), shlex.quote(positional)]
    template = _is_template(positional)
    for dest in sorted(flags, key=lambda d: flags[d][0]):
        flag, value = flags[dest]
        parts.append(flag)
        if value is not None:
            parts.append(shlex.quote(value))
            template = template or _is_template(value)
    label = "alternative engine (Parakeet)" if settings.get("api_url") == TEMPLATE_PARAKEET_URL else None
    return {"command": " ".join(parts), "template": template, "label": label}


def check_suggestions(
    report: CheckReport,
    args: argparse.Namespace,
    supplied: set,
    media: Optional[Path] = None,
    language: Optional[str] = None,
    target: Optional[str] = None,
    min_hole: Optional[float] = None,
    translated: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    The suggested commands for every finding of one report, keyed by finding id, in the table's
    order and without duplicates. Known values come from the run: the file's language (else
    --language), the translation's target (else --translate-to), --min-hole, and an explicit
    --fill-gaps-url. translated marks the report of a translated file (see suggestions_for).
    """
    fill_gaps_url = getattr(args, "fill_gaps_url", None)
    language = language or normalize_language_code(getattr(args, "language", None))
    target = target or getattr(args, "translate_to", None)
    if min_hole is None:
        min_hole = getattr(args, "min_hole", HOLE_MIN_SECONDS)
    in_force = vars(args).copy()
    if getattr(args, "language", None) is not None:
        in_force["language"] = normalize_language_code(args.language)
    if getattr(args, "translate_to", None) is not None:
        in_force["translate_to"] = target
    in_force["fill_gaps_url"] = fill_gaps_url
    suggestions: Dict[str, List[Dict[str, Any]]] = {}
    sub_lang_tag = None
    if report.path is not None and not translated and (media is None or report.path.stem != media.stem):
        sub_lang_tag = file_language_tag(report.path)
    for finding in report.findings:
        commands: List[Dict[str, Any]] = []
        seen = set()
        for settings in suggestions_for(
            finding["check"], language, target, min_hole, fill_gaps_url, translated,
            in_force=in_force,
        ):
            retry_settings = settings
            if sub_lang_tag and "translate_to" not in supplied and "translate_to" not in settings:
                retry_settings = {**settings, "sub_lang_tag": sub_lang_tag}
            record = retry_command(retry_settings, args, supplied, media)
            if record["command"] not in seen:
                seen.add(record["command"])
                commands.append(record)
        suggestions[finding["id"]] = commands
    return suggestions


# The pair checks that already report a translated cue in the wrong language
PAIR_LANGUAGE_CHECKS = ("untranslated", "wrong_language")


def drop_drift_reported_by_pair(
    report: CheckReport, pair: CheckReport, cues_by_index: Dict[int, SubtitleCue]
) -> None:
    """
    Removes from a translated file's own report the language_drift cues its pair report already
    flags as untranslated or wrong_language, so one cue is reported once. A drift finding left
    with no cue is dropped; one with cues left keeps its evidence, with the moved cues named.
    cues_by_index maps the translated file's cue numbers to its cues. Edits report in place.
    """
    reported = {index for f in pair.findings if f["check"] in PAIR_LANGUAGE_CHECKS for index in f["cues"]}
    if not reported:
        return
    findings = []
    for finding in report.findings:
        if finding["check"] != LANGUAGE_DRIFT_CHECK or not reported & set(finding["cues"]):
            findings.append(finding)
            continue
        moved = [index for index in finding["cues"] if index in reported]
        left = [cues_by_index[index] for index in finding["cues"] if index not in reported]
        if left:
            names = ", ".join(str(index) for index in moved)
            noun = "cue" if len(moved) == 1 else "cues"
            verb = "is" if len(moved) == 1 else "are"
            findings.append(check_finding(
                LANGUAGE_DRIFT_CHECK, finding["severity"], left,
                f"{finding['evidence']} ({noun} {names} {verb} in the translation report)",
            ))
    report.findings = findings


def check_report_lines(report: CheckReport, suggestions: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    """
    The text report for one file: a summary line with the finding counts by severity, then the
    findings grouped by check with their time ranges and the suggested commands to try (a
    template command is labelled and not runnable as printed), then the skipped checks with
    their reason. suggestions is check_suggestions' map from finding id to commands; every
    finding of one check shares them, so they print once per group.
    """
    counts = {severity: 0 for severity in CHECK_SEVERITIES}
    for finding in report.findings:
        counts[finding["severity"]] += 1
    name = report.path
    if report.pair:
        name = f"{report.path} (translation of {report.source or 'an unknown source'})"
    lines = [
        f"{name}: {len(report.findings)} finding(s) "
        f"({counts['error']} error, {counts['warn']} warn, {counts['info']} info)"
    ]
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for finding in report.findings:
        groups.setdefault(finding["check"], []).append(finding)
    for check, findings in groups.items():
        lines.append(f"  {check} ({len(findings)}):")
        for f in findings:
            lines.append(f"    [{f['severity']}] {f['check']} {format_timestamp(f['start'])} --> "
                         f"{format_timestamp(f['end'])}: {f['evidence']}")
        for record in suggestions.get(findings[0]["id"], []):
            labels = ["template"] if record["template"] else []
            if record.get("label"):
                labels.append(record["label"])
            suffix = f" ({'; '.join(labels)})" if labels else ""
            lines.append(f"    try{suffix}: {record['command']}")
    for check, reason in report.skipped.items():
        lines.append(f"  {check}: {reason}")
    return lines


def toon_check_files(files: List[Dict[str, Any]], full: bool) -> List[Dict[str, Any]]:
    """The TOON form of a report's files entries; see toon_check_report."""
    entries = []
    for file in files:
        findings = file["findings"]
        shown = findings if full else findings[:CHECK_TOON_FINDING_CAP]
        by_check: Dict[str, Any] = {}
        for finding in shown:
            by_check.setdefault(finding["check"], file["suggestions"].get(finding["id"], []))
        entry: Dict[str, Any] = {}
        for key, value in file.items():
            if key == "findings":
                entry[key] = list(shown)
                if len(shown) < len(findings):
                    entry["shown"] = f"{len(shown)} of {len(findings)}"
                    entry["hint"] = f"Pass --full to list all {len(findings)} findings."
            elif key == "suggestions":
                entry[key] = by_check
            else:
                entry[key] = value
        entries.append(entry)
    return entries


def toon_check_report(report_data: Dict[str, Any], full: bool = False) -> Dict[str, Any]:
    """
    The version-1 report as it is printed in TOON, which is sized for an agent's context: at most
    CHECK_TOON_FINDING_CAP findings per file (all with full) with a shown line and a hint when
    findings were left out, and each check's suggested commands once, keyed by check type,
    where the JSON report repeats them for every finding. A folder report's videos[].files get
    the same form. The JSON report is not changed.
    """
    toon = dict(report_data, files=toon_check_files(report_data["files"], full))
    if "videos" in report_data:
        toon["videos"] = [
            dict(video, files=toon_check_files(video["files"], full)) for video in report_data["videos"]
        ]
    return toon


def run_check(
    parser: argparse.ArgumentParser, args: argparse.Namespace, argv: Optional[Sequence[str]]
) -> int:
    """
    --check: reads the subtitle files for args.input and prints their report. Writes nothing.
    --json prints {version, summary, files}: the schema of docs/check-report.md, version
    CHECK_JSON_VERSION. A folder checks every video discover_video_files finds, each on its own,
    and adds videos: [{path, error, summary, files}]; a video that cannot be read or has no
    subtitle files gets an error and the others are still checked. Exit 0 when no finding is
    error or warn (info-only is clean) and every video was checked, 1 otherwise, EXIT_USAGE (2)
    on usage errors, on a PATH it cannot read and on a folder with no videos.
    """
    supplied = supplied_options(argv)
    option_names = {
        dest: max(action.option_strings, key=len)
        for dest, action in PUBLIC_FLAG_TABLE.items()
    }
    refused = sorted(option_names[dest] for dest in supplied - CHECK_OPTIONS)
    if refused:
        parser.error(f"--check only reads subtitles; it cannot be combined with {', '.join(refused)}.")
    tags = []
    for flag, value in (("--language", args.language), ("--translate-to", args.translate_to)):
        if value:
            code = normalize_language_code(value)
            if flag == "--translate-to" and code not in WHISPER_LANGUAGES:
                parser.error(f"--translate-to: unknown language '{value}'.")
            tags.append(code)
    source = normalize_language_code(args.language)
    target = normalize_language_code(args.translate_to)
    output_format = args.output_format if "output_format" in supplied else None

    videos: Optional[List[Path]] = None
    unreadable: List[Tuple[Path, OSError]] = []
    try:
        if args.input.is_dir():
            if args.against is not None:
                raise CheckUsageError(
                    f"--against compares one video or subtitle file; '{args.input}' is a folder."
                )
            videos, unreadable = check_folder_videos(args.input)
        else:
            files, video = check_targets(args.input, args.output_dir, output_format, tags)
            own_files = list(files)
            if args.against is not None:
                if args.against.suffix.lower() not in SUBTITLE_EXTENSIONS:
                    raise CheckUsageError(f"--against takes an .srt/.vtt file, not '{args.against}'.")
                against, _ = check_targets(args.against)
            else:
                against = []
            loaded = [(path, load_check_cues(path), path in against) for path in files + against]
    except CheckUsageError as e:
        if args.axi:
            hint = (
                "Pass a folder that holds a supported video, or one video, SRT or VTT path."
                if e.code == "no_videos_found"
                else f"Pass an existing video, SRT or VTT path, for example: "
                f"{' '.join(command_prefix(parser.prog))} movie.srt --check"
            )
            print_axi_error(e.code, str(e), hint, args.json)
        else:
            print(f"{parser.prog}: error: {e}", file=sys.stderr)
        return EXIT_USAGE

    if videos is not None:
        return run_check_folder(args, supplied, videos, unreadable, output_format, tags, source, target)
    checked = check_loaded_files(args, supplied, own_files, video, loaded, source, target)
    report_data = check_report_data(checked)
    if args.json:
        print(json.dumps(report_data, ensure_ascii=False, indent=2))
    elif args.axi:
        print(encode_toon(toon_check_report(report_data, args.full)))
    else:
        for report, s in checked:
            for line in check_report_lines(report, s):
                print(line)
    summary = report_data["summary"]
    return 1 if summary["error"] or summary["warn"] else 0


CheckedFiles = List[Tuple[CheckReport, Dict[str, List[Dict[str, Any]]]]]


def check_loaded_files(
    args: argparse.Namespace,
    supplied: set,
    own_files: List[Path],
    video: Optional[Path],
    loaded: List[Tuple[Path, List[SubtitleCue], bool]],
    source: Optional[str],
    target: Optional[str],
) -> CheckedFiles:
    """Checks one --check target's loaded subtitle files: each file's report with its suggestions."""
    if video is not None:
        audio = read_check_audio(video)
        duration, media_skip = check_media_duration(video, audio)
    else:
        audio, (duration, media_skip) = None, (None, NO_MEDIA_DURATION)
    pairs = translation_pairs(own_files, video, args.against, source, target)
    translations = {translated_path for _, translated_path, _ in pairs}
    # Each report keeps the languages its suggestions are built from, and whether it is a translation's
    reports: List[Tuple[CheckReport, Optional[str], Optional[str], bool]] = []
    own_reports: Dict[Path, CheckReport] = {}
    for path, cues, translated in loaded:
        language = check_file_language(path, source, target, translated)
        report = check_subtitle_cues(
            cues, duration, media_skip or NO_MEDIA_DURATION, path, audio, language, args.min_hole,
        )
        own_reports.setdefault(path, report)
        reports.append((report, language, target, translated or path in translations))
    cues_of = {path: cues for path, cues, _ in loaded}
    for source_path, translated_path, reason in pairs:
        pair_source = source or (file_language_tag(source_path) if source_path is not None else None)
        pair_target = target or file_language_tag(translated_path)
        if reason is not None:
            report = CheckReport(translated_path, [], {TRANSLATION_PAIR_CHECK: reason}, pair=True)
        else:
            report = check_translation_pair(
                cues_of[source_path], cues_of[translated_path], pair_source, pair_target,
                args.max_line_len, args.max_lines, translated_path, source_path,
            )
            drop_drift_reported_by_pair(
                own_reports[translated_path], report, {cue.index: cue for cue in cues_of[translated_path]}
            )
        reports.append((report, pair_source, pair_target, False))

    return [
        (report, check_suggestions(report, args, supplied, video, language, pair_target, args.min_hole, translated))
        for report, language, pair_target, translated in reports
    ]


def check_summary(checked: CheckedFiles) -> Dict[str, int]:
    """The finding counts by severity over the checked files."""
    return {
        severity: sum(f["severity"] == severity for report, _ in checked for f in report.findings)
        for severity in CHECK_SEVERITIES
    }


def check_file_entries(checked: CheckedFiles) -> List[Dict[str, Any]]:
    """The report's files entries: each file's report with its suggestions."""
    return [dict(report.to_dict(), suggestions=s) for report, s in checked]


def check_report_data(checked: CheckedFiles) -> Dict[str, Any]:
    """The version-1 report of one --check target: {version, summary, files}."""
    return {"version": CHECK_JSON_VERSION, "summary": check_summary(checked), "files": check_file_entries(checked)}


def run_check_folder(
    args: argparse.Namespace,
    supplied: set,
    videos: List[Path],
    unreadable: List[Tuple[Path, OSError]],
    output_format: Optional[str],
    tags: Sequence[str],
    source: Optional[str],
    target: Optional[str],
) -> int:
    """
    --check DIR: checks each video on its own, with its subtitle files looked up where batch
    generation writes them (output_dir_for). A video that cannot be read or has no subtitle files
    gets an error entry and is not checked; the others still are. So does each UNREADABLE
    subfolder, whose videos cannot even be listed.
    """
    results: List[Tuple[Path, Optional[str], CheckedFiles]] = [
        (folder, f"Cannot read folder '{folder}': {e.strerror or e}", []) for folder, e in unreadable
    ]
    for video in videos:
        output_dir = output_dir_for(video, args.input, args.output_dir)
        try:
            files, _ = check_targets(video, output_dir, output_format, tags)
            loaded = [(path, load_check_cues(path), False) for path in files]
        except CheckUsageError as e:
            results.append((video, str(e), []))
            continue
        # The video's retry commands write to its mirrored folder, the one its files were read from
        video_args = argparse.Namespace(**{**vars(args), "output_dir": output_dir})
        results.append((video, None, check_loaded_files(video_args, supplied, files, video, loaded, source, target)))
    results.sort(key=lambda result: result[0])

    report_data = check_report_data([pair for _, _, checked in results for pair in checked])
    report_data["videos"] = [
        {"path": str(video), "error": error, "summary": check_summary(checked), "files": check_file_entries(checked)}
        for video, error, checked in results
    ]
    if args.json:
        print(json.dumps(report_data, ensure_ascii=False, indent=2))
    elif args.axi:
        print(encode_toon(toon_check_report(report_data, args.full)))
    else:
        for line in check_folder_report_lines(report_data["videos"], [checked for _, _, checked in results]):
            print(line)
    summary = report_data["summary"]
    not_checked = any(error is not None for _, error, _ in results)
    return 1 if summary["error"] or summary["warn"] or not_checked else 0


def check_folder_report_lines(videos: List[Dict[str, Any]], checked: List[CheckedFiles]) -> List[str]:
    """
    The text report of --check DIR: per video a line with its finding counts by severity (or
    "not checked" and why), its files' reports indented under it, then one totals line: videos
    checked, checked videos with an error or warn finding (info-only is clean), and not checked.
    videos are the report's videos entries; checked holds each one's reports, in the same order.
    """
    lines = []
    for video, video_checked in zip(videos, checked):
        if video["error"] is not None:
            lines.append(f"{video['path']}: not checked: {video['error']}")
            continue
        counts = video["summary"]
        lines.append(
            f"{video['path']}: {sum(counts.values())} finding(s) "
            f"({counts['error']} error, {counts['warn']} warn, {counts['info']} info)"
        )
        for report, s in video_checked:
            lines.extend(f"  {line}" for line in check_report_lines(report, s))
    not_checked = sum(video["error"] is not None for video in videos)
    with_findings = sum(video["summary"]["error"] + video["summary"]["warn"] > 0 for video in videos)
    lines.append(
        f"{len(videos)} video(s): {len(videos) - not_checked} checked, "
        f"{with_findings} with findings, {not_checked} not checked"
    )
    return lines


# ----------------------------------------------------------------------
# Recommend: try every engine on sample clips of one video
# ----------------------------------------------------------------------

# Options --recommend cannot be combined with (dests); --model, --api-url and --task translate are
# refused apart, below. Every generation, translation and --check option run_recommend never reads is
# here, so it is a usage error rather than silently ignored.
RECOMMEND_REFUSED = {
    "translate_to", "embed", "overwrite", "repair_only", "check", "from_subs",
    "against", "fill_gaps", "fill_gaps_url", "fill_gaps_model", "api_key", "no_engine_fallback",
    "output_format", "output_dir", "sub_lang_tag", "skip_lang_check", "lang_check_threshold",
    "skip_hole_repair", "min_hole", "min_gap", "min_music_gap", "min",
}
RECOMMEND_ENGINE_OPTIONS_MESSAGE = "--recommend compares the engines in the engines file; drop --model/--api-url"
NO_SPEECH_MESSAGE = "no speech found in {video}; nothing to compare"
SAMPLE_CLIPS_RANGE = (1, 10)
SAMPLE_SECONDS_RANGE = (10, 300)
_SAMPLE_EPSILON = 1e-9


class NoSpeechError(RuntimeError):
    pass


@dataclasses.dataclass
class SampleClip:
    """
    One sample clip: the video-clock spans (start, end) its WAV holds, back to back. A window is one
    span; the short-video clip holds every speech region, so its time map is piecewise.
    """

    pieces: List[Tuple[float, float]]
    wav_path: Optional[Path] = None

    @property
    def start(self) -> float:
        return self.pieces[0][0]

    @property
    def end(self) -> float:
        return self.pieces[-1][1]

    @property
    def duration(self) -> float:
        return sum(end - start for start, end in self.pieces)

    def to_video(self, seconds: float, end: bool = False) -> float:
        """
        The video time of a time in the clip's WAV. On a seam between two pieces a start opens the
        next piece and an end (end=True) closes the previous one.
        """
        offset = 0.0
        for piece_start, piece_end in self.pieces:
            length = piece_end - piece_start
            if seconds < offset + length or (end and seconds <= offset + length):
                return piece_start + max(0.0, seconds - offset)
            offset += length
        return self.pieces[-1][1] + (seconds - offset)


@dataclasses.dataclass
class RecommendSample:
    """The video's speech regions (video clock) and the clips cut from them."""

    speech_regions: List[Tuple[float, float]]
    clips: List[SampleClip]


def shift_clip_cues(cues: Sequence[SubtitleCue], clip: SampleClip) -> List[SubtitleCue]:
    """An engine's cues for a clip (clip clock) as new cues on the video clock."""
    return [
        SubtitleCue(cue.index, clip.to_video(cue.start), clip.to_video(cue.end, end=True), cue.lines)
        for cue in cues
    ]


def _speech_in(regions: Sequence[Tuple[float, float]], start: float, end: float) -> float:
    return sum(max(0.0, min(r_end, end) - max(r_start, start)) for r_start, r_end in regions)


def _video_time_at_speech(regions: Sequence[Tuple[float, float]], seconds: float) -> float:
    """The video time at which seconds of speech have been heard."""
    heard = 0.0
    for start, end in regions:
        if heard + (end - start) >= seconds:
            return start + (seconds - heard)
        heard += end - start
    return regions[-1][1]


def pick_sample_clips(
    regions: Sequence[Tuple[float, float]], count: int, seconds: float
) -> List[SampleClip]:
    """
    count clips of seconds each, spread over the video: the speech time is split into count equal
    parts and each clip is the window with the most speech inside its part (the earliest on a tie).
    With less speech than count x seconds, one clip of every speech region. No speech: no clip.
    """
    regions = sorted((float(start), float(end)) for start, end in regions if end > start)
    if not regions:
        return []
    total = sum(end - start for start, end in regions)
    if total < count * seconds - _SAMPLE_EPSILON:
        return [SampleClip(pieces=regions)]
    bounds = [regions[0][0]] + [_video_time_at_speech(regions, total * k / count) for k in range(1, count)]
    bounds.append(regions[-1][1])
    clips = []
    for low, high in zip(bounds, bounds[1:]):
        latest = max(low, high - seconds)
        # The speech in a window is piecewise linear in its start, so its maximum is where the
        # window starts at a region start or ends at a region end, or at the part's edges
        near = [(start, end) for start, end in regions if end > low and start < high]
        candidates = {low, latest}
        for start, end in near:
            candidates.update((start, end - seconds))
        best_start, best_speech = low, -1.0
        for candidate in sorted(c for c in candidates if low <= c <= latest):
            speech = _speech_in(near, candidate, candidate + seconds)
            if speech > best_speech + _SAMPLE_EPSILON:
                best_start, best_speech = candidate, speech
        clips.append(SampleClip(pieces=[(best_start, best_start + seconds)]))
    return clips


def write_clip_wav(source: Path, clip: SampleClip, path: Path) -> Path:
    """Copies the clip's pieces of the 16 kHz mono source WAV, back to back, into a WAV at path."""
    import wave

    with wave.open(str(source), "rb") as src, wave.open(str(path), "wb") as dst:
        rate, total_frames = src.getframerate(), src.getnframes()
        dst.setparams(src.getparams())
        for start, end in clip.pieces:
            first = min(total_frames, max(0, int(round(start * rate))))
            last = min(total_frames, max(first, int(round(end * rate))))
            src.setpos(first)
            dst.writeframes(src.readframes(last - first))
    return path


@contextlib.contextmanager
def sample_clips(
    video_path: Path, count: int, seconds: float, timeout: float = 600.0
) -> Generator[RecommendSample, None, None]:
    """
    Extracts the video's audio once, finds its speech and writes the picked clips as temporary 16 kHz
    WAVs. Every temporary file is deleted on exit, after success or an exception. Raises
    NoSpeechError when the voice detector finds no speech.
    """
    clip_dir = Path(tempfile.mkdtemp(prefix="video-subtitles-recommend-"))
    try:
        with extract_audio_track(video_path, timeout=timeout, temp_dir=clip_dir) as wav_path:
            regions = detect_speech_regions(wav_path)
            clips = pick_sample_clips(regions, count, seconds)
            if not clips:
                raise NoSpeechError(NO_SPEECH_MESSAGE.format(video=video_path))
            for number, clip in enumerate(clips, 1):
                clip.wav_path = write_clip_wav(wav_path, clip, clip_dir / f"clip{number}.wav")
        yield RecommendSample(speech_regions=list(regions), clips=clips)
    finally:
        shutil.rmtree(clip_dir, ignore_errors=True)


def log_sample_clips(sample: RecommendSample) -> None:
    for number, clip in enumerate(sample.clips, 1):
        spans = ", ".join(f"{format_timestamp(start, '.')}-{format_timestamp(end, '.')}" for start, end in clip.pieces)
        logger.info(f"recommend: clip {number}: {spans} ({clip.duration:.1f} s)")


RECOMMEND_NEEDS_TWO_ENGINES = "--recommend needs at least 2 engines; list them in engines.yaml (see docs/engines.md)"


@dataclasses.dataclass
class ClipTranscription:
    """One engine's transcription of one sample clip: cues on the video clock, or the error."""

    engine: str
    clip: int  # 1-based, in the order of the sample's clips
    seconds: float
    cues: List[SubtitleCue]
    error: Optional[str] = None

    @property
    def status(self) -> str:
        return "ok" if self.error is None else f"failed: {self.error}"


def recommend_engine_names(config: EnginesConfig, requested: Optional[str]) -> List[str]:
    """
    The engines --recommend compares: the names in --engines (comma-separated, in that order), else
    every engine of the resolved engines config. Raises EnginesError on an unknown name or when fewer
    than 2 engines are left.
    """
    if requested is None:
        names = list(config.engines)
    else:
        names = list(dict.fromkeys(name.strip() for name in requested.split(",") if name.strip()))
        for name in names:
            if name not in config.engines:
                raise EnginesError(
                    f"--engines: unknown engine '{name}' (the engines in {config.source}: "
                    f"{', '.join(sorted(config.engines))})"
                )
    if len(names) < 2:
        raise EnginesError(RECOMMEND_NEEDS_TWO_ENGINES)
    return names


def run_engines_on_clips(
    runtime: EngineRuntime,
    names: Sequence[str],
    clips: Sequence[SampleClip],
    language: Optional[str],
    **options: Any,
) -> List[ClipTranscription]:
    """
    Transcribes every clip with every named engine, engine by engine, through build_cues with the
    spoken language and no hole repair, gap fill or engine fallback. Each engine is released before
    the next one loads, so two local models are never in memory at once. API calls time out after
    runtime.api_timeout; a local model has no per-clip timeout (faster-whisper cannot be
    interrupted). An engine that fails to load or to transcribe a clip is recorded as failed, with
    API keys redacted, and the run goes on. options go to build_cues (decoding and line settings).
    """
    results: List[ClipTranscription] = []

    def record(name: str, number: int, clock: float, cues: List[SubtitleCue], error: Optional[Exception]):
        reason = None if error is None else str(runtime.redact_error(error)) or type(error).__name__
        result = ClipTranscription(name, number, time.perf_counter() - clock, cues, reason)
        results.append(result)
        if reason is None:
            logger.info(f"recommend: {name} on clip {number}: {len(cues)} cues in {result.seconds:.1f} s")
        else:
            logger.warning(f"recommend: {name} on clip {number}: {result.status} ({result.seconds:.1f} s)")

    for name in names:
        try:
            clock = time.perf_counter()
            try:
                engine = runtime.load(name)
            except Exception as e:
                for number in range(1, len(clips) + 1):
                    record(name, number, clock, [], e)
                continue
            for number, clip in enumerate(clips, 1):
                clock = time.perf_counter()
                try:
                    result = build_cues(
                        clip.wav_path,
                        model=engine.model,
                        api_url=engine.api_url,
                        task="transcribe",
                        language=language,
                        remote_model=engine.model_size,
                        api_timeout=runtime.api_timeout,
                        api_key=engine.api_key,
                        fallback_engines=None,
                        fill_gaps=False,
                        repair_holes=False,
                        source_name=f"{name} clip {number}",
                        **options,
                    )
                except Exception as e:
                    record(name, number, clock, [], e)
                else:
                    record(name, number, clock, shift_clip_cues(result.cues, clip), None)
        finally:
            runtime.release(name)
    return results


@dataclasses.dataclass
class EngineScore:
    """
    One engine's objective scores over all its clips. failures name the hard checks it fails
    ("loop", "language", "failed clip"); speech holes are in findings and hole_seconds but never fail
    an engine. A WER is None when there was nothing to compare it with.
    """

    engine: str
    failures: List[str]
    findings: List[Dict[str, Any]]
    hole_seconds: float
    language_check: Optional[str]  # why the language check was skipped, or None when it ran
    agreement_wer: Optional[float]
    reference_wer: Optional[float]
    seconds_per_clip: float
    rank: int = 0
    reason: Optional[str] = None  # the LLM's reason, when the LLM tie-break ran

    @property
    def passed(self) -> bool:
        return not self.failures

    @property
    def checks(self) -> str:
        return "passes" if self.passed else f"fails checks: {', '.join(self.failures)}"

    @property
    def agreement(self) -> str:
        return "-" if self.agreement_wer is None else f"{self.agreement_wer:.3f}"

    @property
    def reference(self) -> str:
        return "-" if self.reference_wer is None else f"{self.reference_wer:.3f}"


def normalize_words(text: str) -> List[str]:
    """The words of text for a word error rate: Unicode NFKC, lowercase, punctuation removed."""
    import unicodedata

    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text).split()


def word_error_rate(words: Sequence[str], reference: Sequence[str]) -> Optional[float]:
    """
    1 - matched / len(reference), matched being the words difflib.SequenceMatcher pairs up. None when
    the reference has no words.
    """
    if not reference:
        return None
    matcher = difflib.SequenceMatcher(None, list(words), list(reference), autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return 1.0 - matched / len(reference)


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _cues_text(cues: Sequence[SubtitleCue]) -> str:
    return " ".join(" ".join(cue.lines) for cue in cues)


def clip_reference_texts(reference: Sequence[SubtitleCue], clips: Sequence[SampleClip]) -> List[str]:
    """The reference text of each clip: the cues whose middle falls inside one of the clip's pieces."""
    ordered = sorted(reference, key=lambda cue: (cue.start, cue.end))
    texts = []
    for clip in clips:
        inside = [
            cue for cue in ordered
            if any(start <= (cue.start + cue.end) / 2 < end for start, end in clip.pieces)
        ]
        texts.append(_cues_text(inside))
    return texts


def _clip_speech(regions: Sequence[Tuple[float, float]], clip: SampleClip) -> List[Tuple[float, float]]:
    """The speech regions cut to the clip's pieces: speech outside the clip is no engine's hole."""
    cut = []
    for start, end in clip.pieces:
        cut.extend((max(a, start), min(b, end)) for a, b in regions if min(b, end) > max(a, start))
    return sorted(cut)


def score_engines(
    names: Sequence[str],
    transcriptions: Sequence[ClipTranscription],
    clips: Sequence[SampleClip],
    speech_regions: Sequence[Tuple[float, float]],
    language: Optional[str],
    reference: Optional[Sequence[SubtitleCue]] = None,
) -> Tuple[List[EngineScore], bool]:
    """
    Scores and ranks the engines (names in the order of the engines config) on their clip
    transcriptions, with the epic 07 checks: a loop (check_loops error: a run of LOOP_GATE_MIN_RUN
    identical cues), a language check error (check_language against the spoken language) or a failed
    clip fails the engine; speech holes (check_speech_holes on the speech inside each clip) are scored
    only. Agreement is an engine's mean symmetric WER against every other passing engine, clip by
    clip; the reference WER is against the reference cues inside each clip. Passing engines rank by
    reference WER when the reference has words in a clip, else by agreement; failing engines follow.
    Equal scores keep the order of names. Same input, same output. Returns the ranked scores and
    whether they rank by the reference (the one place that decides it, from the normalized words).
    """
    by_engine: Dict[str, Dict[int, ClipTranscription]] = {name: {} for name in names}
    for result in transcriptions:
        if result.engine in by_engine:
            by_engine[result.engine][result.clip] = result
    numbers = range(1, len(clips) + 1)

    scores = []
    for name in names:
        results = by_engine[name]
        failures: List[str] = []
        findings: List[Dict[str, Any]] = []
        hole_seconds = 0.0
        for number, clip in zip(numbers, clips):
            result = results.get(number)
            if result is None or result.error is not None:
                continue
            findings.extend(check_loops(result.cues))
            holes, _ = check_speech_holes(result.cues, _clip_speech(speech_regions, clip))
            findings.extend(holes)
            hole_seconds += sum(finding["end"] - finding["start"] for finding in holes)
        if any(f["check"] == "repeated_cues" and f["severity"] == "error" for f in findings):
            failures.append("loop")
        cues = [cue for number in numbers if number in results for cue in results[number].cues]
        language_findings, language_skipped = check_language(cues, language)
        findings.extend(language_findings)
        if any(f["severity"] == "error" for f in language_findings):
            failures.append("language")
        if any(number not in results or results[number].error is not None for number in numbers):
            failures.append("failed clip")
        seconds = _mean([r.seconds for r in results.values()]) or 0.0
        scores.append(EngineScore(
            name, failures, findings, round(hole_seconds, 3), language_skipped, None, None, seconds
        ))

    words = {
        name: {n: normalize_words(_cues_text(r.cues)) for n, r in by_engine[name].items() if r.error is None}
        for name in names
    }
    passing = [s.engine for s in scores if s.passed]
    for engine_score in scores:
        values = []
        for other in passing:
            if other == engine_score.engine:
                continue
            for number in numbers:
                mine, theirs = words[engine_score.engine].get(number), words[other].get(number)
                if mine is None or theirs is None:
                    continue
                directions = [w for w in (word_error_rate(mine, theirs), word_error_rate(theirs, mine)) if w is not None]
                if directions:
                    values.append(sum(directions) / len(directions))
        engine_score.agreement_wer = _mean(values)

    reference_words = [normalize_words(t) for t in clip_reference_texts(reference or [], clips)]
    for engine_score in scores:
        engine_score.reference_wer = _mean([
            word_error_rate(words[engine_score.engine].get(number, []), ref)
            for number, ref in zip(numbers, reference_words) if ref
        ])

    use_reference = any(reference_words)

    def key(item: Tuple[int, EngineScore]) -> Tuple[bool, bool, float, int]:
        position, engine_score = item
        value = engine_score.reference_wer if use_reference else engine_score.agreement_wer
        return (not engine_score.passed, value is None or not engine_score.passed, value or 0.0, position)

    ranked = [engine_score for _, engine_score in sorted(enumerate(scores), key=key)]
    for rank, engine_score in enumerate(ranked, 1):
        engine_score.rank = rank
    return ranked, use_reference


def log_engine_scores(scores: Sequence[EngineScore], reference: bool) -> None:
    if reference:
        logger.info("recommend: ranking by WER against the reference subtitles")
    else:
        logger.info("recommend: no reference subtitles; ranking by agreement between the engines")
    for s in scores:
        logger.info(
            f"recommend: #{s.rank} {s.engine}: {s.checks}, agreement WER {s.agreement}, "
            f"reference WER {s.reference}, {s.hole_seconds:.1f} s of speech without cues"
            + (f", LLM: {s.reason}" if s.reason else "")
        )


# Passing engines whose agreement WER is within this of the best one in their group are a near-tie
LLM_TIE_WER = 0.02


def llm_labels(engines: Sequence[str], video_name: str) -> Dict[str, str]:
    """
    Label -> engine: the engines shuffled with a generator seeded by the video name (the same on
    every run), then labelled A, B, C... so the LLM cannot tell the engines or their rank apart.
    """
    order = list(engines)
    random.Random(video_name).shuffle(order)
    return {chr(ord("A") + i): engine for i, engine in enumerate(order)}


def validated_llm_ranking(reply: Any, labels: Sequence[str]) -> Tuple[List[str], Dict[str, str]]:
    """The ranking and reasons of a tie-break reply, or raises if a label is missing, repeated or unknown."""
    ranking = reply.get("ranking") if isinstance(reply, dict) else None
    if not isinstance(ranking, list) or not all(isinstance(label, str) for label in ranking):
        raise TranslationError(f"Reply has no 'ranking' list of labels: {ranking!r}"[:300])
    if len(ranking) != len(labels) or set(ranking) != set(labels):
        raise TranslationError(f"Reply ranking {ranking} does not hold each label sent {list(labels)} once.")
    reasons = reply.get("reasons")
    if not isinstance(reasons, dict) or set(reasons) != set(labels):
        got = sorted(reasons) if isinstance(reasons, dict) else reasons
        raise TranslationError(f"Reply reasons {got} do not hold one reason for each label sent {list(labels)}.")
    cleaned = {}
    for label in labels:
        text = reasons[label]
        if not isinstance(text, str) or not text.strip():
            raise TranslationError(f"Reply has an empty reason for {label}.")
        cleaned[label] = " ".join(text.split())
    return list(ranking), cleaned


def apply_llm_ranking(
    scores: Sequence[EngineScore], llm_order: Sequence[str], reasons: Dict[str, str], use_reference: bool
) -> List[EngineScore]:
    """
    Reorders near-ties of a ranking (score_engines' order) by the LLM's order of engines, and adds
    the LLM's reasons. A near-tie group starts at the best remaining passing engine and holds the
    next ones whose agreement WER is within LLM_TIE_WER of that engine's; the next group starts at
    the first engine outside it. Engines with no agreement WER, failing engines and a reference
    ranking are never reordered.
    """
    position = {engine: i for i, engine in enumerate(llm_order)}
    passing = [s for s in scores if s.passed]
    ordered: List[EngineScore] = []
    i = 0
    while i < len(passing):
        anchor = passing[i].agreement_wer
        j = i + 1
        if anchor is not None and not use_reference:
            while (
                j < len(passing)
                and passing[j].agreement_wer is not None
                and passing[j].agreement_wer - anchor <= LLM_TIE_WER + _SAMPLE_EPSILON
            ):
                j += 1
        ordered.extend(sorted(passing[i:j], key=lambda s: position.get(s.engine, len(position))))
        i = j
    ordered.extend(s for s in scores if not s.passed)
    for rank, engine_score in enumerate(ordered, 1):
        engine_score.rank = rank
        if engine_score.passed and engine_score.engine in reasons:
            engine_score.reason = reasons[engine_score.engine]
    return ordered


def _tie_break_prompt(language: Optional[str]) -> str:
    spoken = language_name(language) if language else "the spoken language (not known)"
    return (
        f"You compare transcriptions of the same audio clips made by different speech-to-text engines. "
        f"The audio is in {spoken}.\n"
        'You receive JSON with "clips". Each clip has the text of each engine, under a label (A, B, C...).\n'
        f"Rank the engines by which text reads as the most plausible and complete transcription in {spoken}, "
        "best first, and give one short reason for each engine.\n"
        "Rank every label exactly once. Do not add labels.\n"
        'Reply with JSON only, in this form: {"ranking": ["B", "A"], "reasons": {"A": "...", "B": "..."}}'
    )


def llm_tie_break(
    scores: Sequence[EngineScore],
    transcriptions: Sequence[ClipTranscription],
    clip_count: int,
    language: Optional[str],
    video_name: str,
    use_reference: bool,
    llm_options: Dict[str, Any],
) -> List[EngineScore]:
    """
    Sends one chat request with every clip's text from each passing engine, under shuffled labels,
    and reorders near-ties by the reply (apply_llm_ranking). An invalid reply or an API error is a
    warning and the ranking stays as it is. llm_options go to request_llm_json.
    """
    passing = [s.engine for s in scores if s.passed]
    if len(passing) < 2:
        logger.info("recommend: fewer than 2 engines pass the checks; skipping the LLM tie-break")
        return list(scores)
    labels = llm_labels(passing, video_name)
    texts = {(r.engine, r.clip): _cues_text(r.cues) for r in transcriptions if r.error is None}
    payload = {
        "language": language_name(language) if language else "unknown",
        "clips": [
            {"clip": n, "texts": {label: " ".join(texts.get((engine, n), "").split()) for label, engine in labels.items()}}
            for n in range(1, clip_count + 1)
        ],
    }
    logger.info(f"recommend: asking {llm_options.get('model')} to break near-ties among {len(passing)} engines")
    try:
        reply = request_llm_json(system_prompt=_tie_break_prompt(language), payload=payload, **llm_options)
        ranking, reasons = validated_llm_ranking(reply, list(labels))
    except RuntimeError as e:  # TranslationError, or httpx missing
        logger.warning(
            f"recommend: LLM tie-break skipped: {_redact_api_key(e, llm_options.get('api_key'))}"
        )
        return list(scores)
    return apply_llm_ranking(
        scores, [labels[label] for label in ranking], {labels[label]: text for label, text in reasons.items()},
        use_reference,
    )


RECOMMEND_JSON_VERSION = 1
# The keys of the --recommend report (--json, and TOON in AXI mode), in order; "engines" maps to the
# keys of each engine. docs/engines.md documents them and test_docs_recommend.py compares the two.
RECOMMEND_JSON_KEYS: Dict[str, Optional[Tuple[str, ...]]] = {
    "version": None,
    "video": None,
    "language": None,
    "language_source": None,
    "clips": None,
    "reference": None,
    "engines": (
        "rank", "name", "model", "passed", "checks", "agreement_wer", "reference_wer", "seconds_per_clip",
        "reason",
    ),
    "copy_line": None,
}
NO_ENGINE_PASSED_MESSAGE = "no engine passed the checks on {video}"


def _round(value: Optional[float], digits: int) -> Optional[float]:
    return None if value is None else round(value, digits)


def recommend_report(
    video: Path,
    language: Optional[str],
    language_source: str,
    clips: Sequence[SampleClip],
    use_reference: bool,
    scores: Sequence[EngineScore],
    config: EnginesConfig,
) -> Dict[str, Any]:
    """
    The --recommend report as one JSON-compatible object with the keys of RECOMMEND_JSON_KEYS. The
    copy line is the engines.yaml line '"<lang>": [<1st>, <2nd>, ...]' of the passing engines in rank
    order ('default:' for an unknown language), or None when no engine passes. The language is quoted
    because YAML reads a bare no (Norwegian) as False.
    """
    engines = [
        {
            "rank": s.rank,
            "name": s.engine,
            "model": LoadedEngine(spec=config.engines[s.engine]).model_size,
            "passed": s.passed,
            "checks": s.checks,
            "agreement_wer": _round(s.agreement_wer, 3),
            "reference_wer": _round(s.reference_wer, 3),
            "seconds_per_clip": round(s.seconds_per_clip, 2),
            "reason": s.reason,
        }
        for s in scores
    ]
    passing = [s.engine for s in scores if s.passed]
    key = f'"{language}"' if language else "default"
    copy_line = f"{key}: [{', '.join(passing)}]" if passing else None
    return {
        "version": RECOMMEND_JSON_VERSION,
        "video": str(video),
        "language": language,
        "language_source": language_source,
        "clips": [{"start": round(clip.start, 3), "end": round(clip.end, 3)} for clip in clips],
        "reference": use_reference,
        "engines": engines,
        "copy_line": copy_line,
    }


def recommend_report_lines(report: Dict[str, Any]) -> List[str]:
    """
    The terminal report: the table (rank, engine, model, checks, agreement WER, reference WER, time
    per clip, LLM reason), the clips, the spoken language, the reference and, last, the copy line.
    """
    def dash(value: Any, form: str = "{}") -> str:
        return "-" if value is None else form.format(value)

    header = ["rank", "engine", "model", "checks", "agreement WER", "reference WER", "time per clip", "LLM reason"]
    rows = [
        [
            str(e["rank"]), e["name"], e["model"], e["checks"], dash(e["agreement_wer"], "{:.3f}"),
            dash(e["reference_wer"], "{:.3f}"), f"{e['seconds_per_clip']:.1f} s", dash(e["reason"]),
        ]
        for e in report["engines"]
    ]
    widths = [max(len(row[i]) for row in [header] + rows) for i in range(len(header) - 1)]
    lines = [
        "  ".join([cell.ljust(width) for cell, width in zip(row, widths)] + [row[-1]]).rstrip()
        for row in [header] + rows
    ]
    lines.append("")
    for number, clip in enumerate(report["clips"], 1):
        lines.append(f"clip {number}: {format_timestamp(clip['start'], '.')}-{format_timestamp(clip['end'], '.')}")
    if report["language"]:
        lines.append(f"spoken language: {report['language']} (from {report['language_source']})")
    else:
        lines.append("spoken language: unknown")
    if report["reference"]:
        lines.append("reference: spoken-language subtitles; ranked by WER against them")
    else:
        lines.append("reference: none; ranked by agreement between the engines")
    if report["copy_line"]:
        lines.extend(["", "engines.yaml line to copy:", report["copy_line"]])
    return lines


def print_recommend_report(report: Dict[str, Any], args: argparse.Namespace) -> None:
    """Prints the report as --check does: JSON with --json, TOON in AXI mode, else the table."""
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.axi:
        print(encode_toon(report))
    else:
        for line in recommend_report_lines(report):
            print(line)


def recommend_usage_error(
    parser: argparse.ArgumentParser, args: argparse.Namespace, argv: Optional[Sequence[str]]
) -> Optional[str]:
    """The usage error of a --recommend command line, or None when it is valid."""
    supplied = supplied_options(argv)
    option_names = {a.dest: max(a.option_strings, key=len) for a in option_actions(parser)}
    refused = sorted(option_names[dest] for dest in supplied & RECOMMEND_REFUSED if dest in option_names)
    if args.task == "translate":
        refused.append("--task translate")
    if refused:
        return f"--recommend cannot be combined with {', '.join(refused)}."
    if args.model is not None or args.api_url:
        return RECOMMEND_ENGINE_OPTIONS_MESSAGE
    if args.input is not None:
        return "--recommend takes the video as its value; drop INPUT."
    for name, value, (low, high) in (
        ("--sample-clips", args.sample_clips, SAMPLE_CLIPS_RANGE),
        ("--sample-seconds", args.sample_seconds, SAMPLE_SECONDS_RANGE),
    ):
        if not low <= value <= high:
            return f"{name} must be between {low} and {high} (got {value})."
    if args.recommend.is_dir():
        return f"--recommend takes one video file, not a directory: '{args.recommend}'."
    if not args.recommend.is_file():
        return f"--recommend: no such file: '{args.recommend}'."
    return None


def recommend_reference(video: Path, language: Optional[str]) -> Optional[List[SubtitleCue]]:
    """
    --recommend: the reference cues in the spoken language, as --from-subs finds a source: first the
    '<stem>.<tag>.srt|vtt' sidecars next to video (find_source_sidecars order, read with
    read_source_subtitles), then the video's embedded text tracks in that language (track order,
    extract_subtitle_track); the first one with text is used and logged. None when the language is
    unknown or nothing has text. A file or track that cannot be read, image tracks and a failed probe
    are logged and skipped.
    """
    if language is None:
        return None

    def has_text(cues: Sequence[SubtitleCue]) -> bool:
        return any(line.strip() for cue in cues for line in cue.lines)

    for path in find_source_sidecars(video, [video.parent]).get(language, []):
        try:
            cues = read_source_subtitles(path)
        except (OSError, ValueError) as e:
            logger.warning(f"recommend: could not read '{path}' ({e}); not used as the reference")
            continue
        if has_text(cues):
            logger.info(f"recommend: reference subtitles '{path}' ({len(cues)} cues)")
            return cues
        logger.info(f"recommend: '{path}' has no text; not used as the reference")
    try:
        streams = probe_subtitle_streams(video)
    except RuntimeError as e:
        logger.warning(f"recommend: could not read the subtitle tracks of '{video.name}' ({e})")
        streams = []
    for number, stream in enumerate(streams, start=1):
        tags = stream.get("tags")
        if not subtitle_track_matches_language(tags if isinstance(tags, dict) else {}, language):
            continue
        codec = str(stream.get("codec_name") or "unknown")
        label = subtitle_track_label(number, stream.get("index"))
        if codec not in TEXT_SUBTITLE_CODECS or not isinstance(stream.get("index"), int):
            logger.info(f"recommend: embedded {label} is not a usable text track ({codec}); not used as the reference")
            continue
        try:
            cues = extract_subtitle_track(video, stream["index"])
        except (RuntimeError, ValueError, OSError) as e:
            logger.warning(f"recommend: could not extract embedded {label} ({e}); not used as the reference")
            continue
        if has_text(cues):
            logger.info(f"recommend: reference subtitles: embedded {label}, {codec}, {len(cues)} cues")
            return cues
        logger.info(f"recommend: embedded {label} has no text; not used as the reference")
    logger.info(f"recommend: no \"{language}\" reference subtitles next to or inside {video.name}")
    return None


def run_recommend(
    parser: argparse.ArgumentParser, args: argparse.Namespace, argv: Optional[Sequence[str]]
) -> int:
    """
    --recommend VIDEO: picks --sample-clips clips of --sample-seconds of speech from one video,
    resolves its spoken language and transcribes every clip with every engine of the engines config
    (or --engines), scores and ranks the engines and prints the report (print_recommend_report).
    Writes no file. Exit 0 when at least one engine passes, EXIT_USAGE (2) on usage errors, 1 when no
    engine passes, there is no speech or the audio cannot be read.
    """
    error = recommend_usage_error(parser, args, argv)
    if error:
        parser.error(error)
    try:
        config = resolve_engines_config(str(args.engines_file) if args.engines_file else None)
        names = recommend_engine_names(config, args.engines)
    except EnginesError as e:
        parser.error(str(e))
    runtime = EngineRuntime(
        config,
        device=None if args.device == "auto" else args.device,
        compute_type=args.compute_type,
        api_timeout=args.api_timeout,
    )
    video = args.recommend
    # The 30-second probe uses the default engine's local model, as a normal run does, and releases
    # it after, so the engines below still load one at a time
    default_name = config.default[0] if config.default else None
    local_probe = default_name is not None and config.engines[default_name].type == "local"
    try:
        language, source = spoken_language(
            video,
            language=args.language,
            model_loader=(lambda: runtime.load(default_name).model) if local_probe else None,
        )
    finally:
        if default_name is not None:
            runtime.release(default_name)
    logger.info(f"recommend: spoken language {language or 'unknown'} (from {source})")
    logger.info(f"recommend: engines {', '.join(names)} (from {config.source})")
    reference = recommend_reference(video, language)
    try:
        with sample_clips(video, args.sample_clips, args.sample_seconds, timeout=args.api_timeout) as sample:
            log_sample_clips(sample)
            transcriptions = run_engines_on_clips(
                runtime,
                names,
                sample.clips,
                language,
                vad_filter=not args.no_vad,
                word_timestamps=not args.no_word_timestamps,
                beam_size=args.beam_size,
                temperature=args.temperature,
                max_line_len=args.max_line_len,
                max_lines=args.max_lines,
                show_progress=not args.axi,
            )
            scores, use_reference = score_engines(
                names, transcriptions, sample.clips, sample.speech_regions, language, reference
            )
            if args.llm_url and args.llm_model:
                scores = llm_tie_break(
                    scores, transcriptions, len(sample.clips), language, video.name, use_reference,
                    dict(llm_url=args.llm_url, model=args.llm_model, api_key=args.llm_api_key,
                         timeout=args.api_timeout),
                )
            else:
                logger.info("recommend: no --llm-url and --llm-model; skipping the LLM tie-break")
            log_engine_scores(scores, use_reference)
            report = recommend_report(video, language, source, sample.clips, use_reference, scores, config)
    except NoSpeechError as e:
        return _recommend_error("no_speech", str(e), "Pick a video with speech in its main audio track.", args)
    except (RuntimeError, OSError, ValueError) as e:
        return _recommend_error(
            "audio_unreadable", str(e), "Check that the video has an audio track and FFmpeg is on PATH.", args
        )
    print_recommend_report(report, args)
    if report["copy_line"] is None:
        logger.error(NO_ENGINE_PASSED_MESSAGE.format(video=video))
        return 1
    return 0


def _recommend_error(code: str, message: str, hint: str, args: argparse.Namespace) -> int:
    if args.axi:
        print_axi_error(code, message, hint, args.json)
    else:
        logger.error(message)
    return 1


# ----------------------------------------------------------------------
# CLI Interface
# ----------------------------------------------------------------------

_TOON_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_TOON_NUMBER = re.compile(r"^[+-]?[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?$", re.IGNORECASE)


def _toon_quote(value: str) -> str:
    escaped = []
    for char in value:
        if 0xD800 <= ord(char) <= 0xDFFF:
            raise ValueError("TOON cannot encode an unpaired surrogate")
        escaped.append({
            "\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t",
        }.get(char, f"\\u{ord(char):04x}" if ord(char) < 0x20 else char))
    return '"' + "".join(escaped) + '"'


def _toon_key(value: str) -> str:
    return value if _TOON_KEY.fullmatch(value) else _toon_quote(value)


def _toon_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return "null"
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    text = str(value)
    if (
        not text
        or text != text.strip(" \t")
        or text in ("true", "false", "null")
        or _TOON_NUMBER.fullmatch(text)
        or any(char in text for char in ':",\\[]{}')
        or any(ord(char) < 0x20 for char in text)
        or text.startswith(("-", "#"))
    ):
        return _toon_quote(text)
    return text


def _toon_tabular(value: List[Any]) -> bool:
    return bool(value) and all(isinstance(row, dict) and row for row in value) and all(
        set(row) == set(value[0]) and all(not isinstance(cell, (dict, list)) for cell in row.values())
        for row in value
    )


def _toon_field(key: str, value: Any, depth: int, list_item: bool = False) -> List[str]:
    indent = "  " * depth
    prefix = indent + "- " if list_item else indent
    child_depth = depth + 2 if list_item else depth + 1
    encoded_key = _toon_key(key)
    if isinstance(value, dict):
        lines = [f"{prefix}{encoded_key}:"]
        for child_key, child in value.items():
            lines.extend(_toon_field(child_key, child, child_depth))
        return lines
    if isinstance(value, list):
        if not value:
            return [f"{prefix}{encoded_key}: []"]
        if all(not isinstance(item, (dict, list)) for item in value):
            cells = ",".join(_toon_scalar(item) for item in value)
            return [f"{prefix}{encoded_key}[{len(value)}]: {cells}"]
        if _toon_tabular(value):
            fields = list(value[0])
            header = ",".join(_toon_key(field) for field in fields)
            lines = [f"{prefix}{encoded_key}[{len(value)}]{{{header}}}:"]
            for row in value:
                cells = ",".join(_toon_scalar(row[field]) for field in fields)
                lines.append("  " * child_depth + cells)
            return lines
        lines = [f"{prefix}{encoded_key}[{len(value)}]:"]
        for item in value:
            if isinstance(item, dict):
                if not item:
                    lines.append("  " * child_depth + "-")
                    continue
                first, *rest = item.items()
                lines.extend(_toon_field(first[0], first[1], child_depth, list_item=True))
                for child_key, child in rest:
                    lines.extend(_toon_field(child_key, child, child_depth + 1))
            elif isinstance(item, list):
                raise ValueError("The CLI TOON schema does not contain nested arrays")
            else:
                lines.append("  " * child_depth + "- " + _toon_scalar(item))
        return lines
    return [f"{prefix}{encoded_key}: {_toon_scalar(value)}"]


def encode_toon(value: Dict[str, Any]) -> str:
    """Encode the CLI's JSON-compatible result as TOON specification 4.4."""
    lines: List[str] = []
    for key, child in value.items():
        lines.extend(_toon_field(key, child, 0))
    return "\n".join(lines)


def print_axi_document(document: Dict[str, Any], json_output: bool, min_output: bool = False) -> None:
    if min_output and "error" not in document:
        if not document["files"]:
            print("No output files written.")
        for output in document["files"]:
            print(output["path"])
    elif json_output:
        print(json.dumps(document, ensure_ascii=False, indent=2))
    else:
        print(encode_toon(document))


def print_axi_error(code: str, message: str, hint: str, json_output: bool = False) -> None:
    print_axi_document(
        {"error": {"code": code, "message": message, "hint": hint}},
        json_output,
    )


class _ArgumentParser(argparse.ArgumentParser):
    axi_mode = False
    axi_json = False

    def error(self, message: str) -> None:
        unknown = re.search(r"unrecognized arguments: (.+)", message)
        if unknown:
            flags = [option for action in self._actions for option in action.option_strings]
            candidates = []
            try:
                tokens = shlex.split(unknown.group(1))
            except ValueError:
                # Preserve argparse's structured usage error even for unmatched shell quotes.
                tokens = unknown.group(1).split()
            if "--" in tokens:
                # Everything after -- is a path, never a flag
                tokens = tokens[:tokens.index("--")]
            for token in tokens:
                if token.startswith("-"):
                    candidates.extend(
                        match for match in difflib.get_close_matches(token, flags, n=2, cutoff=0.75)
                        if match != token
                    )
            if candidates:
                message += f". Did you mean {', '.join(dict.fromkeys(candidates))}?"
        if self.axi_mode:
            print_axi_error("usage", message, f"Example: {' '.join(command_prefix(self.prog))} VIDEO --language en", self.axi_json)
            self.exit(2)
        super().error(message)


class _AXIModeAction(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, True)
        parser.axi_mode = True


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Shows defaults in --help, except for secrets read from the environment."""

    SECRET_DESTS = set(SECRET_TEMPLATES)

    def _get_help_string(self, action: argparse.Action) -> str:
        if action.dest in self.SECRET_DESTS:
            return action.help or ""
        return super()._get_help_string(action)

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        # Keep the line breaks of the description and the examples epilog
        fill = super()._fill_text
        # Indented lines are examples and stay as written
        return "\n".join(
            indent + line if line.startswith(" ") else fill(line, width, indent) if line.strip() else ""
            for line in text.splitlines()
        )


def build_parser(prog: Optional[str] = None) -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog=prog or program_name(),
        description=(
            "Extract audio from video files and generate accurate SRT/VTT subtitle files "
            "using local Whisper inference (faster-whisper)."
        ),
        epilog=(
            "examples:\n"
            "  video-subtitles lecture.mp4 --language en   write lecture.srt next to the video\n"
            "  video-subtitles lecture.srt --check         find problems in existing subtitles\n"
            "  video-subtitles lecture.mp4 --axi --json    print the result as JSON for an agent"
        ),
        formatter_class=_HelpFormatter,
        allow_abbrev=False,
    )

    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        help="Path to a video file or directory of videos (batch mode). "
             "With --check: one video (its subtitle files are found by name), one .srt/.vtt file, "
             "or a folder (each video in it is checked on its own). "
             "Optional with --show-engines, which needs no video; omitted with --recommend, which takes the video.",
    )
    parser.add_argument(
        "--engines-file",
        type=Path,
        default=None,
        help="Path to an engines YAML or JSON file that picks the transcription engine per language "
             "(see docs/engines.md). Looked up in order: this path, "
             f"${ENGINES_CONFIG_ENV}, then ~/.config/video-subtitles/engines.yaml|json, then built-in defaults.",
    )
    parser.add_argument(
        "--show-engines",
        action="store_true",
        default=False,
        help="Print the resolved transcription engine per language and where it came from, then exit. "
             "Needs no video, so INPUT may be omitted.",
    )
    parser.add_argument(
        "--version", "-V",
        action="store_true",
        default=False,
        help="Print the installed video-subtitles version, then exit.",
    )
    parser.add_argument(
        "--no-engine-fallback",
        action="store_true",
        default=False,
        help="Do not re-transcribe looping spans with the remaining engines in the language's list.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        default=False,
        help="Check existing subtitles instead of making them: report loops and timing problems "
             "in the subtitle files of PATH and compare a translation with its source (with "
             "--language and --translate-to, or --against), with no model call and no network. "
             "Writes nothing.",
    )
    parser.add_argument(
        "--recommend",
        type=Path,
        default=None,
        metavar="VIDEO",
        help="Try every engine in the engines file on a few sample clips of one video and rank them "
             "for its spoken language. Writes nothing.",
    )
    parser.add_argument(
        "--sample-clips",
        type=int,
        default=3,
        metavar="N",
        help="With --recommend: how many clips to take, spread over the video's speech (1-10).",
    )
    parser.add_argument(
        "--sample-seconds",
        type=int,
        default=60,
        metavar="S",
        help="With --recommend: the length of each clip in seconds (10-300).",
    )
    parser.add_argument(
        "--engines",
        default=None,
        metavar="NAMES",
        help="With --recommend: the engines to compare, as comma-separated names from the engines file "
             "(default: every engine in it; at least 2).",
    )
    parser.add_argument(
        "--against",
        type=Path,
        default=None,
        metavar="TRANSLATED",
        help="With --check: the translated .srt/.vtt file of PATH, checked too and compared with "
             "PATH cue by cue.",
    )
    parser.add_argument(
        "--axi",
        action=_AXIModeAction,
        default=False,
        help="Agent eXperience Interface output: TOON on stdout, short progress on stderr. "
             "Enabled automatically when stdout is not a terminal.",
    )
    parser.add_argument(
        "--min",
        action=_AXIModeAction,
        default=False,
        help="In AXI generation mode: print only the output file paths, one per line.",
    )
    parser.add_argument(
        "--json",
        action=_AXIModeAction,
        default=False,
        help="In AXI mode: print the result as JSON instead of TOON. With --check: print the report "
             f"as JSON (stable schema, version {CHECK_JSON_VERSION}; see docs/check-report.md).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        default=False,
        help="With --check in AXI TOON output: list every finding of each file. By default TOON shows "
             f"the first {CHECK_TOON_FINDING_CAP} per file and says how many were left out.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Whisper model size ('tiny', 'base', 'small', 'medium', 'large-v3', etc.) or local path "
             "(default: 'medium' for local inference, 'large-v3' when --api-url is used).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device ('cuda', 'cpu', or 'auto' for auto-detection).",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default=None,
        help="Quantization compute type (e.g. 'float16', 'int8', 'float32'). Defaults to auto-selection with fallback.",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        default="srt",
        choices=["srt", "vtt", "both"],
        help="Subtitle output format.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=None,
        help="Directory to save generated subtitle and embedded video files (defaults to input video's directory).",
    )
    parser.add_argument(
        "--sub-lang-tag",
        type=str,
        default=None,
        help="Language code appended to subtitle filenames (e.g. 'en' produces 'video.en.srt'). "
             "Media servers such as Plex infer the subtitle language from the filename. Omit for no tag.",
    )
    parser.add_argument(
        "--embed",
        action="store_true",
        default=False,
        help="Soft-embed the generated subtitle track directly back into an output video container using FFmpeg copy.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Reprocess videos whose requested outputs already exist (by default those videos are refused, exit code 3). "
             "Also recreates subtitles when the video already carries a subtitle track in the run's language; "
             "with --embed the new video then drops all source subtitle tracks.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="ISO 639-1 language code of the audio (e.g. 'en', 'es', 'fr', 'de'). Auto-detects by default.",
    )
    parser.add_argument(
        "--max-line-len",
        type=int,
        default=42,
        help="Maximum characters per subtitle line.",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=2,
        help="Maximum lines per subtitle cue.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Beam size for decoding.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        default=False,
        help="Disable Silero VAD (silence filtering and ending subtitles when the voice stops).",
    )
    parser.add_argument(
        "--no-word-timestamps",
        action="store_true",
        default=False,
        help="Disable word-level timestamps.",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=None,
        help="URL of a remote OpenAI-compatible speech-to-text server (e.g. 'http://gpu-server:8000' or 'http://gpu-server:8000/v1'). "
             "If specified, offloads inference to the remote server instead of executing locally.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("VIDEO_SUBTITLES_API_KEY"),
        help="Bearer token for remote servers that require auth (e.g. OpenAI). "
             "Defaults to the VIDEO_SUBTITLES_API_KEY environment variable.",
    )
    parser.add_argument(
        "--fill-gaps",
        action="store_true",
        default=False,
        help="After the main pass, transcribe each 3s+ span with no subtitles again with Whisper, "
             "one short clip at a time and with VAD off. Recovers shouting and speech over loud music "
             "that VAD or Parakeet skip. Lines Whisper rates as noise or repeats are dropped.",
    )
    parser.add_argument(
        "--fill-gaps-url",
        type=str,
        default=None,
        help="Whisper server for --fill-gaps (defaults to --api-url, or the local model). "
             "Set it when --api-url points at a Parakeet server.",
    )
    parser.add_argument(
        "--fill-gaps-model",
        type=str,
        default="large-v3",
        help="Whisper model name sent to the --fill-gaps server.",
    )
    parser.add_argument(
        "--api-timeout",
        type=float,
        default=600.0,
        help="Timeout in seconds for remote API inference requests and FFmpeg tasks.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="transcribe",
        choices=["transcribe", "translate"],
        help="Task to perform: 'transcribe' (speech-to-text in original language) or 'translate' "
             "(translates foreign speech to English subtitles).",
    )
    parser.add_argument(
        "--translate-to",
        type=str,
        default=None,
        help="Two-pass mode: transcribe in the original language, then translate the subtitle text "
             "to this language (e.g. 'en') with a text LLM. Writes '<name>.<source>.srt' and "
             "'<name>.<target>.srt'. Needs --llm-url and --llm-model.",
    )
    parser.add_argument(
        "--from-subs",
        type=str,
        default=None,
        metavar="auto|LANGS",
        help="With --translate-to: translate existing '<name>.<lang>.srt' or '.vtt' subtitles instead of "
             "transcribing. 'auto' uses the spoken language's subtitles first, then any other language; "
             "or list languages to try, e.g. 'sv,da'. A video with none fails; it is never transcribed.",
    )
    parser.add_argument(
        "--llm-url",
        type=str,
        default=os.environ.get("VIDEO_SUBTITLES_LLM_URL"),
        help="URL of an OpenAI-compatible chat API for --translate-to and the --recommend tie-break "
             "(e.g. 'http://litellm:4000'). "
             "Defaults to the VIDEO_SUBTITLES_LLM_URL environment variable.",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=os.environ.get("VIDEO_SUBTITLES_LLM_MODEL"),
        help="Model name for --translate-to and the --recommend tie-break. Defaults to the VIDEO_SUBTITLES_LLM_MODEL environment variable.",
    )
    parser.add_argument(
        "--llm-api-key",
        type=str,
        default=os.environ.get("VIDEO_SUBTITLES_LLM_API_KEY"),
        help="Bearer token for the chat API. Defaults to the VIDEO_SUBTITLES_LLM_API_KEY environment variable.",
    )
    parser.add_argument(
        "--skip-lang-check",
        action="store_true",
        default=False,
        help="Two-pass mode: do not check the language of the source subtitles before translation. "
             "By default, translation stops when too many source cues are in another language "
             "(Parakeet can drift, for example from Spanish into English). Cues marked as lyrics "
             "(with a note sign) are never counted.",
    )
    parser.add_argument(
        "--lang-check-threshold",
        type=float,
        default=LANG_CHECK_THRESHOLD,
        help="Two-pass mode: the share (0-1) of scored source cues in another language above which "
             "translation stops.",
    )
    parser.add_argument(
        "--skip-hole-repair",
        action="store_true",
        default=False,
        help="Do not look for speech with no caption. By default, speech the voice detector finds with "
             "no caption is transcribed again (a caption that ended too early is lengthened instead), "
             "and so is every long stretch with no caption and every gap inside music (see "
             "--min-music-gap); text found in a long stretch or in music is marked as lyrics (with note "
             "signs). Holes still empty are listed in '<subtitle name>.holes.txt'.",
    )
    parser.add_argument(
        "--min-hole",
        type=float,
        default=HOLE_MIN_SECONDS,
        help="Shortest stretch of speech with no caption, in seconds, that counts as a hole.",
    )
    parser.add_argument(
        "--min-gap",
        type=float,
        default=LONG_GAP_SECONDS,
        help="Shortest stretch with no caption at all, in seconds, that is transcribed again whatever "
             "the voice detector says (songs: singing is often not detected as speech).",
    )
    parser.add_argument(
        "--min-music-gap",
        type=float,
        default=MUSIC_GAP_SECONDS,
        help="Shortest stretch with no caption inside music, in seconds, that is transcribed again "
             "(the voice detector misses singing). Text found there is marked as lyrics; music with "
             "no words at all gets one '♪ instrumental music ♪' caption.",
    )
    parser.add_argument(
        "--repair-only",
        action="store_true",
        default=False,
        help="Two-pass mode: repair the caption holes in an existing source and translated pair "
             "(needs --language) without transcribing or translating the whole file again. Only "
             "the new cues are translated; every other translated cue is kept as it is.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        default=False,
        help="Enable debug-level logging.",
    )

    return parser


def option_actions(parser: argparse.ArgumentParser) -> List[argparse.Action]:
    """The parser actions that have command-line option strings."""
    return [action for action in parser._actions if action.option_strings]


PUBLIC_FLAG_TABLE = {action.dest: action for action in option_actions(build_parser())}


def _stdout_is_terminal() -> bool:
    return sys.stdout.isatty()


def installed_version() -> str:
    """The installed package version, or "unknown" when run from an uninstalled source file."""
    import importlib.metadata
    try:
        return importlib.metadata.version("video-subtitles")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def home_bin(prog: str) -> str:
    """Where this program runs from: an absolute path with the home folder shown as ~."""
    argv0 = sys.argv[0] if sys.argv else prog
    if not run_as_script() and Path(argv0).name != CONSOLE_SCRIPT:
        # Embedded or run through another tool (python -m pytest): name the console script
        argv0 = CONSOLE_SCRIPT
    path = os.path.abspath(shutil.which(argv0) or argv0)
    home = str(Path.home())
    if path == home or path.startswith(home + os.sep):
        path = "~" + path[len(home):]
    return path


def home_document(prog: str, description: str) -> Dict[str, Any]:
    """The no-argument home view: static and read-only, the same commands as skills/video-subtitles/SKILL.md."""
    command = " ".join(command_prefix(prog))
    return {
        "bin": home_bin(prog),
        "description": description,
        "next_commands": [
            f"{command} VIDEO",
            f"{command} SUBTITLE --check",
            f"{command} --help",
        ],
    }


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv in (["--version"], ["-V"]):
        # Before the parser is built and before any dependency loads
        print(installed_version())
        return 0
    parser = build_parser(prog)
    terminal = _stdout_is_terminal()
    output = os.environ.get(OUTPUT_ENV, "auto")
    option_argv = raw_argv[:raw_argv.index("--")] if "--" in raw_argv else raw_argv
    parser.axi_mode = (
        output == "axi"
        or (output != "human" and not terminal)
        or any(flag in option_argv for flag in ("--axi", "--json", "--min"))
    )
    parser.axi_json = "--json" in option_argv
    args = parser.parse_args(raw_argv)
    if args.version:
        print(installed_version())
        return 0
    if output not in OUTPUT_MODES:
        message = f"invalid {OUTPUT_ENV} value {output!r}"
        hint = f"Set {OUTPUT_ENV} to one of: {', '.join(OUTPUT_MODES)}."
        if parser.axi_mode:
            print_axi_error("usage", message, hint, parser.axi_json)
        else:
            print(f"{parser.prog}: error: {message}\n{hint}", file=sys.stderr)
        return EXIT_USAGE
    explicit_axi = args.axi
    args.axi = parser.axi_mode or args.json or args.min

    logger.setLevel(logging.DEBUG if args.verbose else logging.WARNING if args.axi else logging.INFO)
    if args.axi and not args.verbose:
        # --verbose keeps the dependencies' diagnostics on stderr
        logging.getLogger().setLevel(logging.WARNING)
        for handler in logging.getLogger().handlers:
            handler.setLevel(logging.WARNING)

    if args.min and args.json:
        parser.error("--min and --json are different output formats; use only one.")
    if not raw_argv and args.input is None:
        home = home_document(parser.prog, parser.description)
        if args.axi:
            print_axi_document(home, args.json)
        else:
            print(f"{home['bin']}: {home['description']}")
            print("Next:")
            for command in home["next_commands"]:
                print(f"  {command}")
        return 0
    if args.show_engines:
        if args.check:
            parser.error("--check and --show-engines cannot be combined.")
        if args.recommend is not None:
            parser.error("--recommend cannot be combined with --show-engines.")
        if args.engines is not None:
            parser.error("--engines works only with --recommend.")
        refused_flags = [flag for flag, given in (("--axi", explicit_axi), ("--json", args.json), ("--min", args.min)) if given]
        if refused_flags:
            parser.error(f"--show-engines has no AXI schema; remove {', '.join(refused_flags)}.")
        try:
            config = resolve_engines_config(str(args.engines_file) if args.engines_file else None)
        except EnginesError as e:
            print(f"{parser.prog}: error: {e}", file=sys.stderr)
            return EXIT_USAGE
        print(describe_engines(config))
        return 0
    if args.input is None and args.recommend is None:
        parser.error("the following arguments are required: input")

    for name, value in (
        ("--max-line-len", args.max_line_len),
        ("--max-lines", args.max_lines),
        ("--beam-size", args.beam_size),
    ):
        if value < 1:
            parser.error(f"{name} must be at least 1 (got {value}).")
    if not math.isfinite(args.api_timeout) or args.api_timeout <= 0:
        parser.error(f"--api-timeout must be a finite number greater than 0 (got {args.api_timeout}).")
    if not math.isfinite(args.temperature) or not 0.0 <= args.temperature <= 1.0:
        parser.error(f"--temperature must be between 0 and 1 (got {args.temperature}).")
    if args.full and (not args.check or args.json or not args.axi):
        parser.error(
            "--full applies to --check output in AXI TOON; the human report and --json always list every finding."
        )
    if not 0.0 <= args.lang_check_threshold <= 1.0:
        parser.error(f"--lang-check-threshold must be between 0 and 1 (got {args.lang_check_threshold}).")
    for name, value in (("--min-hole", args.min_hole), ("--min-gap", args.min_gap),
                        ("--min-music-gap", args.min_music_gap)):
        if not value > 0:
            parser.error(f"{name} must be greater than 0 (got {value}).")
    if args.recommend is not None:
        return run_recommend(parser, args, raw_argv)
    if args.check:
        return run_check(parser, args, raw_argv)
    if args.against is not None:
        parser.error("--against works only with --check.")
    if {"sample_clips", "sample_seconds"} & supplied_options(raw_argv):
        parser.error("--sample-clips and --sample-seconds work only with --recommend.")
    if args.engines is not None:
        parser.error("--engines works only with --recommend.")
    from_subs_languages: Optional[List[str]] = None
    if args.from_subs is not None:
        if not args.translate_to:
            parser.error("--from-subs works only with --translate-to.")
        if args.repair_only:
            parser.error("--from-subs cannot be combined with --repair-only.")
        if args.task == "translate":
            parser.error("--from-subs cannot be combined with --task translate.")
        try:
            from_subs_languages = parse_from_subs(args.from_subs)
        except ValueError as e:
            parser.error(f"--from-subs: {e}.")
    if args.repair_only:
        if not args.translate_to or not args.language:
            parser.error("--repair-only works on an existing pair: it needs --translate-to and --language.")
        if args.overwrite or args.skip_hole_repair or args.embed:
            parser.error("--repair-only cannot be combined with --overwrite, --skip-hole-repair or --embed.")

    target_lang: Optional[str] = None
    source_lang_arg = normalize_language_code(args.language) if args.language else None
    if args.translate_to:
        target_lang = normalize_language_code(args.translate_to)
        if target_lang not in WHISPER_LANGUAGES:
            parser.error(f"--translate-to: unknown language '{args.translate_to}'.")
        if args.task == "translate":
            parser.error("--translate-to and --task translate are two ways to translate. Use only one.")
        if args.sub_lang_tag:
            parser.error("--translate-to sets the file language tags itself. Do not use --sub-lang-tag with it.")
        if not args.llm_url or not args.llm_model:
            parser.error("--translate-to needs --llm-url and --llm-model (or VIDEO_SUBTITLES_LLM_URL / _MODEL).")

    if args.engines_file and (args.model is not None or args.api_url):
        logger.warning("Ignoring --engines-file because --model or --api-url selects the engine.")
    engine_runtime = None
    if args.task == "translate":
        logger.warning("Ignoring the engines file for --task translate; using the command-line engine.")
    elif args.model is None and not args.api_url:
        try:
            engines_config = resolve_engines_config(
                str(args.engines_file) if args.engines_file else None
            )
        except EnginesError as e:
            if args.axi:
                print_axi_error("usage", str(e), "Fix --engines-file or remove it to use the built-in defaults.", args.json)
            else:
                print(f"{parser.prog}: error: {e}", file=sys.stderr)
            return EXIT_USAGE
        if engines_config is not BUILTIN_ENGINES_CONFIG:
            engine_runtime = EngineRuntime(
                engines_config,
                device=None if args.device == "auto" else args.device,
                compute_type=args.compute_type,
                api_timeout=args.api_timeout,
            )

    def runtime_error(code: str, message: str, hint: str, status: int = 1) -> int:
        if args.axi:
            print_axi_error(code, message, hint, args.json)
        else:
            logger.error(message)
        return status

    # 1. System prerequisites check
    try:
        ensure_ffmpeg()
    except RuntimeError as e:
        return runtime_error("ffmpeg_unavailable", str(e), "Install FFmpeg and ensure it is on PATH.")

    # 2. Discover video targets; a subfolder that cannot be listed is skipped, reported and fails the run
    unreadable_folders: List[Tuple[Path, OSError]] = []
    try:
        video_files = discover_video_files(args.input, unreadable_folders)
    except FileNotFoundError as e:
        return runtime_error("input_not_found", str(e), "Pass an existing video file or directory.", 2)
    except OSError as e:  # the input folder itself cannot be listed
        return runtime_error("input_unreadable", f"Cannot read '{args.input}': {e}", "Check the directory permissions.", 2)
    skipped_folders = [{"path": str(folder), "error": e.strerror or str(e)} for folder, e in unreadable_folders]
    for folder in skipped_folders:
        logger.warning(f"Skipping folder '{folder['path']}': cannot read it ({folder['error']}).")

    if not video_files and not skipped_folders:
        return runtime_error(
            "no_videos_found",
            f"No compatible video files found at '{args.input}'. "
            f"Supported extensions: {', '.join(sorted(VIDEO_EXTENSIONS))}",
            "Pass a video file or a directory containing a supported video.",
            2,
        )

    logger.info(f"Discovered {len(video_files)} video file(s) to process.")

    subtitle_formats = ["srt", "vtt"] if args.output_format == "both" else [args.output_format]

    # In two-pass mode the final files carry the target language tag
    output_tag = target_lang or args.sub_lang_tag

    def subtitle_paths(video_path: Path, tag: Optional[str]) -> dict[str, Path]:
        return planned_subtitle_paths(
            video_path, args.output_format, output_dir_for(video_path, args.input, args.output_dir), tag
        )

    def planned_outputs(video_path: Path) -> Tuple[dict[str, Path], Optional[Path]]:
        target_dir = output_dir_for(video_path, args.input, args.output_dir) or video_path.parent
        sub_paths = subtitle_paths(video_path, output_tag)
        embed_path = None
        if args.embed and video_path.suffix.lower() in EMBED_SUBTITLE_CODECS:
            embed_path = target_dir / f"{video_path.stem}_subtitled{video_path.suffix}"
        return sub_paths, embed_path

    # Snapshot existing outputs before the run, so files written during this run
    # (e.g. by a same-named video) are not mistaken for earlier results
    pre_existing: set[Path] = set()
    for vp in video_files:
        vp_subs, vp_embed = planned_outputs(vp)
        source_subs = subtitle_paths(vp, source_lang_arg).values() if target_lang and source_lang_arg else []
        pre_existing.update(
            path
            for path in [*vp_subs.values(), *source_subs, vp_embed]
            if path is not None and path.exists()
        )

    outputs_by_name: dict[Tuple[Path, str], List[str]] = {}
    for vp in video_files:
        out_dir = output_dir_for(vp, args.input, args.output_dir) or vp.parent
        outputs_by_name.setdefault((out_dir, vp.stem), []).append(vp.name)
    for (out_dir, stem), names in outputs_by_name.items():
        if len(names) > 1:
            message = f"{', '.join(names)} share the output name '{stem}' in '{out_dir}'. Rename one of the inputs."
            if args.axi:
                print_axi_error("output_collision", message, "Give each video a unique output name.", args.json)
            else:
                print(f"{parser.prog}: error: {message}", file=sys.stderr)
            return EXIT_USAGE

    successful_count = 0
    skipped_count = 0
    refused: List[Tuple[Path, List[str]]] = []
    refusal_messages: List[str] = []
    failures: List[str] = []
    guard_lang = args.sub_lang_tag or args.language or "the spoken language"
    known_lang = target_lang or ("en" if args.task == "translate" else source_lang_arg)

    # Refuse or skip completed work before any model load or network health check.
    pending_videos = []
    for video_path in video_files:
        sub_paths, embed_path = planned_outputs(video_path)
        if not args.overwrite and not args.embed and not args.repair_only:
            existing = [path for path in sub_paths.values() if path in pre_existing]
            if existing:
                for path in existing:
                    message = existing_subtitles_message(guard_lang, path)
                    refusal_messages.append(message)
                    if not args.axi:
                        print(message)
                refused.append((video_path, [str(path) for path in existing]))
                continue
        missing_formats = [fmt for fmt, path in sub_paths.items() if args.overwrite or path not in pre_existing]
        needs_embed = args.embed and (embed_path is None or args.overwrite or embed_path not in pre_existing)
        if not args.repair_only and not missing_formats and not needs_embed:
            logger.info(f"Skipping '{video_path.name}': outputs already exist (use --overwrite to reprocess).")
            skipped_count += 1
            continue
        tracks = [] if args.overwrite or args.repair_only else embedded_tracks_in_language(video_path, known_lang)
        if tracks:
            for number, index in tracks:
                message = embedded_track_message(known_lang, number, index, video_path)
                refusal_messages.append(message)
                if not args.axi:
                    print(message)
            refused.append(
                (video_path, [f"embedded {subtitle_track_label(number, index)}" for number, index in tracks])
            )
            continue
        pending_videos.append(video_path)
    video_files = pending_videos
    requested_count = len(refused) + skipped_count + len(video_files)

    # 3. Resolve the legacy engine; a config file initializes engines lazily per video
    if args.model is not None:
        model_size = args.model
    else:
        model_size = "large-v3" if args.api_url else "medium"

    model = None
    active_device: Optional[str] = None

    # A video whose subtitle files all exist (--embed reusing a sidecar) needs no speech-to-text
    # engine, no model load and no translation server check.
    needs_engine = args.repair_only or any(
        args.overwrite or path not in pre_existing
        for video_path in video_files
        for path in planned_outputs(video_path)[0].values()
    )
    # --from-subs never transcribes: no model or server is set up front, only a local model for
    # the 30-second spoken-language probe, loaded by the first video that needs it.
    if engine_runtime is None and video_files and needs_engine and args.from_subs is None:
        if args.api_url:
            logger.info(f"Connecting to remote Whisper server at '{args.api_url}'...")
            if not check_remote_api_health(args.api_url, api_key=args.api_key):
                return runtime_error(
                    "speech_to_text_unavailable",
                    f"Failed to connect to remote Whisper server at '{args.api_url}'. "
                    "Check the host and port, and start a speech-to-text server there that offers the OpenAI /v1/audio/transcriptions endpoint.",
                    "Check --api-url and that the speech-to-text server is running.",
                )
            logger.info(
                f"Successfully connected to remote Whisper server: {args.api_url} (model: {model_size})"
            )
        else:
            # Load local Whisper model once for batch efficiency
            try:
                model, active_device, active_compute = load_whisper_model(
                    model_size=model_size,
                    device=None if args.device == "auto" else args.device,
                    compute_type=args.compute_type,
                )
            except Exception as e:
                # AXI keeps the sanitized message; the terminal and --verbose also name the cause
                if args.verbose or not args.axi:
                    logger.error(f"Failed to load the Whisper model: {e}", exc_info=args.verbose)
                if not args.axi:
                    return 1
                return runtime_error(
                    "model_load_failed", "Failed to load the Whisper model.",
                    "Check --model, --device and --compute-type.",
                )

    if video_files and needs_engine and target_lang and not check_llm_api(args.llm_url, api_key=args.llm_api_key):
        return runtime_error(
            "translation_api_unavailable",
            f"Failed to reach the chat API at '{args.llm_url}' (GET /v1/models). "
            "Check --llm-url and --llm-api-key.",
            "Check --llm-url and --llm-api-key.",
        )

    # 4. Process each video file
    def transcribe(video_path: Path) -> TranscriptionResult:
        nonlocal model, active_device
        options = dict(
            video_path=video_path,
            api_url=args.api_url,
            task=args.task,
            language=args.language,
            vad_filter=not args.no_vad,
            word_timestamps=not args.no_word_timestamps,
            beam_size=args.beam_size,
            temperature=args.temperature,
            max_line_len=args.max_line_len,
            max_lines=args.max_lines,
            show_progress=not args.axi,
            remote_model=model_size,
            api_timeout=args.api_timeout,
            api_key=args.api_key,
            fill_gaps=args.fill_gaps,
            fill_gaps_url=args.fill_gaps_url,
            fill_gaps_model=args.fill_gaps_model,
            repair_holes=not args.skip_hole_repair,
            min_hole=args.min_hole,
            min_gap=args.min_gap,
            min_music_gap=args.min_music_gap,
        )
        if engine_runtime is not None:
            options["engine_runtime"] = engine_runtime
            if args.no_engine_fallback:
                options["fallback_engines"] = []
        try:
            return transcribe_video_file(model=model, **options)
        except Exception as e:
            current_engine = engine_runtime.current if engine_runtime is not None else None
            current_device = current_engine.device if current_engine is not None else active_device
            # Missing CUDA libraries and GPU out-of-memory errors only surface once inference starts.
            # Only inference errors qualify: other messages can contain the video path, which may
            # itself contain "cuda" (e.g. barracuda.mp4)
            if (
                current_device != "cuda"
                or not isinstance(e, InferenceError)
                or not re.search(r"cuda|cublas|cudnn", str(e), re.IGNORECASE)
            ):
                raise
            logger.warning(
                f"CUDA failed during transcription ({e}). Reloading the model on CPU for the rest "
                "of this run. CPU inference is much slower."
            )
            if current_engine is not None:
                engine_runtime.reload_current_on_cpu()
                retry_options = dict(
                    options,
                    api_url=None,
                    api_key=None,
                    language=engine_runtime.current_language,
                    remote_model=current_engine.model_size,
                )
                retry_options.pop("engine_runtime")
                return transcribe_video_file(model=current_engine.model, **retry_options)
            model, active_device, _ = load_whisper_model(model_size=model_size, device="cpu")
            return transcribe_video_file(model=model, **options)

    def report_holes(video_path: Path, tag: Optional[str], holes: Sequence[CaptionHole]) -> None:
        """Writes the sidecar report of still-empty holes next to the subtitles it describes."""
        if args.skip_hole_repair:
            return
        path = next(iter(subtitle_paths(video_path, tag).values()))
        write_hole_report(path.with_name(f"{path.stem}.holes.txt"), holes)

    def repair_existing(
        video_path: Path, cues: List[SubtitleCue], language: str
    ) -> Tuple[List[SubtitleCue], List[CaptionHole]]:
        """Repairs the holes in cues read from a file, with the video's audio and the main run's backend."""
        with extract_audio_track(video_path, timeout=args.api_timeout) as wav_path:
            regions = None if args.no_vad else detect_speech_regions(wav_path)
            slice_model = model
            slice_url = args.fill_gaps_url or args.api_url
            slice_model_size = model_size
            slice_api_key = args.api_key
            if engine_runtime is not None:
                engine, _ = engine_runtime.select(wav_path, language)
                slice_model = engine.model
                slice_url = args.fill_gaps_url or engine.api_url
                slice_model_size = engine.model_size
                slice_api_key = args.api_key if args.fill_gaps_url else engine.api_key
            transcribe_slice = make_slice_transcriber(
                wav_path, model=None if slice_url else slice_model, api_url=slice_url,
                remote_model=args.fill_gaps_model if args.fill_gaps_url else slice_model_size,
                language=language, api_key=slice_api_key, timeout=args.api_timeout,
            )
            music_spans = find_music_spans_or_warn(wav_path)
            repaired, holes = repair_caption_holes(
                cues, _wav_duration(wav_path), regions, transcribe_slice, language=language,
                min_hole=args.min_hole, min_gap=args.min_gap,
                max_line_len=args.max_line_len, max_lines=args.max_lines,
                music_spans=music_spans, min_music_gap=args.min_music_gap,
                singing_spans=find_singing_spans_or_warn(wav_path) if music_spans is not None else None,
            )
        log_holes(holes, video_path.name)
        return repaired, holes

    axi_files: List[Dict[str, Any]] = []

    def axi_engine() -> str:
        # No engine runs with --from-subs (owner decision 2026-12-14)
        if args.from_subs is not None:
            return "from-subs"
        return engine_runtime.current.spec.name if engine_runtime is not None and engine_runtime.current else model_size

    def record_axi_outputs(result: TranscriptionResult, exported: dict[str, Path]) -> None:
        if not args.axi:
            return
        engine = axi_engine()
        for path in exported.values():
            axi_files.append({
                "path": str(path),
                "language": result.language,
                "cues": len(result.cues),
                "duration": round(result.duration, 3),
                "engine": engine,
            })

    def write_cues(video_path: Path, tag: str, cues: List[SubtitleCue]) -> None:
        result = TranscriptionResult(video_path, tag, 1.0, 0.0, cues)
        for fmt in subtitle_formats:
            exported = export_subtitles(
                result=result, output_format=fmt, output_dir=output_dir_for(video_path, args.input, args.output_dir), lang_tag=tag
            )
            record_axi_outputs(result, exported)

    def repair_pair(video_path: Path) -> None:
        """--repair-only: repairs the source file's holes and translates only the new cues into the target file."""
        source_paths = list(subtitle_paths(video_path, source_lang_arg).values())
        target_paths = list(subtitle_paths(video_path, target_lang).values())
        missing = [p.name for p in source_paths + target_paths if not p.exists()]
        if missing:
            raise RuntimeError(
                f"--repair-only needs the existing source and translated subtitles; missing {', '.join(missing)}."
            )
        source = parse_subtitle_file(source_paths[0])
        target = parse_subtitle_file(target_paths[0])
        if len(source) != len(target) or any(
            abs(s.start - t.start) > 0.002 or abs(s.end - t.end) > 0.002 for s, t in zip(source, target)
        ):
            raise RuntimeError(
                f"'{source_paths[0].name}' and '{target_paths[0].name}' do not have the same timecodes, so "
                "new cues cannot be merged by time. Use --overwrite to make both files again."
            )
        old = {id(cue): i for i, cue in enumerate(source)}
        repaired, holes = repair_existing(video_path, source, source_lang_arg)
        report_holes(video_path, source_lang_arg, holes)
        if not any(h.status in REPAIRED_STATUSES for h in holes):
            logger.info(f"No caption holes repaired in '{video_path.name}'. The subtitle files are unchanged.")
            return
        # Existing translations keep their text; an extended cue takes its new end from the source
        lines = translate_new_cues(
            repaired,
            [target[old[id(cue)]].lines if id(cue) in old else None for cue in repaired],
            source_lang_arg, target_lang,
            llm_url=args.llm_url, llm_model=args.llm_model, llm_api_key=args.llm_api_key,
            timeout=args.api_timeout, max_line_len=args.max_line_len, max_lines=args.max_lines,
        )
        translated = [SubtitleCue(cue.index, cue.start, cue.end, text) for cue, text in zip(repaired, lines)]
        write_cues(video_path, source_lang_arg, repaired)
        write_cues(video_path, target_lang, translated)

    probe_model_failed = False

    def probe_model() -> Any:
        """A local Whisper model for spoken_language's 30-second probe, loaded on first use only."""
        nonlocal model, active_device, probe_model_failed
        if probe_model_failed:
            raise RuntimeError("the Whisper model could not be loaded")
        if engine_runtime is not None:
            return engine_runtime._load(engine_runtime.config.default[0]).model
        if model is None:
            try:
                model, active_device, _ = load_whisper_model(
                    model_size=model_size,
                    device=None if args.device == "auto" else args.device,
                    compute_type=args.compute_type,
                )
            except Exception:
                probe_model_failed = True
                raise
        return model

    # The probe runs only when a local model is available to the run: not with --api-url alone
    # or an engines config whose default engine is remote
    if engine_runtime is not None:
        default_names = engine_runtime.config.default
        local_probe = bool(default_names) and engine_runtime.config.engines[default_names[0]].type == "local"
    else:
        local_probe = not args.api_url

    def source_tracks(video_path: Path) -> List[Tuple[str, int, Dict[str, Any]]]:
        """--from-subs: (language, track number, stream) of each tagged subtitle track, in track order."""
        try:
            streams = probe_subtitle_streams(video_path)
        except RuntimeError as e:
            logger.warning(
                f"Could not read the subtitle tracks of '{video_path.name}' ({e}); using subtitle files only."
            )
            return []
        tracks = []
        for number, stream in enumerate(streams, start=1):
            tags = stream.get("tags")
            lang = subtitle_track_language(tags if isinstance(tags, dict) else {})
            if lang is None:
                logger.info(
                    f"'{video_path.name}': untagged subtitle {subtitle_track_label(number, stream.get('index'))}; "
                    "not used as a source."
                )
            elif lang != target_lang:  # target-language subtitles are never a source
                tracks.append((lang, number, stream))
        return tracks

    def track_cues(video_path: Path, lang: str, number: int, stream: Dict[str, Any]) -> Optional[List[SubtitleCue]]:
        """The cues of one candidate track, or None (logged) when it cannot be used as a text source."""
        codec = str(stream.get("codec_name") or "unknown")
        label = subtitle_track_label(number, stream.get("index"))
        if codec in IMAGE_SUBTITLE_CODECS:
            logger.info(image_track_message(lang, number, stream.get("index"), codec))
            return None
        if codec not in TEXT_SUBTITLE_CODECS:
            logger.info(
                f'the "{lang}" subtitle {label} has codec {codec}, which is not a text subtitle codec; '
                "not used as a source."
            )
            return None
        if not isinstance(stream.get("index"), int):
            logger.info(f'the "{lang}" subtitle {label}; not used as a source.')
            return None
        try:
            return extract_subtitle_track(video_path, stream["index"])
        except (RuntimeError, ValueError, OSError) as e:
            # ffmpeg failing, an extracted file that cannot be parsed or read: never fails the video
            logger.warning(
                f"Could not extract the \"{lang}\" subtitle {label} from '{video_path.name}' ({e}); "
                "trying the next candidate."
            )
            return None

    def source_subtitles(video_path: Path) -> Tuple[str, List[SubtitleCue]]:
        """
        --from-subs: for each candidate language, its sidecars first, then its embedded text tracks;
        the first one with cue text is used.
        """
        spoken, _ = spoken_language(video_path, args.language, model_loader=probe_model if local_probe else None)
        folders = [video_path.parent]
        out_dir = output_dir_for(video_path, args.input, args.output_dir)
        if out_dir is not None and out_dir.resolve() != video_path.parent.resolve():
            folders.append(out_dir)
        found = find_source_sidecars(video_path, folders)
        found.pop(target_lang, None)  # target-language subtitles are never a source
        tracks = source_tracks(video_path)
        # The spoken language comes first: always with auto, and with a list only when it is listed
        listed = from_subs_languages is None or spoken in from_subs_languages
        candidates = [spoken] if spoken and spoken != target_lang and listed else []
        if from_subs_languages is None:
            # auto: every other language found, by the name of its first file, then each other
            # language of a text track, in track order
            others = sorted((paths[0].name, lang) for lang, paths in found.items() if lang not in candidates)
            candidates += [lang for _, lang in others]
            for lang, _, stream in tracks:
                if lang not in candidates and stream.get("codec_name") in TEXT_SUBTITLE_CODECS:
                    candidates.append(lang)
        else:
            candidates += [lang for lang in from_subs_languages if lang not in candidates and lang != target_lang]
        for lang in candidates:
            for path in found.get(lang, []):
                try:
                    cues = read_source_subtitles(path)
                except (ValueError, OSError) as e:
                    # An unreadable or unparseable sidecar never fails the video
                    logger.warning(f"Could not read '{path.name}' ({type(e).__name__}); trying the next candidate.")
                    continue
                if not any(cue.lines for cue in cues):
                    logger.info(f"'{path.name}' has no subtitle text; not used as a source.")
                    continue
                warning = from_subs_warning(spoken, lang, path, listed)
                if warning:
                    logger.warning(warning)
                logger.info(f"Translating from existing subtitles '{path}' (no transcription).")
                return lang, cues
            for track_lang, number, stream in tracks:
                if track_lang != lang:
                    continue
                track_cues_found = track_cues(video_path, lang, number, stream)
                if track_cues_found is None:
                    continue
                label = subtitle_track_label(number, stream.get("index"))
                if not any(cue.lines for cue in track_cues_found):
                    logger.info(f'the "{lang}" subtitle {label} has no subtitle text; not used as a source.')
                    continue
                warning = from_subs_warning(spoken, lang, label, listed)
                if warning:
                    logger.warning(warning)
                logger.info(f"Translating from existing subtitles: {label} of '{video_path.name}' (no transcription).")
                return lang, track_cues_found
        raise RuntimeError(no_usable_subtitles_message(video_path, candidates, folders))

    def translate_video(video_path: Path, missing_formats: Sequence[str]) -> None:
        """Two-pass mode: source-language cues (reused or transcribed), loop and language gates, then LLM translation."""
        source_cues: Optional[List[SubtitleCue]] = None
        source_lang = source_lang_arg
        duration = 0.0
        if args.from_subs is not None:
            # Existing subtitles replace transcription and the reuse below; no hole repair without a transcript
            source_lang, source_cues = source_subtitles(video_path)
        elif source_lang and not args.overwrite:
            # Reuse an earlier source file, so a failed translation does not cost another Whisper pass
            existing = [p for p in subtitle_paths(video_path, source_lang).values() if p in pre_existing]
            if existing:
                logger.info(f"Reusing source subtitles '{existing[0].name}' (use --overwrite to transcribe again).")
                source_cues = parse_subtitle_file(existing[0])
                # Reused cues keep their original timing: repairing them only in memory would make
                # the translated pair disagree with the source file, which must not be overwritten.
                # Use --overwrite to transcribe and repair both sides, or --repair-only on a pair.
        if source_cues is None:
            result = transcribe(video_path)
            source_lang, source_cues, duration = result.language, result.cues, result.duration
            for fmt, path in subtitle_paths(video_path, source_lang).items():
                if args.overwrite or path not in pre_existing:
                    exported = export_subtitles(
                        result=result,
                        output_format=fmt,
                        output_dir=output_dir_for(video_path, args.input, args.output_dir),
                        lang_tag=source_lang,
                    )
                    record_axi_outputs(result, exported)
            report_holes(video_path, source_lang, result.holes)
        if source_lang == target_lang:
            logger.info(f"Source language is already '{target_lang}'. No translation needed.")
            return source_cues, duration

        runs = detect_repeated_cue_runs(source_cues, min_run=CHECK_LOOP_MIN_RUN)
        loops = [r for r in runs if r[1] - r[0] + 1 >= LOOP_GATE_MIN_RUN]
        if loops:
            # Short runs (3-9 cues) do not stop the file, but when it stops they help find the loops
            short = [r for r in runs if r[1] - r[0] + 1 < LOOP_GATE_MIN_RUN]
            if short:
                summary = "; ".join(
                    f"cues {start + 1}-{end + 1} ({end - start + 1}x '{text[:40]}')"
                    for start, end, text in short
                )
                logger.warning(
                    f"Short repeated-cue runs ({CHECK_LOOP_MIN_RUN}-{LOOP_GATE_MIN_RUN - 1} cues, "
                    f"possible loops): {summary}"
                )
            raise RuntimeError(loop_gate_error(loops, source_cues, source_lang))

        if not args.skip_lang_check:
            # A --from-subs source is checked against its own file's language, not --language
            expected = source_lang if args.from_subs is not None else source_lang_arg or source_lang
            drift = detect_language_drift(source_cues, expected)
            if not drift.supported:
                logger.warning(
                    f"Language check skipped: the detector cannot check '{expected}'. Translating anyway."
                )
            else:
                error = language_drift_error(drift, threshold=args.lang_check_threshold)
                if error:
                    raise RuntimeError(error)
                logger.info(
                    f"Language check passed: {drift.off_language} of {drift.scored} scored cues in another "
                    f"language ({drift.lyrics_skipped} lyrics cues not counted)."
                )

        translated = translate_cues(
            source_cues,
            source_lang=source_lang,
            target_lang=target_lang,
            llm_url=args.llm_url,
            llm_model=args.llm_model,
            llm_api_key=args.llm_api_key,
            timeout=args.api_timeout,
            max_line_len=args.max_line_len,
            max_lines=args.max_lines,
        )
        translated_result = TranscriptionResult(video_path, target_lang, 1.0, duration, translated)
        for fmt in missing_formats:
            exported = export_subtitles(
                result=translated_result,
                output_format=fmt,
                output_dir=output_dir_for(video_path, args.input, args.output_dir),
                lang_tag=target_lang,
            )
            record_axi_outputs(translated_result, exported)
        return translated, duration

    # The language of the subtitles this run makes is known before transcription where possible.
    start_time = time.time()

    for idx, video_path in enumerate(video_files, start=1):
        action_name = "Translating" if args.task == "translate" else "Transcribing"
        if args.axi:
            print(f"[{idx}/{len(video_files)}] {video_path.name}", file=sys.stderr)
        else:
            logger.info(f"\n[{idx}/{len(video_files)}] {action_name} '{video_path.name}'...")
        sub_cues: List[SubtitleCue] = []
        sub_duration = 0.0
        try:
            if args.repair_only:
                repair_pair(video_path)
                successful_count += 1
                continue

            sub_paths, embed_path = planned_outputs(video_path)
            # Without --overwrite, only missing outputs are written so existing files (and hand edits) are kept
            missing_formats = [
                fmt for fmt, path in sub_paths.items() if args.overwrite or path not in pre_existing
            ]
            needs_embed = args.embed and (
                embed_path is None or args.overwrite or embed_path not in pre_existing
            )

            # The pre-loop filter already refused or skipped every video with nothing to write
            if missing_formats and target_lang:
                sub_language = target_lang
                sub_cues, sub_duration = translate_video(video_path, missing_formats)
            elif missing_formats:
                result = transcribe(video_path)
                for fmt in missing_formats:
                    exported = export_subtitles(
                        result=result,
                        output_format=fmt,
                        output_dir=output_dir_for(video_path, args.input, args.output_dir),
                        lang_tag=args.sub_lang_tag,
                    )
                    record_axi_outputs(result, exported)
                report_holes(video_path, args.sub_lang_tag, result.holes)
                sub_language = result.language
                sub_cues, sub_duration = result.cues, result.duration
            else:
                logger.info(f"Reusing existing subtitle file(s) for '{video_path.name}'.")
                if target_lang:
                    sub_language = target_lang
                else:
                    sub_language = "en" if args.task == "translate" else args.language
                if args.axi:
                    # Only to count cues for the report: a file the strict parser rejects (short-form
                    # WebVTT timings, not UTF-8) still embeds, as in human mode, and reports 0 cues
                    reused = sub_paths.get("srt") or sub_paths["vtt"]
                    try:
                        sub_cues = parse_subtitle_file(reused)
                    except ValueError as e:
                        logger.warning(f"Could not count the cues of '{reused.name}': {e}")

            kept = [path.name for fmt, path in sub_paths.items() if fmt not in missing_formats]
            if kept and missing_formats:
                logger.info(f"Kept existing {', '.join(kept)} (use --overwrite to regenerate).")

            if needs_embed:
                embedded_path = embed_subtitles_into_container(
                    video_path=video_path,
                    subtitle_path=sub_paths.get("srt") or sub_paths["vtt"],
                    output_path=embed_path,
                    language=sub_language,
                    timeout=args.api_timeout,
                )
                if args.axi and embedded_path is not None:
                    axi_files.append({
                        "path": str(embed_path), "language": sub_language or "und",
                        "cues": len(sub_cues), "duration": round(sub_duration, 3), "engine": axi_engine(),
                    })

            successful_count += 1
        except Exception as e:
            safe_error = engine_runtime.redact_error(e) if engine_runtime is not None else e
            message = f"Error processing '{video_path.name}': {safe_error}"
            if args.axi:
                detail = "The input or an output file could not be read or written." if isinstance(e, OSError) else str(safe_error)
                failures.append(f"Error processing '{video_path.name}': {detail}")
            else:
                logger.error(message, exc_info=args.verbose and safe_error is e)

    elapsed = time.time() - start_time
    failed_count = requested_count - successful_count - skipped_count - len(refused)
    if not args.axi:
        logger.info(
            f"\nDone! Successfully processed {successful_count}/{requested_count} file(s)"
            + (f", skipped {skipped_count} already done" if skipped_count else "")
            + (f", refused {len(refused)} with existing subtitles" if refused else "")
            + (f", skipped {len(skipped_folders)} unreadable folder(s)" if skipped_folders else "")
            + f" in {elapsed:.1f}s."
        )
    if refused and args.input.is_dir() and not args.axi:
        # Batch mode: one summary listing every refused video and file
        print(f"Refused {len(refused)} video(s) with existing subtitles (use --overwrite to recreate):")
        for video_path, paths in refused:
            for path in paths:
                print(f"  {video_path}: {path}")
    if skipped_folders and not args.axi:
        print(f"Skipped {len(skipped_folders)} folder(s) that cannot be read (check the permissions):")
        for folder in skipped_folders:
            print(f"  {folder['path']}: {folder['error']}")

    exit_code = 1 if failed_count or skipped_folders else EXIT_SUBTITLES_EXIST if refused else 0
    if args.axi:
        document: Dict[str, Any] = {
            "files": axi_files,
            "summary": {
                "videos": requested_count,
                "succeeded": successful_count,
                "skipped": skipped_count,
                "refused": len(refused),
                "failed": failed_count,
            },
        }
        if skipped_folders:
            document["skipped_folders"] = skipped_folders
        command = " ".join(command_prefix(parser.prog))
        if failed_count:
            document["error"] = {
                "code": "processing_failed",
                "message": "; ".join(failures),
                "hint": "Check the input and engine settings, then retry the failed video(s).",
            }
        elif skipped_folders:
            document["error"] = {
                "code": "folders_unreadable",
                "message": "; ".join(f"Cannot read folder '{f['path']}': {f['error']}" for f in skipped_folders),
                "hint": "Check the folder permissions, then rerun to process the videos in the skipped folders.",
            }
        elif refused:
            # The same run with --overwrite: every flag given is kept, a key only as its template
            rerun = retry_command({}, args, supplied_options(raw_argv), media=args.input, rerun=True)
            document["error"] = {
                "code": "subtitles_exist",
                "message": "; ".join(refusal_messages),
                "hint": f"To recreate the subtitles, run: {rerun['command']}",
            }
        else:
            written = [f["path"] for f in axi_files if Path(f["path"]).suffix.lower() in SUBTITLE_EXTENSIONS]
            if written:
                document["next"] = f"{command} {shlex.quote(written[0])} --check"
        print_axi_document(document, args.json, args.min)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
