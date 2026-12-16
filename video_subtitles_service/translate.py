"""
video_subtitles_service/translate.py - the translation step of POST /v1/subtitles.

When `translate_to` is set, the cues go through the CLI's two-pass translation
(`translate_cues`) on the request's credentials: the preset's chat model at
the same base URL and key as speech-to-text, 60 s per chat call. Translated
cues keep the original cue times.

Translation is best effort. A persistent TranslationError leaves the original
subtitles standing: the route still answers 200, with `translation_error` set
to a plain code and no translated fields. Same-language requests skip chat, and
language drift does the same with `translation_language_drift`. A spent, expired
or invalid demo code instead raises the route's fixed demo-code error. A chat call
that times out ends the translation at once (no retry, no split), so a stalled
provider costs one timeout, not one per retry.

translate_cues logs its warnings with the upstream reply in them, and repeated
cue text; while it runs for the service, those records are dropped.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from video_subtitles_service.credentials import Credentials, demo_code_error
from video_subtitles_service.errors import ERROR_MESSAGES
from video_subtitles_service.limits import LimitError
from video_subtitles import (
    WHISPER_LANGUAGES,
    SubtitleCue,
    TranslationError,
    TranslationTimeout,
    detect_language_drift,
    language_drift_error,
    logger as cli_logger,
    translate_cues,
)

CHAT_TIMEOUT = 60.0  # seconds per chat call
UNSUPPORTED_LANGUAGE_MESSAGE = ERROR_MESSAGES["unsupported_language"]
UNSUPPORTED_SOURCE_LANGUAGE_MESSAGE = ERROR_MESSAGES["unsupported_source_language"]

log = logging.getLogger("video_subtitles.service")
_quiet = threading.local()


class _QuietWhileTranslating(logging.Filter):
    """Drops the CLI logger's records in a thread that is translating for the service."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not getattr(_quiet, "on", False)


cli_logger.addFilter(_QuietWhileTranslating())


def target_language(value: Optional[str]) -> Optional[str]:
    """The `translate_to` field as a language code, None when empty; 400 when not a known code.

    Only a known code reaches the chat prompt, so the field cannot carry instructions.
    """
    code = (value or "").strip().lower()
    if not code:
        return None
    if code not in WHISPER_LANGUAGES:
        raise LimitError(400, "unsupported_language", UNSUPPORTED_LANGUAGE_MESSAGE)
    return code


def source_language(value: Optional[str]) -> Optional[str]:
    """The `language` field as a language code, None when empty; 400 when not a known code.

    Only a known code reaches the speech-to-text request.
    """
    code = (value or "").strip().lower()
    if not code:
        return None
    if code not in WHISPER_LANGUAGES:
        raise LimitError(400, "unsupported_language", UNSUPPORTED_SOURCE_LANGUAGE_MESSAGE)
    return code


@dataclass
class TranslationResult:
    cues: Optional[List[SubtitleCue]]  # None when translation failed or was skipped
    error: Optional[str]  # translation_failed, translation_timeout or translation_language_drift
    chat_calls: int
    seconds: float
    skipped: bool = False


def translate(cues: List[SubtitleCue], source_lang: str, target_lang: str,
              creds: Credentials) -> TranslationResult:
    clock = time.perf_counter()
    if source_lang == target_lang:
        return TranslationResult(None, None, 0, time.perf_counter() - clock, skipped=True)
    drift = detect_language_drift(cues, source_lang)
    if language_drift_error(drift):
        return TranslationResult(
            None, "translation_language_drift", 0, time.perf_counter() - clock, skipped=True,
        )
    stats: Dict[str, int] = {}
    translated: Optional[List[SubtitleCue]] = None
    error: Optional[str] = None
    _quiet.on = True
    try:
        translated = translate_cues(
            cues,
            source_lang,
            target_lang,
            llm_url=creds.base_url,
            llm_model=creds.chat_model,
            llm_api_key=creds.api_key,
            timeout=CHAT_TIMEOUT,
            stats=stats,
            retry_timeouts=False,
        )
    except TranslationError as exc:
        used_up = demo_code_error(exc, creds)
        if used_up is not None:
            raise used_up from None
        error = "translation_timeout" if isinstance(exc, TranslationTimeout) else "translation_failed"
        # Type name only: the message can carry the upstream body or the URL.
        log.warning("translation failed: %s", type(exc).__name__)
    finally:
        _quiet.on = False
    return TranslationResult(translated, error, stats.get("chat_calls", 0), time.perf_counter() - clock)
