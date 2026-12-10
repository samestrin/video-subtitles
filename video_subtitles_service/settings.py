"""
video_subtitles_service/settings.py - service-wide settings, read from the environment.

MAX_CONCURRENT_JOBS caps how many subtitle jobs may run at once. It must be a
positive integer; the default is 2. An unset or unreadable value (missing,
blank, not an integer, or zero or negative) falls back to the default, never
to unlimited.
"""

from __future__ import annotations

import os

MAX_CONCURRENT_JOBS_ENV = "MAX_CONCURRENT_JOBS"
DEFAULT_MAX_CONCURRENT_JOBS = 2


def max_concurrent_jobs() -> int:
    """The concurrency cap as a positive integer; the default on any bad value."""
    raw = (os.environ.get(MAX_CONCURRENT_JOBS_ENV) or "").strip()
    if not raw:
        return DEFAULT_MAX_CONCURRENT_JOBS
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_CONCURRENT_JOBS
    return value if value > 0 else DEFAULT_MAX_CONCURRENT_JOBS
