"""The one wording table for responses from the subtitle API service.

Messages are keyed by their stable error code. The two multipart and validation
400s share the ``bad_request`` code but already have different text, so the
latter keeps the explicit ``invalid_request`` wording-table key instead. Cap
messages contain only their existing numeric placeholders.
"""

ERROR_MESSAGES = {
    "internal_error": "Something went wrong on our side. Please try again.",
    "stt_failed": "Speech-to-text failed. Please try again.",
    "stt_timeout": "Speech-to-text took too long to answer. Please try again.",
    "translation_failed": "Translation failed. Please try again.",
    "invalid_request": "The request is not valid.",
    "audio_too_large": "The audio is larger than the {limit} limit ({bytes} bytes).",
    "audio_too_long": "The audio is longer than the {seconds} s limit for this kind of access.",
    "audio_unreadable": "The audio file could not be read.",
    "missing_audio": "Send the audio as a multipart file field named audio.",
    "bad_request": "The request is not a valid multipart upload.",
    "missing_credentials": (
        "Send a demo code in X-Demo-Code, or your key in X-Model-Key with X-Model-Preset."
    ),
    "ambiguous_credentials": "Send either a demo code or a key, not both.",
    "missing_preset": "Name the provider of your key in X-Model-Preset.",
    "unknown_preset": "Unknown model preset. GET /v1/presets lists the presets.",
    "demo_unavailable": "Demo codes are not available on this server.",
    "demo_code_used_up": "This demo code is used up or expired",
    "too_many_jobs": "Too many jobs are running right now. Please try again shortly.",
    "unsupported_language": "Unknown language in translate_to. Use a language code such as en, es or fr.",
}

# The keys above that are not an `error` code: a malformed multipart upload
# answers with the `bad_request` code and the `invalid_request` wording.
WORDING_ONLY_KEYS = frozenset({"invalid_request"})

# Every value the response's `error` field can take, in table order. The OpenAPI
# schema publishes this list, and docs/api.md is checked against it.
ERROR_CODES = tuple(code for code in ERROR_MESSAGES if code not in WORDING_ONLY_KEYS)
