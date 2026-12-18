# Subtitle API

The subtitle service (`video_subtitles_service/`, install with `uv sync --extra service`) is one FastAPI app: audio in, cues plus SRT and VTT out, in the original language and in one translation when asked for. It stores nothing. Every upload lives in its own request temp dir, under `VIDEO_SUBTITLES_SERVICE_TMPDIR` when set, and that dir is removed in a `finally` — after success and after every error.

Run it with `uvicorn video_subtitles_service.main:app`. The interactive schema is at `/docs` and the OpenAPI document at `/openapi.json`; the tables below are checked against that document by `video_subtitles_service/tests/test_api_docs.py`, so a field, header or error code that is not in the schema fails the tests.

Three routes:

- `POST /v1/subtitles` — the work.
- `GET /v1/presets` — the preset ids, labels and models for the key panel.
- `GET /healthz` — liveness.

## POST /v1/subtitles

Send the audio track of one video or audio file as a multipart body. The route answers JSON: the cues in the source language, the same cues as SRT and VTT, and the same three for the translated language when `translate_to` is set. Length is capped by the credential — 180 s for a demo code, 900 s for a visitor key — and the audio body at 25,000,000 bytes (25 MB). Both caps are checked before any model call. At most `MAX_CONCURRENT_JOBS` jobs (a positive integer, default 2) run at once; a request that arrives when they are all running is refused with `429` and a `Retry-After` header, before any model call.

### Request headers

A request needs exactly one way in: a demo code, or a visitor key with its preset.

| Header | Needed with | Meaning |
| --- | --- | --- |
| `X-Demo-Code` | nothing else | The demo gateway's virtual key. The service sends it to `DEMO_GATEWAY_URL` with the `demo` preset's models; with that variable unset, demo codes are refused with `demo_unavailable`. Plain `http` is accepted only for a LAN host (a private IP, `localhost`, or a name ending `.lan`, `.local`, `.internal` or `.localhost`); any other URL must be `https`. A URL that breaks this rule is treated as unset: demo codes are refused the same way and the service logs a warning that names the rule, never the URL. |
| `X-Model-Key` | `X-Model-Preset` | The visitor's own provider key. It is never echoed, logged or stored, and never shown in `repr`. |
| `X-Model-Preset` | `X-Model-Key` | A preset id from `GET /v1/presets`, for example `openai` or `groq`. The base URL always comes from the presets file, never from the request, so a request cannot choose where its key or audio goes. The presets file only accepts public `https://` URLs: a loopback, private or link-local address, `localhost`, or a name ending `.lan`, `.local`, `.internal` or `.localhost` stops the service at startup. |

Sending both a demo code and a key is `ambiguous_credentials`; sending neither is `missing_credentials`.

### Request fields

The body is `multipart/form-data`; the text fields are optional.

| Field | Required | Meaning |
| --- | --- | --- |
| `audio` | yes | The audio file. Any format ffprobe can read. At most 25 MB, read while it streams in, so an over-size body is refused before it is all read. Missing is `missing_audio`; unreadable is `audio_unreadable`. The file name is never used as a path; a name with a `..` part, a control character or over 255 bytes is `bad_request`. |
| `language` | no | Speech-to-text language code, such as `es`. An unknown code is `unsupported_language`, checked before the audio is probed and before any model call. Omit it to let the provider detect the language. |
| `translate_to` | no | Target language code, such as `en`. An unknown code is `unsupported_language`, checked before the audio is probed and before any model call. Omit it for the source language only. A target equal to the source language skips translation: the answer carries the source cues, no translated fields and no error, with 0 chat calls and a skipped `translated` stage. |

### Response fields

`200` answers this object. The translated fields are null when `translate_to` is not set or equals the source language, and also when translation failed or the language-drift gate stopped it: translation is best effort, so those cases still answer `200` with the source subtitles, and `translation_error` names why (it stays unset for the same-language case, where nothing went wrong). A spent, expired or invalid demo code instead answers `401` `demo_code_used_up`.

| Field | Type | Meaning |
| --- | --- | --- |
| `language` | string | The language speech-to-text found (or was given). |
| `cues` | array of `Cue` | The cues in the source language, in order. |
| `translation` | `Translation` or null | The translated cues, with the original cue times. |
| `srt` | string | The source cues as SRT. |
| `vtt` | string | The source cues as WebVTT. |
| `translated_srt` | string or null | The translated cues as SRT. |
| `translated_vtt` | string or null | The translated cues as WebVTT. |
| `translation_error` | string or null | `translation_failed` (the chat calls failed), `translation_timeout` (a chat call stalled; it is not retried), or `translation_language_drift` (an offline language check — no network call — found the source cues drift into another language past its limit; no chat call is made). |
| `duration` | number | The audio duration in seconds, rounded to milliseconds. |
| `stages` | array of `Stage` | What each pipeline step did, in the fixed order below. Numbers only, never transcript text. |

### Cue fields

| Field | Type | Meaning |
| --- | --- | --- |
| `start` | number | Start time in seconds, rounded to milliseconds as in the SRT. |
| `end` | number | End time in seconds, rounded to milliseconds as in the SRT. |
| `text` | string | The subtitle text, already wrapped by the CLI's line rules. |

### Translation fields

| Field | Type | Meaning |
| --- | --- | --- |
| `language` | string | The target language code from `translate_to`. |
| `cues` | array of `Cue` | The translated cues; the same count and the same times as `cues`. |

### Stage fields

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | The step id, one of the seven below. |
| `status` | string | `ran` or `skipped`. |
| `count` | integer or null | What the step counted; left out entirely when the step has no count (otherwise not null). |
| `ms` | integer | Time the step took, in whole milliseconds. |

### Stages

The `stages` array always has these seven ids, in this order.

| Stage id | Count | Meaning |
| --- | --- | --- |
| `audio_extracted` | none | The voice-detection WAV was made from the upload. |
| `transcribed` | words | Speech-to-text ran. |
| `speech_found` | speech regions | Voice detection found speech; `skipped` when it found none or could not run. |
| `cues_built` | cues before the line rules | Cue building from the words. |
| `lines_wrapped` | cues after the line rules | Line wrapping and the reading-time cap. |
| `repetition_check` | repeated runs flagged | The transcription-loop guard: runs of identical cues, and spans where one short phrase repeats across cues. |
| `translated` | chat calls | The two-pass translation; `skipped` when `translate_to` is not set, equals the source language, or the language-drift gate stopped it. |

### Error fields

Every non-200 answer is this object.

| Field | Type | Meaning |
| --- | --- | --- |
| `error` | string | A stable code from the table below; the client switches on it. |
| `message` | string | Plain wording for a person; the client can show it as is. Messages never carry an upstream body, a key or cue text. |

### Errors

| Status | `error` | When |
| --- | --- | --- |
| 400 | `bad_request` | The body is not a valid multipart upload, it has more than 16 parts, a text field is over 1024 bytes, the audio file name has a `..` part, a control character or over 255 bytes, or the body stops before its closing boundary. |
| 400 | `ambiguous_credentials` | Both `X-Demo-Code` and `X-Model-Key` were sent. |
| 400 | `missing_preset` | `X-Model-Key` was sent without `X-Model-Preset`. |
| 400 | `unknown_preset` | `X-Model-Preset` is not an id from `GET /v1/presets` (or is the `demo` preset, which takes a demo code, not a key). |
| 400 | `unsupported_language` | `language` or `translate_to` is not a language code the tool knows. |
| 401 | `missing_credentials` | Neither a demo code nor a key was sent. |
| 401 | `demo_code_used_up` | The demo gateway positively identified the code as expired, out of budget or invalid. The message is exactly `This demo code is used up or expired`. Other gateway failures keep their normal error code, and no upstream text is returned. |
| 413 | `audio_too_large` | The body or the audio part is over 25 MB. |
| 422 | `audio_too_long` | The audio is over the duration cap: 180 s with a demo code, 900 s with a visitor key. |
| 422 | `audio_unreadable` | ffprobe could not read a duration from the upload, ffmpeg could not extract its audio, or it is a WAV whose header claims more audio than the file holds (truncated, or a lying size). |
| 422 | `missing_audio` | The multipart body has no `audio` file part. |
| 429 | `too_many_jobs` | `MAX_CONCURRENT_JOBS` jobs are already running. The response carries a `Retry-After` header; retry later. |
| 500 | `internal_error` | Anything unexpected. The fixed wording only; the exception text is logged as a fixed line with its type name, never its message. |
| 502 | `stt_failed` | Speech-to-text failed (rejected visitor key, provider rate limit, provider 5xx). The provider's error text is dropped. |
| 503 | `demo_unavailable` | A demo code was sent but `DEMO_GATEWAY_URL` is not set, or is treated as unset because it is neither `https` nor plain `http` to a LAN host (a private IP, `localhost`, `.lan`, `.local`, `.internal`, `.localhost`). Demo codes fail closed; they never fall back to a server-side key. |
| 504 | `stt_timeout` | Speech-to-text did not answer within 120 s. |

## GET /v1/presets

No credentials. Lists the presets a visitor key may name, without base URLs or keys.

```json
{
  "presets": [
    {"id": "demo", "label": "Demo code", "credential": "demo_code", "stt_model": "demo-stt", "chat_model": "demo-chat"},
    {"id": "openai", "label": "OpenAI", "credential": "model_key", "stt_model": "whisper-1", "chat_model": "gpt-4o-mini"},
    {"id": "groq", "label": "Groq", "credential": "model_key", "stt_model": "whisper-large-v3-turbo", "chat_model": "llama-3.3-70b-versatile"}
  ]
}
```

## GET /healthz

No credentials, no work. Answers `{"status": "ok"}`.
