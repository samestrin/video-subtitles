# Two-pass translation

`--translate-to LANG` transcribes the speech in its original language, then translates the subtitle text with a text LLM behind any OpenAI-compatible chat API (`/v1/chat/completions`), such as litellm, vLLM, or OpenAI. Both files keep the same timecodes. It works for any target language, and it avoids the repeat loops that Whisper translate mode can produce on long files.

Transcribe Italian speech with a remote Whisper server, then translate the subtitles to English with an LLM:

```bash
python video_subtitles.py /path/to/italian_show/ \
  --api-url http://gpu-server:8000 \
  --language it \
  --translate-to en \
  --llm-url http://litellm:4000 \
  --llm-model your-model-name
```

Each video gets `<name>.it.srt` and `<name>.en.srt`. How it works:

- Cues go to the LLM in batches of 40, with the 5 cues before each batch as context.
- Code checks each reply: every cue ID must come back, in order, with text. A bad reply is sent again, then split in half.
- A translation that is too long is shortened once. If it is still too long, it uses extra lines, so no words are dropped.
- If the source subtitles repeat the same cue 10 or more times in a row (a Whisper loop), the file stops before translation. The error lists every such run — cue range, timecodes and the repeated text, worst first, up to 20 runs plus a count of the rest — and shorter runs (3–9 identical cues) are logged as one warning line.
- If more than 10% of the source cues are in another language, the file stops before translation. See [Language check](#language-check).
- When `--language` is set and `<name>.<source>.srt` already exists, it is reused, so a re-run after an LLM failure skips Whisper.

For reasoning models, thinking improved the translation in testing, at about 1.8x the time. Set it on the server side (for example in a litellm model alias).

Before translation, the source subtitles also go through [hole repair](hole-repair.md), which finds speech with no caption and transcribes it again.

## Language check

Parakeet picks the language for each chunk of audio and cannot be forced to one language, so a Spanish transcript can have some lines in English. Those lines then translate badly. Before translation, an offline language detector ([lingua](https://github.com/pemistahl/lingua-py), no network call) checks each source cue:

- The expected language is `--language`, or the language detected from the speech.
- Only cues with at least 20 letters are checked. Short cues such as "OK" or a name give wrong answers.
- Cues marked as song lyrics with `♪` are never counted, so a show with a song in another language still translates.
- If more than 10% of the checked cues are in another language, the file stops with exit code 1. The error gives the count, the language, the cue numbers and a few example lines. The source subtitle file is kept, so you can look at it. Re-transcribe with a model that can be forced to one language, for example Whisper with `--language es`.
- If the detector does not know the expected language, a warning is logged and the file is translated.

`--lang-check-threshold 0.2` raises the limit to 20%. `--skip-lang-check` turns the check off. The first check in a run loads the detector's models (about 0.6 GB of memory, a few seconds).
