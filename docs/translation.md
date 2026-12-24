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
- Code checks each reply: every cue ID must come back, in order, with text. A bad reply is retried twice, then split in half.
- A translation that is too long is shortened once. If it is still too long, it uses extra lines, so no words are dropped.
- If the source subtitles repeat the same cue 10 or more times in a row (a Whisper loop), the file stops before translation. The error lists every such run — cue range, timecodes and the repeated text, worst first, up to 20 runs plus a count of the rest — and shorter runs (3–9 identical cues) are logged as one warning line.
- If more than 10% of the source cues are in another language, the file stops before translation. See [Language check](#language-check).
- When `--language` is set and `<name>.<source>.srt` already exists, it is reused, so a re-run after an LLM failure skips Whisper.

For reasoning models, thinking improved the translation in testing, at about 1.8x the time. Set it on the server side (for example in a litellm model alias).

Before translation, freshly transcribed source subtitles also go through [hole repair](hole-repair.md), which finds speech with no caption and transcribes it again. A reused `<name>.<source>.srt` and `--from-subs` sources are translated unchanged, with no hole repair: use `--overwrite` to transcribe and repair the source again, or `--repair-only` to repair an existing pair.

## Translate existing subtitles

`--from-subs` replaces the transcription pass: the tool translates subtitles that already exist, as sidecar files (`<name>.<lang>.srt` or `.vtt`) or as text subtitle tracks inside the video. Subtitle timecodes follow the video, not the language, so the translated files keep the source's timecodes. Nothing is transcribed, and with a known spoken language no Whisper model is loaded at all.

```bash
python video_subtitles.py episode.mkv \
  --from-subs auto \
  --translate-to en \
  --llm-url http://litellm:4000 \
  --llm-model your-model-name
```

The value is `auto`, or a comma-separated list of language codes to try in order (`sv,da,no`). The loop gate, the language check (`--skip-lang-check` still turns it off) and the refusal of existing target-language subtitles all still apply. Hole repair does not run: it needs a transcript of the audio.

### The candidate order

The spoken language is looked up first, in this order: `--language`, else the language tag of the default audio track, else a 30-second local Whisper probe (only when a local model is available to the run), else unknown. Then, for each candidate language:

1. **Sidecar files of that language**, `<name>.<tag>.srt` before `<name>.<tag>.vtt`, in the video's folder and then in `--output-dir` when it is set and different. Tags are read as ISO 639-1/2/3, so `ep.swe.srt` and `ep.sv.srt` both count. Files with no tag, or a tag that maps to no language, are logged and not used.
2. **Embedded text tracks of that language** (`subrip`, ASS/SSA, MP4 `mov_text`, WebVTT), after the sidecars of the same language.

With `auto`, the spoken language's subtitles come first, then every other language found: sidecar languages in name order, then track languages in track order. With a list, the spoken language comes first when it is listed too, then the listed languages in the given order. Subtitles in the target language are never a source: the existing-subtitles refusal runs first and stops the video (see [Existing subtitles](existing-subtitles.md)).

### The warnings

When the spoken language is known and differs from the source's language:

```text
no "ko" subtitles; translating from "sv" subtitles '/videos/ep.sv.srt' (a translation of a translation can lose meaning)
```

When the spoken language is unknown:

```text
spoken language unknown; translating from "sv" subtitles '/videos/ep.sv.srt', which may be a translation
```

For an embedded track, `track #2` names the source in place of the file name:

```text
no "ko" subtitles; translating from "sv" subtitles 'track #2 (counting subtitle streams from 1; ffprobe stream index 3)' (a translation of a translation can lose meaning)
```

When a `--from-subs` list leaves out the spoken language, its subtitles are not looked for, and the warning says so:

```text
the spoken language "ko" is not in the --from-subs list; translating from "sv" subtitles '/videos/ep.sv.srt' (a translation of a translation can lose meaning)
```

Subtitles in the spoken language are used with no warning: they are a transcript, not a translation.

### When nothing is found

A video with no source in any candidate language fails, and the batch goes on with the other videos. It is never transcribed as a fallback:

```text
no usable subtitles for /videos/ep.mkv: looked for ko, sv in /videos, /videos/out
```

### Image tracks

Image-only subtitle tracks (PGS, VobSub, DVB) are not supported; there is no OCR. The track is skipped with an info line and the next candidate is tried:

```text
the "sv" subtitle track #2 (counting subtitle streams from 1; ffprobe stream index 3) is an image track (hdmv_pgs_subtitle); it cannot be translated as text
```

In [AXI mode](axi.md), files written from existing subtitles are reported with `engine: "from-subs"`: no engine ran.

## Choosing a translation model

Any chat model behind an OpenAI-compatible API works. These are single-maintainer measurements, documented 2026-12-08; each row names its hardware. These are the results of one test, German to English: the FSFE's own German subtitles of the animated film "[Ada & Zangemann](https://commons.wikimedia.org/wiki/File:Ada-zangemann-ein-maerchen-ueber-software-skateboards-und-himbeereis.webm)" (856 cues, made by people, CC BY-SA 4.0) were translated with this tool's own `translate_cues`, and scored against the FSFE's English subtitles of the same film (783 cues). The two subtitle files split the text differently, so both were grouped into 30-second windows by time before scoring.

| Model | Build | Hardware | BLEU | chrF | Time, 856 cues | Failed replies |
|---|---|---|---|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), thinking off | Q4 GGUF, llama.cpp | RTX 5090, shared with other jobs | 44.6 | 68.4 | 302 s | 33 |
| Qwen4-35B-A3B, thinking on | Q4 GGUF, llama.cpp | RTX 5090, shared with other jobs | 42.7 | 67.3 | 533 s | 6 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), thinking off | [mlx-community 4-bit](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit), `mlx_lm.server` | Mac mini M4 Pro, 64 GB | 41.7 | 66.2 | 617 s | 45 |
| [Hy-MT3-30B-A3B](https://huggingface.co/tencent/Hy-MT3-30B-A3B) (Tencent's translation model) | [netprojects MLX 4-bit](https://huggingface.co/netprojects/Hy-MT3-30B-A3B-MLX-4bit), `mlx_lm.server` | Mac mini M4 Pro, 64 GB | 40.1 | 66.2 | 1017 s | 116 |

How to read it:

- All four are close. The reference is one human translation, so a different but correct wording also lowers the score; a few points of BLEU is not a clear win.
- A failed reply is one the tool sent again or split: invalid JSON, a missing cue ID (the model merged two cues), or an empty cue. The tool recovered every one, and every run translated all 856 cues. Failed replies cost time, not cues.
- Compare times only on the same machine. The two Qwen4 runs shared their server with other jobs, so their times are rough.
- Thinking on was 1.8x slower and scored a little lower here. The 30-second windows do not count words that move to the wrong cue, and with thinking off Qwen4 did move some: "on the schoolyard" and "to their friends" swapped cues. In an earlier test on Italian, thinking on kept the meaning better when a sentence was split across two cues. Try both on your own videos.
- The Hy-MT3 MLX build often broke the JSON the tool asks for, so it was the slower of the two Mac runs (1017 s against 617 s for Qwen3.6). In an earlier test on 200 Spanish cues, Tencent's official GGUF of the same model (`Hy-MT3-30B-A3B-Q4_K_M` on `llama-server --jinja -c 8192`) returned valid JSON for every batch and scored level with Qwen3.8-27B. For Hy-MT3, use the official GGUF on llama.cpp. The smaller Hy-MT3 7B and 1.8B scored lower in that test.

**`mlx_lm.server` needs `--max-tokens`.** Its default reply limit is 512 tokens, and the tool does not send its own limit, so a 40-cue batch is cut off in the middle and fails as invalid JSON. Start the server with `--max-tokens 4096`. For a Qwen model with thinking off, also add `--chat-template-args '{"enable_thinking": false}'`.

## Language check

Parakeet picks the language for each chunk of audio and cannot be forced to one language, so a Spanish transcript can have some lines in English. Those lines then translate badly. Before translation, an offline language detector ([lingua](https://github.com/pemistahl/lingua-py), no network call) checks each source cue:

- The expected language is `--language`, or the language detected from the speech.
- Only cues with at least 20 letters are checked. Short cues such as "OK" or a name give wrong answers.
- Cues marked as song lyrics with `♪` are never counted, so a show with a song in another language still translates.
- If more than 10% of the checked cues are in another language, the file stops with exit code 1. The error gives the count, the language, the cue numbers and a few example lines. The source subtitle file is kept, so you can look at it. Re-transcribe with a model that can be forced to one language, for example Whisper with `--language es`.
- If the detector does not know the expected language, a warning is logged and the file is translated.

`--lang-check-threshold 0.2` raises the limit to 20%. `--skip-lang-check` turns the check off. The first check in a run loads the detector's models (about 0.6 GB of memory, a few seconds).
