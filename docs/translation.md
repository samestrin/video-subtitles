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

Before translation, the source subtitles also go through [hole repair](hole-repair.md), which finds speech with no caption and transcribes it again.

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
