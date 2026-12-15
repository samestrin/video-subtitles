# Repairing caption holes

Speech-to-text sometimes drops a line, and the timing rules can end a caption while the voice goes on. This page covers the two ways the tool finds that speech again: hole repair, which is on by default, and `--fill-gaps`, which you turn on.

## Hole repair

Hole repair is on by default for `--task transcribe` and for two-pass mode. After the timing rules, before translation:

- **Caption ended too early.** When the voice detector finds speech with no caption, starting within 0.3 s of a caption's end, that caption is lengthened to the end of the speech. It never runs into the next caption and never lasts more than 10 s; speech that goes on past 10 s is transcribed again as a hole of its own (below). Lengthening calls no model.
- **No caption at all.** Other speech with no caption (at least `--min-hole` seconds, default 1.5) is cut out with 0.5 s on each side and transcribed again on its own: the source language forced, the voice filter off and, on a local model, a beam of 8. It uses the `--fill-gaps-url` server when you set one, otherwise the same backend as the main run. Lines Whisper rates as noise, lines that repeat 3 or more times (a loop), and dialogue lines the [language check](translation.md#language-check) puts in another language are dropped.
- **Long gaps.** Singing is often not detected as speech. So every stretch of `--min-gap` seconds (default 20) with no caption is transcribed again in windows of up to 30 s, whatever the voice detector says. Silence and music with no words come back empty and stay uncaptioned.
- **Gaps inside songs.** The gaps between the lines of a song are often shorter than `--min-gap`, and the voice detector misses singing. So a small offline audio tagger finds where music plays, once per file: Google's [YAMNet](https://huggingface.co/zeropointnine/yamnet-onnx) (Apache-2.0, 16 MB, run on the CPU with onnxruntime, a few seconds for an hour of audio). It is downloaded to the Hugging Face cache the first time hole repair runs, pinned to one version and checked by hash. A second is music when its "Music" or "Singing" score is at least 0.4; music seconds up to 2 s apart are joined, and stretches shorter than 5 s (stings, jingles) are left out. Inside music, every stretch of `--min-music-gap` seconds (default 3) with no caption is transcribed again like a long gap. Music that still has no words gets one `♪ instrumental music ♪` caption of up to 4 s at its start, however long the music lasts. Silence gets nothing. If the tagger cannot be downloaded or run, a warning is logged and the other repairs go on without it.
- **Lyrics.** Text found in a long gap or inside music is marked as a song (`♪ … ♪`) only on evidence: the audio tagger's *Singing* score (not just *Music*) covers at least half of the cue, or the voice detector found no speech under it. Anything else is dialogue over background music and is not marked. The thresholds (a second counts as singing at a *Singing* score of 0.3; half of the cue must be covered) are first guesses and have not been measured on real episodes yet. If neither detector ran, the old rule applies (text from a long gap or music is lyrics).
- **Whisper hallucinations.** Cues that hole repair or `--fill-gaps` add are checked against a per-language list (English, Italian, Spanish, French, German) of phrases Whisper makes up over music and silence: "thanks for watching", "subscribe to the channel", subtitle credits ("sottotitoli a cura di …", "subtitles by …"), amara.org. A cue that is one of them as a whole is dropped and logged; short real dialogue such as "Grazie." stays. The main transcript is never filtered.
- **Lyrics (continued).** Lyrics are kept in any language. In two-pass mode, lyrics already in the target language (at least 20 letters, checked offline) are copied as they are; other lyrics are translated and keep their marks.

The run log lists each hole with its time, its kind and the result. Speech holes that are still empty are written to `<subtitle name>.holes.txt` next to the subtitles (for example `video.es.holes.txt`), so you can jump to them; the file is removed when a later run leaves no holes. `--skip-hole-repair` turns all of this off.

## Repairing an episode you already translated

`--repair-only` works on an existing pair, without transcribing or translating the whole file again:

```bash
python video_subtitles.py /path/to/show/ \
  --api-url http://gpu-server:8000 \
  --language es \
  --translate-to en \
  --llm-url http://litellm:4000 \
  --llm-model your-model-name \
  --repair-only
```

It reads `<name>.es.srt` and `<name>.en.srt`, repairs the holes in the Spanish file with the video's audio, sends only the new cues to the LLM (with the 5 cues before each as context), and adds them to the English file by time. Every other English cue keeps its text and timing; a lengthened Spanish cue gives its new end time to the English cue. Both files are written back with the same timecodes. If either file is missing, or the two files do not have the same timecodes, the video fails with a clear message and nothing is written. Without `--repair-only`, a video whose files all exist is refused, not skipped: each existing file gets its refusal line, the run ends with exit code 3, and `--overwrite` is the way to reprocess it (see [existing subtitles](existing-subtitles.md)).

When only `<name>.<source>.srt` exists (for example after a failed translation) and `--language` is set, it is reused and translated as it is: its cues and timing are not repaired, so the translation keeps the same timecodes as the source file. Only a fresh transcription is repaired. Use `--overwrite` to transcribe and repair the source again, or, once the translation exists, `--repair-only` to repair the pair.

## Filling gaps

VAD skips speech it cannot tell apart from noise, such as shouting or talking over loud music. Parakeet skips the same speech. Without VAD, Whisper hears it, but on a full episode it often loops (one test repeated "¡Gracias!" 1,254 times).

`--fill-gaps` gets both: after the main pass, it finds every span of 3 seconds or more with no words, and sends each one to Whisper as its own short clip with VAD off. A short clip cannot loop for long. Lines that Whisper itself rates as likely noise (no-speech probability over 0.6, average log probability under -1.0, or compression ratio over 2.4) are dropped, and so are 3 or more identical lines in a row.

```bash
python video_subtitles.py /path/to/spanish_show/ \
  --api-url http://gpu-server:8000 \
  --language es \
  --fill-gaps \
  --translate-to en \
  --llm-url http://litellm:4000 \
  --llm-model your-model-name
```

On a 49-minute Mexican Spanish episode (single-maintainer measurement documented 2026-12-09, Whisper large-v3 on an RTX 3090), measured against the human subtitles in the file, Whisper alone missed 10% of the lines. With `--fill-gaps` it missed 4%, and added 7 short lines (such as "¡Salud!") with no human line at that time. It took about 1 minute more.

When `--api-url` points at a Parakeet server, set `--fill-gaps-url` to a Whisper server. Gap filling works only for `--task transcribe`.
