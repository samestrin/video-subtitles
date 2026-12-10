# Choosing a speech-to-text setup

No single speech-to-text model or setting works best for every video. Results depend on the language, the accent, the background sound, and the length of the file. The same model can be the best choice for one show and the worst for the next. For this reason, the tool supports more than one speech-to-text backend, and options that fix the problems each one has:

- **Whisper** (local, or a remote server with `--api-url`): about 99 languages. On long files it can loop, which means it repeats one line for minutes.
- **Parakeet** (the included server, see [Parakeet server](parakeet-server.md)): 25 European languages. It rarely loops and is much faster. It skips noisy speech, and on some accents it switches to English words.
- **`--fill-gaps`** ([Filling gaps](hole-repair.md#filling-gaps)): sends the spots with no subtitles to Whisper again as short clips, to recover shouting and speech over loud music.
- **`--temperature`, `--model`** (for example `large-v2` instead of `large-v3`): other Whisper settings that can stop a loop.

## Results from real shows

Single-maintainer measurements, documented 2026-12-09, on an RTX 3090 unless a row says otherwise.

| Show | Audio | Setup | Result |
|---|---|---|---|
| A French TV drama | French, 47 min | Whisper `large-v3` | Looped: one line 38 times. Translation stopped. |
| A French TV drama | French, 47 min | Whisper `large-v3`, `--temperature 0.2` | Looped worse: one line 123 times. |
| A French TV drama | French, 47 min | Whisper `large-v2` | Worked. |
| A French TV drama | French, 12 episodes | Parakeet | Worked on all 12, with no loops. About 12 seconds per episode for the speech-to-text step. |
| A Mexican TV drama | Mexican Spanish, 49 min | Parakeet | Missed 7% of the lines (shouting, parties). 23 lines had English words mixed in, such as "And you también". |
| A Mexican TV drama | Mexican Spanish, 49 min | Whisper `large-v3` | No loops and no English words, but missed 10% of the lines. |
| A Mexican TV drama | Mexican Spanish, 49 min | Whisper `large-v3`, `--fill-gaps` | Missed 4% of the lines. Some recovered lines in loud scenes were misheard. |

The missed-line numbers come from a comparison with the human-made subtitles in the video file.

## How to choose

1. **Test one episode first.** Do not start with a whole season.
2. **Start with Whisper** for most languages. Add `--fill-gaps` if the show has loud music, action, or party scenes.
3. **Watch the log.** If it shows a `Possible transcription loop` warning with 10 or more repeats, or translation stops, try Parakeet (for European languages) or Whisper `--model large-v2`.
4. **Watch a few minutes with subtitles.** Check one quiet scene and one loud scene. If you see English words in the source-language file, or long blank spots, change the setup and test again.
5. **When one setup works, run it on the rest of the show.** Keep the same setup for the whole season, so the subtitles stay consistent.

| What you see | What to try |
|---|---|
| The same line repeated many times | Parakeet, or Whisper `--model large-v2` |
| Blank spots in loud or busy scenes | `--fill-gaps` (with `--fill-gaps-url` when you use Parakeet) |
| English words inside non-English subtitles | Whisper instead of Parakeet |
| A language Parakeet does not support (e.g. Japanese, Korean, Chinese, Arabic) | Whisper |
| A line stays on screen after the speaker stops | Keep VAD on (do not use `--no-vad`) |

## Parakeet or Whisper?

| | Parakeet TDT 0.6B v3 | Whisper |
|---|---|---|
| Languages | 25 European languages | About 99 languages |
| Repeat loops on long files | Rare | Common in some files |
| Shouting, speech over loud music | Often skipped, with no text | Skipped when VAD is on; use `--fill-gaps` |
| Mixing in English words | Sometimes, on accented speech (e.g. Mexican Spanish) | Rare when `--language` is set |
| Translation | No (use `--translate-to`) | To English only (`--task translate`) |
| Speed (speech-to-text step) | About 0.75 seconds for a 3-minute clip on an RTX 3090 (about 240x real time) | About 8 seconds for the same clip with `large-v3` on the same RTX 3090 (about 22x real time) |
| GPU memory | About 2-3 GB | About 3-4 GB for `large-v3` |
