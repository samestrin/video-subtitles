# Vision

## Purpose

`video_subtitles.py` turns video files into readable subtitle files (SRT and
WebVTT) with local Whisper transcription, optional two-pass translation, and
optional soft-embedding into the video container. It exists so anyone can
subtitle their own videos on their own hardware, without uploading media to a
third party or paying for a transcription service.

A public demo of the tool is planned: a small web page where a visitor can try
the subtitle generator on a video and see the result, showcasing what the tool
does. The demo runs the same open-source module; it is a showcase, not a
product.

The tool and the demo are free software under the MIT licence (see
[LICENSE](LICENSE)). They are never for sale.

## Audience

- People with video libraries who need subtitles or translations for them:
  home-media owners (e.g. Plex/Jellyfin users), archivists, and anyone with
  foreign-language recordings.
- Developers who want a scriptable, installable subtitle generator they can
  run locally or import into their own services.
- Visitors of the demo who want to see what the tool does before installing
  it.

## Out of scope

- **No sale.** The tool and the demo are free, MIT-licensed software. No paid
  tiers, no commercial hosting of the demo, no selling of the project.
- **No storage of visitor media.** The demo does not keep videos, audio, or
  subtitles that visitors submit; files are processed for the request and not
  retained.
- **No accounts.** No sign-up, no login, no user profiles, for the tool or the
  demo.
