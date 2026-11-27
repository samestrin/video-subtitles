# Video fixtures

`len-*.webm` are videos of an exact length (in seconds) for the length check;
`not-a-video.webm` is text with a video name, for the unreadable message.

`no-duration-10s.webm` is `player-10s.webm` with its Segment Info Duration
element overwritten by a Void element of the same size (11 bytes, at byte
251), so Chromium reports its length as Infinity, as it does for a
MediaRecorder recording. Its sound still decodes to 10 s.

`player-10s.webm` is the player's fixture: 10 s, 160x90 at 10 fps, VP9 video
and Opus sound, made with FFmpeg 8.0 from its built-in test sources (the same
picture and sound as `../audio/clip-10s.webm`, so it carries no one's
recording). The cues in `../subtitles/fr-translated-en.json` fall inside it.

```sh
A="aevalsrc=exprs='0.4*sin(2*PI*(300+40*t)*t)|0.4*sin(2*PI*523*t)*(0.5+0.5*sin(2*PI*0.5*t))':s=48000:d=10"
V="testsrc2=s=160x90:r=10:d=10"
ffmpeg -f lavfi -i "$V" -f lavfi -i "$A" -c:v libvpx-vp9 -b:v 40k -deadline good \
  -c:a libopus -b:a 32k -ac 2 -shortest player-10s.webm
```
