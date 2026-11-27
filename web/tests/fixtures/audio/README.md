# Audio fixtures

Made with FFmpeg 7.0 from its built-in test sources, so they carry no one's
recording. Each video is 160x90 at 10 fps; the sound is 48 kHz stereo (a slow
chirp on the left, a pulsing 523 Hz tone on the right), so decoding has to
resample and downmix.

| File | Video | Audio | Path it tests |
| --- | --- | --- | --- |
| `clip-10s.webm` | VP8 | Opus, 10 s | Web Audio |
| `clip-10s.mp4` | H.264 | AAC, 10 s | ffmpeg.wasm fallback |
| `no-audio.webm` | VP8 | none | the no-audio message |

```sh
A="aevalsrc=exprs='0.4*sin(2*PI*(300+40*t)*t)|0.4*sin(2*PI*523*t)*(0.5+0.5*sin(2*PI*0.5*t))':s=48000:d=10"
V="testsrc2=s=160x90:r=10:d=10"
ffmpeg -f lavfi -i "$V" -f lavfi -i "$A" -c:v libx264 -preset veryslow -crf 40 -pix_fmt yuv420p \
  -profile:v baseline -c:a aac -b:a 64k -ac 2 -movflags +faststart -shortest clip-10s.mp4
ffmpeg -f lavfi -i "$V" -f lavfi -i "$A" -c:v libvpx -b:v 50k -c:a libopus -b:a 48k -ac 2 -shortest clip-10s.webm
ffmpeg -f lavfi -i "$V" -c:v libvpx -b:v 50k no-audio.webm
```

The 15-minute speech track for the encoder-size test is generated in the test
(`tests/helpers/speech.js`), not stored here.
