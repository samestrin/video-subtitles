# Sample clips

The clips behind "Try a sample". Each one is a LibriVox recording of a poem
whose text is long out of copyright. LibriVox puts its recordings in the
public domain, and the Internet Archive marks each one with the Public Domain
Mark 1.0. The picture is a plain colour made with FFmpeg's `color` source, so
it carries nothing of anyone's; the clips as a whole are dedicated to the
public domain the same way.

Only public-domain or CC0 clips go here, each with a `## <file>` section that
has a `- Licence:` line and a `- Source:` URL. `tests/unit/samples.test.js`
fails on any file in this folder that is not listed here, or listed without
them.

How they were made, with FFmpeg 8.0: a 320x180 plain colour picture at
2 fps (VP9) and the recording as 48 kHz mono Opus at 32 kb/s, cut to the
recording's length. The French recording is mono, so it is made stereo first
for the same downmix.

```sh
mk() { # source.mp3 out.webm colour seconds
  ffmpeg -f lavfi -i "color=c=$3:s=320x180:r=2:d=$4" -i "$1" \
    -filter_complex "[1:a]aresample=48000,pan=mono|c0=0.5*c0+0.5*c1,atrim=0:$4[a]" \
    -map 0:v -map "[a]" -map_metadata -1 \
    -c:v libvpx-vp9 -b:v 20k -deadline good -c:a libopus -b:a 32k "$2"
}
mk sonnet18_shakespeare_alp.mp3 sonnet-18-en.webm 0x1f3a5f 65
ffmpeg -i dormeur_du_val_1rimbaud_neb.mp3 -ac 2 fr.wav
mk fr.wav le-dormeur-du-val-fr.webm 0x3f5f1f 69
```

## sonnet-18-en.webm

- Language: English
- Content: William Shakespeare (1564-1616), Sonnet 18 ("Shall I compare thee
  to a summer's day?"), read by Algy Pug for the LibriVox Weekly Poetry project
  of 17 April 2016, with the LibriVox opening and closing lines. 65 s.
- Licence: Public domain (Public Domain Mark 1.0, https://creativecommons.org/publicdomain/mark/1.0/)
- Source: https://archive.org/details/sonnet_18_1604.poem_librivox
- Source file: https://archive.org/download/sonnet_18_1604.poem_librivox/sonnet18_shakespeare_alp.mp3
  (SHA-256 `5629902eb7feb84cfeb6e40c7bec79ecb6950eeaa60f8eb9963e8cd255e1850f`)

## le-dormeur-du-val-fr.webm

- Language: French
- Content: Arthur Rimbaud (1854-1891), "Le Dormeur du val" (1870), read by
  NEB for the LibriVox Poème du mois project, with the LibriVox opening and
  closing lines. 69 s.
- Licence: Public domain (Public Domain Mark 1.0, https://creativecommons.org/publicdomain/mark/1.0/)
- Source: https://archive.org/details/poeme_du_mois_1106_librivox
- Source file: https://archive.org/download/poeme_du_mois_1106_librivox/dormeur_du_val_1rimbaud_neb.mp3
  (SHA-256 `b651798cd8b5e9b84a944fe2555f741b4b514501d5eff86bb7588b68e727a160`)
