# Third-party code the web page serves

The page serves these files itself, from `web/vendor/`. `npm ci` copies them
there out of `node_modules/` (`scripts/vendor.js`); nothing is loaded from
another host. `tests/unit/third-party.test.js` checks that this list, the
copy script and `package.json` agree.

## @ffmpeg/ffmpeg 0.12.15

The JavaScript side of ffmpeg.wasm: it starts the FFmpeg worker and talks to
it. Loaded only when Web Audio cannot read a video.

- Licence: MIT
- Copyright (c) 2019 Jerome Wu
- Source: https://github.com/ffmpegwasm/ffmpeg.wasm/tree/v12.15/packages/ffmpeg
- Files: `vendor/ffmpeg/index.js`, `vendor/ffmpeg/classes.js`, `vendor/ffmpeg/const.js`,
  `vendor/ffmpeg/errors.js`, `vendor/ffmpeg/types.js`, `vendor/ffmpeg/utils.js`,
  `vendor/ffmpeg/worker.js`

## @ffmpeg/core 0.12.10

FFmpeg built to WebAssembly (single thread), with the libraries ffmpeg.wasm
compiles into it. Loaded only when Web Audio cannot read a video.

- Licence: GPL-2.0-or-later
- Source: https://github.com/ffmpegwasm/ffmpeg.wasm/tree/v12.15 (the release
  that published this core; its build scripts name the FFmpeg version and
  every library in the core, with their own licences). The files below are
  served unmodified, as published to npm.
- Files: `vendor/ffmpeg-core/ffmpeg-core.js`, `vendor/ffmpeg-core/ffmpeg-core.wasm`

## libflacjs 5.6.0

libflac.js: the reference FLAC encoder (libFLAC) built to WebAssembly. Encodes
the audio track before it is sent.

- Licence: MIT (libFLAC itself: BSD-3-Clause, Xiph.Org Foundation)
- Source: https://github.com/mmig/libflac.js
- Files: `vendor/libflac/libflac.min.wasm.js`, `vendor/libflac/libflac.min.wasm.wasm`

```text
The MIT License (MIT)

Copyright (c) 2014-2020 DFKI GmbH

based on FLAC encoder:
Copyright (C) 2000-2009  Josh Coalson
Copyright (C) 2011-2014  Xiph.Org Foundation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
