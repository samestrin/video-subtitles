// Copy the page's third-party files out of node_modules/ into web/vendor/, so
// the page serves them itself and loads nothing from another host. Runs after
// every `npm ci` (the postinstall script). THIRD_PARTY.md lists each file, and
// tests/unit/third-party.test.js keeps the two in step.
import { copyFileSync, mkdirSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const WEB = resolve(import.meta.dirname, '..');

export const VENDORED = [
  {
    package: '@ffmpeg/ffmpeg',
    from: 'dist/esm',
    to: 'ffmpeg',
    files: ['index.js', 'classes.js', 'const.js', 'errors.js', 'types.js', 'utils.js', 'worker.js'],
  },
  { package: '@ffmpeg/core', from: 'dist/esm', to: 'ffmpeg-core', files: ['ffmpeg-core.js', 'ffmpeg-core.wasm'] },
  {
    package: 'libflacjs',
    from: 'dist',
    to: 'libflac',
    files: ['libflac.min.wasm.js', 'libflac.min.wasm.wasm'],
  },
];

export function copyVendor(out = join(WEB, 'vendor')) {
  rmSync(out, { recursive: true, force: true });
  for (const { package: name, from, to, files } of VENDORED) {
    mkdirSync(join(out, to), { recursive: true });
    for (const file of files) copyFileSync(join(WEB, 'node_modules', name, from, file), join(out, to, file));
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  copyVendor();
  console.log(`vendored ${VENDORED.reduce((n, v) => n + v.files.length, 0)} files into web/vendor/`);
}
