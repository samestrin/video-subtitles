// Strict SRT and WebVTT readers for the download tests: a downloaded file
// "parses back" only if every block is well formed. Each returns
// [{start, end, text}] with times in seconds, or throws naming the bad block.

function seconds(h, m, s, ms) {
  return Number(h) * 3600 + Number(m) * 60 + Number(s) + Number(ms) / 1000;
}

function blocks(text) {
  return text.replace(/\r\n/g, '\n').trim().split(/\n{2,}/);
}

function cue(lines, timing, block) {
  const at = lines.findIndex((line) => timing.test(line));
  const match = lines[at]?.match(timing);
  if (!match) throw new Error(`no timing line in block: ${JSON.stringify(block)}`);
  const start = seconds(match[1], match[2], match[3], match[4]);
  const end = seconds(match[5], match[6], match[7], match[8]);
  if (!(end > start)) throw new Error(`cue ends before it starts: ${JSON.stringify(block)}`);
  const text = lines.slice(at + 1).join('\n');
  if (!text) throw new Error(`cue has no text: ${JSON.stringify(block)}`);
  return { start, end, text, before: lines.slice(0, at) };
}

const SRT_TIMING = /^(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})$/;
const VTT_TIMING = /^(\d{2}):(\d{2}):(\d{2})\.(\d{3}) --> (\d{2}):(\d{2}):(\d{2})\.(\d{3})(?: .*)?$/;

export function parseSrt(text) {
  if (!text.trim()) throw new Error('empty SRT');
  return blocks(text).map((block, i) => {
    const lines = block.split('\n');
    if (lines[0] !== String(i + 1)) throw new Error(`SRT block ${i + 1} is numbered ${JSON.stringify(lines[0])}`);
    const { start, end, text: body, before } = cue(lines, SRT_TIMING, block);
    if (before.length !== 1) throw new Error(`SRT timing is not on line 2: ${JSON.stringify(block)}`);
    return { start, end, text: body };
  });
}

export function parseVtt(text) {
  const [header, ...rest] = blocks(text);
  if (!/^WEBVTT(?:[ \t].*)?$/.test(header.split('\n')[0])) throw new Error('missing WEBVTT header');
  if (!rest.length) throw new Error('VTT has no cues');
  return rest.map((block) => {
    const { start, end, text: body, before } = cue(block.split('\n'), VTT_TIMING, block);
    if (before.length > 1) throw new Error(`VTT cue has more than one id line: ${JSON.stringify(block)}`);
    return { start, end, text: body };
  });
}
