// Generated speech for the encoder-size test: a seeded formant synthesiser, so
// a 15-minute track can be made in the test instead of committed. It is shaped
// like a talker, not a tone or noise: voiced syllables with moving pitch and
// vowel formants, fricative and plosive consonants, gaps between words, longer
// pauses between phrases, now and then a knock, a cough or a laugh, and a quiet
// room-noise floor under all of it (which is what keeps FLAC from cheating on
// the silences).

// Vowel formants (F1, F2, F3 in Hz), roughly an adult talker.
const VOWELS = [
  [730, 1090, 2440],
  [530, 1840, 2480],
  [270, 2290, 3010],
  [570, 840, 2410],
  [300, 870, 2240],
  [660, 1720, 2410],
  [490, 1350, 1690],
  [440, 1020, 2240],
];

function random(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// A two-pole resonator at freq Hz with bandwidth bw Hz; tune() moves it
// without losing its state.
function tune(f, freq, bw, rate) {
  const r = Math.exp((-Math.PI * bw) / rate);
  f.a1 = 2 * r * Math.cos((2 * Math.PI * freq) / rate);
  f.a2 = -r * r;
  f.gain = 1 - r;
  return f;
}

function resonator(freq, bw, rate) {
  return tune({ y1: 0, y2: 0 }, freq, bw, rate);
}

function ring(f, x) {
  const y = f.gain * x + f.a1 * f.y1 + f.a2 * f.y2;
  f.y2 = f.y1;
  f.y1 = y;
  return y;
}

/**
 * Make `seconds` of speech-like mono audio at `rate` Hz, peak about 0.6.
 * The same seed always gives the same samples.
 */
export function synthSpeech({ seconds, rate = 16000, seed = 1 }) {
  const rand = random(seed);
  const out = new Float32Array(Math.round(seconds * rate));
  const ms = (n) => Math.round((n / 1000) * rate);
  let at = 0;

  const noise = () => rand() * 2 - 1;

  function vowel(len, f0Start, f0End, from, to, level) {
    const filters = from.map((f, i) => resonator(f, 60 + 40 * i, rate));
    let phase = 0;
    for (let i = 0; i < len && at + i < out.length; i++) {
      const p = i / len;
      const f0 = f0Start + (f0End - f0Start) * p + 3 * Math.sin(i / 90) + noise() * 1.5;
      phase += f0 / rate;
      let pulse = 0;
      if (phase >= 1) {
        phase -= 1;
        pulse = 1;
      }
      const source = pulse + 0.02 * noise();
      let y = 0;
      for (let k = 0; k < 3; k++) {
        if (i % 64 === 0) tune(filters[k], from[k] + (to[k] - from[k]) * p, 60 + 40 * k, rate);
        y += ring(filters[k], source) / (k + 1);
      }
      const env = Math.min(1, i / ms(25), (len - i) / ms(40));
      out[at + i] += y * env * level * 6;
    }
    at += len;
  }

  function fricative(len, level) {
    let last = 0;
    const tint = resonator(3500 + rand() * 3000, 1500, rate);
    for (let i = 0; i < len && at + i < out.length; i++) {
      const n = noise();
      const hiss = ring(tint, n - last);
      last = n;
      const env = Math.min(1, i / ms(15), (len - i) / ms(20));
      out[at + i] += hiss * env * level;
    }
    at += len;
  }

  function plosive(level) {
    at += ms(30 + rand() * 30);
    fricative(ms(12 + rand() * 10), level * 2);
  }

  function knock() {
    const body = resonator(180 + rand() * 120, 40, rate);
    for (let hit = 0; hit < 3; hit++) {
      for (let i = 0; i < ms(220) && at + i < out.length; i++) {
        out[at + i] += ring(body, i < 20 ? noise() * 4 : 0) * 1.5;
      }
      at += ms(220);
    }
  }

  function cough() {
    const chest = resonator(400 + rand() * 300, 600, rate);
    const len = ms(280);
    for (let i = 0; i < len && at + i < out.length; i++) {
      out[at + i] += ring(chest, noise()) * Math.exp((-4 * i) / len) * 1.2;
    }
    at += len;
  }

  function laugh() {
    for (let k = 0; k < 4 + Math.floor(rand() * 3); k++) {
      fricative(ms(60), 0.15);
      vowel(ms(110), 240 - k * 10, 220 - k * 10, VOWELS[0], VOWELS[0], 0.8);
      at += ms(70);
    }
  }

  let f0 = 130 + rand() * 60;
  while (at < out.length) {
    // A phrase: a few words with falling pitch, then a pause.
    const words = 3 + Math.floor(rand() * 8);
    let pitch = f0 + 30;
    for (let w = 0; w < words && at < out.length; w++) {
      const syllables = 1 + Math.floor(rand() * 3);
      for (let s = 0; s < syllables; s++) {
        const level = 0.6 + rand() * 0.5;
        const onset = rand();
        if (onset < 0.35) fricative(ms(60 + rand() * 80), 0.25 * level);
        else if (onset < 0.6) plosive(0.25 * level);
        const a = VOWELS[Math.floor(rand() * VOWELS.length)];
        const b = VOWELS[Math.floor(rand() * VOWELS.length)];
        const next = pitch - 3 - rand() * 6;
        vowel(ms(110 + rand() * 160), pitch, next, a, b, level);
        pitch = next;
        if (rand() < 0.2) fricative(ms(50 + rand() * 60), 0.2 * level);
      }
      at += ms(40 + rand() * 120);
    }
    at += ms(300 + rand() * 700);
    const event = rand();
    if (event < 0.04) knock();
    else if (event < 0.08) cough();
    else if (event < 0.11) laugh();
    if (event < 0.11) at += ms(300 + rand() * 400);
    f0 = 110 + rand() * 90;
  }

  let peak = 0;
  for (const x of out) peak = Math.max(peak, Math.abs(x));
  const scale = peak > 0 ? 0.6 / peak : 1;
  for (let i = 0; i < out.length; i++) out[i] = out[i] * scale + noise() * 0.0006;
  return out;
}

/**
 * Describe a track in 20 ms frames: how much of it is sound, how many pauses
 * of at least 300 ms it has, and how many of its sounding frames are hiss-like
 * (high zero-crossing rate) or voiced (low).
 */
export function describe(samples, rate = 16000) {
  const size = Math.round(rate / 50);
  const frames = Math.floor(samples.length / size);
  let active = 0;
  let pauses = 0;
  let quietRun = 0;
  let hiss = 0;
  let voiced = 0;
  for (let f = 0; f < frames; f++) {
    let energy = 0;
    let crossings = 0;
    for (let i = f * size; i < (f + 1) * size; i++) {
      energy += samples[i] * samples[i];
      if (i > 0 && samples[i] >= 0 !== samples[i - 1] >= 0) crossings++;
    }
    const rms = Math.sqrt(energy / size);
    if (rms > 0.01) {
      if (quietRun >= 15) pauses++;
      quietRun = 0;
      active++;
      const zcr = crossings / size;
      if (zcr > 0.3) hiss++;
      else if (zcr < 0.1) voiced++;
    } else {
      quietRun++;
    }
  }
  return { activeShare: active / frames, pauses, hissFrames: hiss, voicedFrames: voiced };
}
