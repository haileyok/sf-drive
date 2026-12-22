/**
 * The sounds of sound.ts, made here away from the page's own thread when sound first starts: the coupe's flat six at six revs on and off load, a car's
 * four and the bus's diesel, noise, the crossings' ticks, pops on the overrun, people talking in a bar, a little jazz and the street's echo. Every
 * one is a loop whose end meets its start. Asked with the page's sample rate; answers with the arrays (handed over, not copied).
 */
export interface Made {
  revs: number[]; on: Float32Array[]; off: Float32Array[]; car: Float32Array; diesel: Float32Array; hiss: Float32Array; hiss2: Float32Array;
  slow: Float32Array; fast: Float32Array; crackle: Float32Array; babble: Float32Array; music: Float32Array; echoL: Float32Array; echoR: Float32Array;
}
/** the coupe's engine loops are made at these revs; between two of them both play, faster or slower, and cross over */
export const REVS = [800, 1700, 3000, 4600, 6400, 8400];
const TAU = Math.PI * 2;
let SR = 48000;

/** a repeatable random number generator */
function rng(seed: number): () => number {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}
/** an RBJ biquad over a whole array, in place */
function biquad(x: Float32Array, kind: "band" | "low" | "high", f: number, q: number, gain = 1): Float32Array {
  const w = (TAU * f) / SR, cw = Math.cos(w), a = Math.sin(w) / (2 * q), a0 = 1 + a;
  let b0: number, b1: number, b2: number;
  if (kind === "band") { b0 = a; b1 = 0; b2 = -a; } else if (kind === "low") { b0 = (1 - cw) / 2; b1 = 1 - cw; b2 = b0; } else { b0 = (1 + cw) / 2; b1 = -(1 + cw); b2 = b0; }
  b0 *= gain / a0; b1 *= gain / a0; b2 *= gain / a0;
  const a1 = (-2 * cw) / a0, a2 = (1 - a) / a0;
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let n = 0; n < x.length; n++) { const x0 = x[n], y = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2; x2 = x1; x1 = x0; y2 = y1; y1 = y; x[n] = y; }
  return x;
}
function normalise(x: Float32Array, peak = 0.9): Float32Array { let m = 1e-9; for (let n = 0; n < x.length; n++) m = Math.max(m, Math.abs(x[n])); const k = peak / m; for (let n = 0; n < x.length; n++) x[n] *= k; return x; }
/** white noise, repeatable */
function noise(seconds: number, seed: number): Float32Array { const R = rng(seed), x = new Float32Array(Math.round(seconds * SR)); for (let n = 0; n < x.length; n++) x[n] = R() * 2 - 1; return x; }

/**
 * One loop of an engine at `rpm`: `cyl` exhaust pulses per two turns, each cylinder a little different (that is where the off-beat burble comes from),
 * through the exhaust's resonances [Hz, Q, gain on load, gain off load]. On load the pulses are sharper, with more of the high resonances and some rasp;
 * off load they are soft and dull. The pulses repeat exactly and the filters run over four rounds of them, so that the loop's end meets its start.
 */
function engine(rpm: number, cyl: number, on: boolean, formants: number[][], seed: number): Float32Array {
  const per = Math.round((120 / rpm) * SR), cycles = Math.max(2, Math.ceil((0.3 * SR) / per)), L = per * cycles, R = rng(seed);
  const amp: number[] = [], late: number[] = [];
  for (let k = 0; k < cyl; k++) { amp.push(1 + (k % 2 ? 0.12 : -0.08) + (R() - 0.5) * 0.16); late.push((R() - 0.5) * 0.05); }
  const rasp = noise(L / SR, seed + 1), one = new Float32Array(L), tr = ((on ? 0.07 : 0.12) * per) / cyl, len = Math.floor(per * 0.9);
  const pulse = new Float32Array(len);
  for (let i = 0; i < len; i++) { const t = i / tr; pulse[i] = t * Math.exp(1 - t); }
  const dry = on ? 1 : 0.6, grit = on ? 0.35 : 0.08;
  for (let c = 0; c < cycles; c++) for (let k = 0; k < cyl; k++) {
    const at = Math.floor(c * per + ((k + late[k]) * per) / cyl), a = amp[k] * (1 + (R() - 0.5) * (on ? 0.1 : 0.05));
    for (let i = 0; i < len; i++) { const n = (at + i) % L, v = pulse[i] * a; one[n] += v * (dry + grit * rasp[n]); }
  }
  const x = new Float32Array(L * 4);
  for (let r = 0; r < 4; r++) x.set(one, r * L);
  const sum = biquad(x.slice(), "low", on ? 900 : 380, 0.7, 0.6), y = new Float32Array(x.length);
  for (const [f, q, gOn, gOff] of formants) { y.set(x); biquad(y, "band", f, q, on ? gOn : gOff); for (let n = 0; n < x.length; n++) sum[n] += y[n]; }
  biquad(sum, "high", 28, 0.7);
  return normalise(sum.slice(L * 3, L * 4), 0.8);
}

/** a click train: `period` seconds apart, each a short decaying tone */
function ticks(period: number, f: number, decay: number, seconds: number): Float32Array {
  const x = new Float32Array(Math.round(seconds * SR)), step = Math.round(period * SR);
  for (let s = 0; s < x.length; s += step) for (let i = 0; i < decay * 6 * SR && s + i < x.length; i++) { const t = i / SR; x[s + i] += Math.sin(TAU * f * t) * Math.exp(-t / decay) + (i < 24 ? (1 - i / 24) * 0.6 : 0); }
  return normalise(x, 0.8);
}

/** pops of an engine on the overrun: a loop of random cracks */
function crackle(seconds: number, seed: number): Float32Array {
  const R = rng(seed), x = new Float32Array(Math.round(seconds * SR));
  for (let s = 0; s < x.length; s += Math.round((0.02 + R() * 0.09) * SR)) {
    const a = 0.3 + R() * 0.7, len = Math.round((0.004 + R() * 0.012) * SR);
    for (let i = 0; i < len && s + i < x.length; i++) x[s + i] += a * (R() * 2 - 1) * Math.exp(-i / (len * 0.3));
  }
  return normalise(biquad(x, "band", 900, 0.8), 0.9);
}

/** many people talking at once, inside: syllables of filtered noise with changing vowels, now and then a laugh */
function babble(seconds: number, seed: number): Float32Array {
  const R = rng(seed), L = Math.round(seconds * SR), out = new Float32Array(L), env = new Float32Array(L), a1 = new Float32Array(L), a2 = new Float32Array(L);
  for (let v = 0; v < 7; v++) {
    env.fill(0);
    let t = R() * 0.5;
    while (t < seconds) {
      const dur = 0.08 + R() * 0.18, a = 0.4 + R() * 0.6, s0 = Math.round(t * SR), n = Math.round(dur * SR);
      for (let i = 0; i < n && s0 + i < L; i++) env[s0 + i] = Math.max(env[s0 + i], a * Math.sin((Math.PI * i) / n));
      t += dur + (R() < 0.15 ? 0.4 + R() * 0.8 : R() * 0.08);
    }
    for (let n = 0; n < L; n++) a1[n] = R() * 2 - 1;
    a2.set(a1);
    biquad(a1, "band", 450 + R() * 400, 4); biquad(a2, "band", 1200 + R() * 900, 6);
    for (let n = 0; n < L; n++) out[n] += (a1[n] + 0.6 * a2[n]) * env[n];
  }
  for (let k = 0; k < 3; k++) {
    const s0 = Math.round(R() * (seconds - 1) * SR), f = 220 + R() * 200, n = Math.round(0.09 * SR);
    for (let b = 0; b < 5; b++) for (let i = 0; i < n; i++) { const m = (s0 + Math.round(b * 0.16 * SR) + i) % L, t = i / SR; out[m] += 0.25 * Math.sin(TAU * f * t + Math.sin(TAU * f * 2 * t)) * Math.sin((Math.PI * i) / n); }
  }
  // the ends cross over, so the loop has no seam
  const x = Math.round(0.25 * SR);
  for (let i = 0; i < x; i++) { const w = i / x; out[i] = out[i] * w + out[L - x + i] * (1 - w); }
  return normalise(out.slice(0, L - x), 0.8);
}

/** a little jazz through a wall: four bars at 120 a minute, walking bass, piano on two and four, brushes; a loop of 8 s */
function music(): Float32Array {
  const L = 8 * SR, out = new Float32Array(L), beat = SR / 2, R = rng(77);
  const add = (at: number, f: number, dur: number, a: number, parts: number[], decay: number) => {
    const n = Math.round(dur * SR), w = (TAU * f) / SR;
    for (let i = 0; i < n; i++) {
      const e = a * Math.exp(-i / (decay * SR)) * Math.min(1, i / 60);
      let v = 0;
      for (let p = 0; p < parts.length; p++) v += parts[p] * Math.sin(w * (p + 1) * i);
      out[(at + i) % L] += e * v;
    }
  };
  const hz = (m: number) => 440 * 2 ** ((m - 69) / 12);
  // Gm7, C7, Fmaj7, D7: walking quarters and the chords
  const walk = [43, 46, 50, 48, 48, 52, 55, 53, 41, 45, 48, 50, 50, 54, 57, 50], chords = [[55, 58, 62, 65], [52, 55, 58, 62], [57, 60, 64, 65], [54, 57, 60, 62]];
  walk.forEach((m, k) => add(k * beat, hz(m - 12), 0.5, 0.5, [1, 0.5, 0.2], 0.25));
  chords.forEach((ch, bar) => { for (const b of [1, 3]) for (const m of ch) add(bar * 4 * beat + b * beat + Math.round(beat * 0.08), hz(m), 0.6, 0.09, [1, 0.35, 0.15, 0.05], 0.3); });
  for (let k = 0; k < 32; k++) { const at = Math.floor(k / 2) * beat + (k % 2 ? Math.round(beat * 0.66) : 0), a = k % 2 ? 0.05 : 0.08; for (let i = 0; i < 0.08 * SR; i++) out[(at + i) % L] += a * (R() * 2 - 1) * Math.exp(-i / (0.025 * SR)); }
  return normalise(biquad(out, "low", 3500, 0.7), 0.8);
}

/** the street's echo, one ear: two seconds of decaying noise, darker as it fades */
function echo(seed: number): Float32Array {
  const L = Math.round(2.2 * SR), R = rng(seed), x = new Float32Array(L);
  let lp = 0;
  for (let n = 0; n < L; n++) { const t = n / SR, k = 0.15 + 0.8 * Math.exp(-t / 0.5); lp += k * (R() * 2 - 1 - lp); x[n] = n < 0.012 * SR ? 0 : lp * Math.exp(-t / 0.55); }
  return normalise(x, 0.5);
}

/** all of it, at sample rate `sr` */
export function make(sr: number): Made {
  SR = sr;
  // the flat six's two pipes and silencers
  const F6 = [[90, 1.4, 1, 1], [230, 2.2, 1.1, 0.7], [470, 3, 0.9, 0.35], [1100, 3.5, 0.55, 0.12], [2300, 4.5, 0.3, 0.04], [4200, 4, 0.12, 0.01]];
  const F4 = [[110, 1.5, 1, 1], [320, 2.5, 0.7, 0.5], [800, 3, 0.35, 0.15], [1900, 4, 0.12, 0.04]];
  const FD = [[70, 1.4, 1, 1], [190, 2, 0.9, 0.6], [520, 3, 0.5, 0.2], [1300, 4, 0.2, 0.05]];
  return {
    revs: REVS, on: REVS.map((r, i) => engine(r, 6, true, F6, 100 + i)), off: REVS.map((r, i) => engine(r, 6, false, F6, 200 + i)),
    car: engine(1000, 4, true, F4, 300), diesel: engine(700, 6, true, FD, 400), hiss: noise(2.3, 3), hiss2: noise(3.1, 4),
    slow: ticks(1, 1050, 0.006, 1), fast: ticks(0.1, 1500, 0.004, 1), crackle: crackle(1.7, 11), babble: babble(5, 21), music: music(), echoL: echo(5), echoR: echo(6),
  };
}

onmessage = (e: MessageEvent<number>) => {
  const m = make(e.data), all = [...m.on, ...m.off, m.car, m.diesel, m.hiss, m.hiss2, m.slow, m.fast, m.crackle, m.babble, m.music, m.echoL, m.echoR];
  (postMessage as (m: unknown, t: Transferable[]) => void)(m, all.map((a) => a.buffer));
};
