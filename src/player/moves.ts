import type { Rig } from "./rig";

/** Rows of numbers, one per moment: 14 turns of the upper body, the hips' place, 8 numbers for each foot (blender/player/moves.py). */
export const UPPER = 14, HIPS = UPPER * 4, FEET = HIPS + 3, ROW = FEET + 16;
/** of a foot: beside and ahead of the person's middle, height of the sole, turns down, out, sideways, bend of the toes, way of the knee */
export const FX = 0, FZ = 1, FH = 2, PITCH = 3, YAW = 4, ROLL = 5, TOE = 6, KNEE = 7;

export interface Gait {
  name: string; cycles: number; frames: number;
  /** metres and seconds of a cycle as recorded */
  speed: number; period: number;
  /** share of a cycle a foot is on the ground */
  off: number;
  /** first number in `data` */
  at: number;
  /** how far ahead of her the heel comes down */
  reach: number;
}

export class Moves {
  private constructor(readonly data: Float32Array, readonly up: string[], readonly gait: Record<string, Gait>) {}

  static async load(url: string): Promise<Moves> {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${r.url}: ${r.status}`);
    const b = await r.arrayBuffer(), n = new DataView(b).getUint32(0, true), h = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))) as { up: string[]; size: number; gaits: Gait[] };
    if (h.size !== ROW || h.up.length !== UPPER) throw new Error(`${url}: made for another program`);
    const raw = new Int16Array(b, 4 + n), data = new Float32Array(raw.length);
    for (let i = 0; i < raw.length; i++) data[i] = raw[i] / 16384;
    for (const g of h.gaits) { g.reach = 0; for (let c = 0; c < g.cycles; c++) g.reach += data[g.at + c * g.frames * ROW + FEET + FZ] / g.cycles; }
    return new Moves(data, h.up, Object.fromEntries(h.gaits.map((g) => [g.name, g])));
  }

  /**
   * Adds `share` of a gait at `phase` (in cycles) to a row; `s`: longer or shorter steps than recorded; `off`: share of a cycle the feet are on the ground now, `offs`: that
   * of each foot in this step. Whoever runs faster than the recording lifts them sooner: the recorded moments are moved so that every foot leaves and comes down when it does, and the
   * body rides over it.
   */
  add(g: Gait, phase: number, share: number, s: number, off: number, offs: readonly number[], out: Float32Array): void {
    const whole = Math.floor(phase), ph = phase - whole;
    // the body is led to those moments and back without a jolt
    const w = Math.sin(2 * Math.PI * ph), body = off < g.off && g.off < 0.5 ? ph + (g.off - off) * w * w : ph;
    this.lay(g, whole + body, share, 0, FEET, out);
    for (let k = 0; k < 2; k++) {
      const t = phase + k * 0.5, from = Math.floor(t), p = t - from, lift = offs[k], own = from - k * 0.5 + (p < lift ? (p * g.off) / lift : g.off + ((p - lift) * (1 - g.off)) / (1 - lift)), o = FEET + k * 8;
      const z = out[o + FZ];
      this.lay(g, own, share, o, o + 8, out);
      out[o + FZ] = z + (out[o + FZ] - z) * s;
    }
  }
  /** the row at a moment: a curve through the four rows around it, for between two of them she moves on for several frames */
  private lay(g: Gait, phase: number, share: number, from: number, to: number, out: Float32Array): void {
    const d = this.data, all = g.cycles * g.frames, f = (phase - Math.floor(phase / g.cycles) * g.cycles) * g.frames, i = Math.floor(f), u = f - i, u2 = u * u, u3 = u2 * u;
    const a = g.at + ((i + all - 1) % all) * ROW, b = g.at + (i % all) * ROW, c = g.at + ((i + 1) % all) * ROW, e = g.at + ((i + 2) % all) * ROW;
    const A = share * 0.5 * (2 * u2 - u - u3), B = share * 0.5 * (3 * u3 - 5 * u2 + 2), C = share * 0.5 * (4 * u2 + u - 3 * u3), E = share * 0.5 * (u3 - u2);
    for (let k = from; k < to; k++) out[k] += d[a + k] * A + d[b + k] * B + d[c + k] * C + d[e + k] * E;
  }
}

/** Standing at ease with the weight on the left leg; angles in degrees about x (forward down), y (to the right), z (left side down). */
const EASE: Record<string, [number, number, number]> = {
  hips: [2, -4, -4.5], spine1: [-3, 1, 3], spine2: [0, 1, 2.6], chest: [1.5, 2, 1.6], neck: [3, 0, -1], head: [-3.5, 1, -2.2],
  clavL: [0, 0, 1], uarmL: [2, 0, 7], farmL: [-6, 0, 16], handL: [13, 0, 8],
  clavR: [0, 0, 0], uarmR: [4, 0, -13], farmR: [-9, 0, -16], handR: [12, 0, -8],
};
const EASE_HIPS = [-0.036, -0.012, 0.004];
//                       beside  ahead  h  pitch  yaw  roll toe knee
const EASE_L = [-0.074, -0.012, 0, 0, -0.02, 0, 0, -0.04], EASE_R = [0.092, 0.045, 0, 0, 0.12, 0, 0, 0.16];

/** the two rows of standing: weight on the left leg, weight on the right leg */
export function standing(up: string[]): [Float32Array, Float32Array] {
  const l = new Float32Array(ROW), r = new Float32Array(ROW);
  up.forEach((b, i) => {
    const [x, y, z] = (EASE[b] ?? [0, 0, 0]).map((v) => (v * Math.PI) / 360), sx = Math.sin(x), cx = Math.cos(x), sy = Math.sin(y), cy = Math.cos(y), sz = Math.sin(z), cz = Math.cos(z);
    // z, then x, then y
    const q = [sx * cy * cz + cx * sy * sz, cx * sy * cz - sx * cy * sz, cx * cy * sz - sx * sy * cz, cx * cy * cz + sx * sy * sz];
    l.set(q, i * 4);
    const o = b.endsWith("L") ? b.slice(0, -1) + "R" : b.endsWith("R") ? b.slice(0, -1) + "L" : b;
    r.set([q[0], -q[1], -q[2], q[3]], up.indexOf(o) * 4);
  });
  l.set(EASE_HIPS, HIPS); r.set([-EASE_HIPS[0], EASE_HIPS[1], EASE_HIPS[2]], HIPS);
  const other = (f: number[]) => f.map((v, i) => (i === FX || i === YAW || i === ROLL || i === KNEE ? -v : v));
  l.set(EASE_L, FEET); l.set(EASE_R, FEET + 8);
  r.set(other(EASE_R), FEET); r.set(other(EASE_L), FEET + 8);
  return [l, r];
}

const minus = (a: number[], b: number[]) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const over = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a: number[]) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
type Q = [number, number, number, number];
const about = (v: number[], deg: number): Q => { const a = (deg * Math.PI) / 360, s = Math.sin(a); return [v[0] * s, v[1] * s, v[2] * s, Math.cos(a)]; };
const times = (a: Q, b: Q): Q => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];

/** Hands: 0 = hanging at ease, 1 = running, loosely closed. Both hands, all fingers: together, each bent a little more than the one before it. */
export function fingers(rig: Rig, closed: number): void {
  const at = (n: string) => { const i = rig.index(n) * 3; return [rig.at[i], rig.at[i + 1], rig.at[i + 2]]; }, set = (n: string, q: Q) => rig.q.set(q, rig.index(n) * 4), c = closed;
  for (const [s, k] of [["L", 1], ["R", -1]] as const) {
    const m = unit(minus(at("middle2" + s), at("middle1" + s))), across = minus(at("index1" + s), at("pinky1" + s));
    let palm = unit(over(across, m)); if (palm[0] * k < 0) palm = palm.map((v) => -v);
    const each: [string, number, number, number][] = [["index", 22, 34, 3], ["middle", 30, 42, 0], ["ring", 36, 46, -3], ["pinky", 40, 46, -7]];
    for (const [f, a, b, spread] of each) {
      const d = unit(minus(at(f + "2" + s), at(f + "1" + s))), flat = unit(d.map((v, i) => v - palm[i] * dot(d, palm))), side = Math.asin(Math.max(-1, Math.min(1, dot(over(flat, m), palm)))) * 57.3, bend = unit(over(m, palm));
      const next = times(about(bend, a + 34 * c), about(palm, side * 0.9 + spread * k));
      set(f + "1" + s, next); set(f + "2" + s, about(unit(over(d, palm)), b + 34 * c));
    }
    // the thumb lies along the first finger
    const t = unit(minus(at("thumb2" + s), at("thumb1" + s))), to = unit([0, 1, 2].map((i) => m[i] + palm[i] * (0.34 + 0.25 * c) + unit(across)[i] * 0.10)), ax = over(t, to), far = Math.asin(Math.min(1, Math.hypot(...ax))) * 57.3;
    set("thumb1" + s, about(unit(ax), far * 0.95)); set("thumb2" + s, about(unit(over(t, palm)), 12 + 22 * c));
  }
  rig.grip();
}
