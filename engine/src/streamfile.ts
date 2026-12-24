/**
 * moves_traffic.streams.bin (engine/export/streams.mjs): the lanes of the city's busier streets, along which the lights of cars move by night for whoever
 * sees them from afar (src/streams.ts, wgsl/streams.wgsl), and the cars on them. No imports, so that tests in node can read it too.
 */

/** Share of the cars of a lane without signals that are there: the others make the gaps between groups (wgsl/streams.wgsl KEEP). */
export const KEEP = 0.8;
/** How busy the streets are at an hour, against half past nine in the evening, for which the file has its cars an hour (wgsl/streams.wgsl busy()). */
export function busy(h: number): number {
  const sm = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }, hh = h < 4 ? h + 24 : h;
  return (0.2 + 1.1 * sm(4, 7.5, hh) * (1 - sm(20, 28, hh)) + 0.5 * Math.exp(-(((h - 8) / 1.3) ** 2)) + 0.6 * Math.exp(-(((h - 17.5) / 1.6) ** 2))) / BUSY_AT;
}
/** busy() before it is divided: at half past nine, and at the busiest hour (half past five; wgsl/streams.wgsl BUSIEST) */
const BUSY_AT = 1.1996, BUSIEST_RAW = 1.9;
export const BUSIEST = BUSIEST_RAW / BUSY_AT;

export interface StreamData {
  /** each point x, y, z (scene x, z; world y), 0 */
  points: Float32Array;
  /** each lane 8 words: first point, points | kind << 16, metres between points, m/s, share of the cycle in which its cars come (1: no signals),
   *  cycle (s), when in it they begin to come (s), cars an hour */
  lanes: ArrayBuffer;
  /** each car its lane and where on it at time 0 (0-1, f32 bits) */
  cars: Uint32Array;
  /** how many lanes, how many cars, how many of these are seen at a time at half past nine */
  nLanes: number; nCars: number; seen: number;
}

/** The lanes, and on them so many cars that some `most` are seen at a time at the busiest hour at most (fewer where the streets carry fewer; at half past nine
 *  1 / BUSIEST of them, at night fewer still). Null if the bytes aren't such a file. */
export function readStreams(buf: ArrayBuffer, most = 9000, seed = 0x51f15e): StreamData | null {
  if (buf.byteLength < 16) return null;
  const d = new DataView(buf), b = new Uint8Array(buf);
  if (b[0] !== 0x53 || b[1] !== 0x46 || b[2] !== 0x53 || b[3] !== 0x31) return null;
  const L = d.getUint32(4, true), P = d.getUint32(8, true);
  let q = 16 + L * 28;
  if (q + (P - L) * 3 !== buf.byteLength) return null;
  const points = new Float32Array(P * 4), lanes = new ArrayBuffer(L * 32), lu = new Uint32Array(lanes), lf = new Float32Array(lanes), seen = new Float64Array(L);
  let k = 0, all = 0;
  for (let i = 0; i < L; i++) {
    const o = 16 + i * 28, n = d.getUint16(o + 16, true);
    if (n < 2) return null;
    let x = d.getFloat32(o, true), z = d.getFloat32(o + 4, true), y = d.getFloat32(o + 8, true);
    const step = d.getFloat32(o + 12, true), speed = Math.max(1, b[o + 18] / 4), share = b[o + 19] === 255 ? 1 : Math.max(0.1, b[o + 19] / 255), flow = d.getUint16(o + 20, true);
    const cycle = Math.max(20, b[o + 22]), kind = b[o + 24];
    lu[i * 8] = k; lu[i * 8 + 1] = n | (kind << 16); lf[i * 8 + 2] = step; lf[i * 8 + 3] = speed; lf[i * 8 + 4] = share; lf[i * 8 + 5] = cycle; lf[i * 8 + 6] = (b[o + 23] / 256) * cycle; lu[i * 8 + 7] = flow;
    for (let j = 0; j < n; j++, k++) {
      if (j) { x += d.getInt8(q) / 8; z += d.getInt8(q + 1) / 8; y += d.getInt8(q + 2) / 20; q += 3; }
      points[k * 4] = x; points[k * 4 + 1] = y; points[k * 4 + 2] = z;
    }
    seen[i] = ((flow / 3600) * (n - 1) * step) / speed;
    all += seen[i];
  }
  // so many on each lane that its share of the cycle (or KEEP) of them are there; evenly, give or take
  let s = seed >>> 0;
  const rnd = () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const scale = all * BUSIEST > most ? most / (all * BUSIEST) : 1, out: number[] = [], f = new Float32Array(1), fu = new Uint32Array(f.buffer);
  let shown = 0;
  for (let i = 0; i < L; i++) {
    const share = lf[i * 8 + 4], want = (seen[i] * scale * BUSIEST) / (share < 1 ? share : KEEP), n = Math.floor(want + rnd());
    shown += seen[i] * scale;
    for (let j = 0; j < n; j++) { f[0] = (j + 0.5 + 0.8 * (rnd() - 0.5)) / n; out.push(i, fu[0]); }
  }
  return { points, lanes, cars: Uint32Array.from(out), nLanes: L, nCars: out.length / 2, seen: shown };
}
