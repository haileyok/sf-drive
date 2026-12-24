/** The lamps that burn, and the trees by which one of them is drawn by chance. No card and no page in here, so that a worker can do it while one walks (src/tree.worker.ts). */
import { LAMP } from "./lamp";
import { MOST_LIGHTS, MOVING_LIGHTS } from "./most";

/** `lamps`: 16 numbers each | `tree`: 8 a branch | `trees`: where the one over those in the open and the one over those in rooms begin (in fours), with their numbers | `open`: 8 numbers for each that may light the air */
export interface Burning { n: number; lamps: Float32Array<ArrayBuffer>; tree: Uint32Array<ArrayBuffer>; trees: [number, number, number, number]; open: Float32Array<ArrayBuffer> }

const on = (F: Float32Array, o: number, hour: number, night: number) => { const a = F[o + 16], b = F[o + 17]; return a < 0 ? night > 0.35 : a === b ? true : a < b ? hour >= a && hour < b : hour >= a || hour < b; };
/** How far lamps in rooms and lamps in the open are taken along; the strong ones in the open further. */
const ROOMS = 150, OPEN = 420;      // beyond it wgsl/light.wgsl far_lamps goes on, by a map

/** Lamps of a tile of the city with its middle, or without one lamps that count everywhere. */
export interface Lamps { lamps: Float32Array<ArrayBuffer>; at?: [number, number] }
/** The lamps of all tiles so near that one of theirs may matter here. */
export function nearby(all: Lamps[], eye: [number, number]): Float32Array<ArrayBuffer> { const some = all.filter((l) => !l.at || Math.max(Math.abs(l.at[0] - eye[0]), Math.abs(l.at[1] - eye[1])) < 128 + OPEN + 40); if (some.length === 1) return some[0].lamps; const f = new Float32Array(some.reduce((a, l) => a + l.lamps.length, 0)); let o = 0; for (const l of some) { f.set(l.lamps, o); o += l.lamps.length; } return f; }
/** Which of all lamps `F` burn at this hour round `eye`, and the trees over them. */
export function burning(F: Float32Array, hour: number, night: number, eye: [number, number]): Burning {
  const all = F.length / LAMP, burn: number[] = [];
  for (let i = 0; i < all; i++) { const o = i * LAMP; if (!on(F, o, hour, night)) continue; const dx = F[o] - eye[0], dz = F[o + 2] - eye[1], d2 = dx * dx + dz * dz; if (d2 > (F[o + 18] ? ROOMS * ROOMS : OPEN * OPEN)) continue; burn.push(o); if (burn.length >= MOST_LIGHTS - MOVING_LIGHTS) break; }
  const n = burn.length, f = new Float32Array(Math.max(1, n) * 16), power = new Float32Array(n); burn.forEach((o, i) => { f.set(F.subarray(o, o + 16), i * 16); power[i] = F[o + 19]; });
  // two trees over them, those in the open and those in rooms: every branch knows where its lamps are and how strong they are together, so that one can be drawn by chance
  // without looking at the others, and a wall in the street doesn't ask the lamps behind it
  const u = new Uint32Array(Math.max(1, 2 * n) * 8), g = new Float32Array(u.buffer); let used = 0;
  const grow = (ids: number[]) => {
    const root = used++, stack: [number, number, number][] = [[root, 0, ids.length]];
    while (stack.length) {
      const [k, a, b] = stack.pop()!, o = k * 8, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]; let w = 0;
      for (let i = a; i < b; i++) { const p = ids[i] * 16; w += power[ids[i]]; for (let c = 0; c < 3; c++) { if (f[p + c] < lo[c]) lo[c] = f[p + c]; if (f[p + c] > hi[c]) hi[c] = f[p + c]; } }
      g.set([...lo, w, ...hi], o);
      if (b - a === 1) { u[o + 7] = (0x80000000 | ids[a]) >>> 0; continue; }
      const e = hi.map((v, c) => v - lo[c]), ax = e[0] > e[1] ? (e[0] > e[2] ? 0 : 2) : e[1] > e[2] ? 1 : 2, mid = (lo[ax] + hi[ax]) / 2; let i = a, j = b - 1;
      while (i <= j) if (f[ids[i] * 16 + ax] < mid) i++; else { const t = ids[i]; ids[i] = ids[j]; ids[j--] = t; }
      if (i === a || i === b) i = (a + b) >> 1;
      u[o + 7] = used; stack.push([used + 1, i, b], [used, a, i]); used += 2;
    }
    return root * 2;
  };
  const open: number[] = [], rooms: number[] = []; burn.forEach((o, i) => (F[o + 18] ? rooms : open).push(i));
  // branch numbers count from the start of `u`
  const trees: [number, number, number, number] = [open.length ? grow(open) : 0, open.length, rooms.length ? grow(rooms) : 0, rooms.length];
  // those in the open that are strong enough to light the air: place, strength, colour, whether they shine down
  const strong = open.filter((i) => power[i] > 25), air = new Float32Array(strong.length * 8); strong.forEach((i, k) => { air.set(f.subarray(i * 16, i * 16 + 3), k * 8); air[k * 8 + 3] = power[i]; air.set(f.subarray(i * 16 + 8, i * 16 + 11), k * 8 + 4); const o = i * 16; air[k * 8 + 7] = f[o + 3] === 1 && f[o + 5] < -0.5 ? 1 : 0; if (f[o + 3] === 1 && f[o + 5] >= -0.5) { const part = Math.min(1, (1 - f[o + 15]) * 0.75); for (let c = 3; c < 7; c++) air[k * 8 + c] *= part; } /* a floodlight on a wall lights only the air in its beam: taken for a bulb, City Hall's dome filled the square with orange fog */ if (f[o + 3] === 2) { const a = 4 * Math.hypot(f[o + 12], f[o + 13], f[o + 14]) * f[o + 15]; for (let c = 4; c < 7; c++) air[k * 8 + c] *= a; } });
  return { n, lamps: f, tree: u.slice(0, Math.max(1, used) * 8), trees, open: air };
}
