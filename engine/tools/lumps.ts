/** Pieces of geometry with corners of their own, for tools/tile.ts and top.ts: how they are put together, placed, made coarser (cells.worker.ts) and written as units (unitpack.ts). */
import { copyFileSync, existsSync, mkdirSync, openSync, readFileSync, readSync, closeSync, rmSync, statSync, writeSync, writeFileSync } from 'node:fs';
import { execFile } from 'node:child_process';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { gzip } from 'node:zlib';
import { promisify } from 'node:util';
import { Worker } from 'node:worker_threads';
import { small } from './unitpack.ts';
import type { Lump, Task } from './cells.worker.ts';
export type { Lump } from './cells.worker.ts';

export const BASE = process.env.SF_ENGINE ?? join(homedir(), 'scratch-ref/sf-drive/engine'), THREADS = Number(process.env.SF_THREADS ?? 4);
export const readWords = (p: string): Uint32Array<ArrayBuffer> => { const n = statSync(p).size, b = new Uint8Array(Math.ceil(n / 4) * 4), h = openSync(p, 'r'); for (let q = 0; q < n;) q += readSync(h, b, q, Math.min(n - q, 1 << 30), q); closeSync(h); return new Uint32Array(b.buffer); };
export const writeWords = (p: string, a: ArrayBufferView) => { const h = openSync(p, 'w'), b = new Uint8Array(a.buffer as ArrayBuffer, a.byteOffset, a.byteLength); for (let q = 0; q < b.length;) q += writeSync(h, b, q, Math.min(b.length - q, 1 << 30)); closeSync(h); };
export const none = (): Lump => ({ v: new Uint32Array(0), idx: new Uint32Array(0), mats: new Uint32Array(0) });

/** metres of a cell's side; nearest eye it is made for. The one of 256 m is a tile of the city; those above it lie over 8 x 8 tiles. A cell gives way only when all below it are there, so one far wider than
 *  those makes much come early that isn't near. */
export const PAINTED = 5;      // from this level on
export const LEVELS = [{ size: 32, from: 0 }, { size: 32, from: 16 }, { size: 64, from: 40 }, { size: 64, from: 80 }, { size: 128, from: 160 }, { size: 256, from: 400 }, { size: 512, from: 1200 }], TILE = 5, TOP = 6, FIRST = 3;
/** how far a shape may be off, metres: so many pixels of a picture 1440 lines high */
export const tolAt = (l: number) => LEVELS[l].from * 0.0006 * [0, 1.4, 1.8, 2, 2, 2, 2][l], leafAt = (l: number) => (l < 2 ? 0 : LEVELS[l].from * 0.0006 * [0, 0, 4, 5, 6, 9, 9][l]);

export interface Mats { families: string[]; materials: string[]; words: Uint32Array }
/** What the simplifier has to know about every material. */
export class Kinds {
  /* hair of strands gets fewer and thicker ones; a cap with painted strands (p[9] = 1, hair.wgsl) is a shape like any other */
  readonly near: Uint8Array; readonly mid: Uint8Array; readonly far: Uint8Array; readonly top: Uint8Array; readonly timed: Uint8Array; readonly gone: Uint8Array; readonly close: Uint8Array; readonly never: Uint8Array; private readsWord: boolean[]; readonly m: Mats;
  constructor(m: Mats) {
    this.m = m;
    const Q = m.words, F = new Float32Array(Q.buffer, Q.byteOffset, Q.length), n = m.materials.length, kinds = new Uint8Array(n); this.readsWord = m.families.map((f) => { const p = join(import.meta.dirname, `../wgsl/surfaces/${f}.wgsl`); return existsSync(p) && /\bh\.ix\b/.test(readFileSync(p, 'utf8')); });
    for (let i = 0; i < n; i++) { const flags = Q[i * 32 + 1], label = m.materials[i]; kinds[i] = /^ground\/(asphalt|walk|lot|terrain|kerb|grass|gutter|yard|deck|concrete)/.test(label) ? 1 : (flags & 3) !== 0 && /leaves|leaf|twig|frond|fern|floret|blade|serrate|spray|lavender|needle|grass|far_|ivy|foliage/i.test(label) ? (/twig/i.test(label) && !/label/.test(label) ? 5 : 2) : m.families[Q[i * 32]] === 'hair' && F[i * 32 + 29] !== 1 ? 4 : /^houses\/(sign paint|letter returns|lit letters|gold leaf)/.test(label) ? 7 : /^beyond\/wall [^p]/.test(label) ? 3 : 0; }
    this.mid = kinds; this.timed = Uint8Array.from(kinds, (_, i) => (Q[i * 32 + 1] & 32 ? 1 : 0));                   // their corners' words say when they burn
    this.far = Uint8Array.from(kinds, (k) => (k === 1 ? 6 : k === 7 ? 0 : k));                                                     // far off even the ground's borders may give
    this.top = this.far.map((k, i) => (k === 3 && /^beyond/.test(m.materials[i]) ? 0 : k));                         // walls of the city beyond the map (export/beyond.py), two triangles each with rows of windows: whole except in the coarsest level
    this.gone = Uint8Array.from(kinds, (_, i) => (/^ground\/(joint|weed)|^grass\//.test(m.materials[i]) ? 1 : 0));              // what lies in cracks a hand wide and less: nobody sees it from 80 m on
    this.close = Uint8Array.from(kinds, (_, i) => (/^grass\//.test(m.materials[i]) ? 1 : 0));                         // the lawns' blades (export/grass.py): only near by; from 16 m on the ground's picture is the lawn
    this.near = Uint8Array.from(kinds, (k, i) => (m.families[Q[i * 32]] === 'car_paint' ? 3 : k)); this.never = new Uint8Array(n);     // near by, lacquer keeps every triangle: it mirrors the street
  }
  /** Does the surface of any of these triangles look at the word of the thing it is part of? */
  wordy(l: Lump): boolean { return l.mats.some((q) => this.readsWord[this.m.words[q * 32]]); }
}

/** The workers that make lumps coarser. */
export class Coarser {
  private pool: { w: Worker; busy: boolean }[] = []; private waiting: { t: Task; done: (l: Lump) => void }[] = []; private open = new Map<number, (l: Lump) => void>(); private n = 0; private readonly k: Kinds;
  constructor(k: Kinds, threads = THREADS) {
    this.k = k;
    for (let i = 0; i < threads; i++) { const f = { w: new Worker(new URL('./cells.worker.ts', import.meta.url)), busy: false }; f.w.on('message', (r: { id: number; lump: Lump }) => { f.busy = false; const d = this.open.get(r.id)!; this.open.delete(r.id); d(r.lump); this.push(); }); f.w.on('error', (e) => { throw e; }); this.pool.push(f); }
  }
  private push() { for (const f of this.pool) { if (f.busy) continue; const j = this.waiting.pop(); if (!j) return; f.busy = true; this.open.set(j.t.id, j.done); f.w.postMessage(j.t); } }
  /** `scale`: how many times as big the thing stands there; `lock`, `off`: corners on these lines stay (cells.worker.ts); `bends`: a body, whose corners' words are bones; `paint`: it has its colours in its
   *  corners (painted); `most`: no more triangles than that, however coarse it gets. */
  async make(lump: Lump, level: number, o: { scale?: number; lock?: number; off?: [number, number]; bends?: boolean; paint?: number; most?: number } = {}): Promise<Lump> {
    // lit windows are as coarse as can be from the start
    if (o.paint) { const [win, rest] = parted(lump, (m) => LIT.test(this.k.m.materials[m])); if (win.mats.length && rest.mats.length) { const w = level >= TOP ? fewer(win) : win; return joined([w, await this.make(rest, level, { ...o, most: o.most && Math.round(Math.max(o.most * 0.5, o.most - w.mats.length)) })].filter((q) => q.mats.length)); } }
    // what shines at night (lit floors, crowns, signs) is little, and would be the first to go where the rest has to get very coarse: by itself, only as coarse as one can't see
    if (o.paint && o.most) {
      const plain = this.k.m.materials.indexOf('far/plain'), [lit, rest] = parted(lump, (m) => m !== plain); if (lit.mats.length && rest.mats.length) { const { most, ...open } = o; let a = await this.once(lit, level, 1, open); if (a.mats.length > most * 0.4) a = await this.make(lit, level, { ...open, most: Math.round(most * 0.4) }); const b = await this.make(rest, level, { ...o, most: most - a.mats.length }); return joined([a, b].filter((q) => q.mats.length)); }
    }
    let l = lump; for (let by = 1; ; by *= 1.5) { l = await this.once(l, level, by, o); if (!o.most || l.mats.length <= o.most * 1.15) return l; if (by > 5) return this.once(l, level, 1, { ...o, share: o.most / l.mats.length }); }
  }
  private once(lump: Lump, level: number, by: number, { scale: size = 1, lock = 0, off = [0, 0], bends = false, paint = 0, share = 0 }: { scale?: number; lock?: number; off?: [number, number]; bends?: boolean; paint?: number; share?: number }): Promise<Lump> {
    if (!lump.mats.length) return Promise.resolve(lump); const k = this.k, l = level, scale = size / by;
    return new Promise<Lump>((done) => {
      this.waiting.push({ t: { id: this.n++, lump, lock, off, paint, share, shut: l === 3 ? 0.03 : 0, even: l < 4 ? 0 : l === 4 ? 6 : 12, tol: tolAt(l) / scale, leaf: leafAt(l) / scale, cover: [1e9, 14, 10, 7, 5, 2.5, 2][l] / by, corners: [0, 4, 4, 4, 4, 4, 4][l], swell: [1, 1.28, 1, 1, 1, 1, 1][l], twigs: [1, 1, 2.5, 3, 4, 1e9, 1e9][l] * by, stout: [1, 1, 1.7, 1.8, 2, 1, 1][l], hairs: [1, 5, 14, 28, 60, 100, 100][l], skip: [1, 2, 4, 8, 20, 20, 20][l], bend: [4, 2, 0.8, 0.5, 0.4, 0.3, 0.3][l], slide: [0.7, 0.4, 0.08, 0.02, 0, 0, 0][l], kinds: l < 2 ? k.near : l === TOP ? k.top : l > 2 ? k.far : k.mid, gone: l > 2 ? k.gone : l > 0 ? k.close : null, apart: bends ? k.never : l < 2 ? null : k.timed }, done });
      this.waiting.sort((a, b) => a.t.lump.mats.length - b.t.lump.mats.length); this.push();
    });
  }
  end() { for (const f of this.pool) void f.w.terminate(); }
}

const LIT = /^houses\/room back lit/, AHEAD = 0.5;
/** Lit windows (Painter.windows: two triangles each) for the farthest level, where one is less than a pixel: every other one, by its place, twice as large and further before its front. */
function fewer(l: Lump): Lump {
  const v = l.v.slice(), f = new Float32Array(v.buffer), idx: number[] = [], mats: number[] = [];
  for (let k = 0; k + 1 < l.mats.length; k += 2) { const c = [0, 1, 2].map((q) => l.idx[k * 3 + q]).concat(l.idx[k * 3 + 5]), m = [0, 1, 2].map((e) => (f[c[0] * 8 + e] + f[c[2] * 8 + e]) / 2); if (((Math.imul(Math.floor(m[0] * 3), 73856093) ^ Math.imul(Math.floor(m[1] * 3), 19349663) ^ Math.imul(Math.floor(m[2] * 3), 83492791)) >>> 9) & 1) continue;
    const n = oct(v[c[0] * 8 + 3] | 0); for (const q of c) for (let e = 0; e < 3; e++) f[q * 8 + e] = m[e] + (f[q * 8 + e] - m[e]) * Math.SQRT2 + n[e] * 0.8; idx.push(...l.idx.subarray(k * 3, k * 3 + 6)); mats.push(l.mats[k], l.mats[k + 1]); }
  return { v, idx: Uint32Array.from(idx), mats: Uint32Array.from(mats) };
}

/** A lump in two: the triangles whose material is asked for, and the others. */
export function parted(l: Lump, of: (m: number) => boolean): [Lump, Lump] {
  const is = l.mats.map((m) => (of(m) ? 1 : 0)), some = is.reduce((a, b) => a + b, 0); if (!some || some === l.mats.length) return some ? [l, none()] : [none(), l];
  return [1, 0].map((w) => { const num = new Map<number, number>(), from: number[] = [], idx: number[] = [], mats: number[] = []; for (let k = 0; k < l.mats.length; k++) { if (is[k] !== w) continue; mats.push(l.mats[k]); for (let c = 0; c < 3; c++) { const q = l.idx[k * 3 + c]; let n = num.get(q); if (n === undefined) { num.set(q, (n = from.length)); from.push(q); } idx.push(n); } } const v = new Uint32Array(from.length * 8); from.forEach((q, i) => v.set(l.v.subarray(q * 8, q * 8 + 8), i * 8)); return { v, idx: Uint32Array.from(idx), mats: Uint32Array.from(mats) }; }) as [Lump, Lump];
}
export function joined(l: Lump[]): Lump {
  if (l.length === 1) return l[0]; let nv = 0, nt = 0; for (const a of l) { nv += a.v.length; nt += a.mats.length; } const v = new Uint32Array(nv), idx = new Uint32Array(nt * 3), mats = new Uint32Array(nt); let a = 0, b = 0;
  for (const q of l) { v.set(q.v, a); for (let i = 0; i < q.idx.length; i++) idx[b * 3 + i] = q.idx[i] + a / 8; mats.set(q.mats, b); a += q.v.length; b += q.mats.length; } return { v, idx, mats };
}
/** Corners that are the same in everything become one again, so that cells grown together can lose the seam. */
export function welded(l: Lump): Lump {
  const n = l.v.length / 8, table = new Int32Array(1 << Math.max(4, Math.ceil(Math.log2(n * 2 + 1)))).fill(-1), same = new Uint32Array(n), v = new Uint32Array(l.v.length); let used = 0;
  for (let i = 0; i < n; i++) { const o = i * 8; let h = 0; for (let k = 0; k < 8; k++) { h = Math.imul(h ^ l.v[o + k], 0x9e3779b1); h ^= h >>> 15; } h &= table.length - 1; for (;;) { const j = table[h]; if (j < 0) { table[h] = used; v.set(l.v.subarray(o, o + 8), used * 8); same[i] = used++; break; } let k = 0; while (k < 8 && v[j * 8 + k] === l.v[o + k]) k++; if (k === 8) { same[i] = j; break; } h = (h + 1) & (table.length - 1); } }
  const idx = new Uint32Array(l.idx.length), mats: number[] = []; let q = 0; for (let i = 0; i < l.mats.length; i++) { const a = same[l.idx[i * 3]], b = same[l.idx[i * 3 + 1]], c = same[l.idx[i * 3 + 2]]; if (a === b || b === c || a === c) continue; idx[q++] = a; idx[q++] = b; idx[q++] = c; mats.push(l.mats[i]); } return { v: v.slice(0, used * 8), idx: idx.slice(0, q), mats: Uint32Array.from(mats) };
}
const lin = Float32Array.from({ length: 256 }, (_, i) => { const v = i / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }), s8 = (v: number) => Math.round(Math.min(1, v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055) * 255);
export const oct = (w: number) => { let x = ((w << 16) >> 16) / 32767, y = (w >> 16) / 32767; const z = 1 - Math.abs(x) - Math.abs(y); if (z < 0) { const c = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1); y = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1); x = c; } return [x, y, z]; };
export const unoct = (x: number, y: number, z: number) => { const l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1; let a = x / l, b = y / l; if (z < 0) { const c = (1 - Math.abs(b)) * (a >= 0 ? 1 : -1); b = (1 - Math.abs(a)) * (b >= 0 ? 1 : -1); a = c; } return ((Math.round(a * 32767) & 0xffff) | ((Math.round(b * 32767) & 0xffff) << 16)) >>> 0; };
/** A thing's shape where it stands: `at` its three rows, `tint` its colour. */
export function placed(l: Lump, at: ArrayLike<number>, tint: number): Lump {
  const v = new Uint32Array(l.v), f = new Float32Array(v.buffer), src = new Float32Array(l.v.buffer, l.v.byteOffset, l.v.length), [p, q, r, s, t, u, a, b, c] = [at[0], at[1], at[2], at[4], at[5], at[6], at[8], at[9], at[10]], flip = p * (t * c - u * b) - q * (s * c - u * a) + r * (s * b - t * a) < 0;
  let N = [t * c - u * b, u * a - s * c, s * b - t * a, r * b - q * c, p * c - r * a, q * a - p * b, q * u - r * t, r * s - p * u, p * t - q * s]; if (flip) N = N.map((k) => -k);
  for (let k = 0; k < v.length; k += 8) {
    const x = src[k], y = src[k + 1], z = src[k + 2]; for (let g = 0; g < 3; g++) f[k + g] = at[g * 4] * x + at[g * 4 + 1] * y + at[g * 4 + 2] * z + at[g * 4 + 3]; const e = oct(v[k + 3] | 0); v[k + 3] = unoct(N[0] * e[0] + N[1] * e[1] + N[2] * e[2], N[3] * e[0] + N[4] * e[1] + N[5] * e[2], N[6] * e[0] + N[7] * e[1] + N[8] * e[2]);
    if (tint !== 0xffffffff) { const w = v[k + 6]; v[k + 6] = (s8(lin[w & 255] * lin[tint & 255]) | (s8(lin[(w >>> 8) & 255] * lin[(tint >>> 8) & 255]) << 8) | (s8(lin[(w >>> 16) & 255] * lin[(tint >>> 16) & 255]) << 16) | (w & 0xff000000)) >>> 0; }
  }
  const idx = new Uint32Array(l.idx); if (flip) for (let k = 0; k < idx.length; k += 3) { const w = idx[k + 1]; idx[k + 1] = idx[k + 2]; idx[k + 2] = w; } return { v, idx, mats: l.mats };
}

const DRY = [0.32, 0.26, 0.15];
/** What is far off, in one material with the mean colours of its own in its corners: so walls, windows and trim can become one. What shines keeps its material, for the city's lights at night. */
export class Painter {
  private readonly plain: number; private readonly mean: Uint32Array; private readonly Q: Uint32Array; private readonly F: Float32Array;
  private readonly names: string[]; /** 1 grass, dry where the hills are high or steep (surfaces/ground.wgsl), 2 wild grass, dry everywhere */ private readonly grass: Uint8Array;
  constructor(k: Kinds, means: Uint32Array) { this.names = k.m.materials; this.grass = Uint8Array.from(this.names, (n) => (n === 'ground/grass' ? 1 : n === 'ground/wild' ? 2 : 0)); this.plain = k.m.materials.indexOf('far/plain'); this.mean = means; this.Q = k.m.words; this.F = new Float32Array(this.Q.buffer, this.Q.byteOffset, this.Q.length); if (this.plain < 0) throw new Error('the list of materials has no far/plain'); }
  private named: Map<string, number> | null = null;
  private colour(m: number): number[] { let w = this.mean[m]; if (!w) { if (!this.named) { this.named = new Map(); this.names.forEach((q, i) => { if (this.mean[i]) this.named!.set(q, this.mean[i]); }); } w = this.named.get(this.names[m]) ?? 0; }      // newer than the last look at all of them (matmeans.mjs): what others of its name have
     if (this.Q[m * 32 + 1] & 4) return [0.13, 0.17, 0.21];      // glass: a dark room behind it, with some of the sky
     if (w) return [0, 1, 2].map((c) => (((w >>> (c * 8)) & 255) / 255) ** 2); const o = m * 32; return [0, 1, 2].map((c) => Math.min(1, Math.max(0, this.F[o + 8 + c] * 0.5))); }
  /** From afar a lit room is its window: one square as large as the panes before it (houses.ts: glassLit) and where they are, with its back wall's light and hours; panes and back wall go. Kept behind its
   *  house, the wall would come through the front once that gets coarse, four times as big as the window (measured on 298 fine tiles: 65 times the light of the plain ones). */
  private windows(l: Lump): Lump {
    const back = (m: number) => LIT.test(this.names[m]), pane = (m: number) => /^houses\/glass (dusty |grimy )?lit/.test(this.names[m]), kind = new Map<number, number>(); for (const m of l.mats) if (!kind.has(m)) kind.set(m, back(m) ? 1 : pane(m) ? 2 : 0);
    const backs: number[] = [], panes: number[] = []; for (let k = 0; k < l.mats.length; k++) { const q = kind.get(l.mats[k]); if (q === 1) backs.push(k); else if (q === 2) panes.push(k); } if (!backs.length && !panes.length) return l;
    const f = new Float32Array(l.v.buffer, l.v.byteOffset, l.v.length), G = 8, grid = new Map<string, number[]>(), P = (k: number, c: number, e: number) => f[l.idx[k * 3 + c] * 8 + e];
    // rooms: back walls' triangles that share a corner
    const room = new Map<number, number>(), root = (i: number): number => { while (room.get(i) !== i) i = room.get(i)!; return i; }; for (const k of backs) { const c = [0, 1, 2].map((q) => l.idx[k * 3 + q]); for (const q of c) if (!room.has(q)) room.set(q, q); const r = root(c[0]); room.set(root(c[1]), r); room.set(root(c[2]), r); }
    const box = backs.map((k) => { const b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; for (let c = 0; c < 3; c++) for (let e = 0; e < 3; e++) { b[e] = Math.min(b[e], P(k, c, e)); b[e + 3] = Math.max(b[e + 3], P(k, c, e)); } return b; });
    box.forEach((b, i) => { for (let x = Math.floor(b[0] / G); x <= Math.floor(b[3] / G); x++) for (let z = Math.floor(b[2] / G); z <= Math.floor(b[5] / G); z++) { const key = `${x},${z}`, g = grid.get(key); if (g) g.push(i); else grid.set(key, [i]); } });
    // what one room shows to one side
    const shown = new Map<string, { k: number; n: number[]; at: number[]; area: number; lo: number; hi: number }>(), mats = l.mats.slice(), dark = this.names.indexOf('houses/glass');
    for (const k of panes) {
      const u = [0, 1, 2].map((e) => P(k, 1, e) - P(k, 0, e)), w = [0, 1, 2].map((e) => P(k, 2, e) - P(k, 0, e)), n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], area = Math.hypot(n[0], n[1], n[2]) / 2; if (area < 1e-6) continue;
      const p = [0, 1, 2].map((e) => (P(k, 0, e) + P(k, 1, e) + P(k, 2, e)) / 3); let best = 100, who = -1;      // no room within 10 m: a dark pane
      for (let x = -1; x <= 1; x++) for (let z = -1; z <= 1; z++) for (const i of grid.get(`${Math.floor(p[0] / G) + x},${Math.floor(p[2] / G) + z}`) ?? []) { const b = box[i], d = [0, 1, 2].reduce((s, e) => { const q = Math.max(0, b[e] - p[e], p[e] - b[e + 3]) * (e === 1 ? 3 : 1); return s + q * q; }, 0); if (d < best) { best = d; who = i; } }
      if (who < 0) { mats[k] = dark < 0 ? this.plain : dark; kind.set(-k - 1, 0); continue; }
      const key = `${root(l.idx[backs[who] * 3])},${Math.round((Math.atan2(n[2], n[0]) / Math.PI) * 4 + 8) % 8}`; let s = shown.get(key); if (!s) shown.set(key, (s = { k: backs[who], n: [0, 0, 0], at: [0, 0, 0], area: 0, lo: 1e9, hi: -1e9 }));
      s.area += area; for (let e = 0; e < 3; e++) { s.n[e] += n[e]; s.at[e] += p[e] * area; } for (let c = 0; c < 3; c++) { s.lo = Math.min(s.lo, P(k, c, 1)); s.hi = Math.max(s.hi, P(k, c, 1)); }
    }
    const on: number[] = [], to: number[] = [], base = l.v.length / 8, more = new Uint32Array(shown.size * 32), g = new Float32Array(more.buffer); let i = 0;
    for (let k = 0; k < mats.length; k++) if (!kind.get(l.mats[k]) || kind.has(-k - 1)) { on.push(mats[k]); to.push(l.idx[k * 3], l.idx[k * 3 + 1], l.idx[k * 3 + 2]); }
    for (const s of shown.values()) {
      const d = Math.hypot(s.n[0], s.n[2]); if (d < 1e-6) continue; const nx = s.n[0] / d, nz = s.n[2] / d, h = Math.min(Math.max(0.4, s.hi - s.lo), Math.max(1, Math.sqrt(s.area) * 1.3)), w = s.area / h, from = l.idx[s.k * 3] * 8, word = unoct(nx, 0, nz);
      // corners against the clock seen from outside, a hand's width before the front, that a coarser front stays behind it
      [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([a, b], c) => { const o = (i * 4 + c) * 8; g[o] = s.at[0] / s.area + nx * AHEAD + nz * a * w / 2; g[o + 1] = s.at[1] / s.area + b * h / 2; g[o + 2] = s.at[2] / s.area + nz * AHEAD - nx * a * w / 2; more[o + 3] = word; more[o + 6] = l.v[from + 6]; more[o + 7] = l.v[from + 7]; });
      const q = base + i * 4; on.push(l.mats[s.k], l.mats[s.k]); to.push(q, q + 1, q + 2, q, q + 2, q + 3); i++;
    }
    const v = new Uint32Array(l.v.length + i * 32); v.set(l.v); v.set(more.subarray(0, i * 32), l.v.length); return welded({ v, idx: Uint32Array.from(to), mats: Uint32Array.from(on) });
  }
  paint(lump: Lump): Lump {
    const l = this.windows(lump); const shines = (m: number) => { const o = m * 32; return this.F[o + 16] > 0 || this.F[o + 17] > 0 || this.F[o + 18] > 0; }, num = new Map<number, number>(), from: number[] = [], ms: number[] = [], idx = new Uint32Array(l.idx.length), mats = new Uint32Array(l.mats.length), most = this.Q.length / 32 + 1;
    for (let k = 0; k < l.mats.length; k++) { const m = l.mats[k], keep = m === this.plain || shines(m); mats[k] = keep ? m : this.plain; for (let c = 0; c < 3; c++) { const v = l.idx[k * 3 + c], key = v * most + (keep ? most - 1 : m); let n = num.get(key); if (n === undefined) { num.set(key, (n = from.length)); from.push(v); ms.push(keep ? -1 : m); } idx[k * 3 + c] = n; } }
    const f = new Float32Array(l.v.buffer, l.v.byteOffset, l.v.length), v = new Uint32Array(from.length * 8), cache = new Map<number, number[]>(); from.forEach((q, i) => { v.set(l.v.subarray(q * 8, q * 8 + 8), i * 8); const m = ms[i]; if (m < 0) return; let c = cache.get(m); if (!c) cache.set(m, (c = this.colour(m))); if (this.grass[m]) { const h = f[q * 8 + 1], n = oct(l.v[q * 8 + 3] | 0), up = n[1] / (Math.hypot(n[0], n[1], n[2]) || 1), y = this.grass[m] === 2 ? 1 : Math.min(1, Math.max(0, (h - 95) / 40, (0.95 - up) / 0.08)); c = c.map((k, e) => k + (DRY[e] - k) * y); } const w = l.v[q * 8 + 6]; let o = 0xff000000; for (let e = 0; e < 3; e++) o |= Math.max(0, Math.min(255, Math.round((s8(lin[(w >>> (e * 8)) & 255] * c[e])) / 6) * 6)) << (e * 8); v[i * 8 + 4] = v[i * 8 + 5] = v[i * 8 + 7] = 0; v[i * 8 + 6] = o >>> 0; }); return { v, idx, mats };
  }
}

/** A lump as a file, and back: how many corners and triangles, then the lists. */
export const saveLump = (p: string, l: Lump) => { const o = new Uint32Array(2 + l.v.length + l.idx.length + l.mats.length); o[0] = l.v.length / 8; o[1] = l.mats.length; o.set(l.v, 2); o.set(l.idx, 2 + l.v.length); o.set(l.mats, 2 + l.v.length + l.idx.length); writeWords(p, o); };
export const loadLump = (p: string): Lump => { const o = readWords(p), a = 2 + o[0] * 8, b = a + o[1] * 3; return { v: o.slice(2, a), idx: o.slice(a, b), mats: o.slice(b, b + o[1]) }; };

/** A unit made small: its bytes, how many corners, triangles and nodes it has, the box round it, and the tiers of its tree. */
export interface Unit { z: Buffer; n: [number, number, number]; box: number[]; tiers: number[] }
const squeeze = promisify(gzip), run = promisify(execFile);
/** Search trees for lumps, as if each were a mesh of one scene, and each small for the line. `bent`: these keep their triangles whole, for they bend on the card. */
export async function units(list: { lump: Lump; level: number; bent?: boolean }[], mats: string, work: string, most = 24e6): Promise<Unit[]> {
  const out: Unit[] = []; for (let from = 0; from < list.length;) { let to = from, n = 0; while (to < list.length && (to === from || n + list[to].lump.mats.length <= most)) n += list[to++].lump.mats.length; out.push(...(await some(list.slice(from, to), mats, `${work}.${from}`))); from = to; } return out;
}
async function some(list: { lump: Lump; level: number; bent?: boolean }[], mats: string, work: string): Promise<Unit[]> {
  rmSync(work, { recursive: true, force: true }); mkdirSync(work, { recursive: true }); let nv = 0, nt = 0; for (const u of list) { nv += u.lump.v.length / 8; nt += u.lump.mats.length; } const V = new Uint32Array(nv * 8), T = new Uint32Array(nt * 4), meshes = new Uint32Array(list.length * 2), bent = list.flatMap((u, i) => (u.bent ? [i] : []));
  { let a = 0, b = 0; list.forEach((u, i) => { const { v, idx, mats: m } = u.lump; V.set(v, a * 8); meshes[i * 2] = b; meshes[i * 2 + 1] = m.length; for (let k = 0; k < m.length; k++) { const o = (b + k) * 4; T[o] = idx[k * 3] + a; T[o + 1] = idx[k * 3 + 1] + a; T[o + 2] = idx[k * 3 + 2] + a; T[o + 3] = m[k]; } a += v.length / 8; b += m.length; u.lump = none(); }); }
  const one = new Uint32Array(16); new Float32Array(one.buffer).set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]); one[14] = 0xffffffff; writeWords(join(work, 'verts.bin'), V); writeWords(join(work, 'tris.bin'), T); writeWords(join(work, 'meshes.bin'), meshes); writeWords(join(work, 'place.bin'), one); copyFileSync(mats, join(work, 'mats.bin')); if (bent.length) writeFileSync(join(work, 'whole.bin'), new Uint8Array(Uint32Array.from(bent).buffer));
  await run(join(BASE, 'bin/bvh'), [work, '99000000'], { maxBuffer: 1 << 26 }); const at = readWords(join(work, 'meshat.bin')), atf = new Float32Array(at.buffer), lists = { V, T, N: readWords(join(work, 'nodes.bin')), B: readWords(join(work, 'btris.bin')), at, units: list.length }; rmSync(work, { recursive: true, force: true });
  const out: Unit[] = []; for (let i = 0; i < list.length; i += 32) out.push(...(await Promise.all(list.slice(i, i + 32).map(async (u, k) => { const s = small(lists, i + k, u.level); return { z: await squeeze(s.b, { level: 7 }), n: [s.nc, s.nt, s.nn] as [number, number, number], box: [2, 3, 4, 5, 6, 7].map((c) => Math.round(atf[(i + k) * 8 + c] * 1000) / 1000), tiers: s.tiers }; })))); return out;
}
