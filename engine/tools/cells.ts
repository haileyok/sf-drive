/**
 * Cuts a packed scene (tools/cull.ts) into cells with several levels of detail, for a page that loads what is near finely and what is far coarsely (src/stream.ts).
 *   node engine/tools/cells.ts <scene>        writes ship/<scene>/{cells.json, things.bin, packs/*}; pictures come from ship_pictures.py
 * A cell of level L is good enough from LEVELS[L].from metres on; nearer than that its children take its place. What stands around many times (cars, trees, lamp posts) stays a thing
 * of its own with levels of its own; far off, small things are built into the cells. Triangles, corners and search trees of one cell or thing at one level are a unit: it comes over the
 * line, onto the card and off it as a whole.
 */
import { openSync, writeSync, closeSync, readSync, statSync, readFileSync, writeFileSync, mkdirSync, rmSync, renameSync, existsSync, copyFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { gzip } from 'node:zlib';
import { promisify } from 'node:util';
import { Worker } from 'node:worker_threads';
import type { Lump, Task } from './cells.worker.ts';

const BASE = process.env.SF_ENGINE ?? join(homedir(), 'scratch-ref/sf-drive/engine'), name = process.argv[2], from = join(BASE, 'scene', name), to = join(BASE, 'ship', name), tmp = `${to}.new`, work = join(BASE, 'scene', `${name}.cells`);
const t0 = performance.now(), say = (s: string) => console.log(`${((performance.now() - t0) / 1000).toFixed(1).padStart(6)} s  ${s}`), THREADS = Number(process.env.SF_THREADS ?? 12);
const load = (f: string) => { const b = readFileSync(join(from, f)); return new Uint32Array(b.buffer, b.byteOffset, b.byteLength >> 2); };
/** metres of a cell's side; nearest eye it is made for; how small a leaf may be */
const LEVELS = [{ size: 32, from: 0 }, { size: 32, from: 16 }, { size: 64, from: 40 }, { size: 64, from: 80 }, { size: 128, from: 160 }, { size: 512, from: 400 }, { size: 2048, from: 1200 }], TOP = LEVELS.length - 1, FIRST = 3;      // FIRST: the level that serves as a first picture of what is near
/** how far a shape may be off, metres: so many pixels of a picture 1440 lines high */
const tolAt = (l: number) => LEVELS[l].from * 0.0006 * [0, 1.4, 1.8, 2, 2, 2, 2][l], leafAt = (l: number) => (l < 2 ? 0 : LEVELS[l].from * 0.0006 * 3.5);
/** where the eye may be, scene coordinates: x, z, x, z */
const BLOCK = [-130, -125, 130, 125], farthest = (a: number[]) => Math.hypot(Math.max(0, a[0] - BLOCK[0], BLOCK[2] - a[2]), Math.max(0, a[1] - BLOCK[1], BLOCK[3] - a[3])), gap = (a: number[]) => Math.hypot(Math.max(0, a[0] - BLOCK[2], BLOCK[0] - a[2]), Math.max(0, a[1] - BLOCK[3], BLOCK[1] - a[3]));

const json = JSON.parse(readFileSync(join(from, 'scene.json'), 'utf8')) as { families: string[]; materials: string[]; moving?: { name: string; mesh: number }[]; movers?: string[] } & Record<string, unknown>;
const T0 = load('tris.bin'), V0 = load('verts.bin'), T = new Uint32Array(T0.length + 24e6), V = new Uint32Array(V0.length + 64e6), Vf = new Float32Array(V.buffer), M = load('meshes.bin'), P = load('place.bin'), Pf = new Float32Array(P.buffer, P.byteOffset, P.length), Q = load('mats.bin');
T.set(T0); V.set(V0); let nT = T0.length / 4, nV = V0.length / 8;                   // with room for what cutting adds
const nm = json.materials.length, kinds = new Uint8Array(nm), readsWord = json.families.map((f) => { const p = join(import.meta.dirname, `../wgsl/surfaces/${f}.wgsl`); return existsSync(p) && /\bh\.ix\b/.test(readFileSync(p, 'utf8')); });
for (let m = 0; m < nm; m++) { const flags = Q[m * 32 + 1], label = json.materials[m]; kinds[m] = /^ground\/(asphalt|walk|lot|terrain|kerb|grass|gutter|yard|deck|concrete)/.test(label) ? 1 : (flags & 3) !== 0 && /leaves|leaf|twig|frond|fern|floret|blade|serrate|spray|lavender|needle|grass|far_|ivy|foliage/i.test(label) ? 2 : 0; }
const timed = Uint8Array.from(kinds, (_, m) => (Q[m * 32 + 1] & 32 ? 1 : 0));                                       // their corners' words say when they burn
const loose = Uint8Array.from(kinds, (k) => (k === 1 ? 0 : k));                                                       // far off even the ground's borders may give
const mirrors = Uint8Array.from(kinds, (k, m) => (json.families[Q[m * 32]] === 'car_paint' ? 3 : k));             // near by, lacquer keeps every triangle: it mirrors the street

// --- the workers
interface Free { w: Worker; busy: boolean }
const pool: Free[] = [], waiting: { t: Task; done: (l: Lump) => void }[] = [], open = new Map<number, (l: Lump) => void>(); let tasks = 0;
const push = () => { for (const f of pool) { if (f.busy) continue; const j = waiting.pop(); if (!j) return; f.busy = true; open.set(j.t.id, j.done); f.w.postMessage(j.t); } };
for (let i = 0; i < THREADS; i++) { const f: Free = { w: new Worker(new URL('./cells.worker.ts', import.meta.url)), busy: false }; f.w.on('message', (r: { id: number; lump: Lump }) => { f.busy = false; const d = open.get(r.id)!; open.delete(r.id); d(r.lump); push(); }); f.w.on('error', (e) => { throw e; }); pool.push(f); }
const coarser = (lump: Lump, level: number, scale = 1, lock = 0) => (lump.mats.length ? new Promise<Lump>((done) => { waiting.push({ t: { id: tasks++, lump, lock, tol: tolAt(level) / scale, leaf: leafAt(level) / scale, cover: [1e9, 14, 10, 8, 6, 5, 5][level], bend: [4, 2, 0.8, 0.5, 0.4, 0.3, 0.3][level], slide: [0.7, 0.4, 0.08, 0.02, 0, 0, 0][level], kinds: level < 2 ? mirrors : level > 3 ? loose : kinds, apart: level < 2 ? null : timed }, done }); waiting.sort((a, b) => a.t.lump.mats.length - b.t.lump.mats.length); push(); }) : Promise.resolve(lump));

/** Some of the scene's triangles with only their own corners. */
function lumpOf(which: ArrayLike<number>): Lump {
  const idx = new Uint32Array(which.length * 3), mats = new Uint32Array(which.length), num = new Map<number, number>(); for (let k = 0; k < which.length; k++) { const o = which[k] * 4; for (let c = 0; c < 3; c++) { const v = T[o + c]; let n = num.get(v); if (n === undefined) num.set(v, (n = num.size)); idx[k * 3 + c] = n; } mats[k] = T[o + 3]; }
  const v = new Uint32Array(num.size * 8); let i = 0; for (const k of num.keys()) v.set(V.subarray(k * 8, k * 8 + 8), i++ * 8); return { v, idx, mats };
}
function joined(l: Lump[]): Lump {
  if (l.length === 1) return l[0]; let nv = 0, nt = 0; for (const a of l) { nv += a.v.length; nt += a.mats.length; } const v = new Uint32Array(nv), idx = new Uint32Array(nt * 3), mats = new Uint32Array(nt); let a = 0, b = 0;
  for (const q of l) { v.set(q.v, a); for (let i = 0; i < q.idx.length; i++) idx[b * 3 + i] = q.idx[i] + a / 8; mats.set(q.mats, b); a += q.v.length; b += q.mats.length; } return { v, idx, mats };
}
/** Corners that are the same in everything become one again, so that cells grown together can lose the seam. */
function welded(l: Lump): Lump {
  const n = l.v.length / 8, table = new Int32Array(1 << Math.max(4, Math.ceil(Math.log2(n * 2 + 1)))).fill(-1), same = new Uint32Array(n), v = new Uint32Array(l.v.length); let used = 0;
  for (let i = 0; i < n; i++) { const o = i * 8; let h = 0; for (let k = 0; k < 8; k++) { h = Math.imul(h ^ l.v[o + k], 0x9e3779b1); h ^= h >>> 15; } h &= table.length - 1; for (;;) { const j = table[h]; if (j < 0) { table[h] = used; v.set(l.v.subarray(o, o + 8), used * 8); same[i] = used++; break; } let k = 0; while (k < 8 && v[j * 8 + k] === l.v[o + k]) k++; if (k === 8) { same[i] = j; break; } h = (h + 1) & (table.length - 1); } }
  const idx = new Uint32Array(l.idx.length), mats: number[] = []; let q = 0; for (let i = 0; i < l.mats.length; i++) { const a = same[l.idx[i * 3]], b = same[l.idx[i * 3 + 1]], c = same[l.idx[i * 3 + 2]]; if (a === b || b === c || a === c) continue; idx[q++] = a; idx[q++] = b; idx[q++] = c; mats.push(l.mats[i]); } return { v: v.slice(0, used * 8), idx: idx.slice(0, q), mats: Uint32Array.from(mats) };
}
const lin = Float32Array.from({ length: 256 }, (_, i) => { const v = i / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }), s8 = (v: number) => Math.round(Math.min(1, v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055) * 255);
const oct = (w: number) => { let x = ((w << 16) >> 16) / 32767, y = (w >> 16) / 32767; const z = 1 - Math.abs(x) - Math.abs(y); if (z < 0) { const c = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1); y = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1); x = c; } return [x, y, z]; }, unoct = (x: number, y: number, z: number) => { const l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1; let a = x / l, b = y / l; if (z < 0) { const c = (1 - Math.abs(b)) * (a >= 0 ? 1 : -1); b = (1 - Math.abs(a)) * (b >= 0 ? 1 : -1); a = c; } return ((Math.round(a * 32767) & 0xffff) | ((Math.round(b * 32767) & 0xffff) << 16)) >>> 0; };
/** A thing's shape where it stands. */
function placed(l: Lump, i: number): Lump {
  const at = Pf.subarray(i * 16, i * 16 + 12), tint = P[i * 16 + 14], v = new Uint32Array(l.v), f = new Float32Array(v.buffer), src = new Float32Array(l.v.buffer, l.v.byteOffset, l.v.length), [p, q, r, , s, t, u, , a, b, c] = at, flip = p * (t * c - u * b) - q * (s * c - u * a) + r * (s * b - t * a) < 0;
  let N = [t * c - u * b, u * a - s * c, s * b - t * a, r * b - q * c, p * c - r * a, q * a - p * b, q * u - r * t, r * s - p * u, p * t - q * s]; if (flip) N = N.map((k) => -k);
  for (let k = 0; k < v.length; k += 8) {
    const x = src[k], y = src[k + 1], z = src[k + 2]; for (let g = 0; g < 3; g++) f[k + g] = at[g * 4] * x + at[g * 4 + 1] * y + at[g * 4 + 2] * z + at[g * 4 + 3]; const e = oct(v[k + 3] | 0); v[k + 3] = unoct(N[0] * e[0] + N[1] * e[1] + N[2] * e[2], N[3] * e[0] + N[4] * e[1] + N[5] * e[2], N[6] * e[0] + N[7] * e[1] + N[8] * e[2]);
    if (tint !== 0xffffffff) { const w = v[k + 6]; v[k + 6] = (s8(lin[w & 255] * lin[tint & 255]) | (s8(lin[(w >>> 8) & 255] * lin[(tint >>> 8) & 255]) << 8) | (s8(lin[(w >>> 16) & 255] * lin[(tint >>> 16) & 255]) << 16) | (w & 0xff000000)) >>> 0; }
  }
  const idx = new Uint32Array(l.idx); if (flip) for (let k = 0; k < idx.length; k += 3) { const w = idx[k + 1]; idx[k + 1] = idx[k + 2]; idx[k + 2] = w; } return { v, idx, mats: l.mats };
}

// --- the things' levels
const units: { lump: Lump; what: string }[] = [], unit = (lump: Lump, what: string) => { if (!lump.mats.length) return -1; units.push({ lump, what }); return units.length - 1; };
const kindsOf = M.length / 2, uses = new Map<number, number[]>(); for (let i = 0; i < P.length / 16; i++) { const m = P[i * 16 + 12]; if (m) (uses.get(m) ?? uses.set(m, []).get(m)!).push(i); }
const moves = new Map((json.moving ?? []).map((g) => [g.mesh, g.name])), scaleOf = (i: number) => Math.hypot(Pf[i * 16], Pf[i * 16 + 4], Pf[i * 16 + 8]);
const shapes = new Map<number, Lump[]>(), wordy = new Set<number>(), MOVES = 3;      // what moves has three levels
await Promise.all(Array.from({ length: kindsOf - 1 }, async (_, k) => {
  const m = k + 1; if (!uses.has(m) && !moves.has(m)) return; const whole = lumpOf(Uint32Array.from({ length: M[m * 2 + 1] }, (_, i) => M[m * 2] + i)), scale = Math.max(...(uses.get(m) ?? []).map(scaleOf), 0.01); if (whole.mats.some((q) => readsWord[Q[q * 32]])) wordy.add(m);
  const l = [whole]; for (let q = 1; q <= (uses.has(m) ? TOP : MOVES - 1); q++) l.push(await coarser(l[q - 1], q, uses.has(m) ? scale : 1)); shapes.set(m, l);
}));
{ const sum = (l: number) => [...shapes.values()].reduce((a, s) => a + (s[l]?.mats.length ?? 0), 0) / 1e6; say(`${shapes.size} kinds of things; M triangles by level: ${LEVELS.map((_, l) => sum(l).toFixed(2)).join(', ')}`); }

// --- the cells: what lies in which, from the top down
interface Cell { level: number; x: number; z: number; tris: number[]; things: number[]; kids: Cell[]; lump?: Lump; stay?: number[]; unit?: number }
const roots = new Map<string, Cell>(), box = (c: Cell) => { const s = LEVELS[c.level].size; return [c.x * s, c.z * s, (c.x + 1) * s, (c.z + 1) * s]; };
const find = (px: number, pz: number): Cell => {
  let level = TOP, map = roots, c: Cell; for (;;) {
    const s = LEVELS[level].size, x = Math.floor(px / s), z = Math.floor(pz / s), key = `${x},${z}`; const kids = map; c = kids.get(key)!; if (!c) { c = { level, x, z, tris: [], things: [], kids: [] }; kids.set(key, c); }
    if (level === 0 || gap(box(c)) >= LEVELS[level].from) return c; const byKey = ((c as { map?: Map<string, Cell> }).map ??= new Map()); map = byKey; level--;
  }
};
// Triangles that reach over a cell's border are cut there, so that cells don't overlap and a ray goes from one to the next. Both sides of an edge get the same new corner.
const cuts = new Map<string, number>(); let cutN = 0;
const middle = (a: number, b: number, axis: 0 | 2, at_: number, x: number) => {
  if (a > b) [a, b] = [b, a]; const key = `${a} ${b} ${axis}${at_} ${x}`, had = cuts.get(key); if (had !== undefined) return had; const o = a * 8, q = b * 8, n = nV++, d = n * 8, t = (at_ - Vf[o + axis]) / (Vf[q + axis] - Vf[o + axis]); for (const k of [0, 1, 2, 4, 5]) Vf[d + k] = Vf[o + k] + (Vf[q + k] - Vf[o + k]) * t; Vf[d + axis] = at_;
  const e = oct(V[o + 3] | 0), f = oct(V[q + 3] | 0), l = Math.hypot(e[0], e[1], e[2]), m = Math.hypot(f[0], f[1], f[2]); V[d + 3] = unoct(...([0, 1, 2].map((c) => (e[c] / l) * (1 - t) + (f[c] / m) * t) as [number, number, number])); let w = 0; for (let c = 0; c < 32; c += 8) w |= Math.round(((V[o + 6] >>> c) & 255) * (1 - t) + ((V[q + 6] >>> c) & 255) * t) << c; V[d + 6] = w >>> 0; V[d + 7] = x; cuts.set(key, n); return n;
};
function give(p: number[], mat: number, whole: number) {
  let x = 0, z = 0; for (const v of p) { x += Vf[v * 8] / p.length; z += Vf[v * 8 + 2] / p.length; } const c = find(x, z), b = box(c);
  for (const [axis, line, low] of [[0, b[0], true], [0, b[2], false], [2, b[1], true], [2, b[3], false]] as [0 | 2, number, boolean][]) {
    if (!p.some((v) => (low ? Vf[v * 8 + axis] < line - 1e-3 : Vf[v * 8 + axis] > line + 1e-3))) continue; const near: number[] = [], far: number[] = [], word = V[p[0] * 8 + 7]; cutN++;
    p.forEach((v, i) => { const w = p[(i + 1) % p.length], dv = Vf[v * 8 + axis] - line, dw = Vf[w * 8 + axis] - line; if (dv <= 1e-3) near.push(v); if (dv >= -1e-3) far.push(v); if ((dv < -1e-3 && dw > 1e-3) || (dv > 1e-3 && dw < -1e-3)) { const m = middle(v, w, axis, line, word); near.push(m); far.push(m); } });
    if (near.length < 3 || far.length < 3) continue; give(near, mat, -1); give(far, mat, -1); return;                    // a corner that hangs over by a hair isn't worth a cut
  }
  if (whole >= 0) { c.tris.push(whole); return; } for (let i = 1; i + 1 < p.length; i++) { const o = nT * 4; T[o] = p[0]; T[o + 1] = p[i]; T[o + 2] = p[i + 1]; T[o + 3] = mat; c.tris.push(nT++); }
}
for (let i = M[0]; i < M[0] + M[1]; i++) give([T[i * 4], T[i * 4 + 1], T[i * 4 + 2]], T[i * 4 + 3], i);
cuts.clear(); say(`${(cutN / 1e6).toFixed(2)} M cuts at the cells' borders, ${((nT - T0.length / 4) / 1e6).toFixed(2)} M triangles more`);
for (const l of uses.values()) for (const i of l) find(Pf[i * 16 + 3], Pf[i * 16 + 11]).things.push(i);
const all: Cell[] = [], walk = (c: Cell) => { c.kids = [...((c as { map?: Map<string, Cell> }).map?.values() ?? [])]; for (const k of c.kids) walk(k); all.push(c); }; for (const c of roots.values()) walk(c);
say(`${all.length} cells: ${LEVELS.map((v, l) => `${all.filter((c) => c.level === l).length} of ${v.size} m`).join(', ')}`);
for (let l = 0; l <= TOP; l++) {
  await Promise.all(all.filter((c) => c.level === l).map(async (c) => {
    // things too small or too plain to stand by themselves from here on are built in
    // a cell that every eye in the block is too near for is never drawn; the levels up to FIRST serve as a first picture all the same
    const never = l > FIRST && farthest(box(c)) < LEVELS[l].from; const own = c.kids.length ? c.kids.flatMap((k) => k.stay!) : c.things, built: Lump[] = []; c.stay = [];
    for (const i of own) { const m = P[i * 16 + 12], s = shapes.get(m)![l]; if (!s.mats.length) continue; const many = uses.get(m)!.length; if (l >= 2 && !(wordy.has(m) && P[i * 16 + 13] !== 0) && s.mats.length <= (many > 2 ? 1200 : 30000) * (l > 4 ? 4 : 1)) built.push(placed(s, i)); else c.stay.push(i); }
    if (never) { c.lump = { v: new Uint32Array(0), idx: new Uint32Array(0), mats: new Uint32Array(0) }; c.unit = -2; c.stay = []; return; }
    const base = c.kids.length ? joined(c.kids.map((k) => k.lump!)) : lumpOf(c.tris); c.tris = [];
    const thin = l === 0 ? base : await coarser(c.kids.length > 1 ? welded(base) : base, l, 1, LEVELS[l].size); c.lump = built.length ? joined([thin, ...built]) : thin; c.unit = unit(c.lump, `cell ${l}`);
  }));
  say(`level ${l}: ${(all.filter((c) => c.level === l).reduce((a, c) => a + c.lump!.mats.length, 0) / 1e6).toFixed(2)} M triangles in cells, ${all.filter((c) => c.level === l).reduce((a, c) => a + c.stay!.length, 0)} things by themselves`);
}
for (const f of pool) void f.w.terminate();
const lib = new Map<number, number[]>(); for (const [m, l] of shapes) lib.set(m, l.map((s, q) => unit(s, `${moves.has(m) ? 'moving' : 'thing'} ${q}`)));

// --- trees for all units, as if each were a mesh of one scene
rmSync(work, { recursive: true, force: true }); mkdirSync(work, { recursive: true });
let nv = 0, nt = 0; for (const u of units) { nv += u.lump.v.length / 8; nt += u.lump.mats.length; } const bigV = new Uint32Array(nv * 8), bigT = new Uint32Array(nt * 4), meshes = new Uint32Array(units.length * 2); { let a = 0, b = 0; units.forEach((u, i) => { const { v, idx, mats } = u.lump; bigV.set(v, a * 8); meshes[i * 2] = b; meshes[i * 2 + 1] = mats.length; for (let k = 0; k < mats.length; k++) { bigT[(b + k) * 4] = idx[k * 3] + a; bigT[(b + k) * 4 + 1] = idx[k * 3 + 1] + a; bigT[(b + k) * 4 + 2] = idx[k * 3 + 2] + a; bigT[(b + k) * 4 + 3] = mats[k]; } a += v.length / 8; b += mats.length; }); }
const save = (f: string, a: Uint32Array) => { const h = openSync(join(work, f), 'w'), b = new Uint8Array(a.buffer, a.byteOffset, a.byteLength); for (let p = 0; p < b.length;) p += writeSync(h, b, p, Math.min(b.length - p, 1 << 30)); closeSync(h); }, one = new Uint32Array(16); new Float32Array(one.buffer).set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]); one[14] = 0xffffffff;
save('verts.bin', bigV); save('tris.bin', bigT); save('meshes.bin', meshes); save('place.bin', one); copyFileSync(join(from, 'mats.bin'), join(work, 'mats.bin')); say(`${units.length} units, ${(nt / 1e6).toFixed(2)} M triangles, ${(nv / 1e6).toFixed(2)} M corners`);
execFileSync(join(BASE, 'bin/bvh'), [work, '99000000'], { stdio: 'inherit' }); const get = (f: string) => { const p = join(work, f), n = statSync(p).size, b = new Uint8Array(n), h = openSync(p, 'r'); for (let q = 0; q < n;) q += readSync(h, b, q, Math.min(n - q, 1 << 30), q); closeSync(h); return new Uint32Array(b.buffer); }, N = get('nodes.bin'), B = get('btris.bin'), at = get('meshat.bin'), atf = new Float32Array(at.buffer, at.byteOffset, at.length);

// --- each unit small for the line: corners in 28 bytes (places as steps from the one before), triangles in 16 in the order of its tree, nodes turned, bytes of a kind together; wgsl/unit.wgsl undoes it
const zig = (d: number) => ((d << 1) ^ (d >> 31)) >>> 0, number = new Int32Array(nv).fill(-1);
/** the grid of positions by level, as a power of two of a quarter of a millimetre; and how many of their lowest bits normals and pictures' places may lose */
const GRID = [0, 1, 3, 4, 5, 7, 8], BLUNT = [3, 3, 5, 6, 6, 7, 7], SMEAR = [0, 0, 2, 3, 3, 4, 4];
function small(i: number): { b: Uint8Array; nc: number; nt: number; nn: number } {
  const level = Number(units[i].what.split(' ')[1]), bn = 1 << BLUNT[level], bu = 1 << SMEAR[level], n0 = at[i * 8], t1 = at[i * 8 + 1], nn = (i + 1 < units.length ? at[(i + 1) * 8] : N.length / 20) - n0, count = (i + 1 < units.length ? at[(i + 1) * 8 + 1] : B.length / 12) - t1, order: number[] = [], tri = new Uint32Array(count * 4);
  for (let k = 0; k < count; k++) { const o = B[(t1 + k) * 12 + 11] * 4; for (let c = 0; c < 3; c++) { const v = bigT[o + c]; if (number[v] < 0) { number[v] = order.length; order.push(v); } tri[k * 4 + c] = number[v]; } tri[k * 4 + 3] = bigT[o + 3]; } for (const v of order) number[v] = -1;
  const nc = order.length, kb = Math.ceil(nc / 256), tb = Math.ceil(count / 256), c6 = new Uint32Array(nc * 7), cb = new Uint32Array(kb * 8), cf = new Float32Array(cb.buffer), ci = new Int32Array(cb.buffer), t4 = new Uint32Array(count * 4), base = new Uint32Array(tb), F = new Float32Array(bigV.buffer);
  for (let k = 0; k < kb; k++) {
    const a = k * 256, b = Math.min(nc, a + 256), lo = [Infinity, Infinity, Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity, -Infinity, -Infinity];
    for (let j = a; j < b; j++) { const o = order[j] * 8; for (let c = 0; c < 5; c++) { const v = F[o + (c < 3 ? c : c + 1)]; if (v < lo[c]) lo[c] = v; if (v > hi[c]) hi[c] = v; } }
    const wide = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]); let s = GRID[level]; while (wide / (2 ** s / 4096) > 2097000) s++; const g = 4096 / 2 ** s, b3 = [0, 1, 2].map((c) => Math.floor(lo[c] * g)), us = (hi[3] - lo[3]) / 65535 || 1, vs = (hi[4] - lo[4]) / 65535 || 1; ci.set(b3, k * 8); cb[k * 8 + 3] = s; cf.set([lo[3], lo[4], us, vs], k * 8 + 4); const was = [0, 0, 0];
    for (let j = a; j < b; j++) { const o = order[j] * 8, x = Math.round(F[o] * g) - b3[0], y = Math.round(F[o + 1] * g) - b3[1], z = Math.round(F[o + 2] * g) - b3[2], n = bigV[o + 3], q = (w: number) => Math.max(-32767, Math.min(32767, Math.round(((w << 16) >> 16) / bn) * bn)) & 0xffff, r = (w: number) => Math.min(65535, Math.round(w / bu) * bu); [x, y, z].forEach((p, c) => { c6[nc * c + j] = zig(p - was[c]); was[c] = p; }); c6[nc * 3 + j] = (r((F[o + 4] - lo[3]) / us) | (r((F[o + 5] - lo[4]) / vs) << 16)) >>> 0; c6[nc * 4 + j] = (q(n) | (q(n >>> 16) << 16)) >>> 0; c6[nc * 5 + j] = bigV[o + 6]; c6[nc * 6 + j] = bigV[o + 7]; }
  }
  for (let k = 0; k < tb; k++) { const a = k * 256, b = Math.min(count, a + 256); let lo = 0xffffffff; for (let j = a; j < b; j++) lo = Math.min(lo, tri[j * 4]); base[k] = lo; for (let j = a; j < b; j++) { const o = j * 4; t4[j] = tri[o] - lo; t4[count + j] = zig(tri[o + 1] - tri[o]); t4[count * 2 + j] = zig(tri[o + 2] - tri[o]); t4[count * 3 + j] = tri[o + 3]; } }
  const turned = new Uint32Array(nn * 20); for (let j = 0; j < nn; j++) for (let w = 0; w < 20; w++) turned[w * nn + j] = N[(n0 + j) * 20 + w];
  // the parts one after the other: blocks of corners, of triangles (whole words), then corners, triangles, nodes, each word in four planes of bytes
  const b = new Uint8Array((cb.length + base.length + c6.length + t4.length + turned.length) * 4); let p = 0; for (const a of [cb, base]) { b.set(new Uint8Array(a.buffer), p); p += a.byteLength; }
  const planes = (a: Uint32Array, n: number) => { for (let w = 0; w < a.length / n; w++) { for (let j = 0; j < n; j++) { const v = a[w * n + j]; b[p + j] = v; b[p + n + j] = v >>> 8; b[p + n * 2 + j] = v >>> 16; b[p + n * 3 + j] = v >>> 24; } p += n * 4; } }; planes(c6, nc); planes(t4, count); planes(turned, nn); return { b, nc, nt: count, nn };
}
rmSync(tmp, { recursive: true, force: true }); mkdirSync(join(tmp, 'packs'), { recursive: true }); mkdirSync(join(tmp, 'pic'));
const squeeze = promisify(gzip), table: number[][] = [], packs: Uint8Array[][] = [], fill: number[] = []; let raw = 0, sent = 0;
// what is used together lies together: cells by themselves, things of a level in packs of a megabyte
const lane = new Map<string, number>(), inPack = (lane_: string, n: number, most: number) => { let p = lane.get(lane_); if (p === undefined || fill[p] + n > most) { p = packs.length; packs.push([]); fill.push(0); lane.set(lane_, p); } return p; };
for (let i = 0; i < units.length; i += 64) {
  const part = await Promise.all(Array.from({ length: Math.min(64, units.length - i) }, async (_, k) => { const s = small(i + k); return { ...s, z: await squeeze(s.b, { level: 7 }) }; }));
  part.forEach((s, k) => { const id = i + k, what = units[id].what, p = inPack(what.startsWith('cell') && s.z.length > 200e3 ? `${id}` : what, s.z.length, 1e6); table[id] = [p, fill[p], s.z.length, s.nc, s.nt, s.nn, ...[2, 3, 4, 5, 6, 7].map((c) => Math.round(atf[id * 8 + c] * 1000) / 1000)]; packs[p].push(s.z); fill[p] += s.z.length; raw += s.b.length; sent += s.z.length; });
}
packs.forEach((p, i) => writeFileSync(join(tmp, `packs/${i}.bin`), Buffer.concat(p)));

// --- the description
const cells: (number | number[])[][] = [], things: number[] = [], number2 = new Map<Cell, number>(), kinds2 = [...lib.keys()], kindAt = new Map(kinds2.map((m, i) => [m, i])), W = new Uint32Array(1), WF = new Float32Array(W.buffer); void WF;
for (const c of all) { number2.set(c, cells.length); const first = things.length / 16; for (const i of c.stay!) things.push(...P.subarray(i * 16, i * 16 + 12), kindAt.get(P[i * 16 + 12])!, P[i * 16 + 13], P[i * 16 + 14], 0); cells.push([c.level, ...box(c), c.unit!, first, c.stay!.length, c.kids.map((k) => number2.get(k)!)]); }
// how much is there at once at most, over all places in the block: that much room the card needs
const most = [0, 0, 0]; let mean = 0, places = 0; for (let x = BLOCK[0]; x <= BLOCK[2]; x += 10) for (let z = BLOCK[1]; z <= BLOCK[3]; z += 10) {
  const use = new Set<number>(), visit = (c: Cell) => { const b = box(c), d = Math.hypot(Math.max(0, b[0] - x, x - b[2]), Math.max(0, b[1] - z, z - b[3])); if (c.kids.length && (c.unit === -2 || d < LEVELS[c.level].from * 1.1)) { c.kids.forEach(visit); return; } if (c.unit! >= 0) use.add(c.unit!); for (const i of c.stay!) use.add(lib.get(P[i * 16 + 12])![c.level]); }; for (const c of roots.values()) visit(c); for (const m of moves.keys()) for (const u of lib.get(m)!) use.add(u);
  const s = [0, 0, 0]; for (const u of use) if (u >= 0) for (let k = 0; k < 3; k++) s[k] += table[u][3 + k]; for (let k = 0; k < 3; k++) most[k] = Math.max(most[k], s[k]); mean += s[1]; places++;
}
const levelBytes = LEVELS.map((_, l) => table.reduce((a, u, i) => a + (units[i].what.endsWith(` ${l}`) ? u[2] : 0), 0) / 1e6);
writeFileSync(join(tmp, 'things.bin'), new Uint8Array(Uint32Array.from(things).buffer));
writeFileSync(join(tmp, 'cells.json'), JSON.stringify({ levels: LEVELS, first: FIRST, cells, units: table, packs: fill, kinds: kinds2.map((m) => lib.get(m)), moving: (json.moving ?? []).map((g) => ({ name: g.name, kind: kindAt.get(g.mesh) })), most }));
for (const f of ['mats', 'recs', 'texrefs']) copyFileSync(join(from, `${f}.bin`), join(tmp, `${f}.bin`)); for (const f of ['ground', 'sight']) copyFileSync(join(from, `${f}.bin`), join(tmp, `${f}.bin`)); for (const m of json.movers ?? []) if (existsSync(join(from, `moves_${m}.json`))) copyFileSync(join(from, `moves_${m}.json`), join(tmp, `moves_${m}.json`));
say(`${packs.length} packs, ${(raw / 1e6).toFixed(0)} -> ${(sent / 1e6).toFixed(0)} MB; by level: ${levelBytes.map((b) => b.toFixed(0)).join(', ')} MB; at once at most ${(most[1] / 1e6).toFixed(2)} M triangles, on average ${(mean / places / 1e6).toFixed(2)} M`);
rmSync(work, { recursive: true, force: true });
execFileSync(join(homedir(), 'scratch-ref/sf-drive/venv/bin/python'), ['-I', join(import.meta.dirname, 'ship_pictures.py'), from, join(from, 'src'), BASE, tmp, '72', 'sizes'], { stdio: 'inherit' });
writeFileSync(join(tmp, 'scene.json'), JSON.stringify({ ...json, pictures: undefined, cells: true, pics: JSON.parse(readFileSync(join(tmp, 'pictures.json'), 'utf8')) })); rmSync(join(tmp, 'pictures.json'));
if (existsSync(to)) { rmSync(`${to}.old`, { recursive: true, force: true }); renameSync(to, `${to}.old`); } renameSync(tmp, to); say(to);
