/**
 * Puts parts (engine/CONTRACT.md) together into one scene that the renderer loads as it is: one list of corners, one of triangles, search trees, materials, lights, and the
 * list of pictures. The trees come from engine/tools/bvh.cpp, the packed pictures from engine/tools/textures.py (build.sh first).
 *   node engine/tools/pack.ts <scene> <part> [<part> ...] [--slim 0.8] [--world city --tile i,j|far [--clip part,part]] [--bare]
 * --slim: leaves out what nobody inside the block can see: shapes may move by so many pixels of a 1440 lines high picture, seen from the nearest place in the block, and what is
 * smaller than half of that goes.
 */
import { readFileSync, writeFileSync, mkdirSync, openSync, readSync, closeSync, renameSync, rmSync, existsSync, statSync, linkSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { homedir } from 'node:os';
import { execFileSync } from 'node:child_process';
import { Worker } from 'node:worker_threads';
import type { Job } from './slim.worker.ts';
import { eyes } from './eyes.ts';
import { withPlaces } from './places.ts';
import { FLAG, sizeOf, type PartFile } from './part.ts';

const BASE = process.env.SF_ENGINE ?? join(homedir(), 'scratch-ref/sf-drive/engine');
const PARTS = process.env.SF_PARTS ?? join(BASE, 'parts'), /** a part lies with the fine ones or, until its tile has them, with the plain ones */ dirOf = (n: string) => { const f = join(PARTS, n); return existsSync(join(f, 'part.json')) ? f : join(BASE, 'parts_plain', n); };
const args = process.argv.slice(2), slimAt = args.indexOf('--slim'), SLIM = slimAt < 0 ? 0 : Number(args.splice(slimAt, 2)[1]) * 0.0006, bareAt = args.indexOf('--bare'), /** only what tools/tile.ts and top.ts read: no trees, no heights, no eyes */ BARE = bareAt >= 0 && !!args.splice(bareAt, 1);
const take = (k: string) => { const i = args.indexOf(`--${k}`); return i < 0 ? '' : args.splice(i, 2)[1]; }, WORLD = take('world'), TILE = take('tile'), CLIP = new Set(take('clip').split(',').filter(Boolean));
// a tile of the city (256 m), or what lies outside the nine; of parts that aren't cut into tiles yet only what lies there is taken (--clip)
const CITY = 384, [ti, tj] = TILE.split(',').map(Number), SQUARE = !TILE ? null : TILE === 'far' ? [-CITY, -CITY, CITY, CITY] : [ti * 256 - 128, tj * 256 - 128, ti * 256 + 128, tj * 256 + 128], here = (x: number, z: number) => !SQUARE || (x >= SQUARE[0] && x < SQUARE[2] && z >= SQUARE[1] && z < SQUARE[3]) !== (TILE === 'far');
const [scene, ...names] = args;
if (!names.length) { console.log('node engine/tools/pack.ts <scene> <part> ...'); process.exit(2); }
const t0 = performance.now(), say = (s: string) => console.log(`${((performance.now() - t0) / 1000).toFixed(1).padStart(6)} s  ${s}`);

const parts = names.map((n) => {
  const dir = dirOf(n), json = JSON.parse(readFileSync(join(dir, 'part.json'), 'utf8')) as PartFile;
  const fd = openSync(join(dir, json.bin), 'r');
  const read = (at: number, bytes: number) => { const b = new Uint8Array(bytes); let d = 0; while (d < bytes) { const k = readSync(fd, b, d, Math.min(bytes - d, 1 << 28), at + d); if (!k) throw new Error(`${n}: the file ends early`); d += k; } return b.buffer; };
  return { n, dir, json, read, close: () => closeSync(fd) };
});

interface World { families: string[]; classes: number[]; layers: number[]; pictures: object[]; materials: string[]; map: Record<string, number[]> }
const world = WORLD ? (JSON.parse(readFileSync(join(BASE, 'scene', `${WORLD}.world`, 'world.json'), 'utf8')) as World) : null;
for (const p of parts) p.json.instances = p.json.instances.filter((i) => i.form !== 'reference' && !(p.n === 'people' && names.includes('coupe') && /^coupe /.test(p.json.meshes[i.mesh].name)));      // the coupe one drives stands there now

// --- pictures
interface Pic { key: string; class: number; layer: number; use: string; from: object }
const pics = new Map<string, Pic>(), CLASSES = [4096, 2048, 1024, 512, 256], perClass = CLASSES.map(() => 0);
const NONE = 0xffffffff;
/** The number a surface program uses for a picture: class in the upper half, layer in the lower. */
function picture(p: (typeof parts)[number], from: string | object | undefined, use: string): number {
  if (!from) return NONE;
  const key = `${use}|${p.n}|${JSON.stringify(from)}`;
  let t = pics.get(key);
  if (!t) {
    const files = typeof from === 'string' ? [from] : Object.values(from).filter((v) => v && typeof v !== 'boolean').map((v) => (Array.isArray(v) ? v[0] : v) as string);
    const size = Math.max(...files.map((f) => sizeOf(join(p.dir, f))));
    let c = CLASSES.length - 1; while (c > 0 && CLASSES[c] < size * 0.76) c--;
    const at = (f: string) => `${p.n}/${f}`;
    const abs = typeof from === 'string' ? { file: at(from) } : Object.fromEntries(Object.entries(from).map(([k, v]) => [k, Array.isArray(v) ? [at(v[0]), v[1]] : typeof v === 'string' ? at(v) : v]));
    t = { key, class: c, layer: perClass[c]++, use, from: abs }; pics.set(key, t);
  }
  return ((t.class << 16) | t.layer) >>> 0;
}

// --- how much there is
const same = (m: number[]) => m.every((v, i) => Math.abs(v - (i % 5 === 0 ? 1 : 0)) < 1e-7);
const still = new Set<string>(), used = new Set<string>(); let nv = 0, nt = 0;
const moving = new Map<string, string>(); for (const p of parts) for (const n of p.json.moving ?? []) { const k = p.json.meshes.findIndex((m) => m.name === n); if (k < 0) throw new Error(`${p.n}: no mesh "${n}" to move`); moving.set(`${p.n}:${k}`, `${p.n}/${n}`); }
for (const p of parts) for (const i of p.json.instances) used.add(`${p.n}:${i.mesh}`); for (const k of moving.keys()) used.add(k);
for (const p of parts) for (const i of p.json.instances) if (same(i.m) && !i.x && !i.tint && p.json.instances.filter((q) => q.mesh === i.mesh).length === 1) still.add(`${p.n}:${i.mesh}`);
for (const p of parts) if (CLIP.has(p.n)) { p.json.instances = p.json.instances.filter((i) => still.has(`${p.n}:${i.mesh}`) || here(i.m[3], i.m[11])); p.json.lights = (p.json.lights as { pos: number[] }[] | undefined)?.filter((l) => here(l.pos[0], l.pos[2])); }
used.clear(); for (const p of parts) for (const i of p.json.instances) used.add(`${p.n}:${i.mesh}`); for (const k of moving.keys()) used.add(k);
for (const p of parts) p.json.meshes.forEach((m, k) => { if (used.has(`${p.n}:${k}`)) { nv += m.verts; nt += m.tris; } });
say(`${parts.length} parts, ${(nt / 1e6).toFixed(2)} M triangles, ${(nv / 1e6).toFixed(2)} M corners, ${still.size} meshes that stand still`);

const vb = new ArrayBuffer(nv * 32), vf = new Float32Array(vb), vu = new Uint32Array(vb);
const tris = new Uint32Array(nt * 4);
const mats: number[] = [], matNames: string[] = [], families: string[] = ['pbr'], texrefs: number[] = [], recs: Uint32Array[] = [], lights: object[] = [];
let nrec = 0; const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer), F = (v: number) => { f32[0] = v; return u32[0]; };
const oct = (x: number, y: number, z: number) => { const l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1; let a = x / l, b = y / l; if (z < 0) { const c = (1 - Math.abs(b)) * (a >= 0 ? 1 : -1); b = (1 - Math.abs(a)) * (b >= 0 ? 1 : -1); a = c; } return ((Math.round(a * 32767) & 0xffff) | ((Math.round(b * 32767) & 0xffff) << 16)) >>> 0; };
/** How far a box is from the nearest place inside the block where one can stand (world x 700..960, z 2010..2260, eyes up to 3 m above the ground there). */
const BLOCK = SQUARE ?? [700 - 830, 2010 - 2135, 960 - 830, 2260 - 2135];
const near = (b: number[]) => TILE && TILE !== 'far' ? 2.2 : Math.max(2.2, Math.hypot(Math.max(0, b[0] - BLOCK[2], BLOCK[0] - b[3]), Math.max(0, b[2] - BLOCK[3], BLOCK[1] - b[5]), Math.max(0, b[1] - 40)));
const reachOf = new Map<string, number>(); let gone = 0, slimmed = 0;
const placed = (m: number[], b: number[]) => { const w = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]; for (let j = 0; j < 8; j++) { const X = b[j & 1 ? 3 : 0], Y = b[j & 2 ? 4 : 1], Z = b[j & 4 ? 5 : 2]; for (let g = 0; g < 3; g++) { const v = m[g * 4] * X + m[g * 4 + 1] * Y + m[g * 4 + 2] * Z + m[g * 4 + 3]; w[g] = Math.min(w[g], v); w[g + 3] = Math.max(w[g + 3], v); } } return w; };
if (SLIM) {
  for (const p of parts) {
    const boxes = p.json.meshes.map((m, k) => { if (!used.has(`${p.n}:${k}`)) return null; const a = new Float32Array(p.read(m.pos, m.verts * 12)), b = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]; for (let i = 0; i < a.length; i += 3) for (let c = 0; c < 3; c++) { if (a[i + c] < b[c]) b[c] = a[i + c]; if (a[i + c] > b[c + 3]) b[c + 3] = a[i + c]; } return b; });
    p.json.instances = p.json.instances.filter((i) => {
      const b = boxes[i.mesh]!, w = placed(i.m, b), d = near(w), size = Math.hypot(w[3] - w[0], w[4] - w[1], w[5] - w[2]); if (size < d * SLIM * 1.5) { gone++; return false; }
      const s = Math.hypot(i.m[0], i.m[4], i.m[8]) || 1, key = `${p.n}:${i.mesh}`; reachOf.set(key, Math.min(reachOf.get(key) ?? Infinity, d / s)); return true;
    });
  }
  used.clear(); for (const p of parts) for (const i of p.json.instances) used.add(`${p.n}:${i.mesh}`); for (const k of moving.keys()) { used.add(k); reachOf.set(k, 2.5); }
}
const thin = new Map<string, { idx: Uint32Array<ArrayBuffer>; mm: Uint16Array<ArrayBuffer> | null }>();
if (SLIM) {
  const cache = join(BASE, 'cache/slim'); mkdirSync(cache, { recursive: true }); const jobs: Job[] = [], keys: string[] = [];
  // lacquer mirrors the street: every dent of a millimetre shows, so its shapes stay as they are; cars stay whole altogether, for their lamps have depth
  const mirrors = new Map(parts.map((p) => [p.n, p.json.materials.flatMap((m, i) => (m.family === 'car_paint' || (m.family ?? 'pbr') === 'pbr' && (m.p?.[1] ?? 0) > 0.5 ? [i] : []))]));
  for (const p of parts) p.json.meshes.forEach((m, k) => { const key = `${p.n}:${k}`; if (!used.has(key) || /^(people|walkers)$/.test(p.n.split('@')[0]) || /^(parked_)?car\./.test(m.name)) return; jobs.push({ keep: mirrors.get(p.n)!, border: p.n.split('@')[0] === 'ground', id: keys.length, bin: join(p.dir, p.json.bin), cache, tol: (reachOf.get(key) ?? 2.2) * SLIM, verts: m.verts, tris: m.tris, pos: m.pos, nrm: m.nrm, oct: m.nrmFormat === 'oct16', uv: m.uv, x: m.x, idx: m.idx, mats: m.mats }); keys.push(key); });
  jobs.sort((a, b) => a.tris - b.tris);
  await Promise.all(Array.from({ length: Number(process.env.SF_THREADS ?? 10) }, () => new Promise<void>((res, rej) => {
    const w = new Worker(new URL('./slim.worker.ts', import.meta.url)), next = () => { const j = jobs.pop(); if (j) w.postMessage(j); else { void w.terminate(); res(); } };
    w.on('message', (r: { id: number; idx: Uint32Array<ArrayBuffer>; mm: Uint16Array<ArrayBuffer> | null }) => { thin.set(keys[r.id], r); next(); }); w.on('error', rej); next();
  })));
  say(`${keys.length} meshes made as fine as one can see, ${gone} things that nobody could see left out`);
  for (const p of parts) { const t = [0, 0, 0, 0], c = [0, 0, 0, 0]; p.json.meshes.forEach((m, k) => { const r = thin.get(`${p.n}:${k}`); if (!r) return; const d = reachOf.get(`${p.n}:${k}`) ?? 0, q = d < 25 ? 0 : d < 120 ? 1 : d < 400 ? 2 : 3; t[q] += r.idx.length / 3; c[q] += m.tris; }); console.log(`         ${p.n.padEnd(10)} M triangles up to 25 m, 120 m, 400 m, further: ${t.map((v, q) => `${(v / 1e6).toFixed(2)} of ${(c[q] / 1e6).toFixed(2)}`).join('   ')}`); }
}
const where = new Map<string, { first: number; count: number }>(); let newOf = new Int32Array(0); let v0 = 0, tr0 = 0, turned = 0, flat = 0;

function takeMeshes(which: (key: string) => boolean) {
  for (const p of parts) {
    const base = matBase.get(p.n)!, own = world?.map[p.n];
    p.json.meshes.forEach((m, k) => {
      const key = `${p.n}:${k}`; if (!used.has(key) || !which(key)) return; const cut = CLIP.has(p.n) && still.has(key);
      const pos = new Float32Array(p.read(m.pos, m.verts * 12)), o16 = m.nrmFormat === 'oct16', nr = p.read(m.nrm, m.verts * (o16 ? 4 : 12)), nf = new Float32Array(o16 ? new ArrayBuffer(0) : nr), nu = new Uint32Array(o16 ? nr : new ArrayBuffer(0));
      const uv = m.uv !== undefined ? new Float32Array(p.read(m.uv, m.verts * 8)) : null, col = m.col !== undefined ? new Uint32Array(p.read(m.col, m.verts * 4)) : null, x = m.x !== undefined ? new Uint32Array(p.read(m.x, m.verts * 4)) : null;
      let idx = new Uint32Array(p.read(m.idx, m.tris * 12)), mm = m.mats !== undefined ? new Uint16Array(p.read(m.mats, m.tris * 2)) : null, verts = m.verts, take: Int32Array | null = null;
      if (SLIM) {
        const before = idx.length, r = thin.get(key) ?? { idx, mm };
        const map = new Int32Array(m.verts).fill(-1); verts = 0; for (const v of r.idx) if (map[v] < 0) map[v] = verts++; take = new Int32Array(verts); for (let v = 0; v < m.verts; v++) if (map[v] >= 0) take[map[v]] = v;
        idx = r.idx; mm = r.mm; slimmed += (before - idx.length) / 3; newOf = map;
      }
      for (let k2 = 0; k2 < verts; k2++) {
        const i = take ? take[k2] : k2, o = (v0 + k2) * 8; vf[o] = pos[i * 3]; vf[o + 1] = pos[i * 3 + 1]; vf[o + 2] = pos[i * 3 + 2];
        vu[o + 3] = o16 ? nu[i] : oct(nf[i * 3], nf[i * 3 + 1], nf[i * 3 + 2]);
        if (uv) { vf[o + 4] = uv[i * 2]; vf[o + 5] = uv[i * 2 + 1]; }
        vu[o + 6] = col ? col[i] : NONE; vu[o + 7] = x ? x[i] : 0;
      }
      const first = tr0; let put = 0;
      for (let i = 0; i < idx.length / 3; i++) {
        let a = idx[i * 3]; let b = idx[i * 3 + 1], c = idx[i * 3 + 2];
        const ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2], bx = pos[b * 3], by = pos[b * 3 + 1], bz = pos[b * 3 + 2], cx = pos[c * 3], cy = pos[c * 3 + 1], cz = pos[c * 3 + 2];
        const ux = bx - ax, uy = by - ay, uz = bz - az, wx = cx - ax, wy = cy - ay, wz = cz - az, gx = uy * wz - uz * wy, gy = uz * wx - ux * wz, gz = ux * wy - uy * wx;
        if (!(gx * gx + gy * gy + gz * gz > 1e-18)) { flat++; continue; } if (cut && !here((ax + bx + cx) / 3, (az + bz + cz) / 3)) continue;
        if (!o16) { const s = nf[a * 3] + nf[b * 3] + nf[c * 3], t = nf[a * 3 + 1] + nf[b * 3 + 1] + nf[c * 3 + 1], u = nf[a * 3 + 2] + nf[b * 3 + 2] + nf[c * 3 + 2]; if (gx * s + gy * t + gz * u < 0) { const q = b; b = c; c = q; turned++; } }
        const o = (first + put) * 4;
        const N = take ? newOf : null; tris[o] = v0 + (N ? N[a] : a); tris[o + 1] = v0 + (N ? N[b] : b); tris[o + 2] = v0 + (N ? N[c] : c); const mat = mm ? mm[i] : m.mat ?? 0; tris[o + 3] = own ? own[mat] : base + mat;
        put++;
      }
      if (put) where.set(key, { first, count: put });
      v0 += verts; tr0 += put;
    });
  }
}

// --- materials
const matBase = new Map<string, number>();
for (const p of parts) {
  matBase.set(p.n, mats.length / 32); for (const l of p.json.lights ?? []) lights.push({ ...l, part: p.n.split('@')[0] }); if (world) continue;
  const texBase = texrefs.length, recBase = nrec;
  for (const t of p.json.textures ?? []) texrefs.push(picture(p, t.file, t.use));
  if (p.json.records?.count) { recs.push(new Uint32Array(p.read(p.json.records.offset, p.json.records.count * 16))); nrec += p.json.records.count; }
  for (const m of p.json.materials) {
    const fam = m.family ?? 'pbr'; let f = families.indexOf(fam); if (f < 0) f = families.push(fam) - 1;
    let fl = 0; for (const g of m.flags ?? []) { if (!FLAG[g]) throw new Error(`${p.n}/${m.name}: flag ${g}?`); fl |= FLAG[g]; }
    const b = m.base ?? [1, 1, 1], e = m.emit ?? [0, 0, 0], q = m.p ?? [];
    mats.push(f, fl, picture(p, m.color, fl & 1 ? 'cutout' : 'color'), picture(p, m.detail, 'detail'), picture(p, m.height, 'linear'), picture(p, m.emissive, 'color'), texBase, recBase,
      F(b[0]), F(b[1]), F(b[2]), F(m.rough ?? 1), F(m.metal ?? (m.detail ? 1 : 0)), F(m.bump ?? 1), ...(m.when === 'night' ? [F(-1), F(-1)] : Array.isArray(m.when) ? [F(m.when[0]), F(m.when[1])] : [F(0), F(0)]), F(e[0]), F(e[1]), F(e[2]), 0, ...Array.from({ length: 12 }, (_, i) => F(q[i] ?? 0)));
    matNames.push(`${p.n}/${m.name}`);
  }
}

// --- triangles: first all that stands still, as one mesh
takeMeshes((k) => still.has(k)); const nStill = tr0;
takeMeshes((k) => !still.has(k));
say(`read; ${turned} triangles turned round by their normals, ${flat} without area dropped${SLIM ? `; slim: ${(slimmed / 1e6).toFixed(2)} M triangles less, ${(tr0 / 1e6).toFixed(2)} M stay` : ''}`);

// --- which mesh stands where; the trees come from the helper
const out = join(BASE, 'scene', `${scene}.new`); rmSync(out, { recursive: true, force: true }); mkdirSync(out, { recursive: true });
const meshes: number[] = [], place: number[] = [], names2: string[] = [], number = new Map<string, number>();
const s8 = (v: number) => Math.round(Math.min(1, Math.max(0, v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055)) * 255);
if (nStill) { meshes.push(0, nStill); names2.push('still'); place.push(...[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0].map(F), 0, 0, NONE, 0); }
for (const p of parts) for (const i of p.json.instances) {
  const key = `${p.n}:${i.mesh}`, w = where.get(key); if (!w || still.has(key)) continue;
  let k = number.get(key); if (k === undefined) { k = names2.length; number.set(key, k); meshes.push(w.first, w.count); names2.push(`${p.n.split('@')[0]}/${p.json.meshes[i.mesh].name}`); }
  const c = i.tint ?? [1, 1, 1];
  for (const v of i.m) place.push(F(v));
  place.push(k, i.x ?? 0, (s8(c[0]) | (s8(c[1]) << 8) | (s8(c[2]) << 16) | 0xff000000) >>> 0, k);
}

const goes: { name: string; mesh: number }[] = [];
for (const [key, name] of moving) { const w = where.get(key); if (!w) continue; let k = number.get(key); if (k === undefined) { k = names2.length; number.set(key, k); meshes.push(w.first, w.count); names2.push(name); } goes.push({ name, mesh: k }); }
for (const p of parts) if (p.json.data) { writeFileSync(join(out, `moves_${p.n}.json`), readFileSync(join(p.dir, p.json.data))); for (const f of p.json.files ?? []) writeFileSync(join(out, `moves_${p.n}${f.replace(/^moves/, '')}`), readFileSync(join(p.dir, f))); }
const movers = parts.filter((p) => p.json.moving?.length).map((p) => p.n);

const save = (f: string, a: ArrayBufferView) => writeFileSync(join(out, f), new Uint8Array(a.buffer as ArrayBuffer, a.byteOffset, a.byteLength));
save('verts.bin', new Uint8Array(vb, 0, v0 * 32)); save('tris.bin', tris.subarray(0, tr0 * 4)); if (world) { if (matBase.size) families.splice(0, families.length, ...world.families); for (const f of BARE ? [] : ['mats', 'recs', 'texrefs', ...CLASSES.map((c) => `tex_${c}`)]) linkSync(join(BASE, 'scene', `${WORLD}.world`, `${f}.bin`), join(out, `${f}.bin`)); } else save('mats.bin', Uint32Array.from(mats));
save('meshes.bin', Uint32Array.from(meshes)); save('place.bin', Uint32Array.from(place));
if (!BARE) { execFileSync(join(BASE, 'bin/bvh'), [out], { stdio: 'inherit' }); say('trees'); }
let at = 0;
const rec = new Uint32Array(Math.max(4, nrec * 4)); for (const r of recs) { rec.set(r, at); at += r.length; }
if (!world) { save('recs.bin', rec); save('texrefs.bin', Uint32Array.from(texrefs.length ? texrefs : [NONE])); }
// the ground's height round the block, for whoever walks: 513 x 513 numbers, 2 m apart, the middle one at the origin
if (!BARE) {
  const data = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7/data'), j = JSON.parse(readFileSync(join(data, 'height.json'), 'utf8')) as { x0: number; z0: number; step: number; nx: number; nz: number; base: number; scale: number };
  const b = readFileSync(join(data, 'height.bin')), h = new Uint16Array(b.buffer, b.byteOffset, j.nx * j.nz), g = new Float32Array(513 * 513);
  for (let k = 0; k < 513; k++) for (let i = 0; i < 513; i++) { const x = Math.round((830 + (i - 256) * 2 - j.x0) / j.step), z = Math.round((2135 + (k - 256) * 2 - j.z0) / j.step); g[k * 513 + i] = j.base + j.scale * h[z * j.nx + x]; }
  save('ground.bin', g);
}
// where one can stand and look from; for the far city that is all of the nine tiles
if (!BARE) { const nine = [-1, 0, 1].flatMap((i) => [-1, 0, 1].map((j) => [i, j] as [number, number])); save('eyes.bin', eyes(PARTS, TILE && TILE !== 'far' ? [[ti, tj]] : TILE ? nine : [[0, 0]], 1 << 18, TILE ? 24 : 8)); }
const surfaces = join(import.meta.dirname, '../wgsl/surfaces');
for (const f of families) if (f !== 'pbr' && !existsSync(join(surfaces, `${f}.wgsl`))) say(`no surface program for "${f}" yet: pbr takes its place`);
writeFileSync(join(out, 'scene.json'), JSON.stringify({ scene, parts: names, tris: tr0, verts: v0, instances: place.length / 16, families, classes: CLASSES, layers: world?.layers ?? perClass, pictures: world?.pictures ?? [...pics.values()].map(({ class: c, layer, use, from }) => ({ class: c, layer, use, from })), materials: world?.materials ?? matNames, ...(TILE ? { tile: TILE } : {}), meshes: names2, lights, movers, moving: goes }));
// the parts go on changing while others work on them: the pictures of this scene stay with it, as links
for (const t of pics.values()) for (const v of Object.values(t.from as Record<string, unknown>)) { const f = Array.isArray(v) ? v[0] as string : v; if (typeof f !== 'string') continue; const l = join(out, 'src', f); if (!existsSync(l)) { mkdirSync(dirname(l), { recursive: true }); linkSync(join(PARTS, f), l); } }
if (!world) execFileSync(join(homedir(), 'scratch-ref/sf-drive/venv/bin/python'), ['-I', join(import.meta.dirname, 'textures.py'), out, join(out, 'src'), BASE], { stdio: 'inherit' }); say('pictures');
if (!BARE) { const f = join(out, 'scene.json'), j = JSON.parse(readFileSync(f, 'utf8')); writeFileSync(f, JSON.stringify(withPlaces(j, join(out, 'meshat.bin')))); }
const to = join(BASE, 'scene', scene); if (existsSync(to)) { rmSync(`${to}.old`, { recursive: true, force: true }); renameSync(to, `${to}.old`); } renameSync(out, to);
say(`${to}: ${pics.size} pictures ${perClass.map((n, i) => `${n}x${CLASSES[i]}`).join(' ')}, ${mats.length / 32} materials, ${lights.length} lights, ${(BARE ? ['verts', 'tris'] : ['verts', 'tris', 'nodes', 'btris']).reduce((s, f) => s + statSync(join(to, `${f}.bin`)).size, 0) / 1e6 | 0} MB`);
