#!/usr/bin/env node
/**
 * The coupe's data (moves.json of part coupe; moves_coupe.json in the scene) as a small JSON and two files beside it, so that the page waits for little before
 * its first picture (engine/src/solid.ts unpack, engine/src/moves/coupe.ts):
 *   moves.json      layout, where it waits, paint; `near` and `far` say what lies where in the two files
 *   moves.near.bin  the collision map and part ground's surface within NEAR m of where it waits (comes first)
 *   moves.far.bin   all of it (comes after the first pictures, and takes the place of the near one)
 * Heights stay mm above base (u16, 65535 where there is no ground), each stored as its difference from the plane through the three before it.
 * coupe.mjs writes the part through writeMoves(); run by itself it turns a part whose moves.json still carries everything (base64) into this form:
 *   node engine/export/coupe_moves.mjs [--part coupe]
 * (a copy in <parts>/<part>.new, renamed into place as part.mjs does it).
 */
import { readFileSync, writeFileSync, existsSync, mkdirSync, readdirSync, copyFileSync, rmSync, renameSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { PARTS } from './part.mjs';

/** how far round where it waits the first file reaches, m */
export const NEAR = 128;
const NONE = 65535;

/** heights as u16 (from the base64 of solid.ts Heights) */
const heights = (h) => { const b = Buffer.from(h.data, 'base64'); return new Uint16Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), 0, h.nx * h.nz); };

/** a grid cut to a box [x0, z0, x1, z1] (scene m), or null if they don't meet */
function crop(h, H, box) {
  const i0 = Math.max(0, Math.floor((box[0] - h.x0) / h.step)), i1 = Math.min(h.nx - 1, Math.ceil((box[2] - h.x0) / h.step));
  const k0 = Math.max(0, Math.floor((box[1] - h.z0) / h.step)), k1 = Math.min(h.nz - 1, Math.ceil((box[3] - h.z0) / h.step));
  if (i1 <= i0 || k1 <= k0) return null;
  const nx = i1 - i0 + 1, nz = k1 - k0 + 1, out = new Uint16Array(nx * nz);
  for (let k = 0; k < nz; k++) out.set(H.subarray((k0 + k) * h.nx + i0, (k0 + k) * h.nx + i0 + nx), k * nx);
  return { g: { x0: +(h.x0 + i0 * h.step).toFixed(4), z0: +(h.z0 + k0 * h.step).toFixed(4), step: h.step, nx, nz, base: h.base }, H: out };
}

/** each height as its difference (mod 65536) from the plane through left, below and below left (solid.ts unpack undoes it) */
function residuals(H, nx) {
  const n = H.length, d = new Uint16Array(n);
  for (let i = 0; i < nx && i < n; i++) d[i] = (H[i] - (i ? H[i - 1] : 0)) & 0xffff;
  for (let o = nx; o < n; o += nx) {
    d[o] = (H[o] - H[o - nx]) & 0xffff;
    for (let i = 1; i < nx; i++) d[o + i] = (H[o + i] - (H[o + i - 1] + H[o + i - nx] - H[o + i - nx - 1])) & 0xffff;
  }
  return d;
}

/** the collision map (solid.ts format) cut to the cells that meet a box: the shapes those cells name, numbered anew; or the whole map if box is null */
export function clipSolid(bytes, box) {
  if (!bytes || bytes.length < 40) return null;
  const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length), u = new Uint32Array(buf, 0, 10), f = new Float32Array(buf, 0, 10);
  const [nc, nb, np, nv] = [u[1], u[2], u[3], u[4]], x0 = f[5], z0 = f[6], cell = f[7], nx = u[8], nz = u[9];
  if (!box) return new Uint8Array(buf);
  let at = 40;
  const C = new Float32Array(buf, at, nc * 5); at += nc * 20;
  const B = new Float32Array(buf, at, nb * 8); at += nb * 32;
  const PU = new Uint32Array(buf, at, np * 4), PF = new Float32Array(buf, at, np * 4); at += np * 16;
  const V = new Float32Array(buf, at, nv * 2); at += nv * 8;
  const start = new Uint32Array(buf, at, nx * nz + 1); at += (nx * nz + 1) * 4;
  const list = new Uint32Array(buf, at, start[nx * nz]);
  const i0 = Math.max(0, Math.floor((box[0] - x0) / cell)), i1 = Math.min(nx - 1, Math.floor((box[2] - x0) / cell));
  const k0 = Math.max(0, Math.floor((box[1] - z0) / cell)), k1 = Math.min(nz - 1, Math.floor((box[3] - z0) / cell));
  const mx = i1 - i0 + 1, mz = k1 - k0 + 1, ids = [new Map(), new Map(), new Map()], starts = [0], items = [];
  for (let k = k0; k <= k1; k++) for (let i = i0; i <= i1; i++) {
    const c = k * nx + i;
    for (let j = start[c]; j < start[c + 1]; j++) {
      const e = list[j], kind = e & 3, s = e >>> 2, m = ids[kind];
      if (!m.has(s)) m.set(s, m.size);
      items.push((m.get(s) << 2) | kind);
    }
    starts.push(items.length);
  }
  const corners = [], polys = [];
  for (const [s] of ids[2]) { const first = PU[s * 4], n = PU[s * 4 + 1]; polys.push([corners.length / 2, n, PF[s * 4 + 2], PF[s * 4 + 3]]); for (let q = 0; q < n * 2; q++) corners.push(V[first * 2 + q]); }
  const kc = ids[0].size, kb = ids[1].size, kp = polys.length, kv = corners.length / 2;
  const out = new ArrayBuffer(40 + kc * 20 + kb * 32 + kp * 16 + kv * 8 + (mx * mz + 1) * 4 + items.length * 4), ou = new Uint32Array(out), of = new Float32Array(out);
  ou[0] = 0x314c4f53; ou[1] = kc; ou[2] = kb; ou[3] = kp; ou[4] = kv; of[5] = x0 + i0 * cell; of[6] = z0 + k0 * cell; of[7] = cell; ou[8] = mx; ou[9] = mz;
  let w = 10;
  for (const [s] of ids[0]) for (let q = 0; q < 5; q++) of[w++] = C[s * 5 + q];
  for (const [s] of ids[1]) for (let q = 0; q < 8; q++) of[w++] = B[s * 8 + q];
  for (const p of polys) { ou[w++] = p[0]; ou[w++] = p[1]; of[w++] = p[2]; of[w++] = p[3]; }
  for (const v of corners) of[w++] = v;
  for (const s of starts) ou[w++] = s;
  for (const e of items) ou[w++] = e;
  return new Uint8Array(out);
}

/** one file: the collision map and the grids, each on a 4-byte boundary; returns what goes into moves.json for it */
function pack(dir, file, solid, grids) {
  const parts = [], desc = { file: file.replace(/^moves\./, ''), bytes: 0, solid: null, grids: [] };
  let at = 0;
  const put = (a) => { const b = new Uint8Array(a.buffer, a.byteOffset, a.byteLength), here = at; parts.push(b); at += b.length; const pad = (4 - (at & 3)) & 3; if (pad) { parts.push(new Uint8Array(pad)); at += pad; } return here; };
  if (solid) desc.solid = [put(solid), solid.length];
  for (const { g, H } of grids) desc.grids.push({ ...g, at: put(residuals(H, g.nx)) });
  desc.bytes = at;
  writeFileSync(join(dir, file), Buffer.concat(parts));
  return desc;
}

/**
 * Writes moves.json, moves.near.bin and moves.far.bin into a part's folder. data: the old moves.json's fields (solid as base64 or bytes, ground and coarse as
 * solid.ts Heights, start in scene m), the rest goes into moves.json as it is. Returns the names of the further files (for part.json `files`).
 */
export function writeMoves(dir, data) {
  const { solid: s, ground, coarse, ...rest } = data;
  const solid = s == null ? null : typeof s === 'string' ? new Uint8Array(Buffer.from(s, 'base64')) : new Uint8Array(s);
  const at = data.start ?? { x: 0, z: 0 }, box = [at.x - NEAR, at.z - NEAR, at.x + NEAR, at.z + NEAR];
  const all = [ground, coarse].filter((h) => h && h.data).map((h) => ({ g: { x0: h.x0, z0: h.z0, step: h.step, nx: h.nx, nz: h.nz, base: h.base }, H: heights(h) }));
  const near = all.map(({ g, H }) => crop(g, H, box)).filter(Boolean);
  const json = { ...rest, near: pack(dir, 'moves.near.bin', clipSolid(solid, box), near), far: pack(dir, 'moves.far.bin', clipSolid(solid, null), all) };
  writeFileSync(join(dir, 'moves.json'), JSON.stringify(json));
  return ['moves.near.bin', 'moves.far.bin'];
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
  const name = arg('part', 'coupe'), from = join(PARTS, name), to = join(PARTS, `${name}.new`), old = join(PARTS, `${name}.old`);
  const j = JSON.parse(readFileSync(join(from, 'part.json'), 'utf8')), data = JSON.parse(readFileSync(join(from, j.data ?? 'moves.json'), 'utf8'));
  if (data.near) { console.log(`${name}: its data is in files already`); process.exit(0); }
  rmSync(to, { recursive: true, force: true }); mkdirSync(join(to, 'tex'), { recursive: true });
  copyFileSync(join(from, j.bin), join(to, j.bin));
  for (const t of readdirSync(join(from, 'tex'))) copyFileSync(join(from, 'tex', t), join(to, 'tex', t));
  j.data = 'moves.json'; j.files = writeMoves(to, data);
  writeFileSync(join(to, 'part.json'), JSON.stringify(j));
  rmSync(old, { recursive: true, force: true }); if (existsSync(from)) renameSync(from, old); renameSync(to, join(PARTS, name));
  const size = (f) => statSync(join(PARTS, name, f)).size;
  console.log(`${name}: moves.json ${size('moves.json')} B, ${j.files.map((f) => `${f} ${size(f)} B`).join(', ')} (it was ${statSync(join(old, 'moves.json')).size} B in one)`);
}
