#!/usr/bin/env node
/**
 * The coupe's data (moves.json of part coupe; moves_coupe.json in the scene) as a small JSON and two files beside it, so that the page waits for little before
 * its first picture (engine/src/solid.ts unpack, engine/src/moves/coupe.ts):
 *   moves.json      layout, where it waits, paint; `near` and `far` say what lies where in the two files
 *   moves.near.bin  the collision map and part ground's surface within NEAR m of where it waits (comes first)
 *   moves.far.bin   all of it (comes after the first pictures, and takes the place of the near one)
 * Heights stay mm above base (u16, 65535 where there is no ground), each stored as its difference from the plane through the three before it.
 * coupe.mjs writes the part through writeMoves(); run by itself it turns a part whose moves.json still carries everything (base64) into this form, or gives a
 * part a new collision map (engine/export/coupe_solid.mjs) and keeps its model and its ground as they are:
 *   node engine/export/coupe_moves.mjs [--part coupe] [--solid <solid.bin>]
 * (a copy in <parts>/<part>.new, renamed into place as part.mjs does it).
 */
import { readFileSync, writeFileSync, existsSync, mkdirSync, readdirSync, copyFileSync, rmSync, renameSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { PARTS } from './part.mjs';
import { decode, encode } from './solid_file.mjs';

/** how far round where it waits the first file reaches, m */
export const NEAR = 128;
const NONE = 65535;

/** what writeMoves wrote, read back: moves.json's fields with solid (bytes), ground and coarse (solid.ts Heights) as they were before the split */
export function readMoves(dir) {
  const { near, far, ...rest } = JSON.parse(readFileSync(join(dir, 'moves.json'), 'utf8'));
  const b = readFileSync(join(dir, `moves.${far.file}`)), buf = b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
  const [ground, coarse] = far.grids.map((g) => {
    const n = g.nx * g.nz, d = new Uint16Array(buf, g.at, n), h = new Uint16Array(n), nx = g.nx;
    for (let i = 0; i < nx && i < n; i++) h[i] = ((i ? h[i - 1] : 0) + d[i]) & 0xffff;
    for (let o = nx; o < n; o += nx) { h[o] = (h[o - nx] + d[o]) & 0xffff; for (let i = 1; i < nx; i++) h[o + i] = (h[o + i - 1] + h[o + i - nx] - h[o + i - nx - 1] + d[o + i]) & 0xffff; }
    return { x0: g.x0, z0: g.z0, step: g.step, nx: g.nx, nz: g.nz, base: g.base, data: Buffer.from(h.buffer).toString('base64') };
  });
  return { ...rest, solid: far.solid ? new Uint8Array(buf, far.solid[0], far.solid[1]) : null, ground: ground ?? null, coarse: coarse ?? null };
}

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

/**
 * The collision map (solid.ts format) cut to the cells that meet a box: the shapes those cells name, numbered anew in the order they had (so heavy ones stay
 * before light ones), in SOL2; or the whole map if box is null.
 */
export function clipSolid(bytes, box) {
  if (!bytes || bytes.length < 40) return null;
  const m = decode(bytes);
  if (!box) return new Uint8Array(encode(m));
  const { x0, z0, cell, nx, nz, start, list } = m;
  const i0 = Math.max(0, Math.floor((box[0] - x0) / cell)), i1 = Math.min(nx - 1, Math.floor((box[2] - x0) / cell));
  const k0 = Math.max(0, Math.floor((box[1] - z0) / cell)), k1 = Math.min(nz - 1, Math.floor((box[3] - z0) / cell));
  const mx = i1 - i0 + 1, mz = k1 - k0 + 1, used = [new Set(), new Set(), new Set()];
  for (let k = k0; k <= k1; k++) for (let i = i0; i <= i1; i++) { const c = k * nx + i; for (let j = start[c]; j < start[c + 1]; j++) used[list[j] & 3].add(list[j] >>> 2); }
  const ids = used.map((u) => { const a = [...u].sort((p, q) => p - q); return { a, at: new Map(a.map((s, n) => [s, n])) }; });
  const [C, B, P] = ids;
  const circles = new Float32Array(C.a.length * 5), boxes = new Float32Array(B.a.length * 8), polys = new Uint32Array(P.a.length * 4), polyH = new Float32Array(polys.buffer), corners = [];
  C.a.forEach((s, n) => circles.set(m.circles.subarray(s * 5, s * 5 + 5), n * 5));
  B.a.forEach((s, n) => boxes.set(m.boxes.subarray(s * 8, s * 8 + 8), n * 8));
  P.a.forEach((s, n) => {
    const first = m.polys[s * 4], k = m.polys[s * 4 + 1];
    polys[n * 4] = corners.length / 2; polys[n * 4 + 1] = k; polyH[n * 4 + 2] = m.polyH[s * 4 + 2]; polyH[n * 4 + 3] = m.polyH[s * 4 + 3];
    for (let q = 0; q < k * 2; q++) corners.push(m.corners[first * 2 + q]);
  });
  const s2 = new Uint32Array(mx * mz + 1), items = [];
  for (let k = k0; k <= k1; k++) for (let i = i0; i <= i1; i++) {
    const c = k * nx + i;
    for (let j = start[c]; j < start[c + 1]; j++) { const e = list[j], kind = e & 3; items.push((ids[kind].at.get(e >>> 2) << 2) | kind); }
    s2[(k - k0) * mx + (i - i0) + 1] = items.length;
  }
  const below = (a, h) => a.filter((s) => s < h).length;
  return new Uint8Array(encode({
    circles, boxes, polys, polyH, corners: Float32Array.from(corners), x0: x0 + i0 * cell, z0: z0 + k0 * cell, cell, nx: mx, nz: mz, start: s2, list: Uint32Array.from(items),
    heavyCircles: below(C.a, m.heavyCircles), heavyBoxes: below(B.a, m.heavyBoxes), step: m.step,
  }));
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
  const j = JSON.parse(readFileSync(join(from, 'part.json'), 'utf8')), solidFile = arg('solid', null);
  let data = JSON.parse(readFileSync(join(from, j.data ?? 'moves.json'), 'utf8'));
  if (data.near && !solidFile) { console.log(`${name}: its data is in files already`); process.exit(0); }
  if (data.near) data = readMoves(from);
  if (solidFile) data.solid = new Uint8Array(readFileSync(solidFile));
  rmSync(to, { recursive: true, force: true }); mkdirSync(join(to, 'tex'), { recursive: true });
  copyFileSync(join(from, j.bin), join(to, j.bin));
  for (const t of readdirSync(join(from, 'tex'))) copyFileSync(join(from, 'tex', t), join(to, 'tex', t));
  j.data = 'moves.json'; j.files = writeMoves(to, data);
  writeFileSync(join(to, 'part.json'), JSON.stringify(j));
  rmSync(old, { recursive: true, force: true }); if (existsSync(from)) renameSync(from, old); renameSync(to, join(PARTS, name));
  const size = (f) => statSync(join(PARTS, name, f)).size;
  console.log(`${name}: moves.json ${size("moves.json")} B, ${j.files.map((f) => `${f} ${size(f)} B`).join(", ")}${solidFile ? `, its collision map from ${solidFile}` : ` (it was ${statSync(join(old, "moves.json")).size} B in one)`}`);
}
