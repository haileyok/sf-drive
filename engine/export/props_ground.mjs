/**
 * The height of the ground, so that what stands on it stands on what is drawn, not on the 2 m height grid.
 *   const ground = groundAt([x0, z0, x1, z1]);   // world metres
 *   ground(x, z) -> world y of the ground there, or null (in a building)
 *   ground(x, z, near) -> the surface closest to `near` (for things on a kerb, under a bridge; only where the old part answers)
 * In the city's tiles (parts/ground@i_j, CONTRACT.md) from their heights for whoever walks (ground.bin: 25 cm cells, the highest flat ground in
 * each, bridges' decks left out, and what kind it is): between the four nearest cells of the same kind as the one the point lies in, so that a
 * kerb's top doesn't lift the road beside it. Elsewhere from the meshes of engine/parts/ground (near ones, else far, and ring A's slabs and
 * beds), as before.
 */
import { readFileSync, openSync, readSync, closeSync, existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { PARTS, ORIGIN, FINE_PARTS, PLAIN_PARTS } from './part.mjs';

const CELL = 2;

/** The heights of the city's tiles under a box: [{x0, z0, step, n, h: Float32Array, k: Uint8Array}] from ground@i_j/ground.bin, of the fine finish where a
 *  tile has it (parts/), else of the plain one (parts_plain/; CONTRACT.md, "The whole map"). */
function tileHeights(box) {
  const out = [], seen = new Set();
  for (const parts of [...new Set([FINE_PARTS, PLAIN_PARTS])]) for (const d of existsSync(parts) ? readdirSync(parts) : []) {
    if (!/^ground@-?\d+_-?\d+$/.test(d) || seen.has(d) || !existsSync(join(parts, d, 'part.json'))) continue;
    const g = JSON.parse(readFileSync(join(parts, d, 'part.json'), 'utf8')).ground;
    if (!g || !existsSync(join(parts, d, g.file))) continue;
    const size = g.step * g.n;
    if (g.x0 + size < box[0] || g.x0 > box[2] || g.z0 + size < box[1] || g.z0 > box[3]) continue;
    const b = readFileSync(join(parts, d, g.file));
    seen.add(d);
    if (g.file.endsWith('.pak')) { out.push({ x0: g.x0, z0: g.z0, step: g.step, n: g.n, size, ...readPak(gunzipSync(b)) }); continue; }
    const ab = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
    out.push({ x0: g.x0, z0: g.z0, step: g.step, n: g.n, size, h: new Float32Array(ab, 0, g.n * g.n), k: new Uint8Array(ab, g.n * g.n * 4, g.n * g.n) });
  }
  return out;
}

/** The heights and kinds of a plain tile's `ground.pak` once ungzipped (engine/src/groundpak.ts readGroundPak): kinds, then the heights in steps as what the
 *  predictor left + below - below-left leaves, zigzagged, low bytes then high bytes; NaN where there is no ground. */
function readPak(raw) {
  if (raw[0] !== 0x53 || raw[1] !== 0x46 || raw[2] !== 0x47 || raw[3] !== 0x31) throw new Error('ground.pak: not SFG1');
  const d = new DataView(raw.buffer, raw.byteOffset, raw.byteLength), n = d.getUint32(4, true), base = d.getFloat32(20, true), step = d.getFloat32(24, true), N = n * n;
  if (raw.length < 32 + 3 * N) throw new Error('ground.pak: short');
  const k = raw.slice(32, 32 + N), lo = raw.subarray(32 + N, 32 + 2 * N), hi = raw.subarray(32 + 2 * N, 32 + 3 * N), q = new Uint16Array(N), h = new Float32Array(N);
  for (let y = 0, i = 0; y < n; y++) for (let x = 0; x < n; x++, i++) {
    const p = y === 0 ? (x === 0 ? 0 : q[i - 1]) : x === 0 ? q[i - n] : q[i - 1] + q[i - n] - q[i - n - 1], z = lo[i] | (hi[i] << 8), r = z & 1 ? -((z + 1) >> 1) : z >> 1;
    q[i] = (p + r) & 0xffff;
    h[i] = k[i] === 255 ? NaN : base + step * q[i];
  }
  return { h, k };
}

/** A tile's height at (x, z): bilinear between the four nearest cells of the kind of the cell (x, z) lies in, else that cell's own, else the
 *  nearest of the eight round it; null where there is no ground (buildings). */
function tileAt(t, x, z) {
  const n = t.n, fx = (x - t.x0) / t.step - 0.5, fz = (z - t.z0) / t.step - 0.5;
  const ci = Math.min(n - 1, Math.max(0, Math.floor(fx + 0.5))), cj = Math.min(n - 1, Math.max(0, Math.floor(fz + 0.5)));
  const kind = t.k[cj * n + ci];
  const i0 = Math.floor(fx), j0 = Math.floor(fz), u = fx - i0, v = fz - j0;
  let s = 0, w = 0;
  for (const [di, dj, wt] of [[0, 0, (1 - u) * (1 - v)], [1, 0, u * (1 - v)], [0, 1, (1 - u) * v], [1, 1, u * v]]) {
    const i = Math.min(n - 1, Math.max(0, i0 + di)), j = Math.min(n - 1, Math.max(0, j0 + dj)), y = t.h[j * n + i];
    if (t.k[j * n + i] !== kind || !Number.isFinite(y) || kind === 255) continue;
    s += wt * y; w += wt;
  }
  if (w > 1e-6) return s / w;
  for (let r = 1; r <= 1; r++) for (let dj = -r; dj <= r; dj++) for (let di = -r; di <= r; di++) {
    const i = ci + di, j = cj + dj;
    if (i < 0 || j < 0 || i >= n || j >= n) continue;
    const y = t.h[j * n + i];
    if (Number.isFinite(y)) return y;
  }
  return null;
}

export function groundAt(box, dir = join(FINE_PARTS, 'ground')) {
  const tiles = tileHeights(box);
  let old = null;
  if (!tiles.length) return meshGround(box, dir);
  return (x, z, near) => {
    const t = tiles.find((q) => x >= q.x0 && x < q.x0 + q.size && z >= q.z0 && z < q.z0 + q.size);
    if (t) return tileAt(t, x, z);
    if (old === null) old = meshGround(box, dir);
    return old(x, z, near);
  };
}

/** The old way: the triangles of engine/parts/ground's meshes under the box. */
function meshGround(box, dir) {
  if (!existsSync(join(dir, 'part.json'))) return () => null;
  const j = JSON.parse(readFileSync(join(dir, 'part.json'), 'utf8')), fd = openSync(join(dir, j.bin ?? 'part.bin'), 'r');
  const read = (at, n, T) => { const b = Buffer.alloc(n * T.BYTES_PER_ELEMENT); readSync(fd, b, 0, b.length, at); return new T(b.buffer, b.byteOffset, n); };
  const X0 = box[0] - ORIGIN[0], Z0 = box[1] - ORIGIN[2], nx = Math.ceil((box[2] - box[0]) / CELL), nz = Math.ceil((box[3] - box[1]) / CELL);
  const cells = Array.from({ length: nx * nz }, () => []), tris = [];
  // a tile's near mesh where it has one, else its far one; the slabs and beds of ring A always
  const near = new Set(j.meshes.map((m) => /^ground (-?\d+_-?\d+) near$/.exec(m.name)?.[1]).filter(Boolean));
  for (const m of j.meshes) {
    const t = /^ground (-?\d+)_(-?\d+) (near|far)$/.exec(m.name);
    if (t) {
      const ti = +t[1], tj = +t[2];
      if (t[3] === 'far' && near.has(`${ti}_${tj}`)) continue;
      if ((ti + 1) * 256 < box[0] || ti * 256 > box[2] || (tj + 1) * 256 < box[1] || tj * 256 > box[3]) continue;
    } else if (!/^ring A /.test(m.name)) continue;
    const P = read(m.pos, m.verts * 3, Float32Array), I = read(m.idx, m.tris * 3, Uint32Array);
    for (let k = 0; k < I.length; k += 3) {
      const a = I[k] * 3, b = I[k + 1] * 3, c = I[k + 2] * 3;
      const ax = P[a], az = P[a + 2], bx = P[b], bz = P[b + 2], cx = P[c], cz = P[c + 2];
      const area = (bx - ax) * (cz - az) - (bz - az) * (cx - ax);
      if (Math.abs(area) < 1e-6) continue; // walls of kerbs stand upright: no height to give
      const i0 = Math.max(0, Math.floor((Math.min(ax, bx, cx) - X0) / CELL)), i1 = Math.min(nx - 1, Math.floor((Math.max(ax, bx, cx) - X0) / CELL));
      const j0 = Math.max(0, Math.floor((Math.min(az, bz, cz) - Z0) / CELL)), j1 = Math.min(nz - 1, Math.floor((Math.max(az, bz, cz) - Z0) / CELL));
      if (i0 > i1 || j0 > j1) continue;
      const n = tris.length;
      tris.push([ax, P[a + 1], az, bx, P[b + 1], bz, cx, P[c + 1], cz, area]);
      for (let jj = j0; jj <= j1; jj++) for (let ii = i0; ii <= i1; ii++) cells[jj * nx + ii].push(n);
    }
  }
  closeSync(fd);
  return (x, z, near) => {
    const px = x - ORIGIN[0], pz = z - ORIGIN[2], i = Math.floor((px - X0) / CELL), k = Math.floor((pz - Z0) / CELL);
    if (i < 0 || k < 0 || i >= nx || k >= nz) return null;
    let best = null;
    for (const n of cells[k * nx + i]) {
      const [ax, ay, az, bx, by, bz, cx, cy, cz, A] = tris[n];
      const u = ((bx - px) * (cz - pz) - (bz - pz) * (cx - px)) / A, v = ((cx - px) * (az - pz) - (cz - pz) * (ax - px)) / A, w = 1 - u - v;
      if (u < -1e-6 || v < -1e-6 || w < -1e-6) continue;
      const y = u * ay + v * by + w * cy + ORIGIN[1];
      if (best === null || (near === undefined ? y > best : Math.abs(y - near) < Math.abs(best - near))) best = y;
    }
    return best;
  };
}
