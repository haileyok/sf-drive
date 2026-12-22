/**
 * The height of the ground part's surface (engine/parts/ground, GROUND's meshes: near ones, else far, and ring A's slabs and beds), so that what stands on it stands on what is drawn, not on the 2 m height grid.
 *   const ground = groundAt([x0, z0, x1, z1]);   // world metres; reads the finer meshes of the tiles under the box
 *   ground(x, z) -> world y of the highest surface there, or null
 *   ground(x, z, near) -> the surface closest to `near` (for things on a kerb, under a bridge)
 */
import { readFileSync, openSync, readSync, closeSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { PARTS, ORIGIN } from './part.mjs';

const CELL = 2;

export function groundAt(box, dir = join(PARTS, 'ground')) {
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
