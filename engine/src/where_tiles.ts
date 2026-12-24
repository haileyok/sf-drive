/**
 * The tiles' files for whoever walks and drives, opened and put together (src/where.ts does it in where.worker.ts; tools/where_test.ts in node).
 *
 * walk@i_j/walk.bin (engine/export/walk_tile.mjs; the build serves it as walk/<i>_<j>.bin): little-endian, a u32 length, a head in JSON (padded to 4 bytes) with the tile, the grid
 * (x0, z0, step, n, base) and where its blocks lie (`at`: heights, kinds, solid as [offset, bytes]), then the blocks, each on a 4-byte boundary:
 *   heights  n * n u16: steps of `scale` metres (0.001, or 0.002 on a tile that rises more than 65 m) above `base` (65535: no ground, in a house), sample (c, k) at (x0 + c step, z0 + k step), scene coordinates, the first and last rows and columns on the
 *            tile's borders; each stored as its difference (mod 65536) from the plane through the ones left, below and below left (solid.ts unpack())
 *   kinds    n * n u8: 0 other ground, 1 road, 2 kerb top, 3 walk, 4 water (engine/src/groundpak.ts), 255 none
 *   solid    the tile's collision map, SOL2 (solid.ts), its positions from `solidAt` (the tile's middle) where the head says so
 * A tile over a tunnel says in its head where the tunnel's bores run (`ways`, engine/export/tunnels.json): the floor in there is made here as a second grid (`low`, drive.ts), the
 * bores' walls as heavy boxes.
 * The water (kind 4) is put to the map here as heavy boxes as high as anything: she and the coupe stop at its edge as at a wall (her.ts push(), drive.ts bump()), while
 * the camera, which looks only for outlines (solid.ts inside()), goes out over it. So is a tile of the bay that has no file.
 */
import { Solid, type SolidArrays } from "./solid.ts";

/** a tile of 256 m: its middle at scene (256 i, 256 j) */
export const TILE = 256;
/** the city's tiles (CONTRACT.md, the whole map) */
export const I0 = -17, I1 = 5, J0 = -21, J1 = 1;

export interface TileHead { tile: [number, number]; ways?: Way[]; finish?: string; x0: number; z0: number; step: number; n: number; base: number; scale?: number; /** where the collision map's positions are measured from (the tile's middle); none: the scene's origin */ solidAt?: [number, number]; at: { heights: [number, number]; kinds: [number, number]; solid: [number, number] | null } }
/** One tile opened: its grid as drive.ts reads it (heights in mm, kinds beside), and its collision map's arrays. */
/** a tunnel's bore: its middle line in world x, z and the road's height, half its width at each of these points, how wide the raised walks on its left and right are, how high, and the vault */
export interface Way { name: string; line: [number, number, number][]; half: number[]; walk: [number, number]; curb: number; tall: number }
export interface Tile { low?: { base: number; h: Uint16Array; long: boolean; /** the tunnel as a whole: x, z of its ends and the road there, half its width with all bores: from x, y, z, half width, to x, y, z */ axis?: number[] }; i: number; j: number; x0: number; z0: number; step: number; n: number; base: number; scale: number; h: Uint16Array; k: Uint8Array; map: SolidArrays | null }

/** Opens a tile's file. */
export function openTile(buf: ArrayBuffer): Tile {
  const v = new DataView(buf), L = v.getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, L))) as TileHead, n = head.n, N = n * n;
  const d = new Uint16Array(buf, head.at.heights[0], N), h = new Uint16Array(N);
  for (let c = 0; c < n; c++) h[c] = ((c ? h[c - 1] : 0) + d[c]) & 0xffff;
  for (let o = n; o < N; o += n) {
    h[o] = (h[o - n] + d[o]) & 0xffff;
    for (let c = 1; c < n; c++) h[o + c] = (h[o + c - 1] + h[o + c - n] - h[o + c - n - 1] + d[o + c]) & 0xffff;
  }
  const k = new Uint8Array(buf.slice(head.at.kinds[0], head.at.kinds[0] + N));
  let map: SolidArrays | null = null;
  if (head.at.solid) {
    map = new Solid(new Uint8Array(buf, head.at.solid[0], head.at.solid[1])).arrays();
    const [ox, oz] = head.solidAt ?? [0, 0], C = map.circles, B = map.boxes, V = map.corners;                  // back to scene coordinates
    if (ox || oz) { for (let q = 0; q < C.length; q += 5) { C[q] += ox; C[q + 1] += oz; } for (let q = 0; q < B.length; q += 8) { B[q] += ox; B[q + 1] += oz; } for (let q = 0; q < V.length; q += 2) { V[q] += ox; V[q + 1] += oz; } map.x0 += ox; map.z0 += oz; }
  }
  const under = head.ways ? bores(head.ways, head.x0, head.z0, head.step, n, head.scale ?? 0.001) : null;
  if (under) map = withHeavy(map, under.walls);
  const wet = waterBoxes(k, n, head.x0, head.z0, head.step);
  if (wet.length) map = withHeavy(map, wet);
  return { i: head.tile[0], j: head.tile[1], x0: head.x0, z0: head.z0, step: head.step, n, base: head.base, scale: head.scale ?? 0.001, h, k, map, low: under?.low };
}

/** The floors of the bores over a tile's samples (none: 65535), and their walls that stand in the tile as boxes. */
function bores(ways: Way[], x0: number, z0: number, step: number, n: number, scale: number): { low: { base: number; h: Uint16Array; long: boolean; /** the tunnel as a whole: x, z of its ends and the road there, half its width with all bores: from x, y, z, half width, to x, y, z */ axis?: number[] }; walls: Float32Array } {
  const OX = 830, OZ = 2135, OVER = 1.5, h = new Uint16Array(n * n).fill(65535), base = Math.min(...ways.flatMap((w) => w.line.map((p) => p[2]))) - 1, walls: number[] = [];
  for (const w of ways) for (let s = 0; s < w.line.length - 1; s++) {
    const [ax, az, ay] = w.line[s], [bx, bz, by] = w.line[s + 1], px = ax - OX, pz = az - OZ, l = Math.hypot(bx - ax, bz - az), ux = (bx - ax) / l, uz = (bz - az) / l;
    // a little out of the mouths, so that one floor goes over into the other
    const from = s ? 0 : -OVER, to = s < w.line.length - 2 ? l : l + OVER, most = Math.max(w.half[s], w.half[s + 1]) + 0.5;
    const xs = [px + ux * from, px + ux * to], zs = [pz + uz * from, pz + uz * to];
    const c0 = Math.max(0, Math.floor((Math.min(...xs) - most - x0) / step)), c1 = Math.min(n - 1, Math.ceil((Math.max(...xs) + most - x0) / step)), r0 = Math.max(0, Math.floor((Math.min(...zs) - most - z0) / step)), r1 = Math.min(n - 1, Math.ceil((Math.max(...zs) + most - z0) / step));
    for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) {
      const dx = x0 + c * step - px, dz = z0 + r * step - pz, t = dx * ux + dz * uz, o = dx * uz - dz * ux;                 // along, and to the right
      if (t < from || t > to) continue;
      const k = Math.min(1, Math.max(0, t / l)), half = w.half[s] + (w.half[s + 1] - w.half[s]) * k; if (Math.abs(o) > half + 0.5) continue;
      const up = o < -half + w.walk[0] || o > half - w.walk[1] ? w.curb : 0;
      h[r * n + c] = Math.max(0, Math.min(65534, Math.round((ay + (by - ay) * k + up - base) / scale)));
    }
    const m = Math.max(1, Math.ceil(l / 10)), T = 0.3;
    for (let q = 0; q < m; q++) { const k = (q + 0.5) / m, y = ay + (by - ay) * k, half = w.half[s] + (w.half[s + 1] - w.half[s]) * k; for (const g of [-1, 1]) {
      const x = px + ux * l * k + uz * g * (half + T), z = pz + uz * l * k - ux * g * (half + T); if (x < x0 || z < z0 || x >= x0 + (n - 1) * step || z >= z0 + (n - 1) * step) continue;
      walls.push(x, z, l / m / 2 + 0.05, T, uz, ux, y - 1, y + w.tall);
    } }
  }
  const far = ways.filter((w) => Math.hypot(w.line[w.line.length - 1][0] - w.line[0][0], w.line[w.line.length - 1][1] - w.line[0][1]) > 60), one = far.filter((w) => w.name === far[0].name), long = far.length > 0;
  const mean = (last: boolean, c: number) => one.reduce((t, w) => t + w.line[last ? w.line.length - 1 : 0][c], 0) / one.length;
  const axis = long ? [mean(false, 0) - OX, mean(false, 2), mean(false, 1) - OZ, Math.max(...one.map((w) => Math.hypot(w.line[0][0] - mean(false, 0), w.line[0][1] - mean(false, 1)) + w.half[0])) + 0.6, mean(true, 0) - OX, mean(true, 2), mean(true, 1) - OZ, 0] : undefined;
  return { low: { base, h, long, axis }, walls: Float32Array.from(walls) };
}

/** the kind of water; samples of it joined together fewer than this (a speck, not a pond one sees) are no wall */
export const WATER = 4;
const LEAST_WATER = 12;

/**
 * The water of a grid of kinds (n * n samples `step` apart from (x0, z0)) as boxes (8 numbers each as solid.ts has them: x, z, half along z, half across x, cos, sin, lo,
 * hi), each sample standing for the square of `step` round it: runs of water in a row, and the same run in the rows after it, one box. Open water is one box; a
 * shore that runs aslant is a stair of them half a metre high.
 */
export function waterBoxes(k: Uint8Array, n: number, x0: number, z0: number, step: number): Float32Array {
  const N = n * n;
  let any = false;
  for (let o = 0; o < N; o++) if (k[o] === WATER) { any = true; break; }
  if (!any) return new Float32Array(0);
  const wet = new Uint8Array(N), seen = new Uint8Array(N), stack = new Int32Array(N), group = new Int32Array(N);
  for (let o = 0; o < N; o++) wet[o] = k[o] === WATER ? 1 : 0;
  for (let o = 0; o < N; o++) {
    if (!wet[o] || seen[o]) continue;
    let top = 0, m = 0; stack[top++] = o; seen[o] = 1;
    while (top) {
      const q = stack[--top], c = q % n; group[m++] = q;
      if (c > 0 && wet[q - 1] && !seen[q - 1]) { seen[q - 1] = 1; stack[top++] = q - 1; }
      if (c < n - 1 && wet[q + 1] && !seen[q + 1]) { seen[q + 1] = 1; stack[top++] = q + 1; }
      if (q >= n && wet[q - n] && !seen[q - n]) { seen[q - n] = 1; stack[top++] = q - n; }
      if (q < N - n && wet[q + n] && !seen[q + n]) { seen[q + n] = 1; stack[top++] = q + n; }
    }
    if (m < LEAST_WATER) for (let e = 0; e < m; e++) wet[group[e]] = 0;
  }
  const out: number[] = [];
  const close = (c0: number, c1: number, r0: number, r1: number) => {
    const ax = x0 + (c0 - 0.5) * step, bx = x0 + (c1 + 0.5) * step, az = z0 + (r0 - 0.5) * step, bz = z0 + (r1 + 0.5) * step;
    out.push((ax + bx) / 2, (az + bz) / 2, (bz - az) / 2, (bx - ax) / 2, 1, 0, WALL_LO, WALL_HI);
  };
  // the runs still open (first column, last column, first row), by their first column
  let open: number[] = [];
  for (let r = 0; r <= n; r++) {
    const next: number[] = [];
    let p = 0;
    for (let c = 0; r < n && c < n;) {
      if (!wet[r * n + c]) { c++; continue; }
      const c0 = c; while (c < n && wet[r * n + c]) c++;
      const c1 = c - 1;
      while (p < open.length && open[p] < c0) { close(open[p], open[p + 1], open[p + 2], r - 1); p += 3; }
      if (p < open.length && open[p] === c0 && open[p + 1] === c1) { next.push(c0, c1, open[p + 2]); p += 3; } else next.push(c0, c1, r);
    }
    for (; p < open.length; p += 3) close(open[p], open[p + 1], open[p + 2], r - 1);
    open = next;
  }
  return Float32Array.from(out);
}

/** A tile's map with these boxes among its heavy ones (a map of them alone where it had none); its own cells are no longer kept: merge() makes them anew. */
function withHeavy(m: SolidArrays | null, add: Float32Array): SolidArrays {
  const none = { start: new Uint32Array(1), list: new Uint32Array(0), nx: 0, nz: 0 };
  if (!m) return { circles: new Float32Array(0), boxes: add, polys: new Uint32Array(0), corners: new Float32Array(0), x0: 0, z0: 0, cell: CELL, ...none, heavyCircles: 0, heavyBoxes: add.length / 8 };
  const b = new Float32Array(m.boxes.length + add.length), h = m.heavyBoxes * 8;
  b.set(m.boxes.subarray(0, h)); b.set(add, h); b.set(m.boxes.subarray(h), h + add.length);
  return { ...m, ...none, boxes: b, heavyBoxes: m.heavyBoxes + add.length / 8 };
}

/** cells of the merged map, metres */
const CELL = 8;
/** what an outline of a tile that isn't there stands from and to, metres: nothing goes over it */
const WALL_LO = -1000, WALL_HI = 10000;

/**
 * One map out of the tiles' maps, in a box of tiles [i0, i1] x [j0, j1] and a little more for what hangs over (Solid.take() reads it): heavy circles and boxes of all tiles
 * first, then the light ones, outlines one after the other. Tiles of the box that are `shut` (not there yet, or their file failed) are each an outline as high as
 * anything: one can't go there, and the camera doesn't look in. Those of the `sea` (no file: the bay, or beyond the city) are each a heavy box as high as anything: one
 * can't go there either, but the camera goes out over it as over the water of a tile.
 */
export function merge(tiles: Tile[], shut: [number, number][], box: [number, number, number, number], sea: [number, number][] = []): SolidArrays {
  let hc = 0, lc = 0, hb = sea.length, lb = 0, np = shut.length, nv = shut.length * 4;
  for (const t of tiles) {
    const m = t.map; if (!m) continue;
    hc += m.heavyCircles; lc += m.circles.length / 5 - m.heavyCircles; hb += m.heavyBoxes; lb += m.boxes.length / 8 - m.heavyBoxes; np += m.polys.length / 4; nv += m.corners.length / 2;
  }
  const C = new Float32Array((hc + lc) * 5), B = new Float32Array((hb + lb) * 8), P = new Uint32Array(np * 4), PH = new Float32Array(P.buffer), V = new Float32Array(nv * 2);
  let ch = 0, cl = hc, bh = 0, bl = hb, pp = 0, vv = 0;
  for (const [i, j] of sea) { B.set([i * TILE, j * TILE, TILE / 2, TILE / 2, 1, 0, WALL_LO, WALL_HI], bh * 8); bh++; }
  for (const t of tiles) {
    const m = t.map; if (!m) continue;
    const nc = m.circles.length / 5, nb = m.boxes.length / 8;
    C.set(m.circles.subarray(0, m.heavyCircles * 5), ch * 5); ch += m.heavyCircles; C.set(m.circles.subarray(m.heavyCircles * 5), cl * 5); cl += nc - m.heavyCircles;
    B.set(m.boxes.subarray(0, m.heavyBoxes * 8), bh * 8); bh += m.heavyBoxes; B.set(m.boxes.subarray(m.heavyBoxes * 8), bl * 8); bl += nb - m.heavyBoxes;
    const mp = m.polys, mh = new Float32Array(mp.buffer, mp.byteOffset, mp.length);
    for (let q = 0; q < mp.length; q += 4) { P[pp * 4] = mp[q] + vv; P[pp * 4 + 1] = mp[q + 1]; PH[pp * 4 + 2] = mh[q + 2]; PH[pp * 4 + 3] = mh[q + 3]; pp++; }
    V.set(m.corners, vv * 2); vv += m.corners.length / 2;
  }
  for (const [i, j] of shut) {
    const x0 = i * TILE - TILE / 2, z0 = j * TILE - TILE / 2, x1 = x0 + TILE, z1 = z0 + TILE;
    P[pp * 4] = vv; P[pp * 4 + 1] = 4; PH[pp * 4 + 2] = WALL_LO; PH[pp * 4 + 3] = WALL_HI; pp++;
    V.set([x0, z0, x1, z0, x1, z1, x0, z1], vv * 2); vv += 4;
  }
  // the cells: over the box of tiles and 64 m round it; what lies beyond is cut to the border cells (a query there finds it all the same)
  const X0 = box[0] * TILE - TILE / 2 - 64, Z0 = box[2] * TILE - TILE / 2 - 64, nx = Math.ceil(((box[1] - box[0] + 1) * TILE + 128) / CELL), nz = Math.ceil(((box[3] - box[2] + 1) * TILE + 128) / CELL);
  const count = new Uint32Array(nx * nz + 1);
  const span = (x0: number, z0: number, x1: number, z1: number, f: (c: number) => void) => {
    const i0 = Math.max(0, Math.floor((x0 - X0) / CELL)), i1 = Math.min(nx - 1, Math.floor((x1 - X0) / CELL)), k0 = Math.max(0, Math.floor((z0 - Z0) / CELL)), k1 = Math.min(nz - 1, Math.floor((z1 - Z0) / CELL));
    for (let k = k0; k <= k1; k++) for (let i = i0; i <= i1; i++) f(k * nx + i);
  };
  const each = (f: (x0: number, z0: number, x1: number, z1: number, e: number) => void) => {
    for (let n = 0; n < hc + lc; n++) { const x = C[n * 5], z = C[n * 5 + 1], r = C[n * 5 + 2]; f(x - r, z - r, x + r, z + r, n << 2); }
    for (let n = 0; n < hb + lb; n++) { const o = n * 8, c = Math.abs(B[o + 4]), s = Math.abs(B[o + 5]), ex = s * B[o + 2] + c * B[o + 3], ez = c * B[o + 2] + s * B[o + 3]; f(B[o] - ex, B[o + 1] - ez, B[o] + ex, B[o + 1] + ez, (n << 2) | 1); }
    for (let n = 0; n < np; n++) {
      let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
      for (let q = P[n * 4], e = q + P[n * 4 + 1]; q < e; q++) { const x = V[q * 2], z = V[q * 2 + 1]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (z < z0) z0 = z; if (z > z1) z1 = z; }
      f(x0, z0, x1, z1, (n << 2) | 2);
    }
  };
  each((x0, z0, x1, z1) => span(x0, z0, x1, z1, (c) => { count[c + 1]++; }));
  for (let c = 0; c < nx * nz; c++) count[c + 1] += count[c];
  const list = new Uint32Array(count[nx * nz]), fill = count.slice(0, nx * nz);
  each((x0, z0, x1, z1, e) => span(x0, z0, x1, z1, (c) => { list[fill[c]++] = e; }));
  return { circles: C, boxes: B, polys: P, corners: V, x0: X0, z0: Z0, cell: CELL, nx, nz, start: count, list, heavyCircles: hc, heavyBoxes: hb };
}

/** The tile (i, j) a scene point lies in. */
export const tileOf = (x: number, z: number): [number, number] => [Math.floor((x + TILE / 2) / TILE), Math.floor((z + TILE / 2) / TILE)];
/** Whether (i, j) is one of the city's tiles. */
export const inCity = (i: number, j: number) => i >= I0 && i <= I1 && j >= J0 && j <= J1;
