/**
 * The tiles' files for whoever walks and drives, opened and put together (src/where.ts does it in where.worker.ts; tools/where_test.ts in node).
 *
 * walk@i_j/walk.bin (engine/export/walk_tile.mjs; the build serves it as walk/<i>_<j>.bin): little-endian, a u32 length, a head in JSON (padded to 4 bytes) with the tile, the grid
 * (x0, z0, step, n, base) and where its blocks lie (`at`: heights, kinds, solid as [offset, bytes]), then the blocks, each on a 4-byte boundary:
 *   heights  n * n u16: steps of `scale` metres (0.001, or 0.002 on a tile that rises more than 65 m) above `base` (65535: no ground, in a house), sample (c, k) at (x0 + c step, z0 + k step), scene coordinates, the first and last rows and columns on the
 *            tile's borders; each stored as its difference (mod 65536) from the plane through the ones left, below and below left (solid.ts unpack())
 *   kinds    n * n u8: 0 other ground, 1 road, 2 kerb top, 3 walk, 255 none
 *   solid    the tile's collision map, SOL2 (solid.ts), its positions from `solidAt` (the tile's middle) where the head says so
 */
import { Solid, type SolidArrays } from "./solid.ts";

/** a tile of 256 m: its middle at scene (256 i, 256 j) */
export const TILE = 256;
/** the city's tiles (CONTRACT.md, the whole map) */
export const I0 = -17, I1 = 5, J0 = -21, J1 = 1;

export interface TileHead { tile: [number, number]; finish?: string; x0: number; z0: number; step: number; n: number; base: number; scale?: number; /** where the collision map's positions are measured from (the tile's middle); none: the scene's origin */ solidAt?: [number, number]; at: { heights: [number, number]; kinds: [number, number]; solid: [number, number] | null } }
/** One tile opened: its grid as drive.ts reads it (heights in mm, kinds beside), and its collision map's arrays. */
export interface Tile { i: number; j: number; x0: number; z0: number; step: number; n: number; base: number; scale: number; h: Uint16Array; k: Uint8Array; map: SolidArrays | null }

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
  return { i: head.tile[0], j: head.tile[1], x0: head.x0, z0: head.z0, step: head.step, n, base: head.base, scale: head.scale ?? 0.001, h, k, map };
}

/** cells of the merged map, metres */
const CELL = 8;
/** what an outline of a tile that isn't there stands from and to, metres: nothing goes over it */
const WALL_LO = -1000, WALL_HI = 10000;

/**
 * One map out of the tiles' maps, in a box of tiles [i0, i1] x [j0, j1] and a little more for what hangs over (Solid.take() reads it): heavy circles and boxes of all tiles
 * first, then the light ones, outlines one after the other. Tiles of the box that are `shut` (not there yet, or with nothing to stand on) are each an outline as high as
 * anything: one can't go there, and the camera doesn't look in.
 */
export function merge(tiles: Tile[], shut: [number, number][], box: [number, number, number, number]): SolidArrays {
  let hc = 0, lc = 0, hb = 0, lb = 0, np = shut.length, nv = shut.length * 4;
  for (const t of tiles) {
    const m = t.map; if (!m) continue;
    hc += m.heavyCircles; lc += m.circles.length / 5 - m.heavyCircles; hb += m.heavyBoxes; lb += m.boxes.length / 8 - m.heavyBoxes; np += m.polys.length / 4; nv += m.corners.length / 2;
  }
  const C = new Float32Array((hc + lc) * 5), B = new Float32Array((hb + lb) * 8), P = new Uint32Array(np * 4), PH = new Float32Array(P.buffer), V = new Float32Array(nv * 2);
  let ch = 0, cl = hc, bh = 0, bl = hb, pp = 0, vv = 0;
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
