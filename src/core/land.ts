import type { HeightMeta } from "./heights";
import { I0, I1, J0, J1, TILE, X0, Z0 } from "./extent";
import type { MeshData } from "./sfm";

/** Metres between the points of the coarse ground, and squares along a tile. */
const STEP = 16, N = TILE / STEP;

/**
 * The whole map as one coarse mesh with the aerial photo on it, for where the detailed ground isn't loaded, and the same a little lower for the
 * sun's maps: hills shade the city. Both have one piece per tile, those of the second in groups of 2 x 2. Runs in the worker that has the heights.
 */
export function coarseLand(meta: HeightMeta, h: Uint16Array): { land: MeshData; hills: MeshData } {
  const { nx, nz, x0, z0, step, base, scale } = meta, W = (I1 - I0) * N + 1, H = (J1 - J0) * N + 1, half = STEP / 2;
  // heights every 8 m, two rows and columns more on each side
  const w = 2 * W + 3, l = 2 * H + 3, g = new Float32Array(w * l);
  for (let k = 0, o = 0; k < l; k++) {
    const fz = Math.min(nz - 1.001, Math.max(0, (Z0 + (k - 2) * half - z0) / step)), j = Math.floor(fz), v = fz - j, a = j * nx;
    for (let i = 0; i < w; i++) {
      const f = (X0 + (i - 2) * half - x0) / step, fx = f < 0 ? 0 : f > nx - 1.001 ? nx - 1.001 : f, c = fx | 0, u = fx - c, p = a + c;
      g[o++] = base + scale * ((h[p] * (1 - u) + h[p + 1] * u) * (1 - v) + (h[p + nx] * (1 - u) + h[p + nx + 1] * u) * v);
    }
  }
  const n = W * H, position = new Float32Array(n * 3), low = new Float32Array(n * 3), normal = new Int8Array(n * 4), kind = new Float32Array(n).fill(10);
  // the lowest ground within 16 m, so that what throws the shadow never rises above the real ground: first along each row, then across the rows
  const rows = new Float32Array(l * W);
  for (let k = 0, o = 0; k < l; k++) for (let i = 0, a = k * w; i < W; i++, a += 2) rows[o++] = Math.min(g[a], g[a + 1], g[a + 2], g[a + 3], g[a + 4]);
  for (let k = 0, v = 0; k < H; k++)
    for (let i = 0; i < W; i++, v++) {
      const o = v * 3, q = v * 4, a = (2 * k + 2) * w + 2 * i + 2, r = 2 * k * W + i, x = X0 + i * STEP, z = Z0 + k * STEP;
      const dx = (g[a + 1] - g[a - 1]) / STEP, dz = (g[a + w] - g[a - w]) / STEP, s = 127 / Math.sqrt(dx * dx + dz * dz + 1);
      position[o] = low[o] = x; position[o + 2] = low[o + 2] = z;
      position[o + 1] = g[a] - 0.35;
      low[o + 1] = Math.min(rows[r], rows[r + W], rows[r + 2 * W], rows[r + 3 * W], rows[r + 4 * W]) - 0.5;
      normal[q] = -dx * s; normal[q + 1] = s; normal[q + 2] = -dz * s;
    }
  const tiles: number[] = [], blocks: number[] = [], index = new Uint32Array((W - 1) * (H - 1) * 6);
  let o = 0;
  for (let bj = J0; bj < J1; bj += 2)
    for (let bi = I0; bi < I1; bi += 2) {
      const from = o, all = [Infinity, -Infinity];
      for (let j = bj; j < Math.min(bj + 2, J1); j++)
        for (let i = bi; i < Math.min(bi + 2, I1); i++) {
          const first = o, at = (j - J0) * N * W + (i - I0) * N;
          let y0 = Infinity, y1 = -Infinity;
          for (let k = 0; k <= N; k++) for (let m = 0; m <= N; m++) { const y = position[(at + k * W + m) * 3 + 1]; if (y < y0) y0 = y; if (y > y1) y1 = y; }
          for (let k = 0; k < N; k++)
            for (let m = 0, a = at + k * W; m < N; m++, a++, o += 6) { index[o] = index[o + 3] = a; index[o + 1] = a + 1; index[o + 2] = index[o + 4] = a + W + 1; index[o + 5] = a + W; }
          tiles.push(first, o - first, i * TILE, y0, j * TILE, (i + 1) * TILE, y1, (j + 1) * TILE);
          if (y0 < all[0]) all[0] = y0; if (y1 > all[1]) all[1] = y1;
        }
      blocks.push(from, o - from, bi * TILE, all[0] - 40, bj * TILE, Math.min(bi + 2, I1) * TILE, all[1], Math.min(bj + 2, J1) * TILE);
    }
  const f32 = (data: Float32Array, size: number) => ({ data, size, normalized: false });
  return {
    land: { name: "far", material: "ground", vertexCount: n, index, pieces: new Float32Array(tiles), attributes: { position: f32(position, 3), normal: { data: normal, size: 4, normalized: true }, kind: f32(kind, 1), guv: f32(new Float32Array(n * 2), 2) } },
    hills: { name: "hills", material: "shadow", vertexCount: n, index: index.slice(), pieces: new Float32Array(blocks), attributes: { position: f32(low, 3) } },
  };
}
