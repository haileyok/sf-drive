import type { MeshData } from "./sfm";

/**
 * Small forms of large meshes in an SFM1 file (pipeline/sfm_small.py): most numbers are written as the difference from the one before, folded so that
 * small ones of either sign are small, all low bytes first and then all high bytes. For a worker: the player's browser may have no compiler, so
 * every loop does as little as it can.
 */
export interface Small {
  type: "z16" | "z24" | "z8" | "same" | "up" | "stretch"; offset: number; size: number; from?: number[]; step?: number | number[];
  /** `z8` and `same`: what it is, how many of its columns are written, or the one value that every corner has */
  of?: "f32" | "i8n" | "u8n"; given?: number; value?: number[];
  middle?: [number, number]; near?: number; far?: number; share?: number;
}
/** `cells`: houses in each square, and where the first corner is. How many corners, outlines and roof triangles there are in all. */
export interface Blocks { cells: [number, number, number][]; points: number; rings: number; tris: number; step: number; data: Record<string, number> }

/** Whole numbers in steps, a running sum for each of `size` columns; of two or three bytes. */
export function positions(b: Uint8Array, at: number, n: number, a: Small): Float32Array {
  const size = a.size, wide = a.type === "z24", bytes = wide ? 3 : 2, out = new Float32Array(n * size);
  for (let k = 0; k < size; k++) {
    const lo = at + bytes * k * n, hi = lo + n, top = hi + n, step = typeof a.step === "number" ? a.step : a.step![k];
    let v = a.from![k];
    if (wide)
      for (let i = 0, o = k; i < n; i++, o += size) {
        const z = b[lo + i] | (b[hi + i] << 8) | (b[top + i] << 16);
        v += (z >>> 1) ^ -(z & 1);
        out[o] = v * step;
      }
    else
      for (let i = 0, o = k; i < n; i++, o += size) {
        const z = b[lo + i] | (b[hi + i] << 8);
        v += (z >>> 1) ^ -(z & 1);
        out[o] = v * step;
      }
  }
  return out;
}

/** Whole bytes, a running sum for each of the columns that are written; the others stay 0. */
export function bytes(b: Uint8Array, at: number, n: number, a: Small): Int8Array | Uint8Array {
  const { size } = a, out = new Uint8Array(n * size);
  for (let k = 0, p = at; k < a.given!; k++)
    for (let i = 0, o = k, v = 0; i < n; i++, o += size) { const z = b[p++]; out[o] = v += (z >>> 1) ^ -(z & 1); }
  return a.of === "i8n" ? new Int8Array(out.buffer) : out;
}

/** The same value for every corner. */
export function same(n: number, a: Small): Float32Array | Int8Array | Uint8Array {
  const { size } = a, v = a.value!, out = a.of === "f32" ? new Float32Array(n * size) : a.of === "i8n" ? new Int8Array(n * size) : new Uint8Array(n * size);
  if (size === 1) return out.fill(v[0]);
  if (n && v.some((x) => x !== 0)) { out.set(v); for (let have = size; have < out.length; have *= 2) out.copyWithin(have, 0, have); }
  return out;
}

/** Normals that don't point down: x and z, y follows. */
export function upward(b: Uint8Array, at: number, n: number): Int8Array {
  const out = new Int8Array(n * 4);
  let x = 0, z = 0;
  for (let i = 0, o = 0; i < n; i++, o += 4) {
    const p = b[at + i], q = b[at + n + i];
    x = ((x + ((p >>> 1) ^ -(p & 1))) << 24) >> 24;
    z = ((z + ((q >>> 1) ^ -(q & 1))) << 24) >> 24;
    out[o] = x; out[o + 1] = Math.sqrt(16129 - x * x - z * z); out[o + 2] = z;
  }
  return out;
}

/** Corners as their distance behind the highest one so far, 0: a new one. `wide`: of three bytes. */
export function corners(b: Uint8Array, at: number, n: number, wide = false): Uint32Array {
  const out = new Uint32Array(n), m = n / 3, two = 2 * n;
  let next = 0;
  for (let t = 0, o = 0; t < m; t++)
    for (let k = 0, p = at + t; k < 3; k++, p += m) {
      const z = wide ? b[p] | (b[p + n] << 8) | (b[p + two] << 16) : b[p] | (b[p + n] << 8);
      out[o++] = z ? next - z : next++;
    }
  return out;
}

/** The backdrop's picture has more pixels for its middle: `share` of them for `near` metres around `middle`, the rest out to `far`. */
export function stretched(p: Float32Array, a: Small): Float32Array {
  const n = p.length / 3, out = new Float32Array(n * 2), near = a.near!, share = a.share! / 2, rest = (0.5 - share) / (a.far! - near), inner = share / near;
  for (let k = 0; k < 2; k++) {
    const c = a.middle![k];
    for (let i = 0, o = k, q = k * 2; i < n; i++, o += 2, q += 3) {
      const d = p[q] - c;
      out[o] = 0.5 + (d > near ? share + (d - near) * rest : d < -near ? -share + (d + near) * rest : d * inner);
    }
  }
  return out;
}

/** Plain houses from their outlines: walls that face outwards, a flat roof. Its pieces are the squares of the map they are listed by. */
export function houses(b: Uint8Array, base: number, m: { name: string; material: string; vertices: number; indices: number; blocks: Blocks }): MeshData {
  const { cells, points, rings, tris, step, data } = m.blocks, at = (k: string) => base + data[k], N = cells.reduce((s, c) => s + c[0], 0);
  const position = new Float32Array(m.vertices * 3), normal = new Int8Array(m.vertices * 4), color = new Uint8Array(m.vertices * 4), index = new Uint32Array(m.indices), pieces = new Float32Array(cells.length * 8);
  // four bytes at once
  const N4 = new Uint32Array(normal.buffer), C4 = new Uint32Array(color.buffer);
  const P = at("point"), F = at("foot"), T = at("top"), S = at("size"), R = at("rings"), K = at("tris"), Q = at("corner"), W = at("wall"), O = at("roof");
  const corner = tris * 3;
  let v = 0, i = 0, h = 0, p = 0, s = 0, c = 0, top = 0, wr = 0, wg = 0, wb = 0, rr = 0, rg = 0, rb = 0;
  const X = new Float64Array(4096), Z = new Float64Array(4096);
  for (let e = 0; e < cells.length; e++) {
    const piece = e * 8, from = i;
    let x = cells[e][1], z = cells[e][2], x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    for (let left = cells[e][0]; left > 0; left--, h++) {
      let q = b[T + h] | (b[T + N + h] << 8);
      top += (q >>> 1) ^ -(q & 1);
      q = b[W + h]; wr = (wr + ((q >>> 1) ^ -(q & 1))) & 255; q = b[W + N + h]; wg = (wg + ((q >>> 1) ^ -(q & 1))) & 255; q = b[W + 2 * N + h]; wb = (wb + ((q >>> 1) ^ -(q & 1))) & 255;
      q = b[O + h]; rr = (rr + ((q >>> 1) ^ -(q & 1))) & 255; q = b[O + N + h]; rg = (rg + ((q >>> 1) ^ -(q & 1))) & 255; q = b[O + 2 * N + h]; rb = (rb + ((q >>> 1) ^ -(q & 1))) & 255;
      const y = top * step, wall = (wr | (wg << 8) | (wb << 16) | 0xff000000) >>> 0, roof = (rr | (rg << 8) | (rb << 16) | 0xff000000) >>> 0;
      if (y > y1) y1 = y;
      let n = 0;
      for (let ring = b[R + h]; ring > 0; ring--, s++) {
        const size = b[S + s] | (b[S + rings + s] << 8), first = n;
        for (let k = 0; k < size; k++, n++) {
          q = b[P + p + n] | (b[P + points + p + n] << 8); x += (q >>> 1) ^ -(q & 1);
          q = b[P + 2 * points + p + n] | (b[P + 3 * points + p + n] << 8); z += (q >>> 1) ^ -(q & 1);
          const wx = (X[n] = x * step), wz = (Z[n] = z * step);
          if (wx < x0) x0 = wx; if (wx > x1) x1 = wx; if (wz < z0) z0 = wz; if (wz > z1) z1 = wz;
        }
        for (let k = first; k < n; k++) {
          const foot = b[F + p + k] | (b[F + points + p + k] << 8);
          if (!foot) continue;
          const l = k + 1 < n ? k + 1 : first, ax = X[k], az = Z[k], bx = X[l], bz = Z[l], dx = bx - ax, dz = bz - az, r = 127 / Math.sqrt(dx * dx + dz * dz), low = y - (foot - 1) * step;
          if (low < y0) y0 = low;
          const o = v * 3;
          position[o] = ax; position[o + 1] = low; position[o + 2] = az; position[o + 3] = bx; position[o + 4] = low; position[o + 5] = bz;
          position[o + 6] = bx; position[o + 7] = y; position[o + 8] = bz; position[o + 9] = ax; position[o + 10] = y; position[o + 11] = az;
          const f = ((dz * r) & 255) | (((-dx * r) & 255) << 16);
          N4[v] = N4[v + 1] = N4[v + 2] = N4[v + 3] = f;
          C4[v] = C4[v + 1] = C4[v + 2] = C4[v + 3] = wall;
          index[i] = v; index[i + 1] = v + 1; index[i + 2] = v + 2; index[i + 3] = v; index[i + 4] = v + 2; index[i + 5] = v + 3;
          v += 4; i += 6;
        }
      }
      for (let k = (b[K + h] | (b[K + N + h] << 8)) * 3; k > 0; k--, c++) index[i++] = v + (b[Q + c] | (b[Q + corner + c] << 8));
      for (let k = 0, o = v * 3; k < n; k++, o += 3, v++) { position[o] = X[k]; position[o + 1] = y; position[o + 2] = Z[k]; N4[v] = 0x7f00; C4[v] = roof; }
      p += n;
    }
    pieces[piece] = from; pieces[piece + 1] = i - from;
    pieces[piece + 2] = x0; pieces[piece + 3] = y0; pieces[piece + 4] = z0; pieces[piece + 5] = x1; pieces[piece + 6] = y1; pieces[piece + 7] = z1;
  }
  return {
    name: m.name, material: m.material, vertexCount: m.vertices, index, pieces,
    attributes: { position: { data: position, size: 3, normalized: false }, normal: { data: normal, size: 4, normalized: true }, color: { data: color, size: 4, normalized: true } },
  };
}
