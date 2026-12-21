import type { HeightMeta } from "./heights";

/** Directions around the eye, and samples along each: every 2 m at first, then farther and farther apart. */
export const AROUND = 768;
const FINE = 50, GROW = Math.log(1.025), FAR = 5200;
export const STEPS = FINE + Math.ceil(Math.log(FAR / 102) / GROW);
const DIST = Float32Array.from({ length: STEPS }, (_, s) => (s < FINE ? 4 + 2 * s : 102 * Math.exp((s - FINE + 1) * GROW)));
/** The last sample that is nearer than `d`. */
export const before = (d: number): number => (d < 102 ? Math.floor((d - 4) / 2) : Math.min(STEPS - 1, FINE - 1 + Math.floor(Math.log(d / 102) / GROW)));

/** The lowest of the cells around (i, j), up to `r` away. */
function lowest(T: Uint16Array, nx: number, nz: number, i: number, j: number, r: number): number {
  const i1 = Math.min(nx - 1, i + r), j1 = Math.min(nz - 1, j + r);
  let m = 65535;
  for (let k = Math.max(0, j - r); k <= j1; k++) for (let h = Math.max(0, i - r), o = k * nx + h; h <= i1; h++, o++) if (T[o] < m) m = T[o];
  return m;
}

/**
 * How high everything in `T` (heights of hills and houses, in steps) reaches in every direction up to every distance, as a slope seen from the eye.
 * `r`: everything in `T` counts as narrower by so many cells. false: the eye is inside a house, going by `real`.
 */
export function lookAround(real: Uint16Array, T: Uint16Array, r: number, meta: HeightMeta, x: number, y: number, z: number, lift: number, S: Float32Array): boolean {
  const { nx, nz, x0, z0, step, base, scale } = meta, i0 = Math.round((x - x0) / step), k0 = Math.round((z - z0) / step);
  if (i0 >= 0 && k0 >= 0 && i0 < nx && k0 < nz && base + scale * real[k0 * nx + i0] >= y) return false;
  const eye = (y + lift - base) / scale, fx = (x - x0) / step + 0.5, fz = (z - z0) / step + 0.5;
  for (let a = 0, o = 0; a < AROUND; a++) {
    const w = (a / AROUND) * 2 * Math.PI, dx = Math.sin(w) / step, dz = Math.cos(w) / step;
    let m = -1e3;
    for (let s = 0; s < STEPS; s++, o++) {
      const d = DIST[s], u = fx + dx * d, v = fz + dz * d;
      if (u > 0 && v > 0 && u < nx && v < nz) {
        const t = (((r ? lowest(T, nx, nz, u | 0, v | 0, r) : T[(v | 0) * nx + (u | 0)]) - eye) * scale) / d;
        if (t > m) m = t;
      }
      S[o] = m;
    }
  }
  return true;
}
