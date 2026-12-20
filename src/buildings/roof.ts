import earcut from "earcut";
import type { Wall } from "./outline";
import type { Mat, Sink } from "./sink";
import type { Part } from "./types";

export interface RoofShape {
  pitched: boolean;
  /** Top of the wall at a point: the roof surface, or the flat roof. */
  at(x: number, z: number): number;
  /** Plan position of folds, so that walls under a gable get their peak: signed distance to the ridge line. */
  fold: ((x: number, z: number) => number)[];
  /** Convex plan regions with a single slope each. */
  faces: number[][];
}

export function ringOf(walls: Wall[]): number[] {
  const r: number[] = [];
  for (const w of walls) r.push(w.x0, w.z0);
  return r;
}

/** Moves every wall outwards by its own distance and joins them again. */
export function offsetRing(walls: Wall[], by: (w: Wall) => number): number[] {
  const n = walls.length, out: number[] = [];
  for (let i = 0; i < n; i++) {
    const a = walls[(i + n - 1) % n], b = walls[i];
    const la = Math.hypot(a.x1 - a.x0, a.z1 - a.z0) || 1, lb = Math.hypot(b.x1 - b.x0, b.z1 - b.z0) || 1;
    const ax = (a.x1 - a.x0) / la, az = (a.z1 - a.z0) / la, bx = (b.x1 - b.x0) / lb, bz = (b.z1 - b.z0) / lb;
    const da = by(a), db = by(b), c = ax * bz - az * bx;
    const px = b.x0, pz = b.z0;
    if (Math.abs(c) < 0.15) { const d = (da + db) / 2; out.push(px + ((az + bz) / 2) * d, pz - ((ax + bx) / 2) * d); continue; }
    // intersection of the two shifted lines
    const qx = px + az * da, qz = pz - ax * da, rx = px + bz * db, rz = pz - bx * db;
    let t = ((rx - qx) * bz - (rz - qz) * bx) / c;
    const m = 4 * Math.max(Math.abs(da), Math.abs(db));
    t = Math.max(-m, Math.min(m, t));
    out.push(qx + ax * t, qz + az * t);
  }
  return out;
}

export function shapeOf(part: Part, ring: number[]): RoofShape {
  const r = part.roof, y1 = part.y1, flat: RoofShape = { pitched: false, at: () => y1, fold: [], faces: [] };
  if (!r || r.type === "flat" || r.type === "dome" || !(r.ridge! > y1 + 0.25)) return flat;
  const rise = r.ridge! - y1, a = r.axis ?? longAxis(ring), sx = Math.sin(a), sz = Math.cos(a);
  // s: along the ridge (or the fall of a shed), t: across
  const S = (x: number, z: number) => x * sx + z * sz, T = (x: number, z: number) => x * sz - z * sx;
  let s0 = Infinity, s1 = -Infinity, t0 = Infinity, t1 = -Infinity;
  for (let i = 0; i < ring.length; i += 2) {
    const s = S(ring[i], ring[i + 1]), t = T(ring[i], ring[i + 1]);
    s0 = Math.min(s0, s); s1 = Math.max(s1, s); t0 = Math.min(t0, t); t1 = Math.max(t1, t);
  }
  const X = (s: number, t: number) => s * sx + t * sz, Z = (s: number, t: number) => s * sz - t * sx;
  const quad = (...st: number[]) => { const q: number[] = []; for (let i = 0; i < st.length; i += 2) q.push(X(st[i], st[i + 1]), Z(st[i], st[i + 1])); return q; };
  const tm = (t0 + t1) / 2, sm = (s0 + s1) / 2, h = Math.max(0.5, (t1 - t0) / 2), l = Math.max(0.5, (s1 - s0) / 2), E = 3;
  if (r.type === "shed") return { pitched: true, at: (x, z) => r.ridge! - (rise * (S(x, z) - s0)) / (s1 - s0), fold: [], faces: [quad(s0 - E, t0 - E, s1 + E, t0 - E, s1 + E, t1 + E, s0 - E, t1 + E)] };
  if (r.type === "gable")
    return {
      pitched: true, at: (x, z) => y1 + rise * (1 - Math.abs(T(x, z) - tm) / h), fold: [(x, z) => T(x, z) - tm],
      faces: [quad(s0 - E, t0 - E, s1 + E, t0 - E, s1 + E, tm, s0 - E, tm), quad(s0 - E, tm, s1 + E, tm, s1 + E, t1 + E, s0 - E, t1 + E)],
    };
  // hip and pyramid
  const kh = r.type === "pyramid" ? l : Math.min(h, l), e = E;
  const ends = Math.max(0, l - kh), hh = r.type === "pyramid" ? h : Math.min(h, l);
  const f = (x: number, z: number) => Math.min((h - Math.abs(T(x, z) - tm)) / hh, (l - Math.abs(S(x, z) - sm)) / kh);
  const cap = h > hh + 0.01 ? 1 : 0; // wider than long: the ridge runs the other way
  const u = cap ? h - hh : 0;
  return {
    pitched: true, at: (x, z) => y1 + rise * Math.min(1, f(x, z)), fold: [],
    faces: [
      quad(sm - l - e, tm - h - (e * hh) / kh, sm + l + e, tm - h - (e * hh) / kh, sm + ends, tm - u, sm - ends, tm - u),
      quad(sm + l + e, tm + h + (e * hh) / kh, sm - l - e, tm + h + (e * hh) / kh, sm - ends, tm + u, sm + ends, tm + u),
      quad(sm + l + e, tm - h - (e * hh) / kh, sm + l + e, tm + h + (e * hh) / kh, sm + ends, tm + u, sm + ends, tm - u),
      quad(sm - l - e, tm + h + (e * hh) / kh, sm - l - e, tm - h - (e * hh) / kh, sm - ends, tm - u, sm - ends, tm + u),
    ],
  };
}

function longAxis(ring: number[]): number {
  let best = 0, bl = -1;
  for (let i = 0; i < ring.length; i += 2) {
    const j = (i + 2) % ring.length, l = Math.hypot(ring[j] - ring[i], ring[j + 1] - ring[i + 1]);
    if (l > bl) { bl = l; best = Math.atan2(ring[j] - ring[i], ring[j + 1] - ring[i + 1]); }
  }
  return best;
}

/** Sutherland-Hodgman; `by` is convex. */
function clip(poly: number[], by: number[]): number[] {
  let p = poly;
  const m = by.length / 2;
  let cw = 0;
  for (let i = 0; i < m; i++) { const j = (i + 1) % m; cw += by[i * 2] * by[j * 2 + 1] - by[j * 2] * by[i * 2 + 1]; }
  const sg = cw > 0 ? 1 : -1;
  for (let i = 0; i < m && p.length; i++) {
    const j = (i + 1) % m, ax = by[i * 2], az = by[i * 2 + 1], ex = by[j * 2] - ax, ez = by[j * 2 + 1] - az;
    if (Math.hypot(ex, ez) < 1e-6) continue;
    const side = (x: number, z: number) => sg * (ex * (z - az) - ez * (x - ax));
    const q: number[] = [];
    for (let k = 0; k < p.length; k += 2) {
      const n = (k + 2) % p.length, d0 = side(p[k], p[k + 1]), d1 = side(p[n], p[n + 1]);
      if (d0 >= 0) q.push(p[k], p[k + 1]);
      if (d0 >= 0 !== d1 >= 0) { const t = d0 / (d0 - d1); q.push(p[k] + (p[n] - p[k]) * t, p[k + 1] + (p[n + 1] - p[k + 1]) * t); }
    }
    p = q;
  }
  return p;
}

export function flatRoof(s: Sink, ring: number[], holes: number[][] | undefined, y: number, m: Mat, top = true): void {
  s.use(m);
  const pts = holes?.length ? ring.concat(...holes) : ring, at: number[] = [];
  let n = ring.length / 2;
  for (const h of holes ?? []) { at.push(n); n += h.length / 2; }
  s.cap(pts, earcut(pts, at.length ? at : undefined), y, top, top ? 1 : 0.6);
}

/** Pitched roof over a ring that may already include the overhang. */
export function pitchedRoof(s: Sink, ring: number[], shape: RoofShape, m: Mat, trim: Mat, thick: number, soffit: boolean, fascia = true): void {
  for (const face of shape.faces) {
    const p = clip(ring, face);
    if (p.length < 6) continue;
    const tris = earcut(p);
    s.use(m);
    for (let t = 0; t < tris.length; t += 3) {
      const a = tris[t] * 2, b = tris[t + 1] * 2, c = tris[t + 2] * 2;
      const ccw = (p[b] - p[a]) * (p[c + 1] - p[a + 1]) - (p[b + 1] - p[a + 1]) * (p[c] - p[a]) > 0;
      const [i, j, k] = ccw ? [a, c, b] : [a, b, c];
      s.tri(p[i], shape.at(p[i], p[i + 1]) + thick, p[i + 1], p[j], shape.at(p[j], p[j + 1]) + thick, p[j + 1], p[k], shape.at(p[k], p[k + 1]) + thick, p[k + 1]);
    }
    if (soffit) {
      s.use(trim);
      for (let t = 0; t < tris.length; t += 3) {
        const a = tris[t] * 2, b = tris[t + 1] * 2, c = tris[t + 2] * 2;
        const ccw = (p[b] - p[a]) * (p[c + 1] - p[a + 1]) - (p[b + 1] - p[a + 1]) * (p[c] - p[a]) > 0;
        const [i, j, k] = ccw ? [a, b, c] : [a, c, b];
        s.tri(p[i], shape.at(p[i], p[i + 1]), p[i + 1], p[j], shape.at(p[j], p[j + 1]), p[j + 1], p[k], shape.at(p[k], p[k + 1]), p[k + 1], 0.6);
      }
    }
  }
  if (!fascia) return;
  s.use(trim);
  const n = ring.length / 2;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    let ax = ring[i * 2], az = ring[i * 2 + 1];
    const bx = ring[j * 2], bz = ring[j * 2 + 1];
    const cuts = [1];
    for (const f of shape.fold) { const d0 = f(ax, az), d1 = f(bx, bz); if (d0 * d1 < 0) cuts.unshift(d0 / (d0 - d1)); }
    const x0 = ax, z0 = az;
    for (const t of cuts) {
      const cx = x0 + (bx - x0) * t, cz = z0 + (bz - z0) * t, ya = shape.at(ax, az), yc = shape.at(cx, cz);
      s.quad(ax, ya, az, ax, ya + thick, az, cx, yc + thick, cz, cx, yc, cz);
      ax = cx; az = cz;
    }
  }
}

/** Dome over the outline: the ring shrinks towards its middle. */
export function domeRoof(s: Sink, ring: number[], y: number, top: number, m: Mat, rings = 7): void {
  let cx = 0, cz = 0;
  const n = ring.length / 2;
  for (let i = 0; i < n; i++) { cx += ring[i * 2] / n; cz += ring[i * 2 + 1] / n; }
  s.use(m);
  for (let k = 0; k < rings; k++) {
    const a = (k / rings) * (Math.PI / 2), b = ((k + 1) / rings) * (Math.PI / 2);
    const r0 = Math.cos(a), r1 = Math.cos(b), h0 = y + (top - y) * Math.sin(a), h1 = y + (top - y) * Math.sin(b);
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n, X = (q: number, r: number) => cx + (ring[q * 2] - cx) * r, Z = (q: number, r: number) => cz + (ring[q * 2 + 1] - cz) * r;
      if (r1 < 1e-3) s.tri(X(i, r0), h0, Z(i, r0), cx, h1, cz, X(j, r0), h0, Z(j, r0));
      else s.quad(X(i, r0), h0, Z(i, r0), X(i, r1), h1, Z(i, r1), X(j, r1), h1, Z(j, r1), X(j, r0), h0, Z(j, r0));
    }
  }
}
