/**
 * What makes one parked car differ from the next of the same look (part props): roof racks and stickers, made to fit the body.
 *   const shape = await carShape(file, node);          // the body's triangles in its own frame (+z front, +x right, y up)
 *   rackMesh(part, shape, material) -> mesh or null    // two bars on feet across a roof that is long and flat enough
 *   decalMesh(part, shape, picture, w, h, x, y, material) -> mesh or null   // a sticker laid onto the back of the car, 1.5 mm off it
 * Both stand in the car's frame: give them the car's instance matrix.
 */
import { openGlb, flatten } from './glb.mjs';

const shapes = new Map();
export async function carShape(file, node) {
  const k = `${file}>${node}`;
  if (shapes.has(k)) return shapes.get(k);
  const g = await openGlb(file), T = [];
  for (const n of flatten(g, (q) => q === node))
    for (const p of n.prims) {
      if (/pane|glass/.test(g.json.materials[p.material]?.name ?? '')) continue; // stickers and racks go on the body
      for (let t = 0; t < p.idx.length; t += 3) { const a = p.idx[t] * 3, b = p.idx[t + 1] * 3, c = p.idx[t + 2] * 3; T.push([p.pos[a], p.pos[a + 1], p.pos[a + 2], p.pos[b], p.pos[b + 1], p.pos[b + 2], p.pos[c], p.pos[c + 1], p.pos[c + 2]]); }
    }
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const t of T) for (let i = 0; i < 9; i++) { lo[i % 3] = Math.min(lo[i % 3], t[i]); hi[i % 3] = Math.max(hi[i % 3], t[i]); }
  const s = { tris: T, lo, hi };
  shapes.set(k, s);
  return s;
}

/** First hit of the ray o + t d (t > 0) with the shape: [t, normal facing the ray's origin] or null (Möller–Trumbore). */
function cast(shape, o, d, keep = () => true) {
  let best = null;
  for (const q of shape.tris) {
    if (!keep(q)) continue;
    const e1 = [q[3] - q[0], q[4] - q[1], q[5] - q[2]], e2 = [q[6] - q[0], q[7] - q[1], q[8] - q[2]];
    const p = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]], det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if (Math.abs(det) < 1e-12) continue;
    const inv = 1 / det, s = [o[0] - q[0], o[1] - q[1], o[2] - q[2]], u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
    if (u < 0 || u > 1) continue;
    const r = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]], v = (d[0] * r[0] + d[1] * r[1] + d[2] * r[2]) * inv;
    if (v < 0 || u + v > 1) continue;
    const t = (e2[0] * r[0] + e2[1] * r[1] + e2[2] * r[2]) * inv;
    if (t <= 1e-6 || (best && t >= best[0])) continue;
    let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const l = Math.hypot(...n) || 1;
    n = n.map((x) => x / l);
    if (n[0] * d[0] + n[1] * d[1] + n[2] * d[2] > 0) n = n.map((x) => -x);
    best = [t, n];
  }
  return best;
}

/** Plain boxes and a rounded bar, as arrays for Part.mesh */
function builder() {
  const pos = [], nrm = [], uv = [], idx = [];
  const quad = (a, b, c, d, n) => { const k = pos.length / 3; for (const p of [a, b, c, d]) { pos.push(...p); nrm.push(...n); } uv.push(0, 0, 1, 0, 1, 1, 0, 1); idx.push(k, k + 1, k + 2, k, k + 2, k + 3); };
  return {
    pos, nrm, uv, idx, quad,
    box(x0, y0, z0, x1, y1, z1) {
      quad([x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1], [0, 1, 0]); quad([x0, y0, z1], [x1, y0, z1], [x1, y0, z0], [x0, y0, z0], [0, -1, 0]);
      quad([x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0], [1, 0, 0]); quad([x0, y0, z1], [x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [-1, 0, 0]);
      quad([x0, y0, z1], [x0, y1, z1], [x1, y1, z1], [x1, y0, z1], [0, 0, 1]); quad([x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z0], [0, 0, -1]);
    },
    /** a bar along x with an elliptic section (half sizes a along z, b along y), 12 sides, closed ends */
    bar(x0, x1, cy, cz, a, b, sides = 12) {
      for (let i = 0; i < sides; i++) {
        const t0 = (i / sides) * Math.PI * 2, t1 = ((i + 1) / sides) * Math.PI * 2, P = (t) => [cy + Math.sin(t) * b, cz + Math.cos(t) * a];
        const [y0, z0] = P(t0), [y1, z1] = P(t1), N = (t) => { const ny = Math.sin(t) / b, nz = Math.cos(t) / a, l = Math.hypot(ny, nz); return [0, ny / l, nz / l]; };
        const k = pos.length / 3, n0 = N(t0), n1 = N(t1);
        pos.push(x0, y0, z0, x1, y0, z0, x1, y1, z1, x0, y1, z1); nrm.push(...n0, ...n0, ...n1, ...n1); uv.push(0, 0, 1, 0, 1, 1, 0, 1);
        idx.push(k, k + 2, k + 1, k, k + 3, k + 2);
        for (const [x, s] of [[x0, -1], [x1, 1]]) { const c = pos.length / 3; pos.push(x, cy, cz, x, y0, z0, x, y1, z1); nrm.push(s, 0, 0, s, 0, 0, s, 0, 0); uv.push(0.5, 0.5, 0, 0, 1, 1); idx.push(c, c + 1, c + 2); }
      }
    },
    mesh(part, name, mat) { return part.mesh({ name, pos: Float32Array.from(pos), nrm: Float32Array.from(nrm), uv: Float32Array.from(uv), idx: Uint32Array.from(idx), mat }); },
  };
}

/** Cross bars over the roof: at a quarter and three quarters of its flat part, on four feet, 7.5 cm over the roof. */
export function rackMesh(part, shape, mat, name) {
  const top = shape.hi[1], down = [0, -1, 0];
  const roofAt = (x, z) => { const h = cast(shape, [x, top + 1, z], down); return h && h[1][1] > 0.6 ? top + 1 - h[0] : null; };
  // the flat part of the roof along the middle
  const zs = [];
  for (let z = shape.lo[2]; z <= shape.hi[2]; z += 0.05) { const y = roofAt(0, z); if (y !== null && y > top - 0.06) zs.push(z); }
  if (zs.length < 2 || zs[zs.length - 1] - zs[0] < 0.75) return null;
  const z0 = zs[0], z1 = zs[zs.length - 1], b = builder();
  for (const f of [0.25, 0.72]) {
    const z = z0 + (z1 - z0) * f;
    let half = 0;                                            // how far out the roof reaches at this z, a little in from its edge
    for (let x = 0.2; x < shape.hi[0]; x += 0.02) { const y = roofAt(x, z), y2 = roofAt(-x, z); if (y === null || y2 === null || y < top - 0.16 || y2 < top - 0.16) break; half = x; }
    if (half < 0.4) return null;
    const fx = half - 0.06, ya = roofAt(fx, z), yb = roofAt(-fx, z), bar = Math.max(ya, yb, roofAt(0, z)) + 0.075;
    b.bar(-half - 0.02, half + 0.02, bar, z, 0.036, 0.014);
    for (const [x, y] of [[fx, ya], [-fx, yb]]) b.box(x - 0.022, y - 0.005, z - 0.045, x + 0.022, bar, z + 0.045);
  }
  return b.mesh(part, name, mat);
}

/** A wheel clamp (a boot) on the outside of a wheel, in the wheel's frame: its hub at the origin, `side` +1 on the car's right (+x out of the car) or -1 on
 *  its left, y up, +z the car's front; r the wheel's radius. A plate over the rim with its cap, an arm up the tyre and over its tread, one forward to the
 *  front of the tyre, the lock under the plate. Some 200 triangles. */
export function bootMesh(part, mat, name, r, side) {
  const b = builder(), t = 0.125;                                    // the tyre's outer face, out from the hub
  b.bar(t, t + 0.03, 0, 0, 0.165, 0.165, 20);                        // the plate
  b.bar(t + 0.03, t + 0.055, 0, 0, 0.05, 0.05, 10);                  // its cap
  b.box(t, 0.1, -0.03, t + 0.03, r + 0.065, 0.03);                   // up the tyre's side
  b.box(-t - 0.03, r + 0.025, -0.03, t + 0.03, r + 0.065, 0.03);     // over the tread
  b.box(-t - 0.03, 0.1, -0.03, -t, r + 0.065, 0.03);                 // down a little on the inside
  b.box(t + 0.005, -0.035, 0.1, t + 0.04, 0.035, r * 0.92);          // forward to the front of the tyre
  b.box(t - 0.12, -0.04, r * 0.88, t + 0.04, 0.04, r * 0.92 + 0.04); // round its front
  b.box(t + 0.01, -0.2, 0.05, t + 0.11, -0.07, 0.17);                // the lock
  if (side < 0) {                                                    // the same on the left: mirrored, its triangles turned back round
    for (let i = 0; i < b.pos.length; i += 3) { b.pos[i] = -b.pos[i]; b.nrm[i] = -b.nrm[i]; }
    for (let i = 0; i < b.idx.length; i += 3) { const k = b.idx[i + 1]; b.idx[i + 1] = b.idx[i + 2]; b.idx[i + 2] = k; }
  }
  return b.mesh(part, name, mat);
}

/** A sticker of w x h metres with its middle at (x, y) on the back of the car, laid on the surface as a grid of 12 x 4, 1.5 mm off it. */
export function decalMesh(part, shape, w, h, x, y, mat, name) {
  const NX = 12, NY = 4, fwd = [0, 0, 1], z = shape.lo[2] - 1, pos = [], nrm = [], uv = [], idx = [];
  const back = (q) => Math.min(q[2], q[5], q[8]) < shape.lo[2] + 0.6;
  for (let j = 0; j <= NY; j++)
    for (let i = 0; i <= NX; i++) {
      const px = x - w / 2 + (w * i) / NX, py = y + h / 2 - (h * j) / NY, hit = cast(shape, [px, py, z], fwd, back);
      if (!hit || hit[1][2] > -0.5) return null;              // the back must face backwards, not curve away round the corner
      const n = hit[1], at = [px, py, z + hit[0]];
      pos.push(at[0] + n[0] * 0.0015, at[1] + n[1] * 0.0015, at[2] + n[2] * 0.0015);
      nrm.push(...n);
      uv.push(i / NX, j / NY);                               // u to the right as one stands behind the car, v = 0 at the top
    }
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) { const a = j * (NX + 1) + i, b = a + 1, c = a + NX + 1, d = c + 1; idx.push(a, c, b, b, c, d); }
  return part.mesh({ name, pos: Float32Array.from(pos), nrm: Float32Array.from(nrm), uv: Float32Array.from(uv), idx: Uint32Array.from(idx), mat });
}

/**
 * Where the driver of a car sits, in its own frame: the steering wheel is the densest cluster of triangles on the left of the cabin at the
 * height of a dashboard. Returns { wheel, hip, eye } or null where none is found (a body without an inside).
 */
export function driverSeat(shape) {
  const { lo, hi } = shape, H = hi[1] - lo[1], L = hi[2] - lo[2], bins = new Map(), bus = L > 8;
  const cen = (q) => [(q[0] + q[3] + q[6]) / 3, (q[1] + q[4] + q[7]) / 3, (q[2] + q[5] + q[8]) / 3];
  const [y0, y1, z0, z1, x1] = bus ? [0.25, 0.5, 0.8, 0.97, -1.3] : [0.42, 0.7, 0.2, 0.8, -0.8]; // a bus driver sits low, right behind the windscreen
  const inBand = (c) => c[0] < -0.12 && c[0] > x1 && c[1] > lo[1] + y0 * H && c[1] < lo[1] + y1 * H && c[2] > lo[2] + z0 * L && c[2] < lo[2] + z1 * L;
  for (const q of shape.tris) { const c = cen(q); if (inBand(c)) { const b = Math.round(c[2] / 0.06); bins.set(b, (bins.get(b) ?? 0) + 1); } }
  let best = null, most = 0;
  for (const [b, n] of bins) if (n > most) [best, most] = [b, n];
  if (best === null || most < 250) return null;
  const s = [0, 0, 0]; let n = 0;
  for (const q of shape.tris) { const c = cen(q); if (inBand(c) && Math.abs(c[2] - best * 0.06) < 0.12) { s[0] += c[0]; s[1] += c[1]; s[2] += c[2]; n++; } }
  const w = s.map((v) => v / n);
  return { wheel: w, hip: [w[0], w[1] - 0.36, w[2] - 0.5], eye: [w[0], w[1] + 0.32, w[2] - 0.62] };
}
