/**
 * A search tree over boxes, split where rays have the least to do (surface area, in bins). Plain arrays and no library, so it runs in the page and in a worker: for the
 * things that move. What stands still gets its trees ahead of time (engine/tools/bvh.cpp).
 */
export interface Tree2 { box: Float32Array; left: Int32Array; count: Int32Array; used: number }

const MOST = 24;

/** `box`: six numbers per thing (low x y z, high x y z). Reorders `order[from..to)`. One thing per leaf, or with `force` up to so many. */
export function treeOfTwo(box: Float32Array, order: Uint32Array, from: number, to: number, force = 1): Tree2 {
  const n = to - from, cap = Math.max(2, 2 * (force > 1 ? Math.ceil(n / force) * 4 + 64 : n) + 2);
  let nb = new Float32Array(cap * 6), left = new Int32Array(cap), count = new Int32Array(cap), used = 1;
  const bb = new Float32Array(MOST * 6), bc = new Int32Array(MOST), ra = new Float32Array(MOST), rc = new Int32Array(MOST);
  const stack: number[] = [0, from, to];
  while (stack.length) {
    const b = stack.pop()!, a = stack.pop()!, k = stack.pop()!;
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    let cx0 = Infinity, cy0 = Infinity, cz0 = Infinity, cx1 = -Infinity, cy1 = -Infinity, cz1 = -Infinity;
    for (let i = a; i < b; i++) {
      const o = order[i] * 6, p = box[o], q = box[o + 1], r = box[o + 2], s = box[o + 3], t = box[o + 4], u = box[o + 5];
      if (p < x0) x0 = p; if (q < y0) y0 = q; if (r < z0) z0 = r; if (s > x1) x1 = s; if (t > y1) y1 = t; if (u > z1) z1 = u;
      const cx = p + s, cy = q + t, cz = r + u;
      if (cx < cx0) cx0 = cx; if (cx > cx1) cx1 = cx; if (cy < cy0) cy0 = cy; if (cy > cy1) cy1 = cy; if (cz < cz0) cz0 = cz; if (cz > cz1) cz1 = cz;
    }
    nb[k * 6] = x0; nb[k * 6 + 1] = y0; nb[k * 6 + 2] = z0; nb[k * 6 + 3] = x1; nb[k * 6 + 4] = y1; nb[k * 6 + 5] = z1;
    const m = b - a;
    if (m <= force) { left[k] = a; count[k] = m; continue; }
    const BINS = m <= 6 ? 6 : m <= 32 ? 12 : MOST;
    let best = Infinity, axis = -1, cut = 0;
    const lo = [cx0, cy0, cz0], ext = [cx1 - cx0, cy1 - cy0, cz1 - cz0];
    for (let ax = 0; ax < 3 && m > 2; ax++) {
      if (!(ext[ax] > 0)) continue;
      const scale = BINS * 0.99999 / ext[ax], l = lo[ax];
      for (let i = 0; i < BINS; i++) { bc[i] = 0; const o = i * 6; bb[o] = bb[o + 1] = bb[o + 2] = Infinity; bb[o + 3] = bb[o + 4] = bb[o + 5] = -Infinity; }
      for (let i = a; i < b; i++) {
        const o = order[i] * 6, h = ((box[o + ax] + box[o + 3 + ax] - l) * scale) | 0, d = h * 6;
        bc[h]++;
        if (box[o] < bb[d]) bb[d] = box[o]; if (box[o + 1] < bb[d + 1]) bb[d + 1] = box[o + 1]; if (box[o + 2] < bb[d + 2]) bb[d + 2] = box[o + 2];
        if (box[o + 3] > bb[d + 3]) bb[d + 3] = box[o + 3]; if (box[o + 4] > bb[d + 4]) bb[d + 4] = box[o + 4]; if (box[o + 5] > bb[d + 5]) bb[d + 5] = box[o + 5];
      }
      let p = Infinity, q = Infinity, r = Infinity, s = -Infinity, t = -Infinity, u = -Infinity, c = 0;
      for (let i = BINS - 1; i > 0; i--) {
        const d = i * 6; c += bc[i];
        if (bb[d] < p) p = bb[d]; if (bb[d + 1] < q) q = bb[d + 1]; if (bb[d + 2] < r) r = bb[d + 2]; if (bb[d + 3] > s) s = bb[d + 3]; if (bb[d + 4] > t) t = bb[d + 4]; if (bb[d + 5] > u) u = bb[d + 5];
        const X = s - p, Y = t - q, Z = u - r; ra[i] = c ? X * Y + Y * Z + Z * X : 0; rc[i] = c;
      }
      p = q = r = Infinity; s = t = u = -Infinity; c = 0;
      for (let i = 0; i < BINS - 1; i++) {
        const d = i * 6; c += bc[i];
        if (bb[d] < p) p = bb[d]; if (bb[d + 1] < q) q = bb[d + 1]; if (bb[d + 2] < r) r = bb[d + 2]; if (bb[d + 3] > s) s = bb[d + 3]; if (bb[d + 4] > t) t = bb[d + 4]; if (bb[d + 5] > u) u = bb[d + 5];
        if (!c || !rc[i + 1]) continue;
        const X = s - p, Y = t - q, Z = u - r, cost = (X * Y + Y * Z + Z * X) * c + ra[i + 1] * rc[i + 1];
        if (cost < best) { best = cost; axis = ax; cut = i; }
      }
    }
    let mid = a;
    if (axis >= 0) {
      const scale = BINS * 0.99999 / ext[axis], l = lo[axis];
      let i = a, j = b - 1;
      while (i <= j) {
        const o = order[i] * 6;
        if ((((box[o + axis] + box[o + 3 + axis] - l) * scale) | 0) <= cut) i++; else { const t = order[i]; order[i] = order[j]; order[j] = t; j--; }
      }
      mid = i;
    }
    if (mid === a || mid === b) mid = (a + b) >> 1;       // all in one place
    if (used + 2 > left.length) { const c = left.length * 2, f = new Float32Array(c * 6), g = new Int32Array(c), h = new Int32Array(c); f.set(nb); g.set(left); h.set(count); nb = f; left = g; count = h; }
    left[k] = used; count[k] = 0;
    stack.push(used + 1, mid, b, used, a, mid); used += 2;
  }
  return { box: nb, left, count, used };
}

/** A tree of twos over the instances, 16 words per node: low and high of the left child with its number, then of the right one. A number with the top bit set is an instance. */
export function treeOfInstances(box: Float32Array): Float32Array {
  const n = box.length / 6, order = Uint32Array.from({ length: n }, (_, i) => i);
  const t = treeOfTwo(box, order, 0, n);
  const inner: number[] = [], number = new Int32Array(t.used).fill(-1);
  for (let i = 0; i < t.used; i++) if (!t.count[i]) { number[i] = inner.length; inner.push(i); }
  const f = new Float32Array(Math.max(1, inner.length) * 16), u = new Uint32Array(f.buffer);
  const child = (at: number, k: number) => { const o = k * 6; for (let a = 0; a < 3; a++) { f[at + a] = t.box[o + a]; f[at + 4 + a] = t.box[o + 3 + a]; } return t.count[k] ? (0x80000000 | order[t.left[k]]) >>> 0 : number[k]; };
  if (!inner.length) { const w = child(0, 0); u[3] = w; u[7] = w; f[8] = f[9] = f[10] = 1e30; f[12] = f[13] = f[14] = -1e30; return f; }
  inner.forEach((k, i) => { const at = i * 16; u[at + 3] = child(at, t.left[k]); u[at + 7] = child(at + 8, t.left[k] + 1); });
  return f;
}
