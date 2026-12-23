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

/** Where nodes lie in the tree over cells and things, counted from its top: 0 above all, 1 what stands still, 2 and 3 the two halves of what moves, then the 8 + 64 nodes of each (wgsl/place.wgsl), then
 * the rest of what stands still. */
export const TOP_FREE = 148;
/** numbers for each place in the list of what is drawn: thing (or -1 less the quarters a cell has given up), unit, first node, first triangle, the cell's middle */
export const PLACE = 6;
/**
 * The search tree over the instances with eight branches at each fork, compressed like those in the meshes (Ylitie, Karras and Laine 2017): 20 words a node. A leaf names one instance by way
 * of `table`, whose places go by eights, one for each node, so that a node's branch number is the place. `free`: first node after the fixed ones. `ids`: what the table says for each box; without
 * them its number.
 */
export function wideTree(box: Float32Array, ids?: Uint32Array): { nodes: Uint32Array<ArrayBuffer>; table: Uint32Array<ArrayBuffer> } {
  const n = box.length / 6, order = Uint32Array.from({ length: n }, (_, i) => i), t = treeOfTwo(box, order, 0, n), B = t.box, area = (k: number) => { const o = k * 6, x = B[o + 3] - B[o], y = B[o + 4] - B[o + 1], z = B[o + 5] - B[o + 2]; return x * y + y * z + z * x; };
  let cap = Math.max(16, n), u = new Uint32Array((TOP_FREE + cap) * 20), f = new Float32Array(u.buffer), table = new Uint32Array(cap * 8), used = TOP_FREE, tables = 0;
  const todo: [number, number][] = [[0, 1]];      // node of the tree of twos, its place here
  while (todo.length) {
    const [k, at] = todo.pop()!, kids: number[] = t.count[k] ? [k] : [t.left[k], t.left[k] + 1];
    for (;;) { if (kids.length === 8) break; let best = -1, most = -1; kids.forEach((c, i) => { if (!t.count[c] && area(c) > most) { most = area(c); best = i; } }); if (best < 0) break; const c = kids[best]; kids[best] = t.left[c]; kids.push(t.left[c] + 1); }
    // which branch each child gets: the one from whose corner it is nearest, so that rays of any direction meet near ones first
    const mid = [0, 1, 2].map((c) => (B[k * 6 + c] + B[k * 6 + 3 + c]) / 2), slot = new Int32Array(8).fill(-1), given = new Set<number>(), costs: [number, number, number][] = [];
    kids.forEach((c, i) => { const d = [0, 1, 2].map((a) => (B[c * 6 + a] + B[c * 6 + 3 + a]) / 2 - mid[a]); for (let s = 0; s < 8; s++) costs.push([(s & 4 ? -d[0] : d[0]) + (s & 2 ? -d[1] : d[1]) + (s & 1 ? -d[2] : d[2]), s, i]); }); costs.sort((a, b) => a[0] - b[0]); for (const [, s, i] of costs) if (slot[s] < 0 && !given.has(i)) { slot[s] = i; given.add(i); }
    const inner = kids.filter((c) => !t.count[c]).length, leaves = kids.length - inner; if (used + inner > TOP_FREE + cap) { cap *= 2; const v = new Uint32Array((TOP_FREE + cap) * 20), w = new Uint32Array(cap * 8); v.set(u); w.set(table); u = v; f = new Float32Array(u.buffer); table = w; }
    const o = at * 20, lo = [B[k * 6], B[k * 6 + 1], B[k * 6 + 2]], step = [0, 1, 2].map((c) => Math.max(-100, Math.ceil(Math.log2(Math.max(1e-6, B[k * 6 + 3 + c] - lo[c]) / 254)))); let imask = 0, next = used; f.set(lo, o); u[o + 4] = used; u[o + 5] = tables; used += inner; const b8 = new Uint8Array(u.buffer, (o + 6) * 4, 56);
    for (let s = 0; s < 8; s++) {
      const i = slot[s]; if (i < 0) continue; const c = kids[i]; for (let a = 0; a < 3; a++) { const g = 2 ** step[a]; b8[8 + a * 8 + s] = Math.max(0, Math.floor((B[c * 6 + a] - lo[a]) / g)); b8[32 + a * 8 + s] = Math.min(255, Math.ceil((B[c * 6 + 3 + a] - lo[a]) / g)); }
      if (t.count[c]) { b8[s] = (1 << 5) | s; const o = order[t.left[c]]; table[tables + s] = ids ? ids[o] : o; } else { b8[s] = (1 << 5) | (24 + s); imask |= 1 << s; todo.push([c, next++]); }
    }
    if (leaves) tables += 8; u[o + 3] = ((step[0] + 127) | ((step[1] + 127) << 8) | ((step[2] + 127) << 16) | (imask << 24)) >>> 0;
  }
  // above all: what stands still and what moves (put there by wgsl/place.wgsl if anything does); both boxes hold everything
  u.set([0, 0, 0, 0, 1, 0], 0); f.set([-65536, -65536, -65536], 0); u[3] = ((9 + 127) | ((9 + 127) << 8) | ((9 + 127) << 16) | (1 << 24)) >>> 0; const top = new Uint8Array(u.buffer, 24, 56); top[0] = (1 << 5) | 24; for (let a = 0; a < 3; a++) top[32 + a * 8] = 255;
  return { nodes: u.slice(0, used * 20), table: table.slice(0, Math.max(8, tables)) };
}

/** The uppermost nodes of a unit's own tree, down to two forks below the first: ten numbers each: its number there, box, first child in this list (0: none, or some child is a leaf), how many, -. So
 *  that the tree over everything can name them instead of the whole unit (src/tree.worker.ts). `b`: the unit as unitpack.ts lays it out. */
export function tops(b: Uint8Array, nc: number, nt: number, nn: number): Float32Array<ArrayBuffer> {
  const o2 = (Math.ceil(nc / 256) * 8 + Math.ceil(nt / 256)) * 4 + nc * 28 + nt * 16, node = new Uint32Array(20), f = new Float32Array(node.buffer), n8 = new Uint8Array(node.buffer), out: number[] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], depth = [0];
  if (!nn) return new Float32Array(0);
  for (let k = 0; k < out.length / 10; k++) {
    const i = out[k * 10]; for (let w = 0; w < 20; w++) { const o = o2 + nn * 4 * w + i; node[w] = (b[o] | (b[o + nn] << 8) | (b[o + nn * 2] << 16) | (b[o + nn * 3] << 24)) >>> 0; }
    let forks = 0, leaves = 0; const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], kids: number[][] = [];
    for (let s = 0; s < 8; s++) { if (!n8[24 + s]) continue; const q = [0, 0, 0, 0, 0, 0]; for (let c = 0; c < 3; c++) { const g = 2 ** (n8[12 + c] - 127); q[c] = f[c] + n8[32 + c * 8 + s] * g; q[3 + c] = f[c] + n8[56 + c * 8 + s] * g; lo[c] = Math.min(lo[c], q[c]); hi[c] = Math.max(hi[c], q[3 + c]); } if ((n8[15] >> s) & 1) { kids.push([node[4] + forks++, ...q]); } else leaves++; }
    if (k === 0) for (let c = 0; c < 3; c++) { out[1 + c] = lo[c]; out[4 + c] = hi[c]; }
    if (leaves || !forks || depth[k] >= 2) continue; out[k * 10 + 7] = out.length / 10; out[k * 10 + 8] = forks; for (const q of kids) { out.push(...q, 0, 0, 0); depth.push(depth[k] + 1); }
  }
  return Float32Array.from(out);
}
