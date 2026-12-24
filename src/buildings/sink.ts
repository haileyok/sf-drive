import type { MeshData } from "../core/sfm";
import { GROUPS, type Kinds, kinds, split, UNIT, unit } from "./facing";
import { FURNITURE, SPILL, USE } from "./layers";
import { BLOCK, HOUSES } from "./types";
import earcut from "earcut";

/**
 * Trim that no eye in the street comes within 5 m of: what stands more than `high` m over the pavement at the house. There bevels of a few millimetres
 * are plain edges, small ledges have no top (nobody looks down on them), and curves of mouldings keep only what differs by more than `tol` m from a
 * straight line. `on`: false makes everything as it was, to compare.
 */
export const SLIM = { on: true, high: 6, tol: 0.005, tolMid: 0.003 };
/** The whole map's plain finish (engine/export/houses.ts, SF_FINISH=plain): what is out of reach of the eyes (high) is drawn simpler still: brackets as wedges, bosses as cones. */
export const PLAIN_LOOK = { on: false };

/** A vertical wall plane: origin, direction T along the wall (to the right seen from outside) and outward normal N. */
export class Frame {
  /** the house goes on behind both ends: a panel of a bay with slanted sides */
  bay = false;
  constructor(readonly ox: number, readonly oz: number, readonly tx: number, readonly tz: number, readonly len: number) {}
  get nx() {
    return this.tz;
  }
  get nz() {
    return -this.tx;
  }
  static between(x0: number, z0: number, x1: number, z1: number): Frame {
    const l = Math.hypot(x1 - x0, z1 - z0) || 1e-6;
    return new Frame(x0, z0, (x1 - x0) / l, (z1 - z0) / l, l);
  }
  x(u: number, w: number) {
    return this.ox + this.tx * u + this.tz * w;
  }
  z(u: number, w: number) {
    return this.oz + this.tz * u - this.tx * w;
  }
  /** Sub-frame between two points given in this frame. */
  sub(u0: number, w0: number, u1: number, w1: number): Frame {
    return Frame.between(this.x(u0, w0), this.z(u0, w0), this.x(u1, w1), this.z(u1, w1));
  }
}

export interface Mat {
  layer: number;
  r: number;
  g: number;
  b: number;
  /** 0 clean .. 1 streaked and dirty */
  wear: number;
}

export interface WinSpec {
  /** sash type, plus ARCHED */
  kind: number;
  use: number;
  /** cell, then opening, in metres; quantised to what fits a byte */
  cw: number;
  ch: number;
  ww: number;
  wh: number;
  sill: number;
  /** trim around the opening drawn by the shader, and its recess behind the wall face */
  casing: number;
  reveal: number;
  seed: number;
  trim: readonly number[];
  /** panes of a shop front with joinery: angle to the street front (0 along it, positive when the pane runs into the house) and depth of their middle behind it. They go into a mesh of their own */
  turn?: number;
  deep?: number;
  sash: number;
}

/**
 * What a triangle is for. SEEN: the picture alone, too small to throw a shadow. NEAR: the picture and the finest of the sun's maps. CAST: the picture
 * and the two finest maps. SHADE: those two maps alone, a few large triangles instead of the many that lie in the same place; SHADE_NEAR: the finest alone.
 */
export const SEEN = 0, NEAR = 1, CAST = 2, SHADE = 3, SHADE_NEAR = 4;
/** What stands in for something of this sort in the maps. */
const shadeOf = (sort: number) => (sort === CAST ? SHADE : sort === NEAR ? SHADE_NEAR : sort);

/** Points of an outline (pairs of numbers) that still tell its shape to within `tol`: their places, first and last included. */
function gist(p: readonly number[], tol: number): number[] {
  const keep: number[] = [0], split = (a: number, b: number) => {
    const dx = p[b * 2] - p[a * 2], dy = p[b * 2 + 1] - p[a * 2 + 1], l = Math.hypot(dx, dy);
    let far = tol, at = -1;
    for (let i = a + 1; i < b; i++) { const ex = p[i * 2] - p[a * 2], ey = p[i * 2 + 1] - p[a * 2 + 1], d = l < 1e-6 ? Math.hypot(ex, ey) : Math.abs(ex * dy - ey * dx) / l; if (d > far) { far = d; at = i; } }
    if (at > 0) { split(a, at); split(at, b); } else keep.push(b);
  };
  split(0, p.length / 2 - 1);
  return keep;
}
/**
 * How plain the forms for the sun are, by level: joinery (the two finest maps), level 0 (the same maps, but nothing nearer than 27 m), level 1 (the third map).
 * In metres: how far an outline may be off, which the maps forgive (core/sunShadow.ts); and how thick and how wide a thing must be to throw a shadow in the finest
 * map alone, and in all.
 */
const GRAIN = [{ off: 0.012, near: 0.025, cast: 0.055, wide: 0.09 }, { off: 0.025, near: 9, cast: 0.065, wide: 0.1 }, { off: 0.05, near: 9, cast: 0.12, wide: 0.2 }] as const;
/** Faces that look down are never in the sun: they don't matter to its maps. */
const DOWN = -0.95;

export const F_FRONT = 1, F_TOP = 2, F_BOTTOM = 4, F_LEFT = 8, F_RIGHT = 16, F_BACK = 32;

/** Thrown by a sink with as many vertices as it may have. */
export const FULL = new Error("too many vertices");

class Buf {
  /** vertices and indices so far */
  n = 0;
  m = 0;
  cap: number;
  icap: number;
  pos: Float32Array;
  nor: Int8Array;
  uv: Float32Array;
  tint: Uint8Array;
  dat: Uint8Array;
  trim: Uint8Array | null = null;
  win: Uint8Array | null = null;
  win2: Uint8Array | null = null;
  idx: Uint32Array;
  /** where in the index list a new sort of triangles begins: place, sort, place, sort ... */
  readonly sorts: number[] = [];
  /** where each house ends: place in the index list, and number of vertices */
  readonly cuts: number[] = [];
  readonly full: number[] = [];
  /** `most`: with more vertices than that whoever adds some is stopped (FULL). */
  constructor(cap: number, glass: boolean, private readonly most = Infinity) {
    this.cap = cap;
    this.icap = (cap * 3) >> 1;
    this.pos = new Float32Array(cap * 3);
    this.nor = new Int8Array(cap * 4);
    this.uv = new Float32Array(cap * 2);
    this.tint = new Uint8Array(cap * 4);
    this.dat = new Uint8Array(cap * 4);
    this.idx = new Uint32Array(this.icap);
    if (glass) {
      this.trim = new Uint8Array(cap * 4);
      this.win = new Uint8Array(cap * 4);
      this.win2 = new Uint8Array(cap * 4);
    }
  }
  /** The triangles that follow are of this sort. */
  sort(c: number) {
    const S = this.sorts, n = S.length;
    if (n && S[n - 1] === c) return;
    if (n && S[n - 2] === this.m) { S[n - 1] = c; if (n > 2 && S[n - 3] === c) S.length -= 2; } else S.push(this.m, c);
  }
  /** A house ends here. */
  cut() { this.cuts.push(this.m); this.full.push(this.n); }
  /** Has anything been made since the last one ended? */
  get more(): boolean { return this.m > (this.cuts[this.cuts.length - 1] ?? 0); }
  /** What each triangle is for, what it is and where it looks (facing.ts). */
  look(): Kinds {
    const S = this.sorts, m = this.m, K: Kinds = { sort: new Uint8Array(m / 3), kind: new Uint8Array(m / 3), way: new Float32Array(m / 3) };
    if (!S.length) kinds({ pos: this.pos, idx: this.idx, from: 0, to: m }, K, true, this.dat, this.uv);
    for (let i = 0; i < S.length; i += 2) { const from = S[i], to = S[i + 2] ?? m; K.sort.fill(S[i + 1], from / 3, to / 3); kinds({ pos: this.pos, idx: this.idx, from, to }, K, S[i + 1] !== SEEN, this.dat, this.uv); }
    return K;
  }
  /** Brings the triangles into the order of the `n` parts they lie in; returns where in the index list each part ends. */
  gather(K: Kinds, cell: Uint8Array, n: number): number[] {
    const next = new Uint32Array(n + 1), was = this.idx.slice(0, this.m), I = this.idx, { sort, kind, way } = K, s = sort.slice(), k = kind.slice(), w = way.slice();
    for (let t = 0; t < cell.length; t++) next[cell[t] + 1]++;
    for (let i = 1; i <= n; i++) next[i] += next[i - 1];
    const ends = Array.from(next.subarray(1), (e) => e * 3);
    for (let t = 0; t < cell.length; t++) { const p = next[cell[t]]++; sort[p] = s[t]; kind[p] = k[t]; way[p] = w[t]; I[p * 3] = was[t * 3]; I[p * 3 + 1] = was[t * 3 + 1]; I[p * 3 + 2] = was[t * 3 + 2]; }
    return ends;
  }
  /**
   * The index list as houses.ts wants it: first all for the picture, then the walls once more for the maps of the sun, each unit by unit, group by group (`K.kind`), and in a tile house by
   * house. `faces` and `shade` say where each group of each unit begins, `step` numbers per group: HOUSES of them in a tile, where a unit is a block. For a single house there are two such lists for
   * the sun: what only the finest map gets, then what it shares with the others. What is far away (`plain`) is the same for all, and glass near by throws no shadow of its own.
   * `ends`: where each unit ends, or for a tile each house; `blocks`: BLOCK numbers for each block. `uses`: first index and count for the picture, for the finest map, and for the others.
   */
  sorted(K: Kinds, plain: boolean, ends: readonly number[], blocks?: readonly number[]): { index: Uint32Array; uses: number[]; faces: Uint32Array; shade: Uint32Array | null } {
    const I = this.idx, { sort, kind } = K, n = this.m / 3, step = blocks ? HOUSES : 1, many = blocks ? blocks.length / BLOCK : ends.length, key = new Uint32Array(n);
    for (let u = 0, t = 0; u < many; u++) for (let h = blocks ? blocks[u * BLOCK + 6] : u, i = 0, e = blocks ? h + blocks[u * BLOCK + 7] : u + 1; h < e; h++, i++) for (const z = ends[h] / 3; t < z; t++) key[t] = (u * GROUPS + kind[t]) * step + i;
    const size = many * GROUPS * step, faces = new Uint32Array(size + 1), sun = !plain && !this.win, shade = sun ? new Uint32Array(size * (blocks ? 1 : 2) + 1) : null;
    // where in `shade` a sort is counted; -1: nowhere
    const at = [-1, blocks ? -1 : 0, blocks ? 0 : size, blocks ? 0 : size, blocks ? -1 : 0];
    for (let t = 0; t < n; t++) {
      const s = plain ? SEEN : sort[t], k = key[t];
      if (s < SHADE) faces[k + 1] += 3;
      if (s !== SEEN && shade && at[s] >= 0) shade[at[s] + k + 1] += 3;
    }
    for (let i = 1; i <= size; i++) faces[i] += faces[i - 1];
    const a = faces[size];
    let p = a, b = a;
    if (shade) { shade[0] = a; for (let i = 1; i < shade.length; i++) shade[i] += shade[i - 1]; p = shade[shade.length - 1]; if (!blocks) b = shade[size]; }
    const index = new Uint32Array(p), next = faces.slice(), dark = shade?.slice();
    for (let t = 0; t < n; t++) {
      const s = plain ? SEEN : sort[t], k = key[t], i = t * 3, x = I[i], y = I[i + 1], z = I[i + 2];
      if (s < SHADE) { const q = next[k]; index[q] = x; index[q + 1] = y; index[q + 2] = z; next[k] = q + 3; }
      if (s !== SEEN && dark && at[s] >= 0) { const o = at[s] + k, q = dark[o]; index[q] = x; index[q + 1] = y; index[q + 2] = z; dark[o] = q + 3; }
    }
    return { index, uses: plain ? [0, a, 0, a, 0, a] : [0, a, a, p - a, b, p - b], faces, shade };
  }
  /**
   * Cuts what has been made since index m0 and vertex n0 into slabs between the planes (x, y, z)·d = at[0], at[1] ... (ascending), and lays them out one after the other, each slab with
   * vertices of its own. A triangle across a plane is cut along it: its new vertices lie between the old ones, and everything that is drawn flat stays the same, so that a window, its room
   * and its panes look as before on both sides, in one form or the other. Furniture is not cut: it goes wholly to the slab of its middle, as does what isn't the same all over (`same`).
   * Returns where each slab ends: index, vertex.
   */
  slabs(m0: number, n0: number, d: readonly number[], at: readonly number[]): [number, number][] {
    const k = at.length + 1, S = this.sorts, tris: number[][] = Array.from({ length: k }, () => []);
    const side = (v: number) => this.pos[v * 3] * d[0] + this.pos[v * 3 + 1] * d[1] + this.pos[v * 3 + 2] * d[2], slabOf = (x: number) => { let i = 0; while (i < at.length && x >= at[i]) i++; return i; };
    const same = (a: number, b: number) => {
      const { dat, nor, trim, win, win2 } = this;
      if (dat[a * 4] !== dat[b * 4] || dat[a * 4 + 1] !== dat[b * 4 + 1] || dat[a * 4 + 3] !== dat[b * 4 + 3] || nor[a * 4 + 3] !== nor[b * 4 + 3]) return false;
      // the window shader takes these from one corner only (flat), the household from the paint as well (vFhome)
      if (trim) for (let c = 0; c < 4; c++) if (trim[a * 4 + c] !== trim[b * 4 + c] || win![a * 4 + c] !== win![b * 4 + c] || win2![a * 4 + c] !== win2![b * 4 + c] || (c < 3 && this.tint[a * 4 + c] !== this.tint[b * 4 + c])) return false;
      return true;
    };
    // a vertex between a and b, t of the way
    const between = (a: number, b: number, t: number): number => {
      if (t <= 1e-6) return a;
      if (t >= 1 - 1e-6) return b;
      this.room(1, 0);
      const v = this.n++, { pos, nor, uv, tint, dat } = this, l = (A: Float32Array, n: number) => { for (let c = 0; c < n; c++) A[v * n + c] = A[a * n + c] + (A[b * n + c] - A[a * n + c]) * t; };
      const r = (A: Int8Array | Uint8Array, c: number) => Math.round(A[a * 4 + c] + (A[b * 4 + c] - A[a * 4 + c]) * t);
      l(pos, 3); l(uv, 2);
      for (let c = 0; c < 4; c++) { nor[v * 4 + c] = c === 3 ? nor[a * 4 + 3] : r(nor, c); tint[v * 4 + c] = r(tint, c); dat[v * 4 + c] = c === 2 ? r(dat, 2) : dat[a * 4 + c]; }
      if (this.trim) for (let c = 0; c < 4; c++) { this.trim[v * 4 + c] = this.trim[a * 4 + c]; this.win![v * 4 + c] = this.win![a * 4 + c]; this.win2![v * 4 + c] = this.win2![a * 4 + c]; }
      return v;
    };
    let si = 0;
    while (si + 2 < S.length && S[si + 2] <= m0) si += 2;
    for (let i = m0; i < this.m; i += 3) {
      while (si + 2 < S.length && S[si + 2] <= i) si += 2;
      const sort = S.length && S[si] <= i ? S[si + 1] : -1, a = this.idx[i], b = this.idx[i + 1], c = this.idx[i + 2], sa = side(a), sb = side(b), sc = side(c);
      const lo = slabOf(Math.min(sa, sb, sc)), hi = slabOf(Math.max(sa, sb, sc));
      if (lo === hi) { tris[lo].push(a, b, c, sort); continue; }
      if (this.dat[a * 4] === FURNITURE || !same(a, b) || !same(a, c)) { tris[slabOf((sa + sb + sc) / 3)].push(a, b, c, sort); continue; }
      // from plane to plane: what lies before it is that slab's, the rest goes on
      let poly = [a, b, c];
      for (let j = lo; j < hi && poly.length >= 3; j++) {
        const below: number[] = [], above: number[] = [];
        for (let q = 0; q < poly.length; q++) {
          const P = poly[q], Q = poly[(q + 1) % poly.length], dP = side(P) - at[j], dQ = side(Q) - at[j];
          (dP < 0 ? below : above).push(P);
          if (dP < 0 !== dQ < 0) { const R = between(P, Q, dP / (dP - dQ)); below.push(R); above.push(R); }
        }
        for (let q = 1; q + 1 < below.length; q++) tris[j].push(below[0], below[q], below[q + 1], sort);
        poly = above;
      }
      for (let q = 1; q + 1 < poly.length; q++) tris[hi].push(poly[0], poly[q], poly[q + 1], sort);
    }
    // each slab its own vertices, in its order
    const n = this.n - n0, map = new Int32Array(n), order: number[] = [], ends: [number, number][] = [], start: number[] = [];
    for (let g = 0; g < k; g++) {
      start.push(order.length);
      map.fill(-1);
      const T = tris[g];
      for (let t = 0; t < T.length; t += 4) for (let q = 0; q < 3; q++) { const v = T[t + q] - n0; if (map[v] < 0) { map[v] = order.length; order.push(v); } T[t + q] = map[v]; }
    }
    start.push(order.length);
    const copy = <A extends Float32Array | Int8Array | Uint8Array>(A: A, w: number) => { const was = A.slice(n0 * w, (n0 + n) * w); for (let i = 0; i < order.length; i++) for (let c = 0; c < w; c++) A[(n0 + i) * w + c] = was[order[i] * w + c]; };
    if (order.length > n) this.room(order.length - n, 0);
    copy(this.pos, 3); copy(this.nor, 4); copy(this.uv, 2); copy(this.tint, 4); copy(this.dat, 4);
    if (this.trim) { copy(this.trim, 4); copy(this.win!, 4); copy(this.win2!, 4); }
    // and its triangles, with their sorts as before
    while (S.length && S[S.length - 2] >= m0) S.length -= 2;
    let m = m0, count = 0;
    for (const T of tris) count += T.length / 4;
    this.m = m0;
    this.room(0, count * 3);
    for (let g = 0; g < k; g++) {
      const T = tris[g];
      for (let t = 0; t < T.length; t += 4) {
        if (T[t + 3] >= 0) { this.m = m; this.sort(T[t + 3]); }
        this.idx[m] = n0 + T[t]; this.idx[m + 1] = n0 + T[t + 1]; this.idx[m + 2] = n0 + T[t + 2]; m += 3;
      }
      ends.push([m, n0 + start[g + 1]]);
    }
    this.m = m;
    this.n = n0 + order.length;
    return ends;
  }
  /** Another with only the triangles from index i0 to i1, of the vertices from v0 to v1, and their sorts. */
  part(i0: number, i1: number, v0: number, v1: number): Buf {
    const o = new Buf(Math.max(1, v1 - v0), !!this.trim), S = this.sorts;
    o.pos.set(this.pos.subarray(v0 * 3, v1 * 3)); o.nor.set(this.nor.subarray(v0 * 4, v1 * 4)); o.uv.set(this.uv.subarray(v0 * 2, v1 * 2)); o.tint.set(this.tint.subarray(v0 * 4, v1 * 4)); o.dat.set(this.dat.subarray(v0 * 4, v1 * 4));
    if (this.trim) { o.trim!.set(this.trim.subarray(v0 * 4, v1 * 4)); o.win!.set(this.win!.subarray(v0 * 4, v1 * 4)); o.win2!.set(this.win2!.subarray(v0 * 4, v1 * 4)); }
    o.room(0, i1 - i0);
    for (let i = i0; i < i1; i++) o.idx[i - i0] = this.idx[i] - v0;
    o.n = v1 - v0;
    o.m = i1 - i0;
    let j = 0;
    while (j + 2 < S.length && S[j + 2] <= i0) j += 2;
    if (S.length && S[j] <= i0) { o.sorts.push(0, S[j + 1]); j += 2; }
    for (; j < S.length && S[j] < i1; j += 2) if (S[j] > i0) o.sorts.push(S[j] - i0, S[j + 1]);
    return o;
  }
  room(v: number, i: number) {
    if (this.n + v > this.cap) {
      if (this.n + v > this.most) throw FULL;
      const c = (this.cap = Math.min(this.most, Math.max(this.cap * 2, this.n + v)));
      const f = <T extends Float32Array | Int8Array | Uint8Array>(a: T, s: number): T => {
        const b = new (a.constructor as new (n: number) => T)(c * s);
        b.set(a);
        return b;
      };
      this.pos = f(this.pos, 3); this.nor = f(this.nor, 4); this.uv = f(this.uv, 2); this.tint = f(this.tint, 4); this.dat = f(this.dat, 4);
      if (this.trim) { this.trim = f(this.trim, 4); this.win = f(this.win!, 4); this.win2 = f(this.win2!, 4); }
    }
    if (this.m + i > this.icap) {
      this.icap = Math.max(this.icap * 2, this.m + i);
      const b = new Uint32Array(this.icap);
      b.set(this.idx);
      this.idx = b;
    }
  }
}

/** `uses`: what of the index list is for the picture and for the maps of the sun; `faces`, `shade`: where each group of triangles that look the same way begins in it (Buf.sorted); `units`: UNIT numbers (facing.ts) for each block of a tile, each part of a house, or for all of it, the same for all meshes of a tile or a house. */
export interface HouseMesh extends MeshData { uses: number[]; faces: Uint32Array; shade: Uint32Array | null; units: Float32Array }

/** Rectangles in one plane, for the sun: along (tx, tz), at the distance d from the origin; each with its first vertex or -1. */
interface Plane { tx: number; tz: number; d: number; r: number[]; glazed: boolean }

const byte = (v: number) => (v < 0 ? 0 : v > 255 ? 255 : v + 0.5) | 0;

/** Collects the geometry of a tile in two meshes: opaque surfaces, and everything with windows in it; the panes of shops with joinery in a third. */
export class Sink {
  readonly solid: Buf;
  readonly glass: Buf;
  /** Panes of shops that one can look through: drawn twice, room and glass (material.ts). */
  private panes: Buf | null = null;
  /** Current material; set with `use`. */
  layer = 0;
  r = 255;
  g = 255;
  b = 255;
  wear = 0.3;
  seed = 0;
  /** Ground elevation at the building, for dirt near the pavement and light from the street. */
  ground = 0;
  /** Written where the height above the ground would be, or -1: what a board or a lens shines like (BOARD). */
  mark = -1;
  /** Out of reach of every eye in the street (SLIM): y more than SLIM.high over the pavement. */
  high(y: number): boolean { return SLIM.on && y - this.ground > SLIM.high; }
  /** Above the eyes but within reach (3 m to SLIM.high): curves may lose what is under SLIM.tolMid. */
  raised(y: number): boolean { return SLIM.on && y - this.ground > 3; }
  /** Sort of what is made next, -1: by its size. */
  private sort = -1;
  /** Moves the texture along the wall so that houses don't share the same pattern. */
  shift = 0;

  /** Walls of this house, for the sun. */
  private readonly planes = new Map<number, Plane>();
  private readonly sun: (typeof GRAIN)[number];

  /** `grain`: place in GRAIN. Without one there is nothing extra for the sun: far away, and for whoever only wants to know where the walls are. `most`: vertices, then it throws FULL. */
  constructor(cap = 60000, private readonly grain = 9, most = Infinity) {
    this.sun = GRAIN[grain] ?? GRAIN[2];
    this.solid = new Buf(cap, false, most);
    this.glass = new Buf(cap >> 2, true, most);
  }

  /** Everything that f makes is of this sort (SEEN, NEAR, CAST, SHADE). */
  only(sort: number, f: () => void) {
    const was = this.sort;
    if (was < 0) this.sort = sort;
    f();
    this.sort = was;
  }
  /** Sort of a surface with sides a and b. */
  private flatSort(a: number, b: number): number {
    if (this.sort >= 0) return this.sort;
    const d = a < b ? a : b;
    return d >= this.sun.cast ? CAST : d >= this.sun.near ? NEAR : SEEN;
  }
  /** Sort of a body with these three sides: its shadow is as wide as the smaller ones. */
  private bodySort(a: number, b: number, c: number): number {
    if (this.sort >= 0) return this.sort;
    const d = Math.min(a, b, c), e = a + b + c - d - Math.max(a, b, c);
    return d >= this.sun.cast && e >= this.sun.wide ? CAST : d >= this.sun.near ? NEAR : SEEN;
  }
  /** The same for a box on a wall. A ledge draws a line below it that is as wide as it stands out, however thin it is itself. */
  private boxSort(u: number, v: number, w: number): number {
    return this.sort < 0 && w >= this.sun.cast && u >= 0.4 && v >= 0.03 && this.grain < 2 ? CAST : this.bodySort(u, v, w);
  }

  use(m: Mat) {
    this.layer = m.layer;
    this.r = m.r;
    this.g = m.g;
    this.b = m.b;
    this.wear = m.wear;
  }

  private put(B: Buf, x: number, y: number, z: number, nx: number, ny: number, nz: number, u: number, v: number, ao: number) {
    const i = B.n++, i3 = i * 3, i4 = i * 4, i2 = i * 2, { pos, nor, uv, tint, dat } = B;
    pos[i3] = x; pos[i3 + 1] = y; pos[i3 + 2] = z;
    nor[i4] = nx * 127; nor[i4 + 1] = ny * 127; nor[i4 + 2] = nz * 127;
    uv[i2] = u; uv[i2 + 1] = v;
    tint[i4] = this.r; tint[i4 + 1] = this.g; tint[i4 + 2] = this.b; tint[i4 + 3] = byte(ao * 255);
    dat[i4] = this.layer; dat[i4 + 1] = this.seed; dat[i4 + 2] = this.mark < 0 ? byte((y - this.ground) * 10) : this.mark; dat[i4 + 3] = byte(this.wear * 255);
  }

  /** Four corners given clockwise as seen from outside (lower left first), written counter-clockwise: Babylon's front face here. */
  private two(B: Buf, a: number) {
    const I = B.idx;
    let m = B.m;
    I[m++] = a; I[m++] = a + 2; I[m++] = a + 1; I[m++] = a; I[m++] = a + 3; I[m++] = a + 2;
    B.m = m;
  }

  /** Rectangle facing outwards at depth w. */
  front(F: Frame, u0: number, u1: number, v0: number, v1: number, w = 0, ao0 = 1, ao1 = 1) {
    if (u1 - u0 < 1e-3 || v1 - v0 < 1e-3) return;
    const B = this.solid, nx = F.nx, nz = F.nz, s = this.shift;
    B.room(4, 6);
    B.sort(this.sort < 0 ? SEEN : this.sort);
    const a = B.n, x0 = F.x(u0, w), z0 = F.z(u0, w), x1 = F.x(u1, w), z1 = F.z(u1, w);
    if (this.sort < 0) this.plate(F, u0, u1, v0, v1, w, a);
    this.put(B, x0, v0, z0, nx, 0, nz, u0 + s, v0, ao0);
    this.put(B, x0, v1, z0, nx, 0, nz, u0 + s, v1, ao1);
    this.put(B, x1, v1, z1, nx, 0, nz, u1 + s, v1, ao1);
    this.put(B, x1, v0, z1, nx, 0, nz, u1 + s, v0, ao0);
    this.two(B, a);
  }

  /** Strip of wall whose upper edge is dirty or shaded by `ao` at the places `us`; the lower edge is clean. */
  stain(F: Frame, us: number[], ao: number[], v0: number, v1: number, w: number, ao0: number) {
    const n = us.length;
    if (n < 2 || v1 - v0 < 1e-3) return;
    const B = this.solid, nx = F.nx, nz = F.nz, s = this.shift;
    B.room(4 * (n - 1), 6 * (n - 1));
    B.sort(SEEN);
    const first = B.n;
    for (let i = 0; i + 1 < n; i++) {
      if (us[i + 1] - us[i] < 1e-3) continue;
      const a = B.n, x0 = F.x(us[i], w), z0 = F.z(us[i], w), x1 = F.x(us[i + 1], w), z1 = F.z(us[i + 1], w);
      this.put(B, x0, v0, z0, nx, 0, nz, us[i] + s, v0, ao0);
      this.put(B, x0, v1, z0, nx, 0, nz, us[i] + s, v1, ao[i]);
      this.put(B, x1, v1, z1, nx, 0, nz, us[i + 1] + s, v1, ao[i + 1]);
      this.put(B, x1, v0, z1, nx, 0, nz, us[i + 1] + s, v0, ao0);
      this.two(B, a);
    }
    // for the sun it is one piece
    if (B.n > first && this.sort < 0) this.plate(F, us[0], us[n - 1], v0, v1, w);
  }

  /** Same, with a slanted lower or upper edge. */
  frontSlant(F: Frame, u0: number, u1: number, v00: number, v01: number, v10: number, v11: number, w = 0, ao = 1) {
    const B = this.solid, nx = F.nx, nz = F.nz, s = this.shift;
    B.room(4, 6);
    B.sort(this.sort < 0 ? CAST : this.sort);
    const a = B.n, x0 = F.x(u0, w), z0 = F.z(u0, w), x1 = F.x(u1, w), z1 = F.z(u1, w);
    this.put(B, x0, v00, z0, nx, 0, nz, u0 + s, v00, ao);
    this.put(B, x0, v01, z0, nx, 0, nz, u0 + s, v01, ao);
    this.put(B, x1, v11, z1, nx, 0, nz, u1 + s, v11, ao);
    this.put(B, x1, v10, z1, nx, 0, nz, u1 + s, v10, ao);
    this.two(B, a);
  }

  /** Rectangle facing outwards with explicit texture coordinates (atlases). */
  decal(F: Frame, u0: number, u1: number, v0: number, v1: number, w: number, s0: number, t0: number, s1: number, t1: number, ao = 1) {
    if (u1 - u0 < 1e-3 || v1 - v0 < 1e-3) return;
    const B = this.solid, nx = F.nx, nz = F.nz;
    B.room(4, 6);
    B.sort(this.sort < 0 ? SEEN : this.sort);
    const a = B.n, x0 = F.x(u0, w), z0 = F.z(u0, w), x1 = F.x(u1, w), z1 = F.z(u1, w);
    if (this.sort < 0) this.plate(F, u0, u1, v0, v1, w, a);
    this.put(B, x0, v0, z0, nx, 0, nz, s0, t0, ao);
    this.put(B, x0, v1, z0, nx, 0, nz, s0, t1, ao);
    this.put(B, x1, v1, z1, nx, 0, nz, s1, t1, ao);
    this.put(B, x1, v0, z1, nx, 0, nz, s1, t0, ao);
    this.two(B, a);
  }

  /** Horizontal rectangle, facing up or down. */
  flat(F: Frame, u0: number, u1: number, w0: number, w1: number, v: number, up: boolean, ao = 1) {
    if (u1 - u0 < 1e-3 || w1 - w0 < 1e-3) return;
    const B = this.solid, ny = up ? 1 : -1;
    B.room(4, 6);
    B.sort(up ? this.flatSort(u1 - u0, w1 - w0) : SEEN);
    const a = B.n;
    const p = (u: number, w: number) => this.put(B, F.x(u, w), v, F.z(u, w), 0, ny, 0, u + this.shift, w, ao);
    if (up) { p(u0, w1); p(u0, w0); p(u1, w0); p(u1, w1); } else { p(u0, w0); p(u0, w1); p(u1, w1); p(u1, w0); }
    this.two(B, a);
  }

  /** Rectangle across the wall at u, facing along +T (dir 1) or -T (dir -1). */
  cross(F: Frame, u: number, v0: number, v1: number, w0: number, w1: number, dir: number, aoIn = 1, aoOut = 1) {
    if (v1 - v0 < 1e-3 || w1 - w0 < 1e-3) return;
    const B = this.solid, nx = F.tx * dir, nz = F.tz * dir;
    B.room(4, 6);
    B.sort(this.flatSort(v1 - v0, w1 - w0));
    const a = B.n;
    const p = (w: number, v: number, ao: number) => this.put(B, F.x(u, w), v, F.z(u, w), nx, 0, nz, w * -dir, v, ao);
    if (dir > 0) { p(w1, v0, aoOut); p(w1, v1, aoOut); p(w0, v1, aoIn); p(w0, v0, aoIn); }
    else { p(w0, v0, aoIn); p(w0, v1, aoIn); p(w1, v1, aoOut); p(w1, v0, aoOut); }
    this.two(B, a);
  }

  box(F: Frame, u0: number, u1: number, v0: number, v1: number, w0: number, w1: number, faces = F_FRONT | F_TOP | F_BOTTOM | F_LEFT | F_RIGHT, ao = 1) {
    if (u1 - u0 < 1e-3 || v1 - v0 < 1e-3 || w1 - w0 < 1e-3) return;
    const was = this.sort;
    this.sort = this.boxSort(u1 - u0, v1 - v0, w1 - w0);
    if (faces & F_FRONT) this.front(F, u0, u1, v0, v1, w1, ao, ao);
    if (faces & F_TOP) this.flat(F, u0, u1, w0, w1, v1, true, ao);
    if (faces & F_BOTTOM) this.flat(F, u0, u1, w0, w1, v0, false, ao * 0.75);
    if (faces & F_LEFT) this.cross(F, u0, v0, v1, w0, w1, -1, ao * 0.85, ao);
    if (faces & F_RIGHT) this.cross(F, u1, v0, v1, w0, w1, 1, ao * 0.85, ao);
    if (faces & F_BACK) {
      const B = this.solid;
      B.room(4, 6);
      B.sort(this.sort);
      const a = B.n, nx = -F.nx, nz = -F.nz;
      const p = (u: number, v: number) => this.put(B, F.x(u, w0), v, F.z(u, w0), nx, 0, nz, -u, v, ao);
      p(u1, v0); p(u1, v1); p(u0, v1); p(u0, v0);
      this.two(B, a);
    }
    this.sort = was;
  }

  /** Any planar quad; corners clockwise as seen from outside, the normal follows from them. Texture: planar in metres. */
  quad(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, x2: number, y2: number, z2: number, x3: number, y3: number, z3: number, ao0 = 1, ao1 = ao0) {
    let nx = (y1 - y0) * (z2 - z0) - (z1 - z0) * (y2 - y0), ny = (z1 - z0) * (x2 - x0) - (x1 - x0) * (z2 - z0), nz = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    let l = Math.hypot(nx, ny, nz);
    if (l < 1e-9) {
      nx = (y2 - y0) * (z3 - z0) - (z2 - z0) * (y3 - y0); ny = (z2 - z0) * (x3 - x0) - (x2 - x0) * (z3 - z0); nz = (x2 - x0) * (y3 - y0) - (y2 - y0) * (x3 - x0);
      l = Math.hypot(nx, ny, nz);
      if (l < 1e-9) return;
    }
    nx /= l; ny /= l; nz /= l;
    const B = this.solid;
    B.room(4, 6);
    B.sort(ny < DOWN ? SEEN : this.sort >= 0 ? this.sort : this.flatSort(Math.max(Math.hypot(x1 - x0, y1 - y0, z1 - z0), Math.hypot(x2 - x3, y2 - y3, z2 - z3)), Math.max(Math.hypot(x3 - x0, y3 - y0, z3 - z0), Math.hypot(x2 - x1, y2 - y1, z2 - z1))));
    const a = B.n;
    // tangent: horizontal direction in the plane, as the shader reconstructs it
    let tx = -nz, tz = nx;
    const tl = Math.hypot(tx, tz);
    if (tl < 0.02) { tx = 1; tz = 0; } else { tx /= tl; tz /= tl; }
    const bx = -tz * ny, by = tz * nx - tx * nz, bz = tx * ny;
    const p = (x: number, y: number, z: number, ao: number) => this.put(B, x, y, z, nx, ny, nz, x * tx + z * tz + this.shift, x * bx + y * by + z * bz, ao);
    p(x0, y0, z0, ao0); p(x1, y1, z1, ao1); p(x2, y2, z2, ao1); p(x3, y3, z3, ao0);
    this.two(B, a);
  }

  tri(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, x2: number, y2: number, z2: number, ao = 1) {
    const B = this.solid, m = B.m;
    this.quad(x0, y0, z0, x1, y1, z1, x2, y2, z2, x2, y2, z2, ao);
    if (B.m > m) { B.m -= 3; B.n--; }
  }

  /** Horizontal polygon given by triangles over points (x, z), facing up or down. */
  cap(pts: ArrayLike<number>, tris: ArrayLike<number>, y: number, up = true, ao = 1) {
    const B = this.solid, n = pts.length / 2;
    B.room(n, tris.length);
    B.sort(up ? (this.sort < 0 ? CAST : this.sort) : SEEN);
    const a = B.n;
    for (let i = 0; i < n; i++) this.put(B, pts[i * 2], y, pts[i * 2 + 1], 0, up ? 1 : -1, 0, pts[i * 2] + this.shift, pts[i * 2 + 1], ao);
    for (let t = 0; t < tris.length; t += 3) {
      let i = tris[t], j = tris[t + 1], k = tris[t + 2];
      const c = (pts[j * 2] - pts[i * 2]) * (pts[k * 2 + 1] - pts[i * 2 + 1]) - (pts[j * 2 + 1] - pts[i * 2 + 1]) * (pts[k * 2] - pts[i * 2]);
      // seen from above with x right and z up, front faces run counter-clockwise
      if (c > 0 !== up) { const q = j; j = k; k = q; }
      B.idx[B.m++] = a + i; B.idx[B.m++] = a + j; B.idx[B.m++] = a + k;
    }
  }

  /**
   * Extrudes a profile along a path of (x, z) points that has the outside on its right.
   * profile: pairs (distance outwards, height above y), from the bottom of the moulding to its top.
   */
  sweep(path: number[], closed: boolean, y: number, profile: readonly number[], caps = true, ao = 1, atlas?: { t0: number; t1: number; per: number }) {
    const n = path.length / 2, segs = closed ? n : n - 1, np = profile.length / 2;
    if (segs < 1) return;
    const mx: number[] = [], mz: number[] = [];
    for (let i = 0; i < n; i++) {
      const p = i > 0 ? i - 1 : closed ? n - 1 : -1, q = i < n - 1 ? i + 1 : closed ? 0 : -1;
      let ax = 0, az = 0, bx = 0, bz = 0;
      if (p >= 0) { const l = Math.hypot(path[i * 2] - path[p * 2], path[i * 2 + 1] - path[p * 2 + 1]) || 1; ax = (path[i * 2 + 1] - path[p * 2 + 1]) / l; az = -(path[i * 2] - path[p * 2]) / l; }
      if (q >= 0) { const l = Math.hypot(path[q * 2] - path[i * 2], path[q * 2 + 1] - path[i * 2 + 1]) || 1; bx = (path[q * 2 + 1] - path[i * 2 + 1]) / l; bz = -(path[q * 2] - path[i * 2]) / l; }
      if (p < 0) { mx.push(bx); mz.push(bz); } else if (q < 0) { mx.push(ax); mz.push(az); } else {
        const d = Math.max(0.35, 1 + ax * bx + az * bz);
        mx.push((ax + bx) / d); mz.push((az + bz) / d);
      }
    }
    const B = this.solid;
    // normals of the profile in its own plane; a gentle bend is round, a sharp one keeps its edge
    const no: number[] = [], ny: number[] = [];
    for (let k = 0; k < np - 1; k++) { const dd = profile[k * 2 + 2] - profile[k * 2], dh = profile[k * 2 + 3] - profile[k * 2 + 1], pl = Math.hypot(dd, dh) || 1; no.push(dh / pl); ny.push(-dd / pl); }
    const soft = (k: number, j: number): [number, number] => {
      if (j < 0 || j > np - 2 || no[k] * no[j] + ny[k] * ny[j] < 0.72) return [no[k], ny[k]];
      const a = no[k] + no[j], b = ny[k] + ny[j], l = Math.hypot(a, b) || 1;
      return [a / l, b / l];
    };
    // what it throws a shadow with
    let d0 = Infinity, d1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let k = 0; k < np; k++) { if (k < np - 1) { d0 = Math.min(d0, profile[k * 2]); d1 = Math.max(d1, profile[k * 2]); } y0 = Math.min(y0, profile[k * 2 + 1]); y1 = Math.max(y1, profile[k * 2 + 1]); }
    const paint = np === 2 && this.sort < 0 && d1 < 0.03, mine = np > 2 ? this.bodySort(Math.max(this.sun.wide, y1 - y0), d1 - d0, 1) : paint ? SEEN : this.flatSort(1, y1 - y0), few = this.sort < 0 && np > 2 && mine > SEEN ? gist(profile, Math.max(this.sun.off, Math.min(0.02, 0.15 * Math.min(d1 - d0, y1 - y0)))) : null, base: number[] = [];
    let along = this.shift;
    for (let s = 0; s < segs; s++) {
      const i = s, j = (s + 1) % n;
      const x0 = path[i * 2], z0 = path[i * 2 + 1], x1 = path[j * 2], z1 = path[j * 2 + 1];
      const l = Math.hypot(x1 - x0, z1 - z0);
      if (l < 1e-4) continue;
      const nx = (z1 - z0) / l, nz = -(x1 - x0) / l, tx = (x1 - x0) / l, tz = (z1 - z0) / l;
      let v = 0;
      for (let k = 0; k < np - 1; k++) {
        const d0 = profile[k * 2], h0 = profile[k * 2 + 1], d1 = profile[k * 2 + 2], h1 = profile[k * 2 + 3];
        const pl = Math.hypot(d1 - d0, h1 - h0);
        if (pl < 1e-5) { base[k] = -1; continue; }
        const [oa, ya] = soft(k, k - 1), [ob, yb] = soft(k, k + 1);
        B.room(4, 6);
        B.sort(few ? SEEN : mine);
        const a = (base[k] = B.n);
        const e = (ex: number, ez: number, m: number, d: number, h: number, u: number, vv: number, o: number, no: number, ny: number) => {
          const px = ex + mx[m] * d, pz = ez + mz[m] * d;
          const uu = along + u + (px - ex) * tx + (pz - ez) * tz;
          if (atlas) this.put(B, px, y + h, pz, nx * no, ny, nz * no, uu / atlas.per, atlas.t0 + (atlas.t1 - atlas.t0) * ((h - profile[1]) / (profile[np * 2 - 1] - profile[1])), o);
          else this.put(B, px, y + h, pz, nx * no, ny, nz * no, uu, vv, o);
        };
        const o = ny[k] < -0.5 ? ao * 0.7 : ao, o0 = o * (d0 < d1 ? 0.85 : 1);
        e(x0, z0, i, d0, h0, 0, v, o0, oa, ya); e(x0, z0, i, d1, h1, 0, v + pl, o, ob, yb); e(x1, z1, j, d1, h1, l, v + pl, o, ob, yb); e(x1, z1, j, d0, h0, l, v, o0, oa, ya);
        this.two(B, a);
        // paint on a wall, or all the wall there is
        if (paint && d0 === d1) this.plate(Frame.between(x0, z0, x1, z1), 0, l, y + h0, y + h1, d0, a);
        v += pl;
      }
      if (few) {
        B.room(0, few.length * 6);
        B.sort(shadeOf(mine));
        for (let e = 0; e + 1 < few.length; e++) {
          let p = few[e], q = few[e + 1] - 1;
          while (p < q && base[p] < 0) p++;
          while (q > p && base[q] < 0) q--;
          const a = base[p], b = base[q], I = B.idx, dd = profile[few[e + 1] * 2] - profile[few[e] * 2], dh = profile[few[e + 1] * 2 + 1] - profile[few[e] * 2 + 1];
          if (a < 0 || b < 0 || -dd < DOWN * Math.hypot(dd, dh)) continue;
          I[B.m++] = a; I[B.m++] = b + 2; I[B.m++] = b + 1; I[B.m++] = a; I[B.m++] = a + 3; I[B.m++] = b + 2;
        }
      }
      along += l;
    }
    if (caps && !closed) {
      const was = this.sort;
      for (const e of [0, n - 1]) {
        const x = path[e * 2], z = path[e * 2 + 1], ex = mx[e], ez = mz[e], f = e === 0;
        // fan from the inner bottom corner
        const y0 = y + profile[1], fan = (at: number[]) => {
          for (let i = 0; i + 1 < at.length; i++) {
            const k = at[i] * 2, j = at[i + 1] * 2, ax = x + ex * profile[k], az = z + ez * profile[k], ay = y + profile[k + 1], bx = x + ex * profile[j], bz = z + ez * profile[j], by = y + profile[j + 1];
            if (f) this.tri(x, y0, z, bx, by, bz, ax, ay, az, ao);
            else this.tri(x, y0, z, ax, ay, az, bx, by, bz, ao);
          }
        };
        this.sort = few ? SEEN : mine;
        fan(Array.from({ length: np }, (_, i) => i));
        if (few) { this.sort = shadeOf(mine); fan(few); }
      }
      this.sort = was;
    }
  }

  /** Vertical round shaft with n sides. */
  shaft(x: number, z: number, r0: number, r1: number, y0: number, y1: number, n: number, top = false, ao = 1) {
    const B = this.solid;
    B.room((n + 1) * 2 + n, n * 12 + (n - 2) * 3);
    B.sort(n > 6 && this.sort < 0 ? SEEN : this.bodySort(r0 * 2, r0 * 2, y1 - y0));
    const a = B.n;
    for (let k = 0; k <= n; k++) {
      const t = (k / n) * Math.PI * 2, c = Math.cos(t), s = Math.sin(t);
      this.put(B, x + c * r0, y0, z + s * r0, c, 0, s, t * r0, y0, ao);
      this.put(B, x + c * r1, y1, z + s * r1, c, 0, s, t * r0, y1, ao);
    }
    for (let k = 0; k < n; k++) {
      const i = a + k * 2, I = B.idx;
      I[B.m++] = i; I[B.m++] = i + 3; I[B.m++] = i + 1; I[B.m++] = i; I[B.m++] = i + 2; I[B.m++] = i + 3;
    }
    if (top) {
      const c0 = B.n;
      for (let k = 0; k < n; k++) { const t = (k / n) * Math.PI * 2; this.put(B, x + Math.cos(t) * r1, y1, z + Math.sin(t) * r1, 0, 1, 0, Math.cos(t) * r1, Math.sin(t) * r1, ao); }
      for (let k = 1; k < n - 1; k++) { const I = B.idx; I[B.m++] = c0; I[B.m++] = c0 + k; I[B.m++] = c0 + k + 1; }
    }
    if (n > 6 && this.sort < 0) this.staves(a, a + 1, n, Math.max(r0, r1), this.bodySort(r0 * 2, r0 * 2, y1 - y0));
  }

  /** A turned body for the sun: a few flat sides between two rings of n + 1 vertices each, every second one from a and from b. */
  private staves(a: number, b: number, n: number, r: number, sort: number) {
    if (sort === SEEN) return;
    const B = this.solid, off = Math.max(this.sun.off, r * 0.12), m = Math.min(n, Math.max(3, Math.ceil(Math.PI / Math.acos(1 - Math.min(1, off / Math.max(r, off)))))), I = B.idx;
    B.sort(shadeOf(sort));
    for (let k = 0; k < m; k++) {
      const i = Math.round((k * n) / m) * 2, j = Math.round(((k + 1) * n) / m) * 2;
      I[B.m++] = a + i; I[B.m++] = b + j; I[B.m++] = b + i; I[B.m++] = a + i; I[B.m++] = a + j; I[B.m++] = b + j;
    }
  }

  /**
   * Turned post: profile of (radius, height) pairs from bottom to top, n sides. `from`, `span`: only this arc of the turn (radians, from +x towards +z),
   * for a post standing in a corner whose walls hide the rest.
   */
  lathe(x: number, z: number, y: number, profile: readonly number[], n: number, ao = 1, from = 0, span = Math.PI * 2) {
    const B = this.solid, np = profile.length / 2;
    B.room(np * 2 * (n + 1), (np - 1) * n * 12);
    let R = 0;
    for (let k = 0; k < np; k++) R = Math.max(R, profile[k * 2]);
    const mine = this.bodySort(R * 2, R * 2, profile[np * 2 - 1] - profile[1]), few = this.sort < 0 && mine > SEEN && n > 4 ? gist(profile, Math.max(this.sun.off, R * 0.35)) : null, base: number[] = [];
    B.sort(few ? SEEN : mine);
    const nr: number[] = [], ny: number[] = [];
    for (let k = 0; k < np - 1; k++) { const dr = profile[k * 2 + 2] - profile[k * 2], dh = profile[k * 2 + 3] - profile[k * 2 + 1], l = Math.hypot(dr, dh) || 1; nr.push(dh / l); ny.push(-dr / l); }
    const soft = (k: number, j: number): [number, number] => {
      if (j < 0 || j > np - 2 || nr[k] * nr[j] + ny[k] * ny[j] < 0.5) return [nr[k], ny[k]];
      const a = nr[k] + nr[j], b = ny[k] + ny[j], l = Math.hypot(a, b) || 1;
      return [a / l, b / l];
    };
    for (let k = 0; k < np - 1; k++) {
      const r0 = profile[k * 2], h0 = profile[k * 2 + 1], r1 = profile[k * 2 + 2], h1 = profile[k * 2 + 3];
      if (Math.hypot(r1 - r0, h1 - h0) < 1e-5) { base[k] = -1; continue; }
      const [a0, b0] = soft(k, k - 1), [a1, b1] = soft(k, k + 1), a = (base[k] = B.n), o = ny[k] < -0.5 ? ao * 0.75 : ao;
      for (let i = 0; i <= n; i++) {
        const t = from + (i / n) * span, c = Math.cos(t), s = Math.sin(t), u = t * Math.max(r0, r1);
        this.put(B, x + c * r0, y + h0, z + s * r0, c * a0, b0, s * a0, u, y + h0, r0 < r1 ? o * 0.85 : o);
        this.put(B, x + c * r1, y + h1, z + s * r1, c * a1, b1, s * a1, u, y + h1, o);
      }
      const I = B.idx;
      for (let i = 0; i < n; i++) { const q = a + i * 2; I[B.m++] = q; I[B.m++] = q + 3; I[B.m++] = q + 1; I[B.m++] = q; I[B.m++] = q + 2; I[B.m++] = q + 3; }
    }
    if (few) for (let e = 0; e + 1 < few.length; e++) {
      let p = few[e], q = few[e + 1] - 1;
      while (p < q && base[p] < 0) p++;
      while (q > p && base[q] < 0) q--;
      if (base[p] >= 0 && base[q] >= 0) this.staves(base[p], base[q] + 1, n, Math.max(profile[few[e] * 2], profile[few[e + 1] * 2]), mine);
    }
  }

  /** Box on the wall whose front edges are taken off by b: they catch the light. */
  bevel(F: Frame, u0: number, u1: number, v0: number, v1: number, w0: number, w1: number, b = 0.004, faces = F_FRONT | F_TOP | F_BOTTOM | F_LEFT | F_RIGHT, ao = 1) {
    // out of reach: a bevel of a few millimetres is a plain edge, and the top of a small ledge is seen by nobody
    if (b <= 0.006 && this.high(v0)) { this.box(F, u0, u1, v0, v1, w0, w1, w1 - w0 <= 0.06 ? faces & ~F_TOP : faces, ao); return; }
    if (u1 - u0 < 2.2 * b || v1 - v0 < 2.2 * b || w1 - w0 < 1.2 * b) { this.box(F, u0, u1, v0, v1, w0, w1, faces, ao); return; }
    const L = faces & F_LEFT ? b : 0, R = faces & F_RIGHT ? b : 0, T = faces & F_TOP ? b : 0, D = faces & F_BOTTOM ? b : 0, w = w1 - b;
    const was = this.sort, mine = this.boxSort(u1 - u0, v1 - v0, w1 - w0), edge = (f: () => void) => { this.sort = SEEN; f(); this.sort = mine; };
    this.sort = mine;
    this.front(F, u0 + L, u1 - R, v0 + D, v1 - T, w1, ao, ao);
    const X = (u: number, d: number) => F.x(u, d), Z = (u: number, d: number) => F.z(u, d);
    if (T) { edge(() => this.quad(X(u0 + L, w1), v1 - T, Z(u0 + L, w1), X(u0, w), v1, Z(u0, w), X(u1, w), v1, Z(u1, w), X(u1 - R, w1), v1 - T, Z(u1 - R, w1), ao)); this.flat(F, u0, u1, w0, w, v1, true, ao); }
    if (D) { edge(() => this.quad(X(u0, w), v0, Z(u0, w), X(u0 + L, w1), v0 + D, Z(u0 + L, w1), X(u1 - R, w1), v0 + D, Z(u1 - R, w1), X(u1, w), v0, Z(u1, w), ao * 0.8)); this.flat(F, u0, u1, w0, w, v0, false, ao * 0.7); }
    if (L) { edge(() => this.quad(X(u0, w), v0, Z(u0, w), X(u0, w), v1, Z(u0, w), X(u0 + L, w1), v1 - T, Z(u0 + L, w1), X(u0 + L, w1), v0 + D, Z(u0 + L, w1), ao)); this.cross(F, u0, v0, v1, w0, w, -1, ao * 0.75, ao); }
    if (R) { edge(() => this.quad(X(u1 - R, w1), v0 + D, Z(u1 - R, w1), X(u1 - R, w1), v1 - T, Z(u1 - R, w1), X(u1, w), v1, Z(u1, w), X(u1, w), v0, Z(u1, w), ao)); this.cross(F, u1, v0, v1, w0, w, 1, ao * 0.75, ao); }
    this.sort = was;
  }

  /**
   * A profile pulled along a straight line in space: handrails, bargeboards, pipes. (sx, sz): horizontal unit vector to the profile's right when looking
   * from the first point to the second; profile: closed loop of (right, up) pairs, counter-clockwise as seen by that look, square to the line when `square`.
   */
  pull(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, sx: number, sz: number, profile: readonly number[], round = false, square = false, caps = true, ao = 1) {
    const B = this.solid, n = profile.length / 2, dx = x1 - x0, dy = y1 - y0, dz = z1 - z0, l = Math.hypot(dx, dy, dz), h = Math.hypot(dx, dz);
    if (l < 1e-4) return;
    // what "up" means for the profile: straight up, or square to the line
    let ux = 0, uy = 1, uz = 0;
    if (square || h < 1e-3) { ux = (sz * dy) / l; uy = (sx * dz - sz * dx) / l; uz = (-sx * dy) / l; if (uy < 0 || (h < 1e-3 && dy < 0)) { ux = -ux; uy = -uy; uz = -uz; } }
    const P = (i: number, e: number): [number, number, number] => { const a = profile[(i % n) * 2], b = profile[(i % n) * 2 + 1]; return [(e ? x1 : x0) + sx * a + ux * b, (e ? y1 : y0) + uy * b, (e ? z1 : z0) + sz * a + uz * b]; };
    const nx: number[] = [], nr: number[] = [];
    for (let i = 0; i < n; i++) { const j = (i + 1) % n, a = profile[j * 2] - profile[i * 2], b = profile[j * 2 + 1] - profile[i * 2 + 1], m = Math.hypot(a, b) || 1; nx.push(b / m); nr.push(-a / m); }
    // square to the line, for the light
    const vx = (sz * dy) / l, vy = (sx * dz - sz * dx) / l, vz = (-sx * dy) / l, vs = vy < 0 ? -1 : 1;
    let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity;
    for (let i = 0; i < n; i++) { a0 = Math.min(a0, profile[i * 2]); a1 = Math.max(a1, profile[i * 2]); b0 = Math.min(b0, profile[i * 2 + 1]); b1 = Math.max(b1, profile[i * 2 + 1]); }
    const was = this.sort, mine = this.bodySort(a1 - a0, b1 - b0, l), simple = was < 0 && n > 5 && mine > SEEN, base: number[] = [];
    let along = 0, turned = false;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n, p = (i + n - 1) % n, m = Math.hypot(profile[j * 2] - profile[i * 2], profile[j * 2 + 1] - profile[i * 2 + 1]);
      if (m < 1e-5) { base[i] = -1; continue; }
      const mix = (a: number, b: number): [number, number] => { if (!round || nx[a] * nx[b] + nr[a] * nr[b] < 0.3) return [nx[a], nr[a]]; const q = nx[a] + nx[b], r = nr[a] + nr[b], k = Math.hypot(q, r) || 1; return [q / k, r / k]; };
      const n0 = mix(i, p), n1 = mix(i, j), a = (base[i] = B.n), A = P(i, 0), C = P(i, 1), D = P(j, 1), E = P(j, 0);
      B.room(4, 6);
      B.sort(simple ? SEEN : mine);
      const e = (q: [number, number, number], k: [number, number], u: number, v: number) => this.put(B, q[0], q[1], q[2], sx * k[0] + vx * vs * k[1], vy * vs * k[1], sz * k[0] + vz * vs * k[1], u, v, k[1] < -0.5 ? ao * 0.75 : ao);
      e(A, n0, 0, along); e(E, n1, 0, along + m); e(D, n1, l, along + m); e(C, n0, l, along);
      along += m;
      // which way round depends on how the caller's vectors lie: ask the triangle
      const ex = E[0] - A[0], ey = E[1] - A[1], ez = E[2] - A[2], fx = D[0] - A[0], fy = D[1] - A[1], fz = D[2] - A[2];
      const cx = ey * fz - ez * fy, cy = ez * fx - ex * fz, cz = ex * fy - ey * fx, o = cx * B.nor[a * 4] + cy * B.nor[a * 4 + 1] + cz * B.nor[a * 4 + 2], I = B.idx;
      turned = o > 0;
      if (o > 0) { I[B.m++] = a; I[B.m++] = a + 2; I[B.m++] = a + 1; I[B.m++] = a; I[B.m++] = a + 3; I[B.m++] = a + 2; }
      else { I[B.m++] = a; I[B.m++] = a + 1; I[B.m++] = a + 2; I[B.m++] = a; I[B.m++] = a + 2; I[B.m++] = a + 3; }
    }
    if (simple) {
      // the loop in two halves, from its first point to the one farthest from it and back
      let far = 1;
      for (let i = 1; i < n; i++) if (Math.hypot(profile[i * 2] - profile[0], profile[i * 2 + 1] - profile[1]) > Math.hypot(profile[far * 2] - profile[0], profile[far * 2 + 1] - profile[1])) far = i;
      const few = [...gist(profile.slice(0, far * 2 + 2), this.sun.off), ...gist([...profile.slice(far * 2), profile[0], profile[1]], this.sun.off).slice(1).map((i) => i + far)], I = B.idx;
      B.room(0, few.length * 6);
      B.sort(shadeOf(mine));
      for (let e = 0; e + 1 < few.length; e++) {
        const a = base[few[e]], b = base[few[e + 1] - 1], J = B.idx === I ? I : B.idx;
        if (!(a >= 0 && b >= 0)) continue;
        if (turned) { J[B.m++] = a; J[B.m++] = b + 2; J[B.m++] = b + 1; J[B.m++] = a; J[B.m++] = a + 3; J[B.m++] = b + 2; }
        else { J[B.m++] = a; J[B.m++] = b + 1; J[B.m++] = b + 2; J[B.m++] = a; J[B.m++] = b + 2; J[B.m++] = a + 3; }
      }
    }
    if (!caps) return;
    this.sort = simple ? SEEN : mine;
    for (const e of [0, 1]) for (let i = 1; i + 1 < n; i++) {
      const A = P(0, e), C = P(i, e), D = P(i + 1, e), s = e ? 1 : -1;
      const c = ((C[1] - A[1]) * (D[2] - A[2]) - (C[2] - A[2]) * (D[1] - A[1])) * dx + ((C[2] - A[2]) * (D[0] - A[0]) - (C[0] - A[0]) * (D[2] - A[2])) * dy + ((C[0] - A[0]) * (D[1] - A[1]) - (C[1] - A[1]) * (D[0] - A[0])) * dz;
      if (c * s > 0) this.tri(...A, ...C, ...D, ao); else this.tri(...A, ...D, ...C, ao);
    }
    this.sort = was;
  }

  /** Straight bar of square section between two points. */
  bar(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, t: number) {
    const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0, l = Math.hypot(dx, dy, dz);
    if (l < 1e-4) return;
    const h = Math.hypot(dx, dz);
    let ax: number, az: number;
    if (h < 1e-4) { ax = 1; az = 0; } else { ax = dz / h; az = -dx / h; }
    // a: horizontal, b: across both
    const bx = (dy * az) / l, by = (dz * ax - dx * az) / l, bz = (-dy * ax) / l;
    const k = t / 2;
    const c = [[1, 1], [1, -1], [-1, -1], [-1, 1]], was = this.sort;
    this.sort = this.bodySort(t, t, l);
    for (let i = 0; i < 4; i++) {
      const p = c[i], q = c[(i + 1) % 4];
      const px = (ax * p[0] + bx * p[1]) * k, py = by * p[1] * k, pz = (az * p[0] + bz * p[1]) * k;
      const qx = (ax * q[0] + bx * q[1]) * k, qy = by * q[1] * k, qz = (az * q[0] + bz * q[1]) * k;
      this.quad(x0 + px, y0 + py, z0 + pz, x1 + px, y1 + py, z1 + pz, x1 + qx, y1 + qy, z1 + qz, x0 + qx, y0 + qy, z0 + qz);
    }
    this.sort = was;
  }

  /** Part of a wall with windows drawn by the shader; (ou, ov) is the lower left corner of cell 0, 0; ku and kv stretch the pattern. */
  window(F: Frame, s: WinSpec, u0: number, u1: number, v0: number, v1: number, w: number, ou: number, ov: number, ao0 = 1, ao1 = 1, ku = 1, kv = 1) {
    if (u1 - u0 < 1e-3 || v1 - v0 < 1e-3) return;
    const own = s.turn !== undefined, B = own ? (this.panes ??= new Buf(256, true)) : this.glass, nx = F.nx, nz = F.nz;
    B.room(4, 6);
    B.sort(SEEN);
    const a = B.n, x0 = F.x(u0, w), z0 = F.z(u0, w), x1 = F.x(u1, w), z1 = F.z(u1, w);
    if (this.sort < 0 && !own) this.plate(F, u0, u1, v0, v1, w, -1, true);
    this.put(B, x0, v0, z0, nx, 0, nz, (u0 - ou) * ku, (v0 - ov) * kv, ao0);
    this.put(B, x0, v1, z0, nx, 0, nz, (u0 - ou) * ku, (v1 - ov) * kv, ao1);
    this.put(B, x1, v1, z1, nx, 0, nz, (u1 - ou) * ku, (v1 - ov) * kv, ao1);
    this.put(B, x1, v0, z1, nx, 0, nz, (u1 - ou) * ku, (v0 - ov) * kv, ao0);
    for (let k = 0; k < 4; k++) {
      const i = (a + k) * 4;
      B.dat[i + 1] = s.seed; B.dat[i + 3] = s.kind;
      if (own) B.dat[i] = byte(128 + (s.turn! / (Math.PI / 2)) * 127);
      B.trim![i] = s.trim[0]; B.trim![i + 1] = s.trim[1]; B.trim![i + 2] = s.trim[2]; B.trim![i + 3] = own ? byte(s.deep! * 50) : s.sash;
      B.win![i] = byte(s.cw * 20); B.win![i + 1] = byte(s.ch * 40); B.win![i + 2] = byte(s.ww * 40); B.win![i + 3] = byte(s.wh * 40);
      B.win2![i] = byte(s.sill * 40); B.win2![i + 1] = byte(s.casing * 200); B.win2![i + 2] = byte(s.reveal * 200); B.win2![i + 3] = s.use;
    }
    this.two(B, a);
  }

  /**
   * Light from a shop on what is before it, added to the picture where somebody may come near. `p`: four corners clockwise as seen from outside; `uv`: where they lie,
   * in metres from the middle of the shop or board; `seed`, `mark`: whose light; `size`: width and lower and upper edge of what shines; `strength`: SPILL.near alone,
   * one for all corners or one each (it runs smoothly between them). What it falls on has the colour now in use.
   */
  spill(kind: number, p: readonly number[], uv: readonly number[], seed: number, mark: number, size: readonly number[], strength: number | readonly number[] = 1) {
    if (this.grain > 1) return;
    const B = (this.panes ??= new Buf(256, true)), a = B.n;
    B.room(4, 6);
    B.sort(SEEN);
    for (let k = 0; k < 4; k++) {
      this.put(B, p[k * 3], p[k * 3 + 1], p[k * 3 + 2], 0, 1, 0, uv[k * 2], uv[k * 2 + 1], typeof strength === "number" ? strength : strength[k]);
      const i = (a + k) * 4;
      B.dat[i] = kind; B.dat[i + 1] = seed; B.dat[i + 2] = mark; B.dat[i + 3] = 0;
      B.win![i] = byte(size[0] * 10); B.win![i + 1] = byte(size[1] * 40); B.win![i + 2] = byte(size[2] * 40);
      B.win2![i + 3] = USE.spill;
    }
    this.two(B, a);
  }

  /**
   * Light from the window `s` on what is right beside its glass, colour `on`: `p` as for spill, `uv` where they lie in the pattern of the window (as in `window`, with the same colour in
   * use), so that they know which window it is and whether anybody is in.
   */
  glow(s: WinSpec, on: Mat, p: readonly number[], uv: readonly number[]) {
    if (this.grain > 1) return;
    const a = this.panes?.n ?? 0;
    this.spill(SPILL.home, p, uv, s.seed, s.use, [s.cw * 2, s.ch, 0]);
    const B = this.panes!;
    for (let i = a * 4; i < B.n * 4; i += 4) {
      B.trim![i] = s.trim[0]; B.trim![i + 1] = s.trim[1]; B.trim![i + 2] = s.trim[2]; B.trim![i + 3] = s.sash;
      B.win2![i] = on.r; B.win2![i + 1] = on.g; B.win2![i + 2] = on.b;
    }
  }

  // ------------------------------------------------------------------------------------------------ for the sun

  /** Rectangle in a wall that throws a shadow. Alone it shows nowhere; `a`: first of its four vertices if it is drawn as well. */
  plate(F: Frame, u0: number, u1: number, v0: number, v1: number, w: number, a = -1, glazed = false) {
    if (u1 - u0 < 1e-3 || v1 - v0 < 1e-3 || !GRAIN[this.grain]) return;
    const d = F.ox * F.tz - F.oz * F.tx + w, at = F.ox * F.tx + F.oz * F.tz, key = ((Math.round(F.tx * 1000) + 1000) * 2001 + Math.round(F.tz * 1000) + 1000) * 4e5 + Math.round(d * 200) + 2e5;
    let P = this.planes.get(key);
    if (!P) this.planes.set(key, (P = { tx: F.tx, tz: F.tz, d, r: [], glazed: false }));
    P.r.push(at + u0, at + u1, v0, v1, a);
    P.glazed ||= glazed;
  }

  /** A bracket under a cornice, from the wall at y0 out to d at y1, for the sun alone: slim below, thick in the upper half, as its scrolls are. */
  wedge(F: Frame, a: number, b: number, y0: number, y1: number, d: number, sort = SHADE, w = 0) {
    const was = this.sort, h = y1 - y0, X = (u: number, e: number) => F.x(u, w + e), Z = (u: number, e: number) => F.z(u, w + e);
    if (was >= 0 || !GRAIN[this.grain]) return;
    this.sort = sort;
    const E = [d * 0.36, y0, d * 0.48, y0 + h * 0.52, d, y0 + h * 0.76, d, y1];
    this.tri(X(a, 0), y0, Z(a, 0), X(a, 0), y1, Z(a, 0), X(a, E[0]), E[1], Z(a, E[0])); this.tri(X(b, 0), y0, Z(b, 0), X(b, E[0]), E[1], Z(b, E[0]), X(b, 0), y1, Z(b, 0));
    for (let i = 0; i + 3 < E.length; i += 2) {
      const e0 = E[i], v0 = E[i + 1], e1 = E[i + 2], v1 = E[i + 3];
      this.tri(X(a, e0), v0, Z(a, e0), X(a, 0), y1, Z(a, 0), X(a, e1), v1, Z(a, e1)); this.tri(X(b, e0), v0, Z(b, e0), X(b, e1), v1, Z(b, e1), X(b, 0), y1, Z(b, 0));
      this.quad(X(a, e0), v0, Z(a, e0), X(a, e1), v1, Z(a, e1), X(b, e1), v1, Z(b, e1), X(b, e0), v0, Z(b, e0));
    }
    this.sort = was;
  }

  /** A flat polygon square to the wall at u, facing dir along it (+1: towards growing u): points (w, v) from y, in order round the edge. */
  side(F: Frame, u: number, dir: number, y: number, pts: readonly number[], ao = 1) {
    const B = this.solid, n = pts.length / 2, tris = earcut(pts as number[]);
    if (!tris.length) return;
    B.room(n, tris.length);
    B.sort(this.sort < 0 ? SEEN : this.sort);
    const c = B.n, nx = F.tx * dir, nz = F.tz * dir;
    for (let i = 0; i < n; i++) this.put(B, F.x(u, pts[i * 2]), y + pts[i * 2 + 1], F.z(u, pts[i * 2]), nx, 0, nz, pts[i * 2] * -dir, y + pts[i * 2 + 1], ao);
    for (let t = 0; t < tris.length; t += 3) {
      const i = tris[t], j = tris[t + 1], k = tris[t + 2];
      // as two() writes them: reversed to the order whose cross product is the normal
      const ax = F.x(u, pts[j * 2]) - F.x(u, pts[i * 2]), ay = pts[j * 2 + 1] - pts[i * 2 + 1], az = F.z(u, pts[j * 2]) - F.z(u, pts[i * 2]);
      const bx = F.x(u, pts[k * 2]) - F.x(u, pts[i * 2]), by = pts[k * 2 + 1] - pts[i * 2 + 1], bz = F.z(u, pts[k * 2]) - F.z(u, pts[i * 2]);
      const along = (ay * bz - az * by) * nx + (ax * by - ay * bx) * nz;
      if (along > 0) { B.idx[B.m++] = c + i; B.idx[B.m++] = c + k; B.idx[B.m++] = c + j; } else { B.idx[B.m++] = c + i; B.idx[B.m++] = c + j; B.idx[B.m++] = c + k; }
    }
  }

  /** A bracket under a cornice as it looks from the other side of the street, for the picture and the sun alike. `P`: its outline from the foot to the top, pairs of depth and height above y0. */
  bracket(F: Frame, a: number, b: number, y0: number, h: number, P: readonly number[]) {
    if (PLAIN_LOOK.on && P.length > 4 && this.high(y0)) P = [P[0], P[1], P[P.length - 2], P[P.length - 1]];
    const B = this.solid, n = P.length / 2;
    for (let i = 0; i + 3 < P.length; i += 2) {
      const [e0, v0, e1, v1] = [P[i], y0 + P[i + 1], P[i + 2], y0 + P[i + 3]];
      this.only(CAST, () => this.quad(F.x(a, e0), v0, F.z(a, e0), F.x(a, e1), v1, F.z(a, e1), F.x(b, e1), v1, F.z(b, e1), F.x(b, e0), v0, F.z(b, e0), i ? 0.9 : 0.6));
    }
    for (const [u, dir] of [[a, -1], [b, 1]] as const) {
      B.room(n + 2, n * 3);
      B.sort(this.sort < 0 ? CAST : this.sort);
      const c = B.n, nx = F.tx * dir, nz = F.tz * dir, p = (w: number, v: number) => this.put(B, F.x(u, w), y0 + v, F.z(u, w), nx, 0, nz, w * -dir, y0 + v, 0.8);
      p(0, h); p(0, 0);
      for (let i = 0; i < P.length; i += 2) p(P[i], P[i + 1]);
      for (let k = 1; k <= n; k++) { B.idx[B.m++] = c; B.idx[B.m++] = c + k + (dir > 0 ? 1 : 0); B.idx[B.m++] = c + k + (dir > 0 ? 0 : 1); }
    }
  }

  /** Puts the pieces of each wall together, as few large rectangles as will do. */
  private plain() {
    const B = this.solid, eps = this.sun.off, all = [...this.planes.values()].map((P) => {
      let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
      for (let i = 0; i < P.r.length; i += 5) { u0 = Math.min(u0, P.r[i]); u1 = Math.max(u1, P.r[i + 1]); v0 = Math.min(v0, P.r[i + 2]); v1 = Math.max(v1, P.r[i + 3]); }
      return { P, u0, u1, v0, v1 };
    });
    this.planes.clear();
    B.sort(SHADE);
    const gone = new Set<Plane>();
    const emit = (P: Plane, d: number, u0: number, u1: number, v0: number, v1: number) => {
      B.room(4, 6);
      const a = B.n, x0 = P.tx * u0 + P.tz * d, z0 = P.tz * u0 - P.tx * d, x1 = P.tx * u1 + P.tz * d, z1 = P.tz * u1 - P.tx * d;
      this.put(B, x0, v0, z0, P.tz, 0, -P.tx, u0, v0, 1); this.put(B, x0, v1, z0, P.tz, 0, -P.tx, u0, v1, 1);
      this.put(B, x1, v1, z1, P.tz, 0, -P.tx, u1, v1, 1); this.put(B, x1, v0, z1, P.tz, 0, -P.tx, u1, v0, 1);
      this.two(B, a);
    };
    const behind = (o: number[], r: number[]): boolean => {
      for (let i = 0; i < r.length; i += 5) for (let q = 0; q < 5; q++) {
        // in the middle and near the corners
        const e = q < 4 ? 0.1 : 0.5, u = q & 1 ? r[i + 1] + (r[i] - r[i + 1]) * e : r[i] + (r[i + 1] - r[i]) * e, v = q & 2 ? r[i + 3] + (r[i + 2] - r[i + 3]) * e : r[i + 2] + (r[i + 3] - r[i + 2]) * e;
        let on = false;
        for (let k = 0; k < o.length && !on; k += 5) on = o[k] <= u && o[k + 1] >= u && o[k + 2] <= v && o[k + 3] >= v;
        if (!on) return false;
      }
      return true;
    };
    for (const A of all) {
      const { P } = A, n = P.r.length / 5;
      if (Math.min(A.u1 - A.u0, A.v1 - A.v0) < this.sun.cast) continue;
      // paint on a wall, or a board before it: whatever has a wall behind all its pieces
      if (all.some((o) => o !== A && !gone.has(o.P) && Math.abs(o.P.tx - P.tx) + Math.abs(o.P.tz - P.tz) < 0.002 && Math.abs(o.P.d - P.d) < 0.04 && (o.P.d < P.d || o.P.r.length > P.r.length) && o.u0 < A.u0 + 0.05 && o.u1 > A.u1 - 0.05 && o.v0 < A.v0 + 0.05 && o.v1 > A.v1 - 0.05 && behind(o.P.r, P.r))) { gone.add(P); continue; }
      // The third map doesn't know how deep the windows lie: a wall in the plane of its casings would keep the sun off all of them.
      const d = this.grain === 2 && P.glazed ? P.d - 0.15 : P.d;
      if (n === 1 && P.r[4] >= 0 && d === P.d) { this.two(B, P.r[4]); continue; }
      const line = (k: number): number[] => { const s = P.r.filter((_, i) => i % 5 === k || i % 5 === k + 1).sort((a, b) => a - b), o = [s[0]]; for (const v of s) if (v - o[o.length - 1] > eps) o.push(v); return o; };
      const U = line(0), V = line(2), nu = U.length - 1, nv = V.length - 1, has = new Uint8Array(nu * nv), find = (L: number[], v: number) => { let i = 0; while (i + 1 < L.length && L[i + 1] <= v + 1e-6) i++; return i; };
      for (let i = 0; i < P.r.length; i += 5) for (let p = find(U, P.r[i]), p1 = find(U, P.r[i + 1]); p < p1; p++) for (let q = find(V, P.r[i + 2]), q1 = find(V, P.r[i + 3]); q < q1; q++) has[q * nu + p] = 1;
      const full = (p0: number, p1: number, q0: number, q1: number) => { for (let q = q0; q < q1; q++) for (let p = p0; p < p1; p++) if (!has[q * nu + p]) return false; return true; };
      const left = (p0: number, p1: number, q0: number, q1: number) => { let a = 0; for (let q = q0; q < q1; q++) for (let p = p0; p < p1; p++) if (has[q * nu + p] === 1) a += (U[p + 1] - U[p]) * (V[q + 1] - V[q]); return a; };
      for (let q = 0; q < nv; q++) for (let p = 0; p < nu; p++) {
        if (has[q * nu + p] !== 1) continue;
        let best = [p, p + 1, q, q + 1], most = -1;
        for (const wide of [true, false]) {
          let p0 = p, p1 = p + 1, q1 = q + 1;
          const w = () => { while (p1 < nu && full(p1, p1 + 1, q, q1)) p1++; while (p0 > 0 && full(p0 - 1, p0, q, q1)) p0--; }, h = () => { while (q1 < nv && full(p0, p1, q1, q1 + 1)) q1++; };
          if (wide) { w(); h(); } else { h(); w(); }
          const a = left(p0, p1, q, q1);
          if (a > most) { most = a; best = [p0, p1, q, q1]; }
        }
        for (let j = best[2]; j < best[3]; j++) for (let i = best[0]; i < best[1]; i++) has[j * nu + i] = 2;
        emit(P, d, U[best[0]], U[best[1]], V[best[2]], V[best[3]]);
      }
    }
  }

  /**
   * The house made since index m and vertex n of each of the walls and the glass (Buf.slabs): with `keep` only that slab stays; else each slab that has anything ends a house of its own.
   * Returns, for each of those, its number and where its walls and its glass begin and end, as vertices.
   */
  slabs(m: [number, number], n: [number, number], d: readonly number[], at: readonly number[]): { k: number; solid: [number, number]; glass: [number, number] }[] {
    if (this.planes.size) this.plain();
    const A = this.solid.slabs(m[0], n[0], d, at), B = this.glass.slabs(m[1], n[1], d, at), out: { k: number; solid: [number, number]; glass: [number, number] }[] = [];
    let a0 = m[0], b0 = m[1], v0 = n[0], w0 = n[1];
    A.forEach(([a, v], k) => {
      const [b, w] = B[k];
      if (a === a0 && b === b0) return;
      this.solid.cuts.push(a); this.solid.full.push(v); this.glass.cuts.push(b); this.glass.full.push(w);
      out.push({ k, solid: [v0, v], glass: [w0, w] });
      a0 = a; b0 = b; v0 = v; w0 = w;
    });
    return out;
  }

  /** All that has been made, one house, laid out in slabs as `slabs` does, for `piece`: where they end in each of walls, glass and panes. */
  layOut(d: readonly number[], at: readonly number[]): ([number, number][] | null)[] {
    if (this.planes.size) this.plain();
    return [this.solid, this.glass, this.panes].map((B) => (B?.m ? B.slabs(0, 0, d, at) : null));
  }

  /** Slab k of those laid out by `layOut`, as a house of its own. */
  piece(ends: readonly ([number, number][] | null)[], k: number): Sink {
    const o = new Sink(1, this.grain) as unknown as { solid: Buf; glass: Buf; panes: Buf | null }, of = (B: Buf | null, e: [number, number][] | null) => (B && e ? B.part(k ? e[k - 1][0] : 0, e[k][0], k ? e[k - 1][1] : 0, e[k][1]) : null);
    o.solid = of(this.solid, ends[0]) ?? o.solid;
    o.glass = of(this.glass, ends[1]) ?? o.glass;
    o.panes = of(this.panes, ends[2]);
    return o as unknown as Sink;
  }

  /** A house is complete. */
  end(): boolean {
    if (this.planes.size) this.plain();
    if (!this.solid.more && !this.glass.more) return false;
    this.solid.cut();
    this.glass.cut();
    return true;
  }

  /** `blocks`: BLOCK numbers for each block of a tile (index.ts); without them all is one house or one tile. `at`: where the tile lies. */
  finish(blocks?: readonly number[], at: readonly [number, number] = [0, 0]): HouseMesh[] {
    if (this.planes.size) this.plain();
    const out: HouseMesh[] = [], all = ([["facade", this.solid], ["facade_glass", this.glass], ["facade_panes", this.panes]] as const).filter((e): e is ["facade", Buf] => !!e[1]?.m), near = !!GRAIN[this.grain], K = all.map(([, B]) => B.look()), whole = all.map(([, B]) => ({ pos: B.pos, idx: B.idx, from: 0, to: B.m, v0: 0, v1: B.n }));
    // where in each index list the houses end, or the parts of one house, or all of it
    const parts = blocks || !near ? null : split(whole, K), ends = all.map(([, B], i) => (blocks ? B.cuts : parts ? B.gather(K[i], parts.cell[i], parts.n) : [B.m]));
    const many = blocks ? blocks.length / BLOCK : (parts?.n ?? 1), units = new Float32Array(many * UNIT);
    for (let u = 0; u < many; u++) {
      const first = blocks ? blocks[u * BLOCK + 6] : u, last = blocks ? first + blocks[u * BLOCK + 7] : u + 1;
      unit(parts || blocks ? all.map(([, B], i) => ({ pos: B.pos, idx: B.idx, from: first ? ends[i][first - 1] : 0, to: ends[i][last - 1], v0: parts ? undefined : first ? B.full[first - 1] : 0, v1: parts ? undefined : B.full[last - 1] })) : whole, K, units, u * UNIT, at[0], at[1], parts?.turn);
    }
    all.forEach(([name, B], i) => {
      const attributes: MeshData["attributes"] = {
        position: { data: B.pos.slice(0, B.n * 3), size: 3, normalized: false },
        normal: { data: B.nor.slice(0, B.n * 4), size: 4, normalized: true },
        fuv: { data: B.uv.slice(0, B.n * 2), size: 2, normalized: false },
        ftint: { data: B.tint.slice(0, B.n * 4), size: 4, normalized: true },
        fdat: { data: B.dat.slice(0, B.n * 4), size: 4, normalized: true },
      };
      if (B.trim) {
        attributes.ftrim = { data: B.trim.slice(0, B.n * 4), size: 4, normalized: true };
        attributes.fwin = { data: B.win!.slice(0, B.n * 4), size: 4, normalized: true };
        attributes.fwin2 = { data: B.win2!.slice(0, B.n * 4), size: 4, normalized: true };
      }
      out.push({ name, material: name, vertexCount: B.n, attributes, ...B.sorted(K[i], !near, ends[i], blocks), units });
    });
    return out;
  }
}
