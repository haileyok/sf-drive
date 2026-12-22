/** Building geometry from descriptions. Pure TypeScript: runs in the tile worker and in Node. */
import type { MeshData } from "../core/sfm";
import { buildBuilding, type Eye } from "./building";
import { packHouses } from "./pack";
import { paintStreet } from "./palette";
import { FULL, Sink } from "./sink";
import { BLOCK, type Building, HOUSES, type Lod, ROW, type TileJson } from "./types";

export { furnish } from "./furniture";
export type { Building, Edge, Lod, Part, TileJson } from "./types";

const put = (s: Sink, b: Building, lod: Lod, fine = false, less = 1, eye?: Eye) => {
  if (b.landmark) return;
  try {
    buildBuilding(s, b, lod, fine, less, eye);
  } catch (e) {
    if (e === FULL) throw e;
    console.warn("building", b.id, e);
  }
};

/** What `buildTile` is asked for besides a whole tile. */
export interface Ask {
  /** adds the meshes `table` and `blocks`: ROW numbers per building and BLOCK numbers per block of neighbours, see below */
  rows?: boolean;
  /** only these buildings (places in the file), two meshes each, named after the place */
  ids?: number[];
  /** those with their joinery as geometry (relief.ts) */
  fine?: boolean;
  /**
   * Where somebody looks at them from, in the tile's coordinates: those that are too large with everything have their shops as geometry only around that place. A mesh named `cut:` and the place in
   * the file says so: which of the tries it took (AROUND), and how far the shops reach
   */
  eye?: [number, number];
  /** for each of `ids` the try that did last time: whoever goes along the house gets the same storeys again, and at once */
  from?: number[];
  /** where the tile lies: the meshes are in the city's coordinates then, and packed (pack.ts) */
  at?: [number, number];
}

/**
 * Meshes of one tile, in tile-local coordinates: `facade` (walls, trim, roofs) and `facade_glass` (everything with windows).
 * Both use the one material from `createFacadeMaterial`. Single houses with joinery have a third, `facade_panes`: the glass of their shops (houses.ts).
 *
 * A row of the table: place in the file, box around the street fronts (x0, y0, z0, x1, y1, z1; empty without any), box around all of it.
 * Neighbours follow each other in the table, so that a block of them is one piece of it and of each mesh. Where in the meshes their triangles lie: Buf.sorted in sink.ts.
 */
export function buildTile(json: TileJson, lod: Lod, ask: Ask = {}): MeshData[] {
  const list = json.buildings ?? [], out: MeshData[] = [];
  paintStreet(list);
  if (ask.ids) {
    // the slabs asked for of one house all at once, so that it is made once (`slabs`)
    const some = new Map<number, number[]>(), was = new Map<number, number>();
    for (const [k, id] of ask.ids.entries()) { const i = Math.floor(id), p = Math.round((id - i) * SLABS) - 1; if (p >= 0 && list[i]) { some.set(i, [...(some.get(i) ?? []), p]); was.set(i, Math.max(was.get(i) ?? 0, ask.from?.[k] ?? 0)); } }
    for (const [i, P] of some)
      for (const [p, { made, cut }] of slabs(list[i], P, lod, !!ask.fine, ask.at ? MOST : Infinity, ask.at, ask.fine && ask.eye, was.get(i))) {
        const id = i + (p + 1) / SLABS;
        for (const m of made) out.push({ ...m, name: `${m.name} ${id}` });
        if (cut) out.push(numbers(`cut:${id}`, 2, cut));
      }
    for (const [k, id] of ask.ids.entries()) {
      const i = Math.floor(id), b = list[i];
      if (id !== i) continue;
      // a whole block of flats gets less where nobody comes near, or stays at the level before this one
      const eye = ask.fine && ask.eye, tries = eye ? AROUND : ALL;
      for (let n = (eye && ask.from?.[k]) || (eye && b && large.has(b) ? 1 : 0); b && n < tries.length; n++) {
        const [less, reach, more] = tries[n], most = ask.at ? more * MOST : Infinity, s = new Sink(ask.fine ? 40000 : 9000, ask.fine ? 0 : 1, most);
        let made: MeshData[] | null = null;
        try {
          put(s, b, lod, ask.fine, less, eye && reach < Infinity ? [...eye, reach] : undefined);
          made = s.finish(undefined, ask.at);
        } catch (e) { if (e !== FULL) throw e; }
        if (!made || made.reduce((a, m) => a + m.vertexCount, 0) > most) { if (eye) large.add(b); continue; }
        for (const m of made) out.push({ ...m, name: `${m.name} ${i}` });
        if (reach < Infinity) out.push(numbers(`cut:${i}`, 2, [n, reach]));
        break;
      }
    }
  } else {
    const s = new Sink(lod === 0 ? list.length * 5000 + 1000 : lod === 1 ? list.length * 700 + 500 : list.length * 90 + 200, lod + 1);
    const rows: number[] = [], [ax, az] = ask.at ?? [0, 0];
    // the city's coordinates, or the tile's
    const shift = (box: number[]) => box.map((v, k) => v + (k % 3 === 0 ? ax : k % 3 === 2 ? az : 0));
    for (const i of ask.rows ? neighbours(list) : list.keys()) {
      const b = list[i], n0 = s.solid.n, w0 = s.glass.n, m0 = s.solid.m, g0 = s.glass.m, sl = ask.rows ? pieces(b) : null;
      put(s, b, lod);
      if (sl) {
        const front = frontBox(b);
        for (const { k, solid, glass } of s.slabs([m0, g0], [n0, w0], sl.d, sl.at)) {
          const box = boxOf([s.solid.pos, ...solid], [s.glass.pos, ...glass]), f = front.map((v, c) => (c < 3 ? Math.max(v, box[c]) : Math.min(v, box[c])));
          rows.push(i + (k + 1) / SLABS, ...shift([...(f[3] > f[0] && f[5] > f[2] ? f : [Infinity, b.base, Infinity, -Infinity, -Infinity, -Infinity]), ...box]));
        }
      } else if (s.end() && ask.rows) rows.push(i, ...shift([...frontBox(b), ...boxOf([s.solid.pos, n0, s.solid.n], [s.glass.pos, w0, s.glass.n])]));
    }
    const together = ask.rows ? blocks(rows) : undefined;
    out.push(...s.finish(together, [ax, az]));
    if (together) out.push(numbers("table", ROW, rows), numbers("blocks", BLOCK, together));
  }
  const at = ask.at;
  return at ? out.map((m) => (m.attributes.position ? packHouses(m, lod > 0, at[0], at[1]) : m)) : out;
}

/** Vertices of a single house next to the camera, at the most. */
const MOST = 250e3;
/**
 * How much less relief there is above, how far from the eye shops have theirs, and how much more than MOST it may be, one try after the other. A handful of blocks have more than that without any
 * joinery: they may be larger rather than have their shops change right in front of whoever passes.
 */
const ALL = [[1, Infinity, 1], [2, Infinity, 1], [4, Infinity, 1], [8, Infinity, 1]], AROUND = [[1, Infinity, 1], [1, 36, 1], [2, 36, 1], [4, 36, 1], [8, 36, 1], [8, 36, 1.4], [8, 24, 1.4], [8, 14, 1.4]];
/** Those that have been found to be too large with everything. */
const large = new WeakSet<Building>();

/** The place of a slab of a large house in the table: the house's place, and (slab + 1) / SLABS. */
const SLABS = 32;
/**
 * Large houses come in slabs side by side, or one above the other, as the data says (`Building.slabs`), each with about as many vertices as the next: each has its own forms, as if it were a
 * house of its own, so that only what is near gets joinery and nothing of 10 MB goes to the graphics card at once. `at`: where they meet, along d.
 */
interface Slabs { d: number[]; at: number[] }
const cache = new WeakMap<Building, Slabs | null>();
export function pieces(b: Building): Slabs | null {
  let out = cache.get(b);
  if (out !== undefined) return out;
  const c = b.slabs;
  out = !b.landmark && c && c.length > 3 && c.length - 2 < SLABS && c.every(Number.isFinite) ? { d: c.slice(0, 3), at: c.slice(3).sort((p, q) => p - q) } : null;
  cache.set(b, out);
  return out;
}

/**
 * The large house made last, whole and laid out in slabs: those of one house are mostly asked for together, or one after the other. With joinery it has that only between lo and hi along the
 * slabs' direction, where the slabs were that it was made for. Forgotten after a while.
 */
let last: { b: Building; lod: Lod; fine: boolean; less: number; lo: number; hi: number; eye: readonly number[]; s: Sink; ends: ReturnType<Sink["layOut"]> } | null = null, forget: ReturnType<typeof setTimeout> | undefined;

/**
 * Slabs P of a large house: those that came out, by slab, with the try they took when it is one with a reach. With joinery (`fine`) the house has it only between the outer cuts of P,
 * and when somebody looks from `eye` (the tile's coordinates) only within the reach of a try of AROUND, from the second on or from `from`, each slab within its share of MOST, all
 * those asked for together on the same try: as the whole house had it before it came in slabs. With all of it in every slab near the eye the near page filled up (282k triangles near
 * one corner of Mission Bay instead of 128k) and the others lost theirs.
 */
function slabs(b: Building, P: number[], lod: Lod, fine: boolean, most: number, at?: [number, number], eye?: readonly [number, number] | false, from = 0): Map<number, { made: MeshData[]; cut?: [number, number] }> {
  const sl = pieces(b), out = new Map<number, { made: MeshData[]; cut?: [number, number] }>();
  if (!sl) return out;
  // upwards every slab gets all of its joinery
  const level = !sl.d[1], lo = fine && level ? Math.min(...P.map((p) => sl.at[p - 1] ?? -Infinity)) : -Infinity, hi = fine && level ? Math.max(...P.map((p) => sl.at[p] ?? Infinity)) : Infinity;
  // each its share of what the whole house may have (the cuts make the slabs about equally heavy), and a half more: those far off have no joinery
  const band = lo > -Infinity || hi < Infinity, seen = fine && eye, tries = seen ? AROUND : ALL, left = new Set(P.filter((p) => p <= sl.at.length)), share = Math.min(1, 1.5 / (sl.at.length + 1));
  for (let n = seen ? Math.max(1, from) : 0; n < tries.length && left.size; n++) {
    const [less, reach, more] = tries[n], r = seen && reach < Infinity ? reach : Infinity;
    const lim: readonly number[] = [...(band ? [sl.d[0], 0, sl.d[2], lo, hi] : []), ...(seen && r < Infinity ? [...seen, r] : [])];
    if (!last || last.b !== b || last.lod !== lod || last.fine !== fine || last.less !== less || last.lo > lo || last.hi < hi || last.eye.length !== lim.length || last.eye.some((v, k) => k >= 5 || lim.length === 3 ? v !== lim[k] : false)) {
      last = null;
      const s = new Sink(fine ? 40000 : 9000, fine ? 0 : 1);
      put(s, b, lod, fine, less, lim.length ? (lim as unknown as Eye) : undefined);
      last = { b, lod, fine, less, lo, hi, eye: lim, s, ends: s.layOut(sl.d, sl.at) };
    }
    // all those asked for together take the same try, or the relief above would change at a cut
    const all = [...left].map((p) => [p, last!.s.piece(last!.ends, p).finish(undefined, at)] as const), fit = all.filter(([, made]) => made.reduce((a, m) => a + m.vertexCount, 0) <= most * more * (seen ? share : 1));
    if (seen && fit.length < all.length && n + 1 < tries.length) continue;
    for (const [p, made] of fit) { out.set(p, { made, cut: r < Infinity ? [n, r] : undefined }); left.delete(p); }
  }
  clearTimeout(forget);
  forget = setTimeout(() => { last = null; }, 20000);
  (forget as { unref?: () => void }).unref?.();
  return out;
}

const numbers = (name: string, size: number, a: number[]): MeshData => ({ name, material: "", vertexCount: a.length / size, index: new Uint32Array(0), attributes: { [name]: { data: new Float32Array(a), size, normalized: false } } });

/** The houses' places in the list, along a curve that fills the tile. */
function neighbours(list: Building[]): number[] {
  const at = list.map((b) => {
    const r = b.parts[0]?.ring ?? [0, 0], n = r.length / 2;
    let x = 0, y = 0, d = 0;
    for (let i = 0; i < n; i++) { x += r[i * 2] / n; y += r[i * 2 + 1] / n; }
    x = Math.max(0, Math.min(31, Math.floor(x / 8))); y = Math.max(0, Math.min(31, Math.floor(y / 8)));
    // Hilbert's
    for (let s = 16; s > 0; s >>= 1) { const u = x & s ? 1 : 0, v = y & s ? 1 : 0; d += s * s * ((3 * u) ^ v); if (!v) { if (u) { x = 31 - x; y = 31 - y; } const t = x; x = y; y = t; } }
    return d;
  });
  return [...list.keys()].sort((a, b) => at[a] - at[b] || a - b);
}

/** Some houses that follow each other in the table, no farther apart than 60 m. */
function blocks(T: number[]): number[] {
  const out: number[] = [];
  let o = -1;
  for (let r = 0; r < T.length; r += ROW) {
    const box = o < 0 ? [] : [0, 1, 2, 3, 4, 5].map((k) => (k < 3 ? Math.min(out[o + k], T[r + 7 + k]) : Math.max(out[o + k], T[r + 7 + k])));
    if (o < 0 || out[o + 7] >= HOUSES || box[3] - box[0] > 60 || box[5] - box[2] > 60) {
      o = out.length;
      out.push(...T.slice(r + 7, r + 13), r / ROW, 1);
      continue;
    }
    for (let k = 0; k < 6; k++) out[o + k] = box[k];
    out[o + 7]++;
  }
  return out;
}

function boxOf(...lists: [Float32Array, number, number][]): number[] {
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (const [p, a, b] of lists)
    for (let i = a * 3, e = b * 3; i < e; i += 3) {
      const x = p[i], y = p[i + 1], z = p[i + 2];
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (z < z0) z0 = z; if (z > z1) z1 = z;
    }
  return [x0, y0, z0, x1, y1, z1];
}

/** Box around the walls towards the street; empty for buildings without any. */
function frontBox(b: Building): number[] {
  const o = [Infinity, b.base, Infinity, -Infinity, -Infinity, -Infinity];
  for (const p of b.parts) {
    const n = p.ring.length / 2;
    p.edges?.forEach((e, i) => {
      if (e.k !== "street" || b.landmark) return;
      for (const j of [i, (i + 1) % n]) { const x = p.ring[j * 2], z = p.ring[j * 2 + 1]; o[0] = Math.min(o[0], x); o[2] = Math.min(o[2], z); o[3] = Math.max(o[3], x); o[5] = Math.max(o[5], z); }
      o[4] = Math.max(o[4], p.y1 + 1);
    });
  }
  return o;
}
