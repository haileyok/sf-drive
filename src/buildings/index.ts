/** Building geometry from descriptions. Pure TypeScript: runs in the tile worker and in Node. */
import type { MeshData } from "../core/sfm";
import { buildBuilding } from "./building";
import { packHouses } from "./pack";
import { paintStreet } from "./palette";
import { Sink } from "./sink";
import { BLOCK, type Building, type Lod, ROW, type TileJson } from "./types";

export { furnish } from "./furniture";
export type { Building, Edge, Lod, Part, TileJson } from "./types";

const put = (s: Sink, b: Building, lod: Lod, fine = false, less = 1, eye?: readonly [number, number, number]) => {
  if (b.landmark) return;
  try {
    buildBuilding(s, b, lod, fine, less, eye);
  } catch (e) {
    console.warn("building", b.id, e);
  }
};

/** What `buildTile` is asked for besides a whole tile. */
export interface Ask {
  /** adds the meshes `table` and `blocks`: ROW numbers per building and BLOCK numbers per eight neighbours, see below */
  rows?: boolean;
  /** only these buildings (places in the file), two meshes each, named after the place */
  ids?: number[];
  /** those with their joinery as geometry (relief.ts) */
  fine?: boolean;
  /** where somebody looks at them from, in the tile's coordinates: those that are too large with everything have their shops as geometry only around that place. An empty mesh named `cut:` and the place in the file says so */
  eye?: [number, number];
  /** where the tile lies: the meshes are in the city's coordinates then, and packed (pack.ts) */
  at?: [number, number];
}

/**
 * Meshes of one tile, in tile-local coordinates: `facade` (walls, trim, roofs) and `facade_glass` (everything with windows).
 * Both use the one material from `createFacadeMaterial`. Single houses with joinery have a third, `facade_panes`: the glass of their shops (houses.ts).
 *
 * A row of the table: place in the file, box around the street fronts (x0, y0, z0, x1, y1, z1; empty without any), box around all of it,
 * and where its triangles lie in the index of the two meshes (start and count each), then in that of the first mesh those that throw its shadow (sink.ts).
 * Neighbours follow each other in the table and in the meshes, so that a block of them is one piece of each.
 */
export function buildTile(json: TileJson, lod: Lod, ask: Ask = {}): MeshData[] {
  const list = json.buildings ?? [], out: MeshData[] = [];
  paintStreet(list);
  if (ask.ids)
    for (const i of ask.ids) {
      // a whole block of flats gets less where nobody comes near, or stays at the level before this one
      const b = list[i], eye = ask.fine && ask.eye;
      for (const [less, reach] of eye ? AROUND : ALL) {
        if (reach === Infinity && eye && b && large.has(b)) continue;
        const s = new Sink(ask.fine ? 40000 : 9000, ask.fine ? 0 : 1);
        if (b) put(s, b, lod, ask.fine, less, eye && reach < Infinity ? [...eye, reach] : undefined);
        const made = s.finish();
        if (ask.at && made.reduce((a, m) => a + m.vertexCount, 0) > (reach === NEXT_TO ? 1.4 : 1) * MOST) { if (b && eye) large.add(b); continue; }
        for (const m of made) out.push({ ...m, name: `${m.name} ${i}` });
        if (reach < Infinity) out.push(numbers(`cut:${i}`, 1, []));
        break;
      }
    }
  else {
    const s = new Sink(lod === 0 ? list.length * 5000 + 1000 : lod === 1 ? list.length * 700 + 500 : list.length * 90 + 200, lod + 1);
    const rows: number[] = [];
    for (const i of ask.rows ? neighbours(list) : list.keys()) {
      const b = list[i], n0 = s.solid.n, w0 = s.glass.n;
      put(s, b, lod);
      s.end();
      if (ask.rows) rows.push(i, ...frontBox(b), ...boxOf([s.solid.pos, n0, s.solid.n], [s.glass.pos, w0, s.glass.n]), 0, 0, 0, 0, 0, 0);
    }
    const made = s.finish();
    out.push(...made);
    for (const m of made) for (let i = 0; i < m.rows.length / 4 && ask.rows; i++) {
      const [at, n, sun, shade] = m.rows.slice(i * 4, i * 4 + 4), o = i * ROW + 13;
      if (m.name === "facade") { rows[o] = at; rows[o + 1] = n; rows[o + 4] = sun; rows[o + 5] = shade; } else { rows[o + 2] = at; rows[o + 3] = n; }
    }
    if (ask.rows) {
      // the city's coordinates, or the tile's; what has no box has no triangles either
      const [ax, az] = ask.at ?? [0, 0], all: number[] = [];
      for (let o = 0; o < rows.length; o += ROW) if (rows[o + 10] > rows[o + 7]) for (let k = 0; k < ROW; k++) all.push(rows[o + k] + (k === 1 || k === 4 || k === 7 || k === 10 ? ax : k === 3 || k === 6 || k === 9 || k === 12 ? az : 0));
      out.push(numbers("table", ROW, all));
      out.push(numbers("blocks", BLOCK, blocks(all)));
    }
  }
  const at = ask.at;
  return at ? out.map((m) => (m.attributes.position ? packHouses(m, lod > 0, at[0], at[1]) : m)) : out;
}

/** Vertices of a single house next to the camera, at the most. */
const MOST = 250e3;
/** The last try may be larger: a handful of blocks have as much without any joinery. */
const NEXT_TO = 14;
/** How much less relief there is above, and how far from the eye shops have theirs, one try after the other. */
const ALL = [[1, Infinity], [2, Infinity], [4, Infinity], [8, Infinity]], AROUND = [[1, Infinity], [1, 36], [2, 36], [4, 36], [8, 36], [8, 24], [8, NEXT_TO]];
/** Those that have been found to be too large with everything. */
const large = new WeakSet<Building>();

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

/** Up to eight houses that follow each other in the table, no farther apart than 60 m. */
function blocks(T: number[]): number[] {
  const out: number[] = [];
  let o = -1;
  for (let r = 0; r < T.length; r += ROW) {
    const box = o < 0 ? [] : [0, 1, 2, 3, 4, 5].map((k) => (k < 3 ? Math.min(out[o + k], T[r + 7 + k]) : Math.max(out[o + k], T[r + 7 + k])));
    if (o < 0 || out[o + 13] >= 8 || box[3] - box[0] > 60 || box[5] - box[2] > 60) {
      o = out.length;
      out.push(...T.slice(r + 7, r + 13), T[r + 13], T[r + 14], T[r + 15], T[r + 16], T[r + 17], T[r + 18], r / ROW, 1);
      continue;
    }
    for (let k = 0; k < 6; k++) out[o + k] = box[k];
    for (const k of [0, 2, 4]) out[o + 7 + k] = T[r + 13 + k] + T[r + 14 + k] - out[o + 6 + k];
    out[o + 13]++;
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
