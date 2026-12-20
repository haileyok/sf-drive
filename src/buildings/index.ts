/** Building geometry from descriptions. Pure TypeScript: runs in the tile worker and in Node. */
import type { MeshData } from "../core/sfm";
import { buildBuilding } from "./building";
import { paintStreet } from "./palette";
import { Sink } from "./sink";
import { type Building, type Lod, ROW, type TileJson } from "./types";

export type { Building, Edge, Lod, Part, TileJson } from "./types";

const put = (s: Sink, b: Building, lod: Lod, fine = false) => {
  if (b.landmark) return;
  try {
    buildBuilding(s, b, lod, fine);
  } catch (e) {
    console.warn("building", b.id, e);
  }
};

/** What `buildTile` is asked for besides a whole tile. */
export interface Ask {
  /** adds the mesh `table`: ROW numbers per building, see below */
  rows?: boolean;
  /** only these buildings (places in the file), two meshes each, named after the place */
  ids?: number[];
  /** those with their joinery as geometry (relief.ts) */
  fine?: boolean;
  /** where the tile lies: the meshes are in the city's coordinates then */
  at?: [number, number];
}

/**
 * Meshes of one tile, in tile-local coordinates: `facade` (walls, trim, roofs) and `facade_glass` (everything with windows).
 * Both use the one material from `createFacadeMaterial`. Single houses with joinery have a third, `facade_panes`: the glass of their shops (houses.ts).
 *
 * A row of the table: place in the file, box around the street fronts (x0, y0, z0, x1, y1, z1; empty without any), box around all of it,
 * and where its triangles lie in the index of the two meshes (start and count each), then in that of the first mesh those that throw its shadow (sink.ts).
 */
export function buildTile(json: TileJson, lod: Lod, ask: Ask = {}): MeshData[] {
  const list = json.buildings ?? [], out: MeshData[] = [];
  paintStreet(list);
  if (ask.ids)
    for (const i of ask.ids) {
      const s = new Sink(ask.fine ? 40000 : 9000, ask.fine ? 0 : 1);
      if (list[i]) put(s, list[i], lod, ask.fine);
      for (const m of s.finish()) out.push({ ...m, name: `${m.name} ${i}` });
    }
  else {
    const s = new Sink(lod === 0 ? list.length * 5000 + 1000 : lod === 1 ? list.length * 700 + 500 : list.length * 90 + 200, lod + 1);
    const rows: number[] = [];
    list.forEach((b, i) => {
      const n0 = s.solid.n, w0 = s.glass.n;
      put(s, b, lod);
      s.end();
      if (ask.rows) rows.push(i, ...frontBox(b), ...boxOf([s.solid.pos, n0, s.solid.n], [s.glass.pos, w0, s.glass.n]), 0, 0, 0, 0, 0, 0);
    });
    const made = s.finish();
    out.push(...made);
    for (const m of made) for (let i = 0; i < m.rows.length / 4 && ask.rows; i++) {
      const [at, n, sun, shade] = m.rows.slice(i * 4, i * 4 + 4), o = i * ROW + 13;
      if (m.name === "facade") { rows[o] = at; rows[o + 1] = n; rows[o + 4] = sun; rows[o + 5] = shade; } else { rows[o + 2] = at; rows[o + 3] = n; }
    }
    if (ask.rows) out.push({ name: "table", material: "", vertexCount: rows.length / ROW, index: new Uint32Array(0), attributes: { table: { data: new Float32Array(rows), size: ROW, normalized: false } } });
  }
  if (ask.at) for (const m of out) { const p = m.attributes.position?.data; if (p) for (let i = 0; i < p.length; i += 3) { p[i] += ask.at[0]; p[i + 2] += ask.at[1]; } }
  return out;
}

function boxOf(...lists: [Float32Array, number, number][]): number[] {
  const o = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (const [p, a, b] of lists) for (let i = a * 3; i < b * 3; i += 3) for (let k = 0; k < 3; k++) { if (p[i + k] < o[k]) o[k] = p[i + k]; if (p[i + k] > o[k + 3]) o[k + 3] = p[i + k]; }
  return o;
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
