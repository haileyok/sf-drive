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

/**
 * Meshes of one tile, in tile-local coordinates: `facade` (walls, trim, roofs) and `facade_glass` (everything with windows).
 * Both use the one material from `createFacadeMaterial`.
 *
 * near: "table" gives, instead of meshes, one row of ROW numbers per building: its place in the file, the box around its street fronts
 * (x0, y0, z0, x1, y1, z1) and where its triangles lie in the index of the two meshes of level 0 (start and count each).
 * A list of places in the file gives those buildings with all their joinery, two meshes each, named after the place (near.ts).
 */
export function buildTile(json: TileJson, lod: Lod, near?: "table" | number[]): MeshData[] {
  const list = json.buildings ?? [];
  paintStreet(list);
  if (Array.isArray(near))
    return near.flatMap((i) => {
      const s = new Sink(40000);
      if (list[i]) put(s, list[i], 0, true);
      return s.finish().map((m) => ({ ...m, name: `${m.name} ${i}` }));
    });
  const s = new Sink(lod === 0 ? list.length * 5000 + 1000 : lod === 1 ? list.length * 700 + 500 : list.length * 120 + 200);
  const rows: number[] = [];
  list.forEach((b, i) => {
    const m0 = s.solid.m, g0 = s.glass.m;
    put(s, b, lod);
    if (near) rows.push(i, ...frontBox(b), m0, s.solid.m - m0, g0, s.glass.m - g0);
  });
  if (!near) return s.finish();
  return [{ name: "table", material: "", vertexCount: rows.length / ROW, index: new Uint32Array(0), attributes: { table: { data: new Float32Array(rows), size: ROW, normalized: false } } }];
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
