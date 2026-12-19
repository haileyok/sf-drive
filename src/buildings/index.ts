/** Building geometry from descriptions. Pure TypeScript: runs in the tile worker and in Node. */
import type { MeshData } from "../core/sfm";
import { buildBuilding } from "./building";
import { Sink } from "./sink";
import type { Lod, TileJson } from "./types";

export type { Building, Edge, Lod, Part, TileJson } from "./types";

/**
 * Meshes of one tile, in tile-local coordinates: `facade` (walls, trim, roofs) and `facade_glass` (everything with windows).
 * Both use the one material from `createFacadeMaterial`.
 */
export function buildTile(json: TileJson, lod: Lod): MeshData[] {
  const list = json.buildings ?? [];
  const s = new Sink(lod === 0 ? list.length * 5000 + 1000 : lod === 1 ? list.length * 700 + 500 : list.length * 120 + 200);
  for (const b of list) {
    if (b.landmark) continue;
    try {
      buildBuilding(s, b, lod);
    } catch (e) {
      console.warn("building", b.id, e);
    }
  }
  return s.finish();
}
