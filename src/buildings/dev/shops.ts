/**
 * node shops.js <dir with building tiles> <out.json>: every shop front, by tile, in world metres. pipeline/buildings_doors.py runs it.
 * Columns: building id, kind (SHOP_ROOMS in layers.ts), x, z of the two ends of the window front on the wall (seen from the street: left, right), floor inside,
 * lower and upper edge of the glass, how far the glass stands behind the wall, depth of the room, middle of the door in metres from the left end (-1: no door), sign board, ceiling,
 * the byte that its light hangs on (shopLight.ts), number of the name on the sign (rows of `a_names0` to `a_names2`, blender/facades/build_textures.py).
 */
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { buildBuilding } from "../building";
import { shopProbe } from "../parts";
import { Sink } from "../sink";
import type { TileJson } from "../types";

const [dir, out] = process.argv.slice(2), all: Record<string, (string | number)[][]> = {}, r = (v: number) => Math.round(v * 100) / 100;
let n = 0;
for (const f of readdirSync(dir).filter((e) => e.endsWith(".json")).sort()) {
  const tile = f.slice(0, -5), [i, j] = tile.split("_").map(Number), rows: (string | number)[][] = [];
  for (const b of (JSON.parse(readFileSync(`${dir}/${f}`, "utf8")) as TileJson).buildings) {
    if (b.landmark) continue;
    shopProbe.on = (o) => rows.push([b.id ?? "", o.kind, r(o.F.x(o.u0, 0) + i * 256), r(o.F.z(o.u0, 0) + j * 256), r(o.F.x(o.u1, 0) + i * 256), r(o.F.z(o.u1, 0) + j * 256), r(o.floor), r(o.glass), r(o.head), 0.16, 6, o.door > 0 ? r(o.door - o.u0) : -1, o.sign ? 1 : 0, r(o.floor + Math.max(o.head - o.floor + 0.35, 3)), o.byte, o.name]);
    buildBuilding(new Sink(3000), b, 1);
  }
  if (rows.length) { all[tile] = rows; n += rows.length; }
}
writeFileSync(out, JSON.stringify(all));
console.log(n, "shop fronts in", Object.keys(all).length, "tiles");
