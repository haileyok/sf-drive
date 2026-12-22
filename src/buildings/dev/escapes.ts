/**
 * node escapes.js <dir with building tiles> <out.json>: the lowest deck of every fire escape, in world metres: building id, x, z of both ends of its front edge and of the wall,
 * level of its underside, tile, whether or not the house was told to go without (`escape`). pipeline/buildings_escapes.py asks what is under it.
 */
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { buildBuilding } from "../building";
import { escapes } from "../facade";
import { Sink } from "../sink";
import type { TileJson } from "../types";

const [dir, out] = process.argv.slice(2), rows: (string | number)[][] = [], r2 = (v: number) => Math.round(v * 100) / 100;
for (const f of readdirSync(dir).filter((n) => n.endsWith(".json")).sort()) {
  const [i, j] = f.slice(0, -5).split("_").map(Number), json = JSON.parse(readFileSync(`${dir}/${f}`, "utf8")) as TileJson;
  for (const b of json.buildings) {
    if (b.landmark) continue;
    // as if no house had been told to go without, so that a run asks anew each time
    b.escape = undefined;
    escapes.on = (F, u0, u1, y, d) => {
      const p = (u: number, w: number) => [r2(F.x(u, w) + i * 256), r2(F.z(u, w) + j * 256)];
      rows.push([b.id ?? "", ...p(u0, 0), ...p(u1, 0), ...p(u1, d), ...p(u0, d), r2(y), f.slice(0, -5)]);
    };
    buildBuilding(new Sink(3000), b, 1);
  }
}
writeFileSync(out, JSON.stringify(rows));
console.log(rows.length, "fire escapes");
