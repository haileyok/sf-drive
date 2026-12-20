/**
 * node doors.js <dir with building tiles> <out.json> [steps|all]: every door, flight of steps and garage door that the street fronts get, in world metres.
 * pipeline/buildings_doors.py runs it. Columns: building id, kind, x, z of the middle on the wall, nx, nz out of the wall, width,
 * level of the sill, how far the steps reach out, level at their foot, lowest point of their sides, distance to the kerb, whether it is a flight that buildings_ground.py fits to the ground, porch, tile. steps: as if `steps` had not been solved yet; all: nor garages left out.
 */
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { buildBuilding } from "../building";
import { type Opening, probe } from "../facade";
import { Sink } from "../sink";
import type { TileJson } from "../types";

const [dir, out, raw] = process.argv.slice(2), rows: (string | number)[][] = [], r3 = (v: number) => Math.round(v * 1000) / 1000;
for (const f of readdirSync(dir).filter((n) => n.endsWith(".json")).sort()) {
  const [i, j] = f.slice(0, -5).split("_").map(Number), json = JSON.parse(readFileSync(`${dir}/${f}`, "utf8")) as TileJson;
  for (const b of json.buildings) {
    if (b.landmark) continue;
    if (raw) b.steps = undefined;
    if (raw === "all") b.shut = undefined;
    probe.on = (o: Opening) => {
      const u = (o.u0 + o.u1) / 2;
      rows.push([b.id ?? "", o.kind, r3(o.F.x(u, 0) + i * 256), r3(o.F.z(u, 0) + j * 256), r3(o.F.nx), r3(o.F.nz), r3(o.u1 - o.u0), r3(o.y), r3(o.out), r3(o.foot), r3(o.bottom), r3(o.kerb), +o.steps, +o.porch, f.slice(0, -5)]);
    };
    // the plain version has the same doors and is quicker to make
    buildBuilding(new Sink(3000), b, 1);
  }
}
writeFileSync(out, JSON.stringify(rows));
console.log(rows.length, "openings");
