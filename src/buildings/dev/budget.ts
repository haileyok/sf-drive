/** node src/buildings/dev/budget.ts [tile ...]: triangles per building at every level, and which parts of the city they belong to. */
import { readFileSync } from "node:fs";
import { buildTile } from "../index";

for (const t of process.argv.slice(2)) {
  const json = JSON.parse(readFileSync(`${process.env.SFROOT ?? process.cwd()}/public/data/buildings/${t}.json`, "utf8")), n = json.buildings.length;
  const line = ([0, 1, 2, 3] as const).map((l) => { const m = buildTile(json, l); return `L${l} ${m.map((q) => (q.index.length / 3e3).toFixed(0)).join("+")}k tris (${(m.reduce((a, q) => a + q.index.length, 0) / 3 / n).toFixed(0)} each)`; });
  console.log(t, `${n} buildings`, line.join(", "));
  const by: Record<string, number[]> = {};
  for (const b of json.buildings) { const a = (by[b.style] ??= [0, 0, 0, 0, 0]); a[4]++; for (const l of [0, 1, 2, 3] as const) a[l] += buildTile({ buildings: [b] }, l).reduce((c, q) => c + q.index.length / 3, 0); }
  for (const [k, a] of Object.entries(by)) console.log("  ", k.padEnd(16), String(a[4]).padStart(4), a.slice(0, 4).map((v) => (v / a[4]).toFixed(0)).join(" / "));
}
