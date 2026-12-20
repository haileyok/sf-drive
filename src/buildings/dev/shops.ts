/** node src/buildings/dev/shops.ts [tile ...]: street walls with a shop in the data, and shop fronts drawn, by style. */
import { readFileSync } from "node:fs";
import { buildTile } from "../index";
import { shopProbe } from "../parts";
import type { Building } from "../types";

const all: Record<string, [number, number, number]> = {};
for (const t of process.argv.slice(2)) {
  const list: Building[] = JSON.parse(readFileSync(`${process.env.SFROOT ?? process.cwd()}/public/data/buildings/${t}.json`, "utf8")).buildings;
  for (const b of list) {
    const e = b.parts.flatMap((p) => p.edges).filter((e) => e?.k === "street" && e.shop).length;
    if (!e) continue;
    let n = 0;
    shopProbe.on = () => { n++; };
    buildTile({ buildings: [b] } as never, 0);
    const a = (all[b.style] ??= [0, 0, 0]);
    a[0]++; if (n) a[1]++; a[2] += n;
  }
}
for (const [k, v] of Object.entries(all)) console.log(k.padEnd(16), "buildings", v[0], "with shop fronts", v[1], "fronts", v[2]);
