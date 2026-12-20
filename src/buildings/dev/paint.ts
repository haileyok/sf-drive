/** node src/buildings/dev/paint.ts [tile ...]: how often neighbours have nearly the same wall, before and after `paintStreet`. */
import { readFileSync } from "node:fs";
import { paintStreet, scheme } from "../palette";
import type { Building } from "../types";

const lum = (m: { r: number; g: number; b: number }) => [m.r, m.g, m.b];
for (const t of process.argv.slice(2)) {
  const list: Building[] = JSON.parse(readFileSync(`${process.env.SFROOT ?? process.cwd()}/public/data/buildings/${t}.json`, "utf8")).buildings;
  const c = list.map((b) => { const r = b.parts[0].ring; let x = 0, z = 0; for (let i = 0; i < r.length; i += 2) { x += r[i]; z += r[i + 1]; } return [(x / r.length) * 2, (z / r.length) * 2]; });
  const same = () => { const w = list.map((b) => lum(scheme(b).body)); let n = 0, all = 0; list.forEach((_, i) => list.forEach((_, j) => { if (j <= i || Math.hypot(c[i][0] - c[j][0], c[i][1] - c[j][1]) > 11) return; all++; if (Math.hypot(w[i][0] - w[j][0], w[i][1] - w[j][1], w[i][2] - w[j][2]) < 28) n++; })); return `${n} of ${all}`; };
  const before = same(), a = performance.now();
  paintStreet(list);
  console.log(t, "alike", before, "->", same(), (performance.now() - a).toFixed(1), "ms");
}
