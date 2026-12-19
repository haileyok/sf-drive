/** node src/buildings/dev/bench.ts [tile ...]: triangles, bytes, build times and sanity checks of the generator. */
import { readFileSync } from "node:fs";
import { buildTile } from "../index";
import type { Lod } from "../types";

const tiles = process.argv.slice(2).length ? process.argv.slice(2) : ["-7_-1", "-8_-6", "-7_-7", "5_7", "3_4", "4_1"];
for (const t of tiles) {
  const json = JSON.parse(readFileSync(`${process.env.SFROOT ?? process.cwd()}/public/data/buildings/${t}.json`, "utf8"));
  const line: string[] = [];
  for (const lod of [0, 1, 2] as Lod[]) {
    let ms = Infinity, m = buildTile(json, lod);
    for (let i = 0; i < 3; i++) { const a = performance.now(); m = buildTile(json, lod); ms = Math.min(ms, performance.now() - a); }
    const tris = m.reduce((a, q) => a + q.index.length / 3, 0), bytes = m.reduce((a, q) => a + q.index.byteLength + Object.values(q.attributes).reduce((c, k) => c + k.data.byteLength, 0), 0);
    let bad = 0, flip = 0;
    for (const q of m) {
      const p = q.attributes.position.data, n = q.attributes.normal.data, I = q.index;
      for (let i = 0; i < p.length; i++) if (!Number.isFinite(p[i])) bad++;
      for (let i = 0; i < I.length; i += 3) {
        const a = I[i] * 3, b = I[i + 1] * 3, c = I[i + 2] * 3;
        const e = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]], f = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
        const x = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]], k = I[i] * 4;
        // counter-clockwise from outside in a left-handed frame: the algebraic cross product points inwards
        if (x[0] * n[k] + x[1] * n[k + 1] + x[2] * n[k + 2] > 1e-6 * 127) flip++;
      }
    }
    line.push(`LOD${lod} ${Math.round(tris / 100) / 10}k tris ${(bytes / 1e6).toFixed(1)} MB ${ms.toFixed(0)} ms${bad ? ` NaN ${bad}` : ""}${flip ? ` FLIPPED ${flip}` : ""}`);
  }
  console.log(t.padEnd(7), String(json.buildings.length).padStart(3), "buildings |", line.join(" | "));
}
