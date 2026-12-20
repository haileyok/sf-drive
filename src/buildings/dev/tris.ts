/**
 * node tris.js <dir with building tiles> [style or id] [who]: builds every house at every level. Triangles by style: in the picture, in the finest of the
 * sun's maps, in the second; and what goes wrong. `who`: which functions the triangles in the two maps come from, for the forms next to the camera.
 */
import { readFileSync, readdirSync } from "node:fs";
import { buildBuilding } from "../building";
import { paintStreet } from "../palette";
import { Sink } from "../sink";
import type { Lod, TileJson } from "../types";

const made: Record<string, Record<string, [number, number]>> = {};
let houses = 0;
const [dir, only, who] = process.argv.slice(2), sum: Record<string, number[]> = {}, big: Record<string, [number, string]> = {};
/** Notes for every triangle of the maps which function outside sink.ts asked for it. */
function spy(s: Sink, form: string): void {
  const M = (made[form] ??= {});
  for (const B of [s.solid, s.glass]) {
    let sort = 0, m0 = 0, by = "";
    const close = () => { if (sort > 0 && B.m > m0) { const e = (M[by] ??= [0, 0]), n = (B.m - m0) / 3; e[0] += n; if (sort === 2 || sort === 3) e[1] += n; } };
    const old = B.sort.bind(B);
    B.sort = (c: number) => {
      close();
      Error.stackTraceLimit = 14;
      const L = (new Error().stack ?? "").split("\n").slice(2).map((l) => l.trim().split(" ")[1] ?? ""), k = L.findIndex((l) => !/^(Sink|Buf|Object|B)\.|^edge|^fan|^split|^p$/.test(l) && !l.includes("/"));
      by = `${L[Math.max(0, k)]} < ${L[k + 1]} (${L[Math.max(0, k - 1)].replace("Sink.", "")})`; sort = c; m0 = B.m; old(c);
    };
  }
}

for (const f of readdirSync(dir).filter((n) => n.endsWith(".json")).sort()) {
  const json = JSON.parse(readFileSync(`${dir}/${f}`, "utf8")) as TileJson;
  paintStreet(json.buildings);
  for (const b of json.buildings) {
    if (b.landmark || (only && b.style !== only && b.id !== only)) continue;
    const S = (sum[b.style] ??= Array<number>(16).fill(0));
    S[0]++; houses++;
    for (const [i, [lod, fine]] of ([[0, true], [0, false], [1, false], [2, false], [3, false]] as [Lod, boolean][]).entries()) {
      const s = new Sink(20000, i), t0 = performance.now();
      if (who && i < 3) spy(s, ["joinery", "level 0", "level 1"][i]);
      try {
        buildBuilding(s, b, lod, fine);
        let n = 0;
        for (const m of s.finish()) {
          const u = m.uses;
          n += u[1] / 3; S[i * 3 + 2] += u[3] / 3; S[i * 3 + 3] += u[5] / 3;
        }
        for (const m of s.finish()) for (const v of m.attributes.position.data as Float32Array) if (!Number.isFinite(v)) { console.log("not a number", f, b.id, i, m.name); break; }
        S[i * 3 + 1] += n;
        if (!i && n > (big[b.style]?.[0] ?? 0)) big[b.style] = [n, `${b.id} ${f}`];
      } catch (e) { console.log("failed", f, b.id, i, (e as Error).message); }
      if (performance.now() - t0 > 400) console.log("slow", f, b.id, i, Math.round(performance.now() - t0), "ms");
    }
  }
}
console.log("style".padEnd(16), "houses", ...["joinery", "level 0", "level 1", "level 2", "level 3"].map((t) => t.padStart(12) + "   near second"));
for (const [k, [n, ...v]] of Object.entries(sum)) console.log(k.padEnd(16), String(n).padStart(6), ...v.map((x, i) => String(Math.round(x / n)).padStart(i % 3 ? 7 : 12)), "  most", ...big[k]);
for (const f of ["joinery", "level 0", "level 1"]) if (made[f]) console.log(`\n${f}: near, second\n` + Object.entries(made[f]).sort((a, b) => b[1][0] + b[1][1] - a[1][0] - a[1][1]).slice(0, 34).map(([k, [a, b]]) => `${String(Math.round(a / houses)).padStart(8)} ${String(Math.round(b / houses)).padStart(7)}  ${k}`).join("\n"));
