/** node src/buildings/dev/fine.ts [tile ...]: triangles, bytes, build time and sanity of the fine fronts (relief.ts), and the row table of level 1. */
import { readFileSync } from "node:fs";
import { buildTile } from "../index";
import type { HouseMesh } from "../sink";
import { ROW } from "../types";

for (const t of process.argv.slice(2)) {
  const json = JSON.parse(readFileSync(`${process.env.SFROOT ?? process.cwd()}/public/data/buildings/${t}.json`, "utf8"));
  const table = buildTile(json, 0, { rows: true }).find((m) => m.name === "table")!.attributes.table.data, base = buildTile(json, 0), n = table.length / ROW, uses = (i: number) => (base[i] as HouseMesh).uses[1];
  let solid = 0, glass = 0;
  for (let i = 0; i < n; i++) { solid += table[i * ROW + 14]; glass += table[i * ROW + 16]; }
  if (solid !== uses(0) || glass !== uses(1)) console.log(t, "TABLE DOES NOT ADD UP", solid, uses(0), glass, uses(1));
  const by: Record<string, number[]> = {}, worst: [number, string][] = [];
  let bytes = 0, bad = 0, flip = 0, ms = 0, out = 0;
  const flips: Record<string, number> = {};
  for (let i = 0; i < n; i++) {
    const b = json.buildings[i];
    if (!Number.isFinite(table[i * ROW + 1])) continue;
    const a = performance.now(), m = buildTile(json, 0, { ids: [i], fine: true });
    ms += performance.now() - a;
    let tris = 0;
    // reach of the plain version, for things that stick out
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const [q, s, c] of [[base[0], 13, 14], [base[1], 15, 16]] as const) for (let k = table[i * ROW + s]; k < table[i * ROW + s] + table[i * ROW + c]; k++) for (let e = 0; e < 3; e++) { const v = q.attributes.position.data[q.index[k] * 3 + e]; lo[e] = Math.min(lo[e], v); hi[e] = Math.max(hi[e], v); }
    for (const q of m) {
      tris += q.index.length / 3; bytes += q.index.byteLength + Object.values(q.attributes).reduce((c, k) => c + k.data.byteLength, 0);
      const p = q.attributes.position.data, N = q.attributes.normal.data, I = q.index;
      for (let k = 0; k < p.length; k++) { if (!Number.isFinite(p[k])) bad++; if (p[k] < lo[k % 3] - 0.5 || p[k] > hi[k % 3] + 0.5) out++; }
      for (let k = 0; k < I.length; k += 3) {
        const a = I[k] * 3, b2 = I[k + 1] * 3, c = I[k + 2] * 3, e = [p[b2] - p[a], p[b2 + 1] - p[a + 1], p[b2 + 2] - p[a + 2]], f = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
        const x = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]], l = Math.hypot(...x), d = I[k] * 4;
        if (l > 1e-7 && (x[0] * N[d] + x[1] * N[d + 1] + x[2] * N[d + 2]) / l > 25) { flip++; flips[b.style] = (flips[b.style] ?? 0) + 1; }
      }
    }
    (by[b.style] ??= []).push(tris); worst.push([tris, `${b.id} ${b.style}`]);
  }
  worst.sort((a, b) => b[0] - a[0]);
  console.log(t, `${(bytes / 1e6).toFixed(0)} MB ${ms.toFixed(0)} ms NaN ${bad} flipped ${flip} outside ${out}`, flips);
  for (const [k, v] of Object.entries(by)) { v.sort((a, b) => a - b); console.log("  ", k.padEnd(16), String(v.length).padStart(4), `median ${(v[v.length >> 1] / 1000).toFixed(1)}k max ${(v[v.length - 1] / 1000).toFixed(1)}k`); }
  console.log("  ", worst.slice(0, 5).map((w) => `${w[1]} ${(w[0] / 1000).toFixed(0)}k`).join(", "));
}
