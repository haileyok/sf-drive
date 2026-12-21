/**
 * node near.js <dir with building tiles> [x] [z] [pixels of the picture's height]: what the fronts around a place show of each picture of a material. How near the nearest wall
 * with it is that faces the place, and for pictures with 256, 512 and 1024 pixels a side how much of the view (in square degrees) shows their pixels larger than those of the
 * screen. blender/facades/bundle.py knows from this which pictures the first look at the start needs large. Trees and houses in between are not taken away.
 */
import { existsSync, readFileSync } from "node:fs";
import { buildBuilding } from "../building";
import { LAYERS } from "../layers";
import { paintStreet } from "../palette";
import { Sink } from "../sink";
import type { TileJson } from "../types";

const [dir, X = "-1560", Z = "-250", high = "1440"] = process.argv.slice(2), x = +X, z = +Z, pixel = (2 * Math.tan((55 * Math.PI) / 360)) / +high, SIZES = [256, 512, 1024];
const got: Record<string, { d: number; id: string; all: number; coarse: number[] }> = {};
for (let j = Math.floor((z - 200) / 256); j <= Math.floor((z + 200) / 256); j++) for (let i = Math.floor((x - 200) / 256); i <= Math.floor((x + 200) / 256); i++) {
  const f = `${dir}/${i}_${j}.json`;
  if (!existsSync(f)) continue;
  const json = JSON.parse(readFileSync(f, "utf8")) as TileJson;
  paintStreet(json.buildings);
  for (const b of json.buildings) {
    if (b.landmark) continue;
    const s = new Sink(20000, 0), ex = x - i * 256, ez = z - j * 256;
    buildBuilding(s, b, 0, true);
    for (const m of s.finish()) {
      const P = m.attributes.position.data as Float32Array, U = m.attributes.fuv.data as Float32Array, D = m.attributes.fdat.data as Uint8Array;
      for (let t = 0; t < (m as { uses: number[] }).uses[1]; t += 3) {
        const [a, c, e] = [m.index[t], m.index[t + 1], m.index[t + 2]], layer = LAYERS[D[a * 4]];
        if (!layer) continue;
        const v = (n: number, k: number) => P[n * 3 + k], y = (b as { ground?: number }).ground ?? 0;
        void y;
        const p = [0, 1, 2].map((k) => v(c, k) - v(a, k)), q = [0, 1, 2].map((k) => v(e, k) - v(a, k)), n = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]], area = Math.hypot(...n) / 2;
        if (area < 1e-6) continue;
        const mx = (v(a, 0) + v(c, 0) + v(e, 0)) / 3 - ex, mz = (v(a, 2) + v(c, 2) + v(e, 2)) / 3 - ez, d = Math.hypot(mx, mz), dir = -(mx * n[0] + mz * n[2]) / (d * area * 2), cos = Math.abs(dir);
        if (d > 200 || cos < 0.03) continue;
        // metres that one tile of the picture covers
        const uv = Math.abs((U[c * 2] - U[a * 2]) * (U[e * 2 + 1] - U[a * 2 + 1]) - (U[c * 2 + 1] - U[a * 2 + 1]) * (U[e * 2] - U[a * 2])) / 2, size = layer.size || Math.sqrt(area / Math.max(uv, 1e-9));
        const g = (got[layer.name] ??= { d: 1e9, id: "", all: 0, coarse: [0, 0, 0] }), sq = ((area * cos) / (d * d)) * 3283 * (s ? 0.5 : 1);
        g.all += sq;
        if (d < g.d) { g.d = d; g.id = b.id ?? ""; }
        SIZES.forEach((w, k) => { if (size / w > d * pixel) g.coarse[k] += sq; });
      }
    }
  }
}
console.log("material".padEnd(12), "nearest", "square degrees".padStart(16), ...SIZES.map((w) => `coarse at ${w}`.padStart(16)));
for (const [k, g] of Object.entries(got).sort((a, b) => a[1].d - b[1].d)) console.log(k.padEnd(12), g.d.toFixed(1).padStart(7), g.all.toFixed(2).padStart(16), ...g.coarse.map((v) => v.toFixed(3).padStart(16)), " ", g.id);
