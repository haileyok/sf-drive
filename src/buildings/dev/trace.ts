/** node trace.js [tile ...]: which calls produce flipped or broken quads. */
import { readFileSync } from "node:fs";
import { buildTile } from "../index";
import { Sink } from "../sink";
import type { Lod } from "../types";

const count = new Map<string, number>();
const P = Sink.prototype as unknown as Record<string, (...a: unknown[]) => unknown>;
interface B { pos: Float32Array; nor: Int8Array; idx: Uint32Array; m: number }
for (const name of ["front", "frontSlant", "decal", "flat", "cross", "quad", "cap", "sweep", "shaft", "window"]) {
  const f = P[name];
  P[name] = function (this: { solid: B; glass: B }, ...a: unknown[]) {
    const b = name === "window" ? this.glass : this.solid, m = b.m, r = f.apply(this, a), q = name === "window" ? this.glass : this.solid;
    let bad = "";
    for (let i = m; i < q.m; i += 3) {
      const A = q.idx[i] * 3, C = q.idx[i + 1] * 3, D = q.idx[i + 2] * 3, p = q.pos, k = q.idx[i] * 4;
      const e = [p[C] - p[A], p[C + 1] - p[A + 1], p[C + 2] - p[A + 2]], g = [p[D] - p[A], p[D + 1] - p[A + 1], p[D + 2] - p[A + 2]];
      const x = (e[1] * g[2] - e[2] * g[1]) * q.nor[k] + (e[2] * g[0] - e[0] * g[2]) * q.nor[k + 1] + (e[0] * g[1] - e[1] * g[0]) * q.nor[k + 2];
      if (!Number.isFinite(x)) bad = "NaN"; else if (x > 1.3e-4) bad ||= "flip";
    }
    if (bad) { const s = new Error().stack!.split("\n").slice(2, 6).map((l) => l.trim().split(" ")[1]).join(" < "); const key = `${bad} ${name} < ${s}`; count.set(key, (count.get(key) ?? 0) + 1); }
    return r;
  };
}
for (const t of process.argv.slice(2)) for (const lod of [0, 1] as Lod[]) buildTile(JSON.parse(readFileSync(`${process.env.SFROOT}/public/data/buildings/${t}.json`, "utf8")), lod);
for (const [k, n] of [...count].sort((a, b) => b[1] - a[1])) console.log(n, k);
