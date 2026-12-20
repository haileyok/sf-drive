/** node stray.js <dir with building tiles> [metres] [trace]: pieces of buildings that hang more than so far outside the footprint, 3 m or more above its base. */
import { readFileSync, readdirSync } from "node:fs";
import { buildBuilding } from "../building";
import { Sink } from "../sink";
import type { Building, TileJson } from "../types";

const [dir, lim = "2.6"] = process.argv.slice(2), far = Number(lim);
const dist = (b: Building, x: number, z: number): number => {
  let best = Infinity;
  for (const p of b.parts) {
    const r = p.ring, n = r.length;
    let inside = false;
    for (let i = 0, j = n - 2; i < n; j = i, i += 2) {
      const ax = r[j], az = r[j + 1], bx = r[i], bz = r[i + 1], dx = bx - ax, dz = bz - az, t = Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz || 1)));
      best = Math.min(best, Math.hypot(x - ax - dx * t, z - az - dz * t));
      if (az > z !== bz > z && x < ax + ((z - az) / (bz - az)) * dx) inside = !inside;
    }
    if (inside) return 0;
  }
  return best;
};
// who drew it: with a third argument every piece is traced to the calls behind it
const who = new Map<string, number>();
let now: Building | null = null;
if (process.argv[4]) {
  const P = Sink.prototype as unknown as Record<string, (...a: unknown[]) => unknown>;
  interface B { pos: Float32Array; n: number }
  for (const name of ["front", "frontSlant", "decal", "flat", "cross", "quad", "tri", "cap", "sweep", "shaft", "window", "bar"]) {
    const f = P[name];
    P[name] = function (this: { solid: B; glass: B }, ...a: unknown[]) {
      const get = () => (name === "window" ? this.glass : this.solid), m = get().n, r = f.apply(this, a), q = get();
      for (let v = m; v < q.n; v++) if (q.pos[v * 3 + 1] > now!.base + 6 && dist(now!, q.pos[v * 3], q.pos[v * 3 + 2]) > far) {
        const st = new Error().stack!.split("\n").slice(2, 6).map((l) => l.trim().split(" ")[1]).join(" < "), key = `${name} < ${st}`;
        who.set(key, (who.get(key) ?? 0) + 1);
        break;
      }
      return r;
    };
  }
}
let total = 0;
for (const f of readdirSync(dir).filter((n) => n.endsWith(".json"))) {
  const [i, j] = f.slice(0, -5).split("_").map(Number);
  for (const b of (JSON.parse(readFileSync(`${dir}/${f}`, "utf8")) as TileJson).buildings) {
    if (b.landmark) continue;
    for (const lod of [0, 1, 2] as const) {
      const s = new Sink(6000);
      now = b;
      buildBuilding(s, b, lod);
      let worst = 0, at = [0, 0, 0], bad = 0;
      for (const m of s.finish()) {
        const p = m.attributes.position.data;
        for (let v = 0; v < p.length; v += 3) {
          if (!Number.isFinite(p[v] + p[v + 1] + p[v + 2])) { bad++; continue; }
          if (p[v + 1] < b.base + 3) continue;
          const d = dist(b, p[v], p[v + 2]);
          if (d > worst) { worst = d; at = [p[v] + i * 256, p[v + 1], p[v + 2] + j * 256]; }
        }
      }
      if (worst > far || bad) { total++; console.log(b.id, b.style, `lod${lod}`, worst.toFixed(1), "m at", at.map((q) => q.toFixed(1)).join(" "), "base", b.base, bad ? `NaN ${bad}` : ""); }
    }
  }
}
console.log(total, "found");
for (const [k, n] of [...who].sort((a, b) => b[1] - a[1])) console.log(n, k);
