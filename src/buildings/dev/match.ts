/** node match.js [tile ...]: do LOD0 and LOD1 show the same windows? Compares cell origin, opening, seed, use and sash of every window, and flipped cornice pieces. */
import { readFileSync } from "node:fs";
import { buildTile } from "../index";
import type { Lod, TileJson } from "../types";

interface W { x: number; y: number; z: number; key: string }
/** World position of the lower left corner of every opening, with what the shader makes its random choices from. */
function windows(json: TileJson, lod: Lod): W[] {
  const m = buildTile(json, lod).find((q) => q.name === "facade_glass"), out: W[] = [];
  if (!m) return out;
  const A = m.attributes, P = A.position.data, U = A.fuv.data, N = A.normal.data, D = A.fdat.data, V = A.fwin.data, V2 = A.fwin2.data;
  for (let v = 0; v < m.vertexCount; v += 4) {
    const nx = N[v * 4] / 127, nz = N[v * 4 + 2] / 127, l = Math.hypot(nx, nz) || 1, tx = -nz / l, tz = nx / l;
    const cw = V[v * 4] * 0.05, ch = V[v * 4 + 1] * 0.025, ww = V[v * 4 + 2] * 0.025, sill = V2[v * 4] * 0.025;
    const u0 = U[v * 2], v0 = U[v * 2 + 1], u1 = U[(v + 3) * 2], v1 = U[(v + 1) * 2 + 1];
    for (let i = Math.floor(u0 / cw + 0.02); i * cw < u1 - 0.02; i++) for (let j = Math.floor(v0 / ch + 0.02); j * ch < v1 - 0.02; j++) {
      const ou = i * cw + (cw - ww) / 2, ov = j * ch + sill, mu = ou + ww / 2;
      if (mu < u0 || mu > u1 || ov + 0.05 < v0 || ov + 0.05 > v1) continue;
      out.push({ x: P[v * 3] + tx * (ou - u0), y: P[v * 3 + 1] + (ov - v0), z: P[v * 3 + 2] + tz * (ou - u0), key: [i, j, D[v * 4 + 1], D[v * 4 + 3], V[v * 4], V[v * 4 + 1], V[v * 4 + 2], V[v * 4 + 3], V2[v * 4], V2[v * 4 + 3]].join() });
    }
  }
  return out;
}
for (const t of process.argv.slice(2)) {
  const json = JSON.parse(readFileSync(`${process.env.SFROOT}/public/data/buildings/${t}.json`, "utf8")) as TileJson;
  const a = windows(json, 0), b = windows(json, 1), grid = new Map<string, W[]>();
  for (const w of b) { const k = `${Math.round(w.x)},${Math.round(w.y)},${Math.round(w.z)}`; (grid.get(k) ?? grid.set(k, []).get(k)!).push(w); }
  let same = 0, moved = 0, other = 0, none = 0, far = 0;
  const why = new Map<string, number>();
  for (const w of a) {
    let best: W | null = null, bd = 0.9;
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++) for (const o of grid.get(`${Math.round(w.x) + i},${Math.round(w.y) + j},${Math.round(w.z) + k}`) ?? []) { const d = Math.hypot(o.x - w.x, o.y - w.y, o.z - w.z) + (o.key === w.key ? 0 : 0.2); if (d < bd) { bd = d; best = o; } }
    if (!best) { none++; continue; }
    if (best.key !== w.key) { other++; const p = w.key.split(","), q = best.key.split(","), n = ["cell u", "cell v", "seed", "kind", "cw", "ch", "ww", "wh", "sill", "use"].filter((_, i) => p[i] !== q[i]).join("+"); why.set(n, (why.get(n) ?? 0) + 1); continue; }
    // the glass lies behind the wall at LOD0, so up to its recess is fine
    const h = Math.hypot(best.x - w.x, best.z - w.z), dy = Math.abs(best.y - w.y);
    far = Math.max(far, dy);
    if (h < 1.05 && dy < 0.03) same++; else moved++;
  }
  console.log(t.padEnd(7), `LOD0 ${a.length} LOD1 ${b.length} | same ${same} moved ${moved} other ${other} missing ${none} | max dy ${far.toFixed(3)}`, [...why].map(([k, n]) => `${k}:${n}`).join(" "));
}
