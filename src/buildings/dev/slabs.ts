/**
 * node slabs.ts DIR [tile ...] > slabs.json: where the large houses are to be cut into slabs (index.ts `pieces`), by tile and house: a direction d, and where (x, y, z)·d is each cut.
 * From the vertices of each house with all its joinery: one slab for each EACH of them, as many in each, along its longest wall, across it or upwards, whichever comes out most even (upwards only if by far), none
 * thinner than NARROW metres; each cut near its even share where it goes through the fewest triangles. pipeline/buildings_slabs.py writes them into the tiles.
 */
import { readdirSync, readFileSync } from "node:fs";
import { buildTile } from "../index";
import type { HouseMesh } from "../sink";
import type { TileJson } from "../types";

const [dir, ...some] = process.argv.slice(2), EACH = 100e3, MOST = 150e3, NARROW = 3, SLABS = 31;
const tiles = some.length ? some : readdirSync(dir).filter((f) => f.endsWith(".json")).map((f) => f.slice(0, -5));
const out: Record<string, Record<string, number[]>> = {}, r4 = (v: number) => Math.round(v * 1e4) / 1e4;
for (const t of tiles) {
  const json = JSON.parse(readFileSync(`${dir}/${t}.json`, "utf8")) as TileJson;
  json.buildings.forEach((b, i) => {
    if (b.landmark || !b.id) return;
    // walls that aren't shared, a first guess: no house has more than 200 vertices for each square metre of them
    let area = 0, long = 0, ax = 1, az = 0;
    for (const p of b.parts) {
      const r = p.ring, n = r.length / 2;
      for (let k = 0; k < n; k++) {
        const dx = r[((k + 1) % n) * 2] - r[k * 2], dz = r[((k + 1) % n) * 2 + 1] - r[k * 2 + 1], l = Math.hypot(dx, dz);
        if (p.edges?.[k]?.k !== "party") area += l * (p.y1 - p.y0);
        if (l > long) { long = l; ax = dx / l; az = dz / l; }
      }
    }
    if (area * 200 < MOST) return;
    const meshes = (buildTile(json, 0, { ids: [i], fine: true }) as HouseMesh[]).filter((m) => m.attributes.position), pos = meshes.map((m) => m.attributes.position.data), all = pos.reduce((a, p) => a + p.length / 3, 0);
    if (all <= MOST) return;
    const n = Math.min(SLABS, Math.ceil(all / EACH));
    let best: { d: number[]; at: number[]; worst: number } | null = null;
    for (const d of [[ax, 0, az], [-az, 0, ax], [0, 1, 0]]) {
      const s = new Float64Array(all);
      let o = 0;
      for (const p of pos) for (let k = 0; k < p.length; k += 3) s[o++] = p[k] * d[0] + p[k + 1] * d[1] + p[k + 2] * d[2];
      // where each triangle of the picture begins and ends along d
      const lo: number[] = [], hi: number[] = [];
      meshes.forEach((m, q) => {
        const p = pos[q], I = m.index;
        for (let t = m.uses[0]; t < m.uses[0] + m.uses[1]; t += 3) {
          const a = p[I[t] * 3] * d[0] + p[I[t] * 3 + 1] * d[1] + p[I[t] * 3 + 2] * d[2], b = p[I[t + 1] * 3] * d[0] + p[I[t + 1] * 3 + 1] * d[1] + p[I[t + 1] * 3 + 2] * d[2], c = p[I[t + 2] * 3] * d[0] + p[I[t + 2] * 3 + 1] * d[1] + p[I[t + 2] * 3 + 2] * d[2];
          lo.push(Math.min(a, b, c)); hi.push(Math.max(a, b, c));
        }
      });
      s.sort();
      const L = Float64Array.from(lo).sort(), H = Float64Array.from(hi).sort(), below = (A: Float64Array, c: number, strict: boolean) => { let a = 0, b = A.length; while (a < b) { const m = (a + b) >> 1; if (strict ? A[m] < c : A[m] <= c) a = m + 1; else b = m; } return a; };
      // how many triangles a cut there goes through: each makes new vertices
      const across = (c: number) => below(L, c, true) - below(H, c, false);
      const at: number[] = [];
      let through = 0;
      for (let j = 1; j < n; j++) {
        // near the even share, where it goes through the fewest
        let c = NaN, few = Infinity;
        for (let q = -24; q <= 24; q++) { const e = s[Math.min(all - 1, Math.max(0, Math.floor(((j + q / 96) * all) / n)))], x = across(e) * (1 + Math.abs(q) / 48); if (x < few) { few = x; c = e; } }
        if (c - (at.at(-1) ?? s[0]) >= NARROW && s[all - 1] - c >= NARROW) { at.push(c); through = Math.max(through, across(c)); }
      }
      // how many vertices the fullest slab has, and those the cuts add
      let worst = 0, from = 0;
      for (const c of [...at, Infinity]) { const k = below(s, c, true); worst = Math.max(worst, k - from); from = k; }
      worst += through * 3;
      // side by side, rather: then those far away keep a plainer form
      if (!best || worst < best.worst * (d[1] ? 0.8 : 0.97)) best = { d, at, worst };
    }
    if (best?.at.length) (out[t] ??= {})[b.id] = [...best.d.map(r4), ...best.at.map((c) => Math.round(c * 100) / 100)];
    console.error(t, b.id, b.style, all, n, best ? `${best.at.length + 1} slabs ${best.d[1] ? "up" : "along"}, fullest ${best.worst}` : "");
  });
}
console.log(JSON.stringify(out));
