/**
 * node shade.js <tile.json> <house id or number of houses> [outdir]: do the plain forms for the sun (sink.ts) throw the same shadow as what the picture shows?
 * Draws both as the sun sees them, 2 cm to the pixel, for four places of the sun, and compares how far from the sun the first surface is: share of the pixels where
 * light comes through, where the first surface lies deeper, and where it lies nearer to the sun (it would shade what one sees).
 * SUNS="height,azimuth;..." takes others. With an outdir: pictures, red = light comes through, orange = deeper, blue = nearer or nothing there, grey = depth.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { buildTile } from "../index";
import type { HouseMesh } from "../sink";
import type { TileJson } from "../types";

const [file, which, out] = process.argv.slice(2), json = JSON.parse(readFileSync(file, "utf8")) as TileJson;
const ids = json.buildings.map((b, i) => [b, i] as const).filter(([b]) => !b.landmark && (which.length < 4 || b.id === which)).slice(0, which.length < 4 ? Number(which) : 99);
const SUNS = (process.env.SUNS ?? "25,200;12,250;45,160;20,90").split(";").map((s) => s.split(",").map(Number)), STEP = 0.02;

function draw(meshes: HouseMesh[], use: number, M: number[][], box: number[], w: number, h: number): Float32Array {
  const D = new Float32Array(w * h).fill(1e9), P = (p: ArrayLike<number>, i: number) => M.map((m) => m[0] * p[i * 3] + m[1] * p[i * 3 + 1] + m[2] * p[i * 3 + 2]);
  for (const m of meshes) {
    const p = m.attributes.position.data, [at, n] = m.uses.slice(use, use + 2);
    for (let k = at; k < at + n; k += 3) {
      const [a, b, c] = [0, 1, 2].map((e) => P(p, m.index[k + e])).map((v) => [(v[0] - box[0]) / STEP, (v[1] - box[1]) / STEP, v[2]]);
      const s = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
      if (s * SIDE <= 1e-6) continue;                                         // seen from behind
      const y0 = Math.max(0, Math.ceil(Math.min(a[1], b[1], c[1]))), y1 = Math.min(h - 1, Math.floor(Math.max(a[1], b[1], c[1]))), x0 = Math.max(0, Math.ceil(Math.min(a[0], b[0], c[0]))), x1 = Math.min(w - 1, Math.floor(Math.max(a[0], b[0], c[0])));
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const u = ((b[0] - x) * (c[1] - y) - (b[1] - y) * (c[0] - x)) / s, v = ((c[0] - x) * (a[1] - y) - (c[1] - y) * (a[0] - x)) / s, q = 1 - u - v;
        if (u < -1e-6 || v < -1e-6 || q < -1e-6) continue;
        const d = u * a[2] + v * b[2] + q * c[2];
        if (d < D[y * w + x]) D[y * w + x] = d;
      }
    }
  }
  return D;
}
/** which way round a triangle runs that looks at the sun */
const SIDE = -1;

const FORMS = [["joinery, finest", true, 0, 2], ["joinery, second", true, 0, 4], ["level 0", false, 0, 4], ["level 1", false, 1, 4]] as const, sum: Record<string, number[]> = {};
for (const [b, i] of ids) for (const [name, fine, lod, use] of FORMS) {
  let mesh: HouseMesh[];
  if (lod) { const one = { ...json, buildings: [b] }; mesh = buildTile(one, 1).filter((m) => m.name !== "table") as HouseMesh[]; } else mesh = buildTile(json, 0, { ids: [i], fine }) as HouseMesh[];
  mesh = mesh.filter((m) => !m.name.startsWith("facade_panes"));
  for (const [el, az] of SUNS) {
    const e = (el * Math.PI) / 180, a = (az * Math.PI) / 180, d = [-Math.sin(a) * Math.cos(e), -Math.sin(e), -Math.cos(a) * Math.cos(e)], r = [Math.cos(a), 0, -Math.sin(a)];
    const u = [r[1] * d[2] - r[2] * d[1], r[2] * d[0] - r[0] * d[2], r[0] * d[1] - r[1] * d[0]], M = [r, u, d];
    const box = [Infinity, Infinity, -Infinity, -Infinity];
    for (const m of mesh) { const p = m.attributes.position.data; for (let k = 0; k < p.length; k += 3) { const x = r[0] * p[k] + r[1] * p[k + 1] + r[2] * p[k + 2], y = u[0] * p[k] + u[1] * p[k + 1] + u[2] * p[k + 2]; box[0] = Math.min(box[0], x); box[1] = Math.min(box[1], y); box[2] = Math.max(box[2], x); box[3] = Math.max(box[3], y); } }
    const w = Math.ceil((box[2] - box[0]) / STEP), h = Math.ceil((box[3] - box[1]) / STEP);
    if (w * h > 4e7) continue;
    const A = draw(mesh, 0, M, box, w, h), B = draw(mesh, use, M, box, w, h), img = out ? Buffer.alloc(w * h * 3) : null;
    let n = 0, gone = 0, thin = 0, more = 0, extra = 0, far = Infinity, near = -Infinity;
    for (let k = 0; k < A.length; k++) if (A[k] < 1e8) { far = Math.min(far, A[k]); near = Math.max(near, A[k]); }
    for (let k = 0; k < A.length; k++) {
      const p = A[k] < 1e8, q = B[k] < 1e8;
      if (p) n++;
      const D = p && q ? B[k] - A[k] : p ? 99 : q ? -99 : 0;
      if (D === 99) gone++; else if (D > 0.12) thin++; else if (D < -0.05 && q === p) more++; else if (q && !p) extra++;
      if (img) { const g = p ? 230 - (180 * (A[k] - far)) / (near - far) : 255, o = ((h - 1 - Math.floor(k / w)) * w + (k % w)) * 3; img[o] = D < -0.05 ? 0 : D > 0.12 ? 255 : g; img[o + 1] = D < -0.05 || D === 99 ? 0 : D > 0.12 ? 170 : g; img[o + 2] = D < -0.05 ? 255 : D > 0.12 ? 0 : g; }
    }
    const S = (sum[`${name.padEnd(16)} sun ${el} high, ${az}`] ??= [0, 0, 0, 0, 0]);
    if (process.env.EACH && (gone > n * 0.03 || more > n * 0.01)) console.log(b.id, b.style, name, el, az, ((gone / n) * 100).toFixed(1), "through", ((more / n) * 100).toFixed(1), "nearer");
    S[0] += n; S[1] += gone; S[2] += thin; S[3] += more; S[4] += extra;
    if (img) writeFileSync(`${out}/${b.id}_${name.replace(/[ ,]+/g, "_")}_${az}.ppm`, Buffer.concat([Buffer.from(`P6 ${w} ${h} 255\n`), img]));
  }
}
console.log("form and sun".padEnd(38), "light comes through", " surface 12 cm farther", " 5 cm nearer", " shadow of nothing (% of the pixels)");
for (const [k, [n, ...v]] of Object.entries(sum)) console.log(k.padEnd(38), ...v.map((c) => ((c / n) * 100).toFixed(2).padStart(16)));
