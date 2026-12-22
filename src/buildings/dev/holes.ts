/**
 * node holes.js <tile.json> <"=" and a house id, or a number of houses> [outdir]: places where one looks into a house through a gap. From twelve sides, 1 cm to the pixel, below
 * 7 m over the pavement: if the first surface that a ray meets is seen from behind and nothing closes the gap within 35 cm, whatever lies beyond the house shows there. Joinery only. Houses that stand wall to wall with it are there as well.
 * With an outdir: pictures, red = gap, grey = depth. STYLE=storefront takes only houses of one style. WHERE=20 lists every gap larger than 20 cm2.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { buildTile } from "../index";
import type { HouseMesh } from "../sink";
import { ROW, type TileJson } from "../types";

const [file, which, out] = process.argv.slice(2), json = JSON.parse(readFileSync(file, "utf8")) as TileJson, STEP = 0.01, TOP = Number(process.env.TOP ?? 7);
const ids = json.buildings.map((b, i) => [b, i] as const).filter(([b]) => !b.landmark && (!process.env.STYLE || b.style === process.env.STYLE) && (which[0] !== "=" || b.id === which.slice(1))).slice(0, which[0] !== "=" ? Number(which) : 99);
let all = 0;
/** by house: the box around it, for finding those that stand wall to wall */
const table = buildTile(json, 1, { rows: true }).find((m) => m.name === "table")!.attributes.table.data, boxes = new Map<number, number[]>();
// a large house has a row for each slab (index.ts `pieces`)
for (let h = 0; h < table.length / ROW; h++) { const i = Math.floor(table[h * ROW]), q = Array.from(table.subarray(h * ROW + 7, h * ROW + 13)), was = boxes.get(i); boxes.set(i, was ? q.map((v, k) => (k < 3 ? Math.min(v, was[k]) : Math.max(v, was[k]))) : q); }
for (const [b, i] of ids) {
  let open_ = 0;
  const own = buildTile(json, 0, { ids: [i], fine: true }) as HouseMesh[], me = boxes.get(i);
  if (!me) continue;
  const beside = [...boxes].filter(([k, q]) => k !== i && [0, 2].every((c) => q[c] < me[c + 3] + 0.4 && q[c + 3] > me[c] - 0.4)).map(([k]) => k), mesh = [...own, ...(buildTile(json, 0, { ids: beside }) as HouseMesh[])], sums: string[] = [];
  for (let az = 0; az < 360; az += 30) for (const el of [-8, 8]) {
    const e = (el * Math.PI) / 180, a = (az * Math.PI) / 180, d = [Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)], r = [Math.cos(a), 0, -Math.sin(a)];
    const u = [d[1] * r[2] - d[2] * r[1], d[2] * r[0] - d[0] * r[2], d[0] * r[1] - d[1] * r[0]], M = [r, u, d], box = [Infinity, Infinity, -Infinity, -Infinity];
    const S = mesh.map((m) => { const p = m.attributes.position.data, o = new Float32Array(p.length); for (let k = 0; k < p.length; k += 3) for (let c = 0; c < 3; c++) o[k + c] = M[c][0] * p[k] + M[c][1] * p[k + 1] + M[c][2] * p[k + 2]; return o; });
    own.forEach((m, q) => { const p = m.attributes.position.data; for (let k = 0; k < p.length; k += 3) { if (p[k + 1] > b.base + TOP || p[k + 1] < b.base - 1) continue; box[0] = Math.min(box[0], S[q][k]); box[1] = Math.min(box[1], S[q][k + 1]); box[2] = Math.max(box[2], S[q][k]); box[3] = Math.max(box[3], S[q][k + 1]); } });
    const w = Math.ceil((box[2] - box[0]) / STEP), h = Math.ceil((box[3] - box[1]) / STEP);
    if (!(w * h < 6e7)) continue;
    const D = new Float32Array(w * h).fill(1e9), E = new Float32Array(w * h).fill(1e9), back = new Uint8Array(w * h);
    mesh.forEach((m, q) => {
      const p = S[q], [at, n] = m.uses, I = m.index;
      for (let k = at; k < at + n; k += 3) {
        const A = I[k] * 3, B = I[k + 1] * 3, C = I[k + 2] * 3, ax = (p[A] - box[0]) / STEP, ay = (p[A + 1] - box[1]) / STEP, bx = (p[B] - box[0]) / STEP, by = (p[B + 1] - box[1]) / STEP, cx = (p[C] - box[0]) / STEP, cy = (p[C + 1] - box[1]) / STEP, s = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (Math.abs(s) < 1e-6) continue;
        for (let y = Math.max(0, Math.ceil(Math.min(ay, by, cy))); y <= Math.min(h - 1, Math.max(ay, by, cy)); y++) for (let x = Math.max(0, Math.ceil(Math.min(ax, bx, cx))); x <= Math.min(w - 1, Math.max(ax, bx, cx)); x++) {
          const U = ((bx - x) * (cy - y) - (by - y) * (cx - x)) / s, V = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) / s;
          if (U < -1e-6 || V < -1e-6 || U + V > 1 + 1e-6) continue;
          const z = U * p[A + 2] + V * p[B + 2] + (1 - U - V) * p[C + 2], o = y * w + x;
          if (s < 0) E[o] = Math.min(E[o], z); else D[o] = Math.min(D[o], z);
        }
      }
    });
    for (let o = 0; o < D.length; o++) if (E[o] < D[o] - 0.35) back[o] = 1;   // what lies right behind closes it
    // rays that are still under the ground where the house begins don't count
    if (el > 0) for (let x = 0; x < w; x++) {
      let front = Infinity;
      for (let y = 0; y < h; y++) front = Math.min(front, D[y * w + x]);
      for (let y = 0; y < h; y++) if ((b.base + 0.4 - (box[1] + y * STEP) * u[1]) / d[1] > front) back[y * w + x] = 0;
    }
    let n = 0;
    // single pixels are the rounding at the edges
    for (let y = 1; y + 1 < h; y++) for (let x = 1; x + 1 < w; x++) { const o = y * w + x; if (back[o] && back[o - 1] + back[o + 1] + back[o - w] + back[o + w] > 1) { back[o] = 2; n++; } else if (back[o]) back[o] = 1; }
    if (n > w * h * 0.03) { open_++; continue; }                               // a side without a wall: another house stands there
    if (n > 30) sums.push(`${az}/${el}: ${n}`);
    if (process.env.WHERE) {
      // the gaps one by one: how many cm2, and where the ray enters the house
      const todo: number[] = [];
      for (let o = 0; o < back.length; o++) if (back[o] === 2) {
        let c = 0, X = 0, Y = 0, Z = 0; todo.push(o); back[o] = 3;
        while (todo.length) { const q = todo.pop()!; c++; X += q % w; Y += Math.floor(q / w); Z += E[q]; for (const t of [q - 1, q + 1, q - w, q + w, q - w - 1, q - w + 1, q + w - 1, q + w + 1]) if (back[t] === 2) { back[t] = 3; todo.push(t); } }
        if (c < Number(process.env.WHERE)) continue;
        const v = [box[0] + (X / c) * STEP, box[1] + (Y / c) * STEP, Z / c], at = [0, 1, 2].map((k) => r[k] * v[0] + u[k] * v[1] + d[k] * v[2]);
        console.log(`  ${b.id} from ${az}/${el}: ${c} cm2 at ${at.map((t) => t.toFixed(2)).join(" ")}, ${(at[1] - b.base).toFixed(2)} above the ground`);
      }
    }
    all += n;
    if (out && n > 30) {
      let lo = Infinity, hi = -Infinity; for (const z of D) if (z < 1e8) { lo = Math.min(lo, z); hi = Math.max(hi, z); }
      const img = Buffer.alloc(w * h * 3, 255);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const o = (h - 1 - y) * w + x, t = (y * w + x) * 3, g = D[o] < 1e8 ? 235 - (190 * (D[o] - lo)) / (hi - lo) : 255; img[t] = back[o] > 1 ? 255 : g; img[t + 1] = back[o] > 1 ? 0 : g; img[t + 2] = back[o] > 1 ? 0 : g; }
      writeFileSync(`${out}/hole_${b.id}_${az}_${el}.ppm`, Buffer.concat([Buffer.from(`P6 ${w} ${h} 255\n`), img]));
    }
  }
  if (sums.length) console.log(b.id, b.style, "cm2", sums.join("  "), open_ ? `(${open_} views on open sides left out)` : "");
}
console.log(ids.length, "houses,", all, "cm2 of gaps in 24 views each");
