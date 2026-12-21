/**
 * node facing.js <dir with building tiles> [every how many tiles] [furniture.bin]: is what facing.ts leaves out never seen? For the blocks, tiles and houses of every so many tiles, eyes and suns
 * at random places: every triangle whose front looks at the eye, or anywhere within the slack, has to be in one of the groups that are drawn. Corners as the graphics card has them.
 * Then what is left out: triangles that are drawn and that look at the eye, and in how many pieces, by what they are, for gaps of 0 to 200 triangles drawn along.
 */
import { readFileSync, readdirSync } from "node:fs";
import { facing, GROUPS, lit, NOON, PAIRS, UNIT } from "../facing";
import { buildTile, furnish } from "../index";
import { FURNITURE } from "../layers";
import type { HouseMesh } from "../sink";
import { BLOCK, HOUSES, type TileJson } from "../types";

const [dir, every = "9", goods] = process.argv.slice(2), into = new Uint8Array(PAIRS * 2 + 2), GAPS = [0, 40, 100, 200];
let seed = 7;
const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) & 0x7fffffff) >>> 8) / 0x7fffff;
if (goods) await furnish(`data:;base64,${readFileSync(goods).toString("base64")}`);
/** what: triangles, those that face the eye, those that are drawn, units, then pieces for each gap, and triangles for each gap */
const sum: Record<string, number[]> = {};
let wrong = 0, asked = 0, dark = 0;

/** As in houses.ts the answer stands behind another number, whatever that is. */
const at0 = (a: Uint8Array): number => { a[0] = rnd() * 5; return 1; };
/** Corner i of a mesh in 1/4096 m, whole numbers; `rough`: as the maps of the sun have it. */
const corner = (p: ArrayLike<number>, i: number, rough: boolean, out: number[]) => {
  const x = Math.floor(p[i * 3] * 4096 + 0.5), y = Math.floor(p[i * 3 + 1] * 2048 + 0.5) * 2, z = Math.floor(p[i * 3 + 2] * 4096 + 0.5);
  if (rough) { out[0] = Math.floor(x / 8) * 8; out[1] = Math.floor(y / 4) * 4; out[2] = Math.floor(z / 8) * 8; } else { out[0] = x; out[1] = y; out[2] = z; }
};
/** Twice the area times the way its front looks, in whole numbers. */
const front = (p: ArrayLike<number>, I: Uint32Array, k: number, rough: boolean, a: number[]): number[] => {
  const b = [0, 0, 0], c = [0, 0, 0];
  corner(p, I[k], rough, a); corner(p, I[k + 1], rough, b); corner(p, I[k + 2], rough, c);
  const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
  return [uz * vy - uy * vz, ux * vz - uz * vx, uy * vx - ux * vy];
};

/** Does furniture.ts show what stands in a shop to somebody at e? `uv` of its corner i, whose place is p. */
const shown = (uv: ArrayLike<number>, i: number, p: ArrayLike<number>, e: number[]): boolean => {
  const u = uv[i * 2], v = uv[i * 2 + 1], w = Math.floor(u / 128), k = Math.floor(v / 16), a = k * 0.00153398079, t = [Math.cos(a), Math.sin(a)], x = e[0] / 4096 - p[i * 3], z = e[2] / 4096 - p[i * 3 + 2], along = u - w * 128 - 16 + x * t[0] + z * t[1], before = x * t[1] - z * t[0] - (v - k * 16);
  return before >= 0.05 || (before > -1.5 && along > 0 && along < w * 0.1);
};

/** One unit of one mesh: `parts` is where each group lies in the index list. */
function test(what: string, m: HouseMesh, u: number, parts: (g: number) => [number, number], shade: ((g: number) => [number, number][]) | null): void {
  const uv = m.attributes.fuv.data;
  const U = m.units, o = u * UNIT, p = m.attributes.position.data, d = m.attributes.fdat.data, s = (sum[what] ??= Array<number>(4 + GAPS.length * 2).fill(0)), a = [0, 0, 0], big = Math.max(U[o + 4], U[o + 5]);
  for (let round = 0; round < 6; round++) {
    // near by and far away, from the street and from a hill
    const way = rnd() * 2 * Math.PI, far = big * rnd() + 200 * rnd() ** 3, slack = 0.5 + 3 + 0.04 * far, E = [U[o] + Math.cos(way) * far, rnd() < 0.6 ? U[o + 6] + 1.7 : U[o + 6] + rnd() * 40 - 5, U[o + 1] + Math.sin(way) * far];
    const n = facing(U, o, E[0], E[1], E[2], slack, into, at0(into)), on = new Uint8Array(GROUPS);
    for (let i = 1; i <= n; i += 2) on.fill(1, into[i], into[i + 1]);
    // somewhere within the slack
    const c = rnd() * 2 * Math.PI, h = rnd() * 2 - 1, r = slack * 0.999 * rnd() ** 0.3, q = Math.sqrt(1 - h * h), e = [E[0] + r * q * Math.cos(c), E[1] + r * h, E[2] + r * q * Math.sin(c)].map((v) => v * 4096), eye = E.map((v) => v * 4096);
    const run = GAPS.map(() => -1e9);
    s[3]++;
    for (let g = 0; g < GROUPS; g++) {
      const [k0, k1] = parts(g);
      for (let k = k0; k < k1; k += 3) {
        const i = m.index[k], goods = d[i * 4] === FURNITURE, N = front(p, m.index, k, false, a), at = goods ? (shown(uv, i, p, e) || shown(uv, m.index[k + 1], p, e) || shown(uv, m.index[k + 2], p, e) ? 1 : 0) : N[0] * (e[0] - a[0]) + N[1] * (e[1] - a[1]) + N[2] * (e[2] - a[2]);
        asked++;
        if (!on[g] && at > 0) { if (wrong++ < 12) console.log("LEFT OUT", what, m.name, "group", g, "normal", N.map((v) => (v / Math.hypot(...N)).toFixed(4)), "by", (at / Math.hypot(...N) / 4096).toFixed(3), "m, eye", E.map((v) => v.toFixed(1)), "unit", [...U.subarray(o, o + UNIT)].map((v) => +v.toFixed(2)).join(" ")); }
        if (N[0] * (eye[0] - a[0]) + N[1] * (eye[1] - a[1]) + N[2] * (eye[2] - a[2]) > 0) s[1]++;
      }
      s[0] += (k1 - k0) / 3;
      if (!on[g] || k1 === k0) continue;
      s[2] += (k1 - k0) / 3;
      GAPS.forEach((gap, i) => { if (k0 - run[i] > gap * 3) s[4 + i]++; else s[4 + GAPS.length + i] += (k0 - run[i]) / 3; s[4 + GAPS.length + i] += (k1 - k0) / 3; run[i] = k1; });
    }
    if (!shade) continue;
    const az = rnd() * 2 * Math.PI, el = 0.03 + rnd() ** 2 * 1.35, D = [Math.cos(az) * Math.cos(el), Math.sin(el), Math.sin(az) * Math.cos(el)], l = lit(U, o, az, Math.tan(el), into, at0(into));
    on.fill(0);
    for (let i = 1; i <= l; i += 2) on.fill(1, into[i], into[i + 1]);
    // the sun has gone on a little
    let W = D;
    do { const w = D.map((v) => v + (rnd() - 0.5) * 0.13), t = Math.hypot(...w); W = w.map((v) => v / t); } while (W[0] * D[0] + W[1] * D[1] + W[2] * D[2] <= NOON || W[1] < 0.02);
    for (let g = 0; g < GROUPS; g++) if (!on[g]) for (const [k0, k1] of shade(g)) for (let k = k0; k < k1; k += 3) {
      const N = front(p, m.index, k, true, a);
      if (N[0] * W[0] + N[1] * W[1] + N[2] * W[2] > 0 && dark++ < 12) console.log("NOT LIT", what, m.name, "group", g, "normal", N.map((v) => (v / Math.hypot(...N)).toFixed(4)), "sun", W.map((v) => v.toFixed(3)));
    }
  }
}

const files = readdirSync(dir).filter((n) => /^-?\d+_-?\d+\.json$/.test(n)).sort().filter((_, i) => i % Number(every) === 0);
let units = 0;
for (const f of files) {
  const json = JSON.parse(readFileSync(`${dir}/${f}`, "utf8")) as TileJson;
  for (const lod of [1, 2, 3] as const) {
    const made = buildTile(json, lod, { rows: lod === 1 }) as HouseMesh[], B = made.find((m) => m.name === "blocks")?.attributes.blocks.data;
    for (const m of made) {
      if (!m.index.length) continue;
      const C = m.faces, D = m.shade, what = `level ${lod} ${m.name}`;
      if (m.units.length === 0 || C.at(-1) !== m.uses[1]) console.log("WRONG TABLE", f, what);
      if (!B) { test(what, m, 0, (g) => [C[g], C[g + 1]], (g) => [[C[g], C[g + 1]]]); units++; continue; }
      for (let b = 0; b < B.length / BLOCK; b++) { const o = b * GROUPS * HOUSES; units++; test(what, m, b, (g) => [C[o + g * HOUSES], C[o + g * HOUSES + HOUSES]], D && ((g) => [[D[o + g * HOUSES], D[o + g * HOUSES + HOUSES]]])); }
    }
  }
  // some houses one by one
  const ids = json.buildings.map((_, i) => i).filter((i) => i % 11 === 0 && !json.buildings[i].landmark);
  for (const fine of [false, true]) for (const m of buildTile(json, 0, { ids, fine }) as HouseMesh[]) {
    if (!m.index.length) continue;
    units++;
    const C = m.faces, D = m.shade, n = m.units.length / UNIT;
    if (C.at(-1) !== m.uses[1] || (D && (D[0] !== m.uses[2] || D[n * GROUPS] !== m.uses[4] || D.at(-1) !== m.index.length))) console.log("WRONG TABLE", f, m.name);
    for (let u = 0; u < n; u++) test(`${fine ? "joinery" : "level 0"} ${m.name.split(" ")[0]}`, m, u, (g) => [C[u * GROUPS + g], C[u * GROUPS + g + 1]], D && ((g) => [0, n].map((o) => [D[(o + u) * GROUPS + g], D[(o + u) * GROUPS + g + 1]])));
  }
}
console.log(`${files.length} tiles, ${units} units, ${(asked / 1e6).toFixed(0)} M triangles asked: ${wrong} left out that can be seen, ${dark} that the sun can light`);
console.log("".padEnd(24), "triangles  looking  drawn", GAPS.map((g) => `gap ${g}: pieces, drawn`.padStart(24)).join(""));
for (const [k, s] of Object.entries(sum)) console.log(k.padEnd(24), (s[0] / s[3]).toFixed(0).padStart(9), `${((100 * s[1]) / s[0]).toFixed(0)} %`.padStart(8), `${((100 * s[2]) / s[0]).toFixed(0)} %`.padStart(6), GAPS.map((_, i) => `${(s[4 + i] / s[3]).toFixed(1)}, ${((100 * s[4 + GAPS.length + i]) / s[0]).toFixed(0)} %`.padStart(24)).join(""));
process.exit(wrong || dark ? 1 : 0);
