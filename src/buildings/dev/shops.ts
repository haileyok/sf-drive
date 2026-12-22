/**
 * node shops.js <dir with building tiles> <out.json> [signs.json]: every shop front, by tile, in world metres. pipeline/buildings_doors.py runs it.
 * Columns: building id, kind (SHOP_ROOMS in layers.ts), x, z of the two ends of the window front on the wall (seen from the street: left, right), floor inside,
 * lower and upper edge of the glass, how far the glass stands behind the wall, depth of the room, middle of the door in metres from the left end (-1: no door), sign board, ceiling,
 * the byte that its light hangs on (shopLight.ts), number of the name on the sign (rows of `a_names0` to `a_names2`, blender/facades/build_textures.py).
 *
 * With signs.json the names are given out first, so that no trade is found twice within three fronts, nor a name twice within sight: {tile: {building id: [key, name, ...]}} for
 * the houses' `signs`; the names in the first file are then those. A house alone can't know what its neighbours sell.
 */
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { buildBuilding } from "../building";
import { SHOP_ROOMS } from "../layers";
import { rnd } from "../palette";
import { shopName, shopProbe, shopTrade } from "../parts";
import { Sink } from "../sink";
import type { TileJson } from "../types";

interface Shop { tile: string; id: string; seed: number; key: number; name: number; /** middle and way out of each of its fronts */ at: number[][]; rows: (string | number)[][] }
const [dir, out, signs] = process.argv.slice(2), all: Record<string, (string | number)[][]> = {}, shops: Shop[] = [], r = (v: number) => Math.round(v * 100) / 100;
let n = 0;
for (const f of readdirSync(dir).filter((e) => e.endsWith(".json")).sort()) {
  const tile = f.slice(0, -5), [i, j] = tile.split("_").map(Number), rows: (string | number)[][] = [];
  for (const b of (JSON.parse(readFileSync(`${dir}/${f}`, "utf8")) as TileJson).buildings) {
    if (b.landmark) continue;
    if (signs) delete b.signs;
    const mine = new Map<number, Shop>();
    shopProbe.on = (o) => {
      const x0 = o.F.x(o.u0, 0) + i * 256, z0 = o.F.z(o.u0, 0) + j * 256, x1 = o.F.x(o.u1, 0) + i * 256, z1 = o.F.z(o.u1, 0) + j * 256;
      const row = [b.id ?? "", o.kind, r(x0), r(z0), r(x1), r(z1), r(o.floor), r(o.glass), r(o.head), 0.16, 6, o.door > 0 ? r(o.door - o.u0) : -1, o.sign ? 1 : 0, r(o.floor + Math.max(o.head - o.floor + 0.35, 3)), o.byte, o.name];
      rows.push(row);
      if (!mine.has(o.key)) mine.set(o.key, { tile, id: b.id ?? "", seed: b.seed, key: o.key, name: o.name, at: [], rows: [] });
      const s = mine.get(o.key)!; s.at.push([(x0 + x1) / 2, (z0 + z1) / 2, o.F.nx, o.F.nz]); s.rows.push(row);
    };
    buildBuilding(new Sink(3000), b, 1);
    shops.push(...mine.values());
  }
  if (rows.length) { all[tile] = rows; n += rows.length; }
}

/** Three fronts to each side along the same pavement; everybody within sight. */
function around(cell: Map<string, [Shop, number[]][]>, s: Shop): { next: Set<Shop>; seen: Set<Shop> } {
  const next = new Set<Shop>(), seen = new Set<Shop>();
  for (const [x, z, nx, nz] of s.at) {
    const line: [number, Shop][] = [], cx = Math.floor(x / 64), cz = Math.floor(z / 64);
    for (let a = cx - 2; a <= cx + 2; a++) for (let b = cz - 2; b <= cz + 2; b++) for (const [o, p] of cell.get(`${a},${b}`) ?? []) {
      const dx = p[0] - x, dz = p[1] - z, far = Math.hypot(dx, dz);
      if (o === s || far > 110) continue;
      seen.add(o);
      if (far < 26 && nx * p[2] + nz * p[3] > 0.3 && Math.abs(dx * nx + dz * nz) < 7) line.push([dx * nz - dz * nx, o]);
    }
    line.sort((a, b) => Math.abs(a[0]) - Math.abs(b[0]));
    for (const w of [1, -1]) for (const [, o] of line.filter((l) => l[0] * w > 0).slice(0, 3)) next.add(o);
  }
  return { next, seen };
}

/**
 * Streets that are known for their trade: from where to where (world metres) and how far their fronts are from that line; the names that make the street, and what share of the
 * fronts has them, never two side by side; and all others with their weights.
 */
interface Trades { name: string; from: number[]; to: number[]; half: number; share: number; most: number[]; rest: [number, number][] }
const STREETS: Trades[] = [
  // Chinatown's markets: greens, fish and dry goods, between them herbalists, bakers, tea, noodles, pots and pans, a hairdresser
  { name: "Stockton Street, Sacramento Street to Broadway", from: [721.9, 1657.3], to: [640.3, 2150.4], half: 14, share: 0.45, most: [80, 81, 83, 87],
    rest: [[1, 4], [8, 2], [11, 2], [27, 3], [29, 3], [30, 2.5], [34, 2], [41, 2.5], [44, 2.5], [53, 3], [40, 1], [5, 2.5], [9, 2.5], [10, 2.5], [7, 1], [24, 1.5], [18, 1], [67, 1.5], [64, 1.5], [72, 1], [71, 1], [82, 1], [59, 0.7]] },
];

/** Gives the shops along such a street their names, one side after the other. */
function street(t: Trades, shops: Shop[]): void {
  const [x0, z0] = t.from, l = Math.hypot(t.to[0] - x0, t.to[1] - z0), dx = (t.to[0] - x0) / l, dz = (t.to[1] - z0) / l, given: [number, number][] = [];
  const line = shops.flatMap((s) => s.at.map(([x, z, nx, nz]) => ({ s, a: (x - x0) * dx + (z - z0) * dz, b: (x - x0) * dz - (z - z0) * dx, k: Math.abs(nx * dx + nz * dz) })).filter((p) => p.a > -14 && p.a < l + 14 && Math.abs(p.b) < t.half && p.k < 0.3).slice(0, 1));
  // two of them never stand side by side: how often one comes after another kind, so that their share is right in the end
  const go = t.share / (1 - t.share); let most = 0;
  for (const side of [-1, 1]) {
    let last = -1, before = -1;
    for (const { s, a } of line.filter((p) => p.b * side > 0).sort((p, q) => p.a - q.a)) {
      const r = (k: number) => rnd(s.seed, 7000 + s.key * 101 + k), one = !t.most.includes(last) && r(0) < go, list: [number, number][] = one ? t.most.map((n) => [n, 1]) : t.rest;
      // seldom again what is near, and never what is next door but one
      const w = list.map(([n, v]) => (n === last || n === before ? 0 : v * given.reduce((q, [n2, a2]) => (n2 === n ? q * Math.min(1, 0.05 + Math.abs(a2 - a) / 160) : q), 1)));
      let at = r(1) * w.reduce((p, q) => p + q, 0), i = 0;
      while (i < w.length - 1 && (at -= w[i]) > 0) i++;
      s.name = list[i][0]; before = last; last = s.name; given.push([s.name, a]); most += +one;
    }
  }
  console.log(t.name, line.length, "shops,", most, "of them what the street is known for");
}

if (signs) {
  const cell = new Map<string, [Shop, number[]][]>();
  for (const s of shops) for (const p of s.at) { const c = `${Math.floor(p[0] / 64)},${Math.floor(p[1] / 64)}`; if (!cell.has(c)) cell.set(c, []); cell.get(c)!.push([s, p]); }
  const near = new Map(shops.map((s) => [s, around(cell, s)])), kind = (s: Shop) => SHOP_ROOMS[s.name], same = () => shops.filter((s) => [...near.get(s)!.next].some((o) => kind(o) === kind(s))).length;
  console.log(shops.length, "shops; the trade of one of the next three fronts, by chance:", same());
  for (let turn = 0; turn < 4; turn++) for (const s of shops) {
    const { next, seen } = near.get(s)!, kinds = new Set([...next].map(kind)), names = new Set([...seen].map((o) => o.name));
    if (!kinds.has(kind(s)) && (turn > 1 || !names.has(s.name))) continue;
    // every name is as likely as the others, those out of sight before those that can be seen from here
    let best = s.name, top = -1;
    for (let q = 0; q < 96; q++) { const v = rnd(s.seed, 5000 + s.key * 101 + q + turn * 977) + (kinds.has(SHOP_ROOMS[q]) ? 0 : 2) + (names.has(q) ? 0 : 1); if (v > top) { top = v; best = q; } }
    s.name = best;
  }
  console.log("after giving out the names:", same());
  for (const q of STREETS) street(q, shops);
  const list: Record<string, Record<string, number[]>> = {};
  for (const s of shops) {
    const { kind, byte } = shopTrade(s.seed, s.key, s.name);
    for (const row of s.rows) { row[1] = kind; row[14] = byte; row[15] = s.name; }
    if (s.name !== shopName(s.seed, s.key)) ((list[s.tile] ??= {})[s.id] ??= []).push(s.key, s.name);
  }
  writeFileSync(signs, JSON.stringify(list));
}
writeFileSync(out, JSON.stringify(all));
console.log(n, "shop fronts in", Object.keys(all).length, "tiles");
