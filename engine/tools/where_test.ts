/**
 * The tiles to walk and drive on (export/walk_tile.mjs) as the page opens them (src/where_tiles.ts, src/where.ts), in node:
 *   node engine/tools/where_test.ts [folder of walk@i_j parts, default $SF_WALK_OUT or ../parts_plain] [--box i,j]
 * For every tile: bytes (raw and packed), time to open, how much has no ground, the kinds, the heights, the collision map's shapes. Then: neighbours agree on their shared
 * border; a box of 3 x 3 tiles round --box (default 0,0) put together as where.worker.ts does it, the missing ones shut, and asked as her and the coupe ask it (inside, query,
 * height); the water (kind 4) as walls: where she would touch them over water and on land near it; and the known places (places.ts): ground and kind under her feet and
 * under the coupe where their tiles are there.
 */
import { readFileSync, readdirSync, existsSync } from "node:fs";
import { join } from "node:path";
import { homedir } from "node:os";
import { gzipSync } from "node:zlib";
import { openTile, merge, tileOf, waterBoxes, WATER, type Tile } from "../src/where_tiles.ts";
import { Solid } from "../src/solid.ts";
import { PLACES } from "../src/places.ts";

const args = process.argv.slice(2), flag = (k: string) => { const i = args.indexOf(k); return i >= 0 ? args.splice(i, 2)[1] : undefined; };
const boxAt = (flag("--box") ?? "0,0").split(",").map(Number) as [number, number];
const dir = args[0] ?? process.env.SF_WALK_OUT ?? join(homedir(), "scratch-ref/sf-drive/engine/parts_plain"), ORIGIN = [830, 2135];
const tiles = new Map<string, Tile>(), key = (i: number, j: number) => `${i}_${j}`;
const pct = (a: number, b: number) => `${((100 * a) / Math.max(1, b)).toFixed(1)}%`;

console.log("tile       raw KB  gz KB  open ms  no ground  road  kerb  walk  other   low..high m   circles boxes polys corners");
for (const f of readdirSync(dir).sort()) {
  const m = /^walk@(-?\d+)_(-?\d+)$/.exec(f); if (!m || !existsSync(join(dir, f, "walk.bin"))) continue;
  const b = readFileSync(join(dir, f, "walk.bin")), t0 = performance.now(), t = openTile(b.buffer.slice(b.byteOffset, b.byteOffset + b.length) as ArrayBuffer), ms = performance.now() - t0;
  if (t.i !== +m[1] || t.j !== +m[2]) console.log(`  ${f}: the head says tile ${t.i},${t.j}`);
  tiles.set(key(t.i, t.j), t);
  const N = t.n * t.n, kinds = [0, 0, 0, 0]; let none = 0, lo = Infinity, hi = -Infinity;
  for (let o = 0; o < N; o++) { const h = t.h[o]; if (h === 65535) { none++; continue; } const y = t.base + h * t.scale; if (y < lo) lo = y; if (y > hi) hi = y; const k = t.k[o]; if (k < 4) kinds[k]++; }
  const M = t.map, nc = M ? M.circles.length / 5 : 0, nb = M ? M.boxes.length / 8 : 0, np = M ? M.polys.length / 4 : 0, nv = M ? M.corners.length / 2 : 0;
  console.log(`${`${t.i},${t.j}`.padEnd(9)} ${(b.length / 1024).toFixed(0).padStart(7)} ${(gzipSync(b, { level: 9 }).length / 1024).toFixed(0).padStart(6)} ${ms.toFixed(1).padStart(8)} ${pct(none, N).padStart(10)} ${pct(kinds[1], N).padStart(5)} ${pct(kinds[2], N).padStart(5)} ${pct(kinds[3], N).padStart(5)} ${pct(kinds[0], N).padStart(6)} ${`${lo.toFixed(1)}..${hi.toFixed(1)}`.padStart(13)} ${String(nc).padStart(9)} ${String(nb).padStart(5)} ${String(np).padStart(5)} ${String(nv).padStart(7)}`);
}
if (!tiles.size) { console.log(`no walk@i_j parts in ${dir}`); process.exit(1); }

// neighbours share their border samples: the same heights there, within a millimetre or two of rounding
let pairs = 0, worst = 0, worstAt = "";
for (const t of tiles.values()) for (const [di, dj] of [[1, 0], [0, 1]]) {
  const u = tiles.get(key(t.i + di, t.j + dj)); if (!u || u.n !== t.n) continue; pairs++;
  for (let s = 0; s < t.n; s++) {
    const a = di ? t.h[s * t.n + t.n - 1] : t.h[(t.n - 1) * t.n + s], b = di ? u.h[s * u.n] : u.h[s], ya = t.base + a * t.scale, yb = u.base + b * u.scale;
    if (a === 65535 || b === 65535) continue; const d = Math.abs(ya - yb); if (d > worst) { worst = d; worstAt = `${t.i},${t.j} | ${u.i},${u.j} at ${s}`; }
  }
}
console.log(`\nborders: ${pairs} pairs of neighbours, the most two disagree ${(worst * 100).toFixed(1)} cm${worst > 0.005 ? ` (${worstAt})` : ""}`);

// the box round --box as where.worker.ts makes it: tiles there, the others of the box shut
const [bi, bj] = boxAt, here: Tile[] = [], shut: [number, number][] = [];
for (let j = bj - 1; j <= bj + 1; j++) for (let i = bi - 1; i <= bi + 1; i++) { const t = tiles.get(key(i, j)); if (t) here.push(t); else shut.push([i, j]); }
const t0 = performance.now(), map = merge(here, shut, [bi - 1, bi + 1, bj - 1, bj + 1]), mergeMs = performance.now() - t0, S = new Solid(null); S.take(map);
console.log(`box round ${bi},${bj}: ${here.length} tiles there, ${shut.length} shut; put together in ${mergeMs.toFixed(1)} ms: ${map.circles.length / 5} circles, ${map.boxes.length / 8} boxes, ${map.polys.length / 4} outlines, ${map.nx} x ${map.nz} cells, ${(map.list.length / 1e3).toFixed(0)} k entries`);
const height = (x: number, z: number) => {
  for (const g of here) {
    const a = (x - g.x0) / g.step, b = (z - g.z0) / g.step, i = Math.floor(a), k = Math.floor(b); if (i < 0 || k < 0 || i >= g.n - 1 || k >= g.n - 1) continue;
    const H = g.h, o = k * g.n + i, p = H[o], q = H[o + 1], r = H[o + g.n], s = H[o + g.n + 1]; if (p === 65535 || q === 65535 || r === 65535 || s === 65535) continue;
    const u = a - i, w = b - k; return g.base + ((p * (1 - u) + q * u) * (1 - w) + (r * (1 - u) + s * u) * w) * g.scale;
  }
  return NaN;
};
const kind = (x: number, z: number) => { for (const g of here) { const i = Math.round((x - g.x0) / g.step), k = Math.round((z - g.z0) / g.step); if (i >= 0 && k >= 0 && i < g.n && k < g.n) return g.k[k * g.n + i]; } return 255; };
for (const [i, j] of shut) if (!S.inside(i * 256, j * 256, 50)) console.log(`  shut tile ${i},${j} is not a wall in its middle`);
// as she asks: a body of 0.25 m at many points of the middle tile; and as the coupe asks; how long each takes
let inHouse = 0, asked = 0, touches = 0; const q0 = performance.now();
for (let z = bj * 256 - 127; z < bj * 256 + 127; z += 2) for (let x = bi * 256 - 127; x < bi * 256 + 127; x += 2) { asked++; const y = height(x, z); if (S.inside(x, z, (y === y ? y : 0) + 1)) inHouse++; touches += S.query(x, z, 0, 1, 0.25, 0.25, (y === y ? y : 0) + 0.05, (y === y ? y : 0) + 1.7, 1) ? 1 : 0; }
const qMs = performance.now() - q0;
console.log(`middle tile, every 2 m: ${pct(inHouse, asked)} inside an outline, ${pct(touches, asked)} touch something as she would; ${((qMs * 1000) / asked / 2).toFixed(2)} us an ask`);

// the water as walls (where_tiles.ts waterBoxes): of the tiles with water, her body (0.25 m) over every third sample of water, and on land a metre or more from it
console.log("\nwater (kind 4) as walls: tile, samples of water, boxes, ms; where she touches them: over water, on land 1 m or more from it, on land within 1 m");
let wetAll = 0, wetHit = 0, dryAll = 0, dryHit = 0;
for (const t of tiles.values()) {
  const n = t.n; let wet = 0; for (let o = 0; o < n * n; o++) if (t.k[o] === WATER) wet++;
  if (!wet) continue;
  const w0 = performance.now(), wb = waterBoxes(t.k, n, t.x0, t.z0, t.step), wMs = performance.now() - w0;
  const W = new Solid(null); W.take(merge([{ ...t, map: { circles: new Float32Array(0), boxes: wb, polys: new Uint32Array(0), corners: new Float32Array(0), x0: 0, z0: 0, cell: 8, nx: 0, nz: 0, start: new Uint32Array(1), list: new Uint32Array(0), heavyCircles: 0, heavyBoxes: wb.length / 8 } }], [], [t.i, t.i, t.j, t.j]));
  let a = 0, ah = 0, b = 0, bh = 0, c = 0, ch = 0;
  for (let r = 1; r < n - 1; r += 3) for (let q = 1; q < n - 1; q += 3) {
    const o = r * n + q, x = t.x0 + q * t.step, z = t.z0 + r * t.step, hit = W.query(x, z, 0, 1, 0.25, 0.25, 0, 2, 1) > 0;
    if (t.k[o] === WATER) { a++; if (hit) ah++; continue; }
    if (t.k[o] === 255) continue;
    let near = false; for (let dr = -2; dr <= 2 && !near; dr++) for (let dq = -2; dq <= 2; dq++) { const rr = r + dr, qq = q + dq; if (rr >= 0 && qq >= 0 && rr < n && qq < n && t.k[rr * n + qq] === WATER) { near = true; break; } }
    if (near) { c++; if (hit) ch++; } else { b++; if (hit) bh++; }
  }
  wetAll += a; wetHit += ah; dryAll += b; dryHit += bh;
  console.log(`  ${`${t.i},${t.j}`.padEnd(8)} ${String(wet).padStart(7)} ${String(wb.length / 8).padStart(5)} ${wMs.toFixed(1).padStart(5)}   over water ${pct(ah, a).padStart(6)}, on land ${pct(bh, b).padStart(5)}, within 1 m ${pct(ch, c).padStart(6)}`);
}
if (wetAll) console.log(`  all: over water ${pct(wetHit, wetAll)} touch, on land 1 m or more from it ${pct(dryHit, dryAll)}`);

console.log("\nplaces (her feet; the coupe):");
for (const p of PLACES) {
  const x = p.x - ORIGIN[0], z = p.z - ORIGIN[1], [i, j] = tileOf(x, z), t = tiles.get(key(i, j));
  if (!t) { console.log(`  ${p.key.padEnd(10)} tile ${i},${j}: not here`); continue; }
  here.splice(0, here.length, t, ...[...tiles.values()].filter((u) => u !== t)); const S1 = new Solid(null); S1.take(merge([t], [], [i, i, j, j]));
  const y = height(x, z), k = kind(x, z), wall = S1.query(x, z, 0, 1, 0.25, 0.25, y + 0.05, y + 1.7, 1);
  let car = ""; if (p.car) { const cx = p.car[0] - ORIGIN[0], cz = p.car[1] - ORIGIN[1], a = (p.car[2] * Math.PI) / 180, cy = height(cx, cz); car = `; coupe on ${cy.toFixed(2)} m, kind ${kind(cx, cz)}, touches ${S1.query(cx, cz, Math.sin(a), Math.cos(a), 2.25, 0.95, cy + 0.2, cy + 1.3)}`; }
  console.log(`  ${p.key.padEnd(10)} tile ${i},${j}: ground ${y.toFixed(2)} m, kind ${k}, touches ${wall}${car}`);
}
