/**
 * Part `houses`: every building of the city that is not a landmark, from the same generator as the game (src/buildings), written for the engine (engine/CONTRACT.md).
 *
 *   npx rolldown engine/export/houses.ts --platform=node --format=cjs --file /tmp/houses.cjs && node /tmp/houses.cjs [--only A|AB|ABC] [--dry] [--probe]
 *   --probe: counts rooms that leave the outline of their house (must be none). SF_PARTS as in part.mjs; part items (lamps in shops) and part landmarks are read from there.
 *
 * Rings by distance of a house's box from the block (x 700..960, z 2010..2260): A to 25 m at its finest (joinery), B to 120 m near forms, C to 400 m level 0, D beyond level 1,
 * D only what can be seen from Columbus towards downtown. One mesh per house in A and B, one per tile further out.
 *
 * What the game drew in its window shader is geometry here: the wall between the windows, casings, reveals, sashes and bars, the pane (`glass`) and behind it a room, a box
 * with floor, ceiling, back and sides (A and B; where none fits inside the house, a dark wall 0.6 m behind the pane), or a dark wall a metre behind (C and D). The light pools
 * in front of shops are left out: the engine makes its own light. Houses that a landmark of part `landmarks` replaces are left out.
 * No baked occlusion: the vertex colour's alpha is the wear, not shade.
 */
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, readSync, readdirSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { homedir } from "node:os";
import { buildTile } from "../../src/buildings/index";
import { escapeLook, garageArt, shopProbe, type ShopSpot } from "../../src/buildings/parts";
import { escapes, doorways, probe as openings, type Doorway, type Opening } from "../../src/buildings/facade";
import { marquees } from "../../src/buildings/hall";
import { Sink, SHADE, SLIM, PLAIN_LOOK, type Frame } from "../../src/buildings/sink";
import { LAYERS, METAL, FURNITURE, USE, SASH, SASH_TABLE, SASH_COLORS, BARE } from "../../src/buildings/layers";
import type { Building, District, TileJson } from "../../src/buildings/types";
import { shapeOf, ringOf } from "../../src/buildings/roof";
import { outline } from "../../src/buildings/outline";
import { bare, plates, rears, type Anchor, type BareWall, type RearWall } from "../../src/buildings/building";
import { ORIGIN, PARTS, FINE_PARTS, PLAIN_PARTS, FINISH, Part } from "./part.mjs";
import { TRADES, nameStats, shopTitle, denied } from "./houses_names";
import { kelvin as kelvinRgb } from "../src/lamp";
import earcut from "earcut";
import LANDMARKS_PLAN from "./landmarks_plan.json";
import { spawnSync } from "node:child_process";
import { crc32, deflateSync, gunzipSync } from "node:zlib";
import { createHash } from "node:crypto";

/**
 * SF_TILES="i,j i,j ...": the tiles one after the other, each in a process of its own (loading takes a second or two; what one tile leaves in memory is gone before the next).
 * The exit status is 1 when any tile failed; the others are made all the same.
 */
if (process.env.SF_TILES?.trim() && !process.env.SF_TILE) {
  const failed: string[] = [];
  for (const t of process.env.SF_TILES.trim().split(/\s+/)) {
    const env: NodeJS.ProcessEnv = { ...process.env, SF_TILE: t };
    delete env.SF_TILES;
    const r = spawnSync(process.execPath, [...process.execArgv, process.argv[1], ...process.argv.slice(2)], { stdio: "inherit", env });
    if (r.status !== 0) failed.push(`${t} (${r.status ?? r.signal})`);
  }
  if (failed.length) console.warn("warning: tiles that failed:", failed.join(", "));
  process.exit(failed.length ? 1 : 0);
}

/**
 * SINK_PROFILE=1: which calls of the generator make the triangles one sees (not those for the sun alone), by layer, primitive and the three functions above it.
 * Printed at the end, the largest first. Only for looking; it slows the export down.
 */
const sinkProfile = new Map<string, number>();
/** Triangles by what made them (TRI_PROFILE=1): to see where a finish spends them. */
const triBy: Record<string, number> = {};
const tb = (k: string, n: number) => { triBy[k] = (triBy[k] ?? 0) + n; };
// NO_SLIM=1: the trim as it was before SLIM, to compare
if (process.env.NO_SLIM) SLIM.on = false;
// plain is good from 6 m on: mouldings over the eyes may lose what lies within 1.5 cm of a line (6 mm between 3 m and SLIM.high), not 5 and 3 mm
const PLAIN_EARLY = process.env.SF_FINISH === "plain";
PLAIN_LOOK.on = PLAIN_EARLY && !process.env.NO_PLAIN_LOOK;
if (PLAIN_EARLY && !process.env.NO_SLIM) { SLIM.tol = Number(process.env.SLIM_TOL ?? 0.015); SLIM.tolMid = Number(process.env.SLIM_TOL_MID ?? 0.006); }
/**
 * Each call of the generator that makes something by itself (a box, a lathe, a bracket) marks its vertices with a number of its own (1 to 255, round and round), in the
 * byte of the vertex colour that the engine does not take (ftint's a): pieces of ornament are then told apart where they touch another (lift, below).
 */
let opNow = 0, tagNow = 0;
if (!process.env.NO_REPEAT) {
  const P = Sink.prototype as unknown as Record<string, (...a: unknown[]) => unknown>;
  let depth = 0;
  for (const nm of ["front", "stain", "frontSlant", "decal", "flat", "cross", "box", "quad", "tri", "cap", "sweep", "shaft", "lathe", "bevel", "pull", "bar", "window", "plate", "wedge", "bracket", "side"]) {
    const f = P[nm];
    if (typeof f !== "function") continue;
    P[nm] = function (this: unknown, ...a: unknown[]) { if (!depth) opNow = (opNow % 255) + 1; depth++; try { return f.apply(this, a); } finally { depth--; } };
  }
  const put = P.put;
  P.put = function (this: unknown, ...a: unknown[]) { const r = put.apply(this, a), B = a[0] as { n: number; tint: Uint8Array }; B.tint[(B.n - 1) * 4 + 3] = opNow; return r; };
}
if (process.env.SINK_PROFILE) {
  const P = Sink.prototype as unknown as Record<string, (...a: unknown[]) => unknown>;
  type B = { m: number; sorts: number[] };
  // triangles of [m0, m1) whose sort is drawn (below SHADE)
  const drawn = (b: B, m0: number, m1: number) => {
    const S = b.sorts;
    if (!S.length) return (m1 - m0) / 3;
    // before the first change of sort everything is SEEN; from S[k] on, sort S[k + 1]
    let n = S[0] > m0 ? Math.min(S[0], m1) - m0 : 0, k = S.length - 2;
    while (k > 0 && S[k] > m0) k -= 2;
    for (; k < S.length; k += 2) { const from = Math.max(m0, S[k]), to = Math.min(m1, S[k + 2] ?? m1); if (to > from && S[k + 1] < SHADE) n += to - from; }
    return n / 3;
  };
  const name = (l?: string) => (l ?? "").trim().replace(/^at (new )?/, "").replace(/ \(.*$/, "").replace(/^Sink\./, "");
  let depth = 0;
  for (const nm of ["front", "stain", "frontSlant", "decal", "flat", "cross", "box", "quad", "tri", "cap", "sweep", "shaft", "lathe", "bevel", "pull", "bar", "window", "plate", "wedge", "bracket", "side"]) {
    const f = P[nm];
    if (typeof f !== "function") continue;
    P[nm] = function (this: { solid: B; layer: number }, ...a: unknown[]) {
      if (depth++) { try { return f.apply(this, a); } finally { depth--; } }
      const b = this.solid as B & { n: number; pos: Float32Array }, m0 = b.m, n0 = b.n, layer = this.layer;
      try { return f.apply(this, a); } finally {
        depth--;
        const n = drawn(b, m0, b.m);
        if (n > 0) {
          const st = (new Error().stack ?? "").split("\n").slice(2).map(name).filter((q) => q && !q.startsWith("/") && q !== "only" && !q.startsWith("Array."));
          let lo = Infinity;
          for (let v = n0; v < b.n; v++) lo = Math.min(lo, b.pos[v * 3 + 1]);
          const hg = lo - (this as unknown as { ground: number }).ground, band = hg < 3 ? "low" : hg < 6 ? "mid" : "high";
          const key = `${LAYERS[layer]?.name ?? layer}|${nm}|${band}|${st.slice(0, 3).join(" < ")}`;
          sinkProfile.set(key, (sinkProfile.get(key) ?? 0) + n);
        }
      }
    };
  }
  Error.stackTraceLimit = 12;
}

const HOME = homedir(), R7 = join(HOME, "scratch-ref/sf-drive/round7"), TEX = join(HOME, "scratch-ref/sf-drive/engine/cache/houses_tex");
const BLOCK = [700, 2010, 960, 2260], RING = { A: 25, B: 120, C: 400 };
/** Where the first picture is taken from, and which way it looks: ring D is what lies in that half of the city. */
/** Beyond this many metres from the block houses come at the generator's coarsest level: walls simplified to 0.8 m, no cornices, roofs from the outline (a pixel there is 0.9 m). */
const FAR2 = 1500;
const EYE = [797, 2193], LOOK = (135 * Math.PI) / 180, WIDE = (Number(process.env.WIDE ?? 44) * Math.PI) / 180;
/**
 * The height of the pavement (round7 height.json and .bin: a grid of u16 at road level, a kerb's height to add behind kerbs), bilinear, in the scene's coordinates. Walls get
 * their height above it in col.a, for the dirt that gathers at their foot and the streaks under sills (wall.wgsl).
 */
type Grid = { x0: number; z0: number; step: number; nx: number; nz: number; base: number; scale: number; curb: number; a: Uint16Array };
const grid = (dir: string): Grid => {
  const b = readFileSync(join(dir, "height.bin"));
  return { ...JSON.parse(readFileSync(join(dir, "height.json"), "utf8")), a: new Uint16Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)) };
};
/** Ring C's rows north of round7's tiles (houses_ringc.py): their tiles, and the ground under them where round7's height stops (houses_ringc_height.py). */
const NORTH = join(HOME, "scratch-ref/sf-drive/work/houses/ringc/out");
const HGT = grid(join(R7, "data")), HGT_N = existsSync(join(NORTH, "height.json")) ? grid(NORTH) : null;
function pavement(x: number, z: number) {
  if (GTILES.length) { const g = groundBin(x + ORIGIN[0], z + ORIGIN[2]); if (g) return g.y - ORIGIN[1]; }
  return pavementR7(x, z);
}
/** round7's pavement alone (the same for every tile made). */
function pavementR7(x: number, z: number) {
  const xw = x + ORIGIN[0], zw = z + ORIGIN[2];
  const G = HGT_N && zw > HGT.z0 + (HGT.nz - 2) * HGT.step && xw >= HGT_N.x0 && zw >= HGT_N.z0 && xw <= HGT_N.x0 + (HGT_N.nx - 1) * HGT_N.step ? HGT_N : HGT;
  const fx = Math.min(G.nx - 1.001, Math.max(0, (xw - G.x0) / G.step)), fz = Math.min(G.nz - 1.001, Math.max(0, (zw - G.z0) / G.step));
  const i = Math.floor(fx), k = Math.floor(fz), u = fx - i, v = fz - k, A = G.a, n = G.nx;
  const q = (A[k * n + i] * (1 - u) + A[k * n + i + 1] * u) * (1 - v) + (A[(k + 1) * n + i] * (1 - u) + A[(k + 1) * n + i + 1] * u) * v;
  return G.base + q * G.scale + G.curb - ORIGIN[1];
}
/** Height above the pavement as wall.wgsl reads it from col.a and from the sill byte of x: 15 cm steps from 2 m under it to 36 m over it. */
const hagByte = (h: number) => Math.max(0, Math.min(255, Math.round((h + 2) / 0.15)));
const args = process.argv.slice(2), ONLY = args.includes("--only") ? args[args.indexOf("--only") + 1] : "ABCD";
/**
 * --rooms-tiles: data only, for items. The shop rooms and upper windows of every house in the nine tiles of 256 m round ORIGIN, ring C's too (made as ring B's, their
 * geometry thrown away), one file per tile in work/houses/rooms_for_items@i_j.json. Writes no part.
 */
const ROOMS_TILES = args.includes("--rooms-tiles"), DRY = args.includes("--dry") || ROOMS_TILES;
/**
 * The city in tiles (CONTRACT.md, "Tiles of the city"). SF_TILE=i,j: part houses@i_j, every house whose middle (of the box round its footprint) lies in the tile, all made as
 * ring A's, on every side one can walk along; SF_TILE=far: houses@far, everything beyond the nine tiles as rings C and D. Unset: the rings round the block as before.
 */
const TILE_MODE = process.env.SF_TILE ?? "", FAR_MODE = TILE_MODE === "far";
const CELL = TILE_MODE && !FAR_MODE ? TILE_MODE.split(",").map(Number) : null;
/** The whole map (CONTRACT.md, "The whole map"): tiles i -17..5, j -21..1. */
const MAP_I = [-17, 5], MAP_J = [-21, 1];
if (CELL && (CELL.length !== 2 || !CELL.every(Number.isInteger) || CELL[0] < MAP_I[0] || CELL[0] > MAP_I[1] || CELL[1] < MAP_J[0] || CELL[1] > MAP_J[1]))
  throw new Error(`SF_TILE=${TILE_MODE}: i,j with i from ${MAP_I[0]} to ${MAP_I[1]} and j from ${MAP_J[0]} to ${MAP_J[1]}, or far`);
/**
 * SF_FINISH (part.mjs): fine (the default, what the first nine tiles have: every house as ring A's) or plain (good from 6 m on: ring B's near forms without the finest joinery,
 * rooms behind the street's windows, few triangles on sides and backs). Fine parts go to parts/, plain ones to parts_plain/ (SF_PARTS names one folder for both).
 */
const PLAIN = FINISH === "plain";
if (process.env.SF_FINISH && process.env.SF_FINISH !== "fine" && process.env.SF_FINISH !== "plain") throw new Error(`SF_FINISH=${process.env.SF_FINISH}: fine or plain`);
const PART_NAME = CELL ? `houses@${CELL[0]}_${CELL[1]}` : FAR_MODE ? "houses@far" : "houses";
/** The tile's square, world x0, z0, x1, z1 (null when not a tile). */
const TILE_BOX = CELL ? [ORIGIN[0] + 256 * CELL[0] - 128, ORIGIN[2] + 256 * CELL[1] - 128, ORIGIN[0] + 256 * CELL[0] + 128, ORIGIN[2] + 256 * CELL[1] + 128] : null;
/** Whether world x, z lies within m of the tile's square (always, when not a tile). */
const nearTile = (x: number, z: number, m: number) => !TILE_BOX || (x > TILE_BOX[0] - m && x < TILE_BOX[2] + m && z > TILE_BOX[1] - m && z < TILE_BOX[3] + m);
/**
 * Where other parts are read from (LANDMARKS', ITEMS'): fine first, then plain, as the build takes them; then the real folders, where SF_PARTS names one of its own for a trial.
 */
const ROOTS = [...new Set([FINE_PARTS, PLAIN_PARTS, join(HOME, "scratch-ref/sf-drive/engine/parts"), join(HOME, "scratch-ref/sf-drive/engine/parts_plain")])];
/** Where the data for other tracks goes (rooms and doors for items, lantern hooks): work/houses, or SF_HOUSES_WORK for a trial. */
const WORK = process.env.SF_HOUSES_WORK ?? join(HOME, "scratch-ref/sf-drive/work/houses");
/** A plain tile writes that data only where the tile has no fine houses (the build takes the fine part, and its data stands). */
const DATA = !PLAIN || !CELL || !!process.env.SF_HOUSES_WORK || ![FINE_PARTS, join(HOME, "scratch-ref/sf-drive/engine/parts")].some((r) => existsSync(join(r, PART_NAME, "part.json")));
/** The tiles: 256 m square, tile 0_0 has its middle at ORIGIN, i along x (east), j along z (north); in the order they are made. */
const ITEM_TILES = ["0_-1", "1_-1", "-1_0", "0_1", "-1_1", "1_0", "-1_-1", "1_1", "0_0"];
const itemTile = (x: number, z: number) => `${Math.floor((x - ORIGIN[0] + 128) / 256)}_${Math.floor((z - ORIGIN[2] + 128) / 256)}`;
/** Whether tile "i_j" is one of the map's. */
const inMap = (t: string) => { const [i, j] = t.split("_").map(Number); return i >= MAP_I[0] && i <= MAP_I[1] && j >= MAP_J[0] && j <= MAP_J[1]; };
/**
 * In the city's tiles the ground is GROUND's: parts/ground@i_j/ground.bin (25 cm cells, the highest flat ground in each, NaN in buildings, and its kind: 0 other ground, 1 road,
 * 2 kerb top, 3 walk, 255 none), read from SF_GROUND_PARTS or the real parts. A height is bilinear between the four nearest cells of the kind the point lies in, as GROUND's
 * groundAt (props_ground.mjs) has it.
 */
type GTile = { x0: number; z0: number; step: number; n: number; size: number; h: Float32Array; k: Uint8Array };
/** GROUND's fine tiles: n * n f32 heights, then n * n u8 kinds. */
function groundFile(f: string, g: { x0: number; z0: number; step: number; n: number }): GTile | null {
  const b = readFileSync(f), N = g.n * g.n;
  if (b.byteLength < N * 5) return null;
  const ab = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  return { x0: g.x0, z0: g.z0, step: g.step, n: g.n, size: g.step * g.n, h: new Float32Array(ab, 0, N), k: new Uint8Array(ab, N * 4, N) };
}
/** GROUND's plain tiles (ground.pak, as engine/src/groundpak.ts reads it): gzip of a header (SFG1, n, cell, x0, z0 in the scene, base, step), the kinds, then the heights in steps as a
 * predictor (left + below - below-left) leaves them, zigzagged, low bytes then high bytes. x0, z0: the world corner part.json gives. */
function groundPak(f: string, x0: number, z0: number): GTile | null {
  let raw: Buffer;
  try { raw = gunzipSync(readFileSync(f)); } catch { return null; }
  if (raw.length < 32 || raw.toString("latin1", 0, 4) !== "SFG1") return null;
  const n = raw.readUInt32LE(4), cell = raw.readFloatLE(8), base = raw.readFloatLE(20), step = raw.readFloatLE(24), N = n * n;
  if (raw.length < 32 + 3 * N) return null;
  const k = new Uint8Array(raw.subarray(32, 32 + N)), lo = raw.subarray(32 + N, 32 + 2 * N), hi = raw.subarray(32 + 2 * N, 32 + 3 * N), q = new Uint16Array(N), h = new Float32Array(N);
  for (let y = 0, i = 0; y < n; y++) for (let x = 0; x < n; x++, i++) {
    const p = y === 0 ? (x === 0 ? 0 : q[i - 1]) : x === 0 ? q[i - n] : q[i - 1] + q[i - n] - q[i - n - 1], z = lo[i] | (hi[i] << 8), r = z & 1 ? -((z + 1) >> 1) : z >> 1;
    q[i] = (p + r) & 0xffff;
    h[i] = k[i] === 255 ? NaN : base + step * q[i];
  }
  return { x0, z0, step: cell, n, size: cell * n, h, k };
}
const GTILES: GTile[] = (() => {
  const out: GTile[] = [], dirs = process.env.SF_GROUND_PARTS ? [process.env.SF_GROUND_PARTS] : [join(HOME, "scratch-ref/sf-drive/engine/parts"), join(HOME, "scratch-ref/sf-drive/engine/parts_plain")];
  if (!CELL) return out;
  // the tile and its neighbours (houses hang over the border), each of either finish
  for (let i = CELL[0] - 1; i <= CELL[0] + 1; i++) for (let j = CELL[1] - 1; j <= CELL[1] + 1; j++) {
    const d = dirs.map((r) => join(r, `ground@${i}_${j}`)).find((q) => existsSync(join(q, "part.json")));
    if (!d) continue;
    const g = JSON.parse(readFileSync(join(d, "part.json"), "utf8")).ground;
    if (!g || !existsSync(join(d, g.file))) continue;
    const t = g.file.endsWith(".pak") ? groundPak(join(d, g.file), g.x0, g.z0) : groundFile(join(d, g.file), g);
    if (t) out.push(t); else console.warn(`warning: ${join(d, g.file)} can't be read (short, or not what part.json says): left out`);
  }
  if (CELL && !out.some((g) => g.x0 <= TILE_BOX![0] + 1 && g.z0 <= TILE_BOX![1] + 1 && g.x0 + g.size >= TILE_BOX![2] - 1 && g.z0 + g.size >= TILE_BOX![3] - 1))
    console.warn(`warning: no ground@${CELL[0]}_${CELL[1]} of GROUND's (parts or parts_plain): the houses stand on round7's heights`);
  return out;
})();
/** GROUND's ground at world (x, z): its height and kind, or null outside the tiles or in a building. */
/**
 * What LANDMARKS makes in place of houses (their word, 2026-12-22): every house whose middle lies in the Pyramid's lot (with its low annex behind), the Sentinel (46496), and
 * the block on the Broadway tunnel's east portal (2781, outside the nine tiles).
 */
const LANDMARK_LOTS = [[[1192.51, 1925.49], [1192.76, 1924.11], [1221.9, 1928.97], [1223.285, 1920.308], [1219.816, 1919.829], [1229.854, 1854.996], [1230.482, 1851.249], [1230.86, 1849.53], [1194.34, 1846.79], [1132.73, 1836.47], [1131.211, 1845.432], [1129.95, 1846.36], [1120.28, 1904.63], [1120.88, 1906.26], [1120.01, 1911.39], [1122.93, 1911.87], [1123.54, 1913.52], [1180.993, 1922.783], [1181.01, 1923.04], [1183.2, 1922.88], [1183.18, 1922.52], [1190.59, 1923.75], [1190.33, 1925.13], [1192.51, 1925.49]]];
/** (and what the map calls roofs and is none: the Broadway tunnel's west front, 12041, whose posts stood in the bores, and the bus shelters on Fillmore's bridge, whose posts stood on
 *  Geary, in the lanes under it) */
const LANDMARK_HOUSES = new Set(["46496", "2781", "12041", "ow398846231", "ow398846232"]);
function inLot(r: number[][], x: number, z: number) { let o = false; for (let i = 0, k = r.length - 1; i < r.length; k = i++) if (r[i][1] > z !== r[k][1] > z && x < ((r[k][0] - r[i][0]) * (z - r[i][1])) / (r[k][1] - r[i][1]) + r[i][0]) o = !o; return o; }
function groundBin(x: number, z: number): { y: number; kind: number } | null {
  const t = GTILES.find((q) => x >= q.x0 && x < q.x0 + q.size && z >= q.z0 && z < q.z0 + q.size);
  if (!t) return null;
  const n = t.n, fx = (x - t.x0) / t.step - 0.5, fz = (z - t.z0) / t.step - 0.5;
  const ci = Math.min(n - 1, Math.max(0, Math.floor(fx + 0.5))), cj = Math.min(n - 1, Math.max(0, Math.floor(fz + 0.5))), kind = t.k[cj * n + ci];
  if (kind === 255) return null;
  const i0 = Math.floor(fx), j0 = Math.floor(fz), u = fx - i0, v = fz - j0;
  let s = 0, w = 0;
  for (const [di, dj, wt] of [[0, 0, (1 - u) * (1 - v)], [1, 0, u * (1 - v)], [0, 1, (1 - u) * v], [1, 1, u * v]]) {
    const i = Math.min(n - 1, Math.max(0, i0 + di)), j = Math.min(n - 1, Math.max(0, j0 + dj)), y = t.h[j * n + i];
    if (t.k[j * n + i] !== kind || !Number.isFinite(y)) continue;
    s += wt * y; w += wt;
  }
  if (w > 1e-6) return { y: s / w, kind };
  const y = t.h[cj * n + ci];
  return Number.isFinite(y) ? { y, kind } : null;
}

// ------------------------------------------------------------------------------------------------ growing arrays

class Grow<T extends Float32Array | Uint32Array | Uint8Array | Uint16Array> {
  a: T; n = 0;
  constructor(private readonly make: (n: number) => T, cap = 1 << 16) { this.a = make(cap); }
  room(k: number) { if (this.n + k > this.a.length) { const b = this.make(Math.max(this.a.length * 2, this.n + k)); b.set(this.a.subarray(0, this.n)); this.a = b; } }
  push1(v: number) { this.room(1); this.a[this.n++] = v; }
  out(): T { return this.a.slice(0, this.n) as T; }
}

/** One mesh being written: vertices with normal, uv, colour (sRGB, a as the family says) and a word; triangles with a material each. */
class Mesh {
  pos = new Grow((n) => new Float32Array(n)); nrm = new Grow((n) => new Float32Array(n)); uv = new Grow((n) => new Float32Array(n));
  col = new Grow((n) => new Uint8Array(n)); x = new Grow((n) => new Uint32Array(n)); idx = new Grow((n) => new Uint32Array(n)); mats = new Grow((n) => new Uint16Array(n));
  /** the generator's call that made each vertex (opNow), 0 for what is made here; not written */
  tag = new Grow((n) => new Uint8Array(n));
  get verts() { return this.pos.n / 3; }
  vert(p: ArrayLike<number>, n: ArrayLike<number>, u: number, v: number, c: ArrayLike<number>, x: number) {
    this.pos.room(3); this.nrm.room(3); this.uv.room(2); this.col.room(4); this.x.room(1);
    for (let k = 0; k < 3; k++) { this.pos.a[this.pos.n++] = p[k]; this.nrm.a[this.nrm.n++] = n[k]; }
    this.uv.a[this.uv.n++] = u; this.uv.a[this.uv.n++] = v;
    for (let k = 0; k < 4; k++) this.col.a[this.col.n++] = c[k];
    this.x.a[this.x.n++] = x >>> 0;
    this.tag.push1(tagNow);
  }
  tri(a: number, b: number, c: number, mat: number) { this.idx.room(3); this.idx.a[this.idx.n++] = a; this.idx.a[this.idx.n++] = b; this.idx.a[this.idx.n++] = c; this.mats.push1(mat); }
  /** Four corners in order round the edge, all facing n; uv in the order of the corners. */
  quad(P: number[][], n: ArrayLike<number>, uv: number[], c: ArrayLike<number>, x: number, mat: number) {
    const a = this.verts;
    for (let k = 0; k < 4; k++) this.vert(P[k], n, uv[k * 2], uv[k * 2 + 1], c, x);
    // wound so that the front is the side n points to (cross of the first two edges along n), whichever way round the corners came
    const e1 = [P[1][0] - P[0][0], P[1][1] - P[0][1], P[1][2] - P[0][2]], e2 = [P[2][0] - P[0][0], P[2][1] - P[0][1], P[2][2] - P[0][2]];
    const f = (e1[1] * e2[2] - e1[2] * e2[1]) * n[0] + (e1[2] * e2[0] - e1[0] * e2[2]) * n[1] + (e1[0] * e2[1] - e1[1] * e2[0]) * n[2];
    if (f < 0) { this.tri(a, a + 2, a + 1, mat); this.tri(a, a + 3, a + 2, mat); quadsTurned++; } else { this.tri(a, a + 1, a + 2, mat); this.tri(a, a + 2, a + 3, mat); }
  }
  /**
   * Puts the triangles in the order of a curve through space (Morton, 10 bits a side over the mesh's box, cubic cells), so that a block of 128 that the card hides at once lies
   * together: wall by wall, and in a tile's shared meshes house by house (CONTRACT.md: triangles side by side in a part lie side by side in space). Triangles larger than
   * 1.5 m come after the small ones, in the same order among themselves.
   */
  inOrder() {
    const T = this.idx.n / 3, P = this.pos.a, I = this.idx.a, V = this.verts;
    if (T < 2) return;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let v = 0; v < V; v++) for (let k = 0; k < 3; k++) { const c = P[v * 3 + k]; if (c < lo[k]) lo[k] = c; if (c > hi[k]) hi[k] = c; }
    const sc = 1023 / Math.max(1e-6, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    const spread = (q: number) => { let v = Math.max(0, Math.min(1023, q | 0)); v = (v | (v << 16)) & 0x030000ff; v = (v | (v << 8)) & 0x0300f00f; v = (v | (v << 4)) & 0x030c30c3; v = (v | (v << 2)) & 0x09249249; return v; };
    const code = new Uint32Array(T);
    for (let t = 0; t < T; t++) {
      const a = I[t * 3] * 3, b = I[t * 3 + 1] * 3, c = I[t * 3 + 2] * 3;
      const q = (k: number) => ((P[a + k] + P[b + k] + P[c + k]) / 3 - lo[k]) * sc, ext = (k: number) => Math.max(P[a + k], P[b + k], P[c + k]) - Math.min(P[a + k], P[b + k], P[c + k]);
      // large triangles (walls between the windows, roofs) after all the small ones, else one of them in a block makes its box as large as itself
      code[t] = spread(q(0)) + spread(q(1)) * 2 + spread(q(2)) * 4 + (Math.max(ext(0), ext(1), ext(2)) > 1.5 ? 1 << 30 : 0);
    }
    let order: ArrayLike<number>;
    if (T < 1 << 22) { const key = new Float64Array(T); for (let t = 0; t < T; t++) key[t] = code[t] * 4194304 + t; key.sort(); order = Uint32Array.from(key, (k) => k % 4194304); }
    else order = Uint32Array.from({ length: T }, (_, t) => t).sort((a, b) => code[a] - code[b] || a - b);
    const idx = new Uint32Array(T * 3), mats = new Uint16Array(T), M0 = this.mats.a;
    for (let r = 0; r < T; r++) { const t = order[r]; idx[r * 3] = I[t * 3]; idx[r * 3 + 1] = I[t * 3 + 1]; idx[r * 3 + 2] = I[t * 3 + 2]; mats[r] = M0[t]; }
    this.idx.a.set(idx); this.mats.a.set(mats);
  }
  write(part: Part, name: string) {
    if (!this.idx.n) return -1;
    if (!process.env.NO_ORDER) this.inOrder();
    return part.mesh({ name, pos: this.pos.out(), nrm: this.nrm.out(), uv: this.uv.out(), col: this.col.out(), x: this.x.out(), idx: this.idx.out(), mats: this.mats.out() });
  }
}

// ------------------------------------------------------------------------------------------------ materials

const part = DRY ? null : new Part(PART_NAME);
const mats: { name: string; m: Record<string, unknown> }[] = [], matOf = new Map<string, number>();
function mat(name: string, m: Record<string, unknown>) {
  if (!matOf.has(name)) { matOf.set(name, mats.length); mats.push({ name, m: { name, ...m } }); }
  return matOf.get(name)!;
}
/** Light of a strip of lit office windows by colour temperature: about the brightness of the cool pane's (pane far lit cool), its colour that of a lamp of so many kelvin. */
const KELVIN_EMIT: Record<number, number[]> = { 3000: [46, 32, 19], 3700: [46, 36, 26], 4300: [46, 39, 31] };
/** How bright the back wall of a lit room shines, cd/m2 (KELVIN_EMIT is some 34). A flat wall of L cd/m2 and A m2 sends out pi L A lumens. */
const ROOM_GLOW = 35, ROOM_GLOW_HOME = 9;
const roomGlow = { rooms: 0, lumens: 0 };
/** Pictures made here, by name: each made once. */
const madePics = new Map<string, string>();
const madePic = (name: string, make: () => Buffer) => { let p = madePics.get(name); if (p === undefined) { const b = make(); p = (part ? part.pictureBytes(b, name) : name) as string; madePics.set(name, p); } return p; };
/** A venetian blind's slats, 32 to the picture (3.4 cm each over 0.27 m): pale, a shadow under each, the strings. */
function slatsPic() {
  return madePic("venetian_slats.png", () => {
    const W = 64, px = new Uint8Array(W * W * 4);
    for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) { const f = y % 2 === 1 ? 0.55 : 1, s = x === 20 || x === 44 ? 0.8 : 1, g = Math.round(235 * f * s); px.set([g, g, g, 255], (y * W + x) * 4); }
    return png(W, W, px);
  });
}
/** Greens of house plants. */
const PLANT_GREENS = [[0.08, 0.16, 0.05], [0.12, 0.2, 0.07], [0.06, 0.12, 0.06], [0.16, 0.22, 0.08]];
/** What plain hung in homes' windows: plants, lamps, air conditioners. */
const plainStats = { plants: 0, lamps: 0, coolers: 0 };
/** A PNG of w x h pixels, RGBA. */
function png(w: number, h: number, px: Uint8Array) {
  const chunk = (type: string, data: Buffer) => { const b = Buffer.alloc(12 + data.length); b.writeUInt32BE(data.length, 0); b.write(type, 4, "latin1"); data.copy(b, 8); b.writeUInt32BE(crc32(b.subarray(4, 8 + data.length)), 8 + data.length); return b; };
  const head = Buffer.alloc(13); head.writeUInt32BE(w, 0); head.writeUInt32BE(h, 4); head[8] = 8; head[9] = 6;
  const raw = Buffer.alloc((w * 4 + 1) * h);
  for (let y = 0; y < h; y++) { raw[y * (w * 4 + 1)] = 0; Buffer.from(px.buffer, px.byteOffset + y * w * 4, w * 4).copy(raw, y * (w * 4 + 1) + 1); }
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", head), chunk("IDAT", deflateSync(raw, { level: 9 })), chunk("IEND", Buffer.alloc(0))]);
}
/**
 * What one sees of an office through its glass from the street below, by day, as albedo over the pane (u across it, v down from its head): the ceiling, looked up at, with two
 * columns of light panels in rows that grow smaller and closer towards the back, then the line of the back wall and the dark of the room, partitions a little lighter. sRGB.
 */
function officeInside(u: number, v: number, lit = false): number[] {
  const s8 = (x: number) => Math.round(Math.min(1, x <= 0.0031308 ? x * 12.92 : 1.055 * x ** (1 / 2.4) - 0.055) * 255), H = 0.44;
  // (lit: how bright each part is when the lamps burn, as a share of the panels': the ceiling they light, the room under it)
  let a = lit ? (v < H ? 0.5 - 0.2 * (v / H) : v < 0.68 ? 0.22 : v < 0.71 ? 0.3 : 0.18) : v < H ? 0.12 - 0.07 * (v / H) : v < 0.68 ? 0.03 : v < 0.71 ? 0.05 : 0.026;
  if (v < H) for (const k of [0.5, 1.5, 2.5, 3.5, 4.5]) {
    const f = 1 / (1 + 0.8 * k), vc = H * (1 - f), hv = 0.5 * 0.11 * f * f * 1.6, hu = 0.12 * (0.55 + 0.45 * f);
    if (Math.abs(v - vc) < hv && (Math.abs(u - 0.27) < hu || Math.abs(u - 0.73) < hu)) a = lit ? 1 : 0.8;
  }
  if (Math.abs(v - H) < 0.006) a = lit ? 0.1 : 0.015;
  return [s8(a * 0.98), s8(a), s8(a * 1.03)];
}
/**
 * A lit window of a home seen from the street at night, as a share (linear, 0..1) of its material's brightness (paneHome): one of HOME_VIEWS pictures, u across, v down from the
 * top. Rooms seen through bare glass: a ceiling lit from below and its edge (0), a lamp's pool of light in a dark room, left or right (1, 2), a pendant with its cone (3), a
 * bookshelf against a lit wall (4), a lit doorway at the back of a dark room (5), a television's blue on the walls (6), a kitchen's cabinets over a lit splashback (7), a framed
 * picture (8), nearly dark (9), a plant before a lit wall (15); and what hangs there, lit from behind: a drawn curtain's folds (10), a sheer (11), a roller blind (12), a venetian
 * blind's slats (13), a cafe curtain over the lower half (14). Each darkens to its edges (the reveal, the frame).
 */
const HOME_VIEWS = 16;
function homeView(c: number, u: number, v: number): number[] {
  const sm = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const blob = (cu: number, cv: number, su: number, sv: number) => Math.exp(-((u - cu) ** 2) / su - ((v - cv) ** 2) / sv);
  const folds = (n: number) => 0.5 + 0.5 * Math.sin(u * Math.PI * 2 * n + 0.7 * Math.sin(u * 9.3 + c));
  const ceiling = (e: number) => (v < e ? 0.6 + 0.35 * (1 - Math.abs(u - 0.5) * 1.3) * (1 - 0.4 * (v / e)) : 0.42 * (1 - 0.6 * ((v - e) / (1 - e)))) * (Math.abs(v - e) < 0.01 ? 0.55 : 1);
  let L = 0.1, rgb = [1, 1, 1];
  switch (c) {
    case 0: L = ceiling(0.3); break;
    case 1: case 2: { const x = c === 1 ? 0.2 : 0.8, shade = Math.abs(u - x) < 0.08 && v > 0.52 && v < 0.62 ? 1 : 0; L = Math.max(shade, 0.06 + 0.8 * blob(x, 0.6, 0.07, 0.12)); break; }
    case 3: L = (v < 0.1 ? 0.35 : 0.2 + 0.12 * (1 - v)) + blob(0.5, 0.16, 0.003, 0.003) + 0.3 * Math.exp(-((u - 0.5) ** 2) / 0.06) * sm(0.15, 0.45, v) * (1 - sm(0.8, 1, v)); break;
    case 4: {
      L = 0.5 - 0.2 * v;
      if (u > 0.5) { const row = Math.floor(v / 0.2), f = v / 0.2 - row, spine = fh(Math.floor(u * 40) * 1.7 + row * 3.1); L = f > 0.85 ? 0.03 : f < 0.15 + 0.3 * spine ? 0.04 : 0.08 + 0.2 * spine; }
      break;
    }
    case 5: L = u > 0.3 && u < 0.55 && v > 0.22 && v < 0.96 ? 0.85 - 0.15 * v : 0.08 + 0.05 * (1 - v) + (v > 0.85 ? 0.25 * blob(0.43, 0.97, 0.03, 0.01) : 0); break;
    case 6: { L = 0.05 + 0.5 * blob(0.6, 0.62, 0.12, 0.1) * (0.85 + 0.15 * fh(Math.floor(v * 9) * 1.3)); rgb = [0.55, 0.72, 1.15]; break; }
    case 7: L = v < 0.12 ? 0.5 : v < 0.42 ? (Math.abs(((u * 4) % 1) - 0.5) > 0.47 ? 0.05 : 0.12) : v < 0.445 ? 1 : v < 0.62 ? 0.78 - 0.5 * (v - 0.445) : v < 0.66 ? 0.2 : 0.09; break;
    case 8: { const inF = u > 0.28 && u < 0.72 && v > 0.24 && v < 0.56, inP = u > 0.31 && u < 0.69 && v > 0.27 && v < 0.53; L = inP ? 0.18 + 0.12 * fh(Math.floor(u * 12) + Math.floor(v * 9) * 7.1) : inF ? 0.06 : 0.52 - 0.28 * v; break; }
    case 9: L = 0.04 + 0.25 * blob(0.1, 0.9, 0.03, 0.05); break;
    case 10: L = (0.3 + 0.32 * folds(5.5)) * (0.75 + 0.35 * blob(0.5, 0.55, 0.15, 0.2)) * (v > 0.965 ? 0.6 : 1) * (v < 0.03 ? 0.5 : 1); break;
    case 11: L = 0.5 + 0.1 * folds(9) + 0.25 * blob(0.45, 0.5, 0.1, 0.2); break;
    case 12: L = (0.28 + 0.12 * (1 - v) + 0.2 * blob(0.5, 0.6, 0.2, 0.3)) * (v > 0.965 ? 0.15 : 1); break;
    case 13: { const f = (v * 14) % 1; L = (f < 0.72 ? 0.22 + 0.18 * f : 0.85) * (0.8 + 0.25 * blob(0.5, 0.5, 0.2, 0.3)); break; }
    case 14: L = v > 0.52 ? (0.3 + 0.25 * folds(8)) : Math.abs(v - 0.5) < 0.02 ? 0.08 : v < 0.12 ? 0.75 : 0.45 - 0.2 * v; break;
    case 15: { const leaf = [[0.18, 0.75, 0.012, 0.02], [0.28, 0.66, 0.01, 0.015], [0.1, 0.62, 0.008, 0.02], [0.33, 0.8, 0.012, 0.01], [0.22, 0.55, 0.006, 0.012]].some(([cu, cv, a, b]) => (u - cu) ** 2 / a + (v - cv) ** 2 / b < 1); L = leaf || (v > 0.86 && u > 0.12 && u < 0.32) ? 0.05 : 0.55 - 0.22 * v; break; }
  }
  const e = Math.min(u, 1 - u, v, 1 - v), k = Math.max(0, L) * (0.15 + 0.85 * sm(0, 0.08, e));
  return rgb.map((q) => Math.min(1, q * k));
}
/** homeView's pictures side by side in one strip, each 128 x 192 pixels (sRGB), for the emissive map of lit windows without a room. */
function homePic() {
  return madePic("home_windows_lit.png", () => {
    const cw = 128, H = 192, W = cw * HOME_VIEWS, px = new Uint8Array(W * H * 4), s8 = (x: number) => Math.round(Math.min(1, x <= 0.0031308 ? x * 12.92 : 1.055 * x ** (1 / 2.4) - 0.055) * 255);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const c = Math.floor(x / cw), q = homeView(c, ((x % cw) + 0.5) / cw, (y + 0.5) / H); px.set([s8(q[0]), s8(q[1]), s8(q[2]), 255], (y * W + x) * 4); }
    return png(W, H, px);
  });
}
/** How warm a home's lit window is (2700, 3000, 3200, 4000 K; the colour of a lamp of so many kelvin at a luminance of 1) and how bright, cd/m2 where its picture is white. */
const HOME_TONES = [[1.42, 0.92, 0.48], [1.35, 0.94, 0.56], [1.3, 0.95, 0.62], [1.18, 0.98, 0.8]], HOME_TONE_K = [2700, 3000, 3200, 4000], HOME_NITS = [8, 12, 17, 25];
/** officeInside as a picture of 256 pixels square, for a pane of its own (uv 0..1 over the pane). */
function insidePic(lit = false) {
  return madePic(lit ? "office_inside_lit.png" : "office_inside.png", () => {
    const W = 256, px = new Uint8Array(W * W * 4);
    for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) px.set([...officeInside((x + 0.5) / W, (y + 0.5) / W, lit), 255], (y * W + x) * 4);
    return png(W, W, px);
  });
}
/**
 * The mask of a strip of office windows (plainStrips): 256 pixels square, 8 cells of the wall side by side, in each a window q/16 of the cell wide in its middle (opaque, with
 * officeInside squeezed into it), the wall beside it clear (alpha 0). The strip's picture repeats every 8 cells: far off, where a cell is a pixel or less, its smaller copies
 * still hold so many cells that the packer's coverage for cutouts keeps the share of glass.
 */
function maskPic(q: number, lit = false) {
  return madePic(`pane_mask_${String(q).padStart(2, "0")}${lit ? "_lit" : ""}.png`, () => {
    const W = 256, px = new Uint8Array(W * W * 4), half = (q / 16) * 16;
    for (let x = 0; x < W; x++) {
      const c = (x % 32) + 0.5 - 16, on = Math.abs(c) < half, u = (c + half) / (2 * half || 1);
      for (let y = 0; y < W; y++) px.set(on ? [...officeInside(u, (y + 0.5) / W, lit), 255] : [0, 0, 0, 0], (y * W + x) * 4);
    }
    return png(W, W, px);
  });
}
/** A picture into the part: its 1024 copy where houses_small_tex.py made one (insides behind glass, curtains, entrance tiles, Chinatown's and the granite), else the full one. */
const picMemo = new Map<string, string>();
let picPart: unknown = null;
const pic = (file: string) => {
  if (!part) return file;
  // looked up once a file (materials are asked for over and over, and each look on the disk costs)
  if (picPart !== part) { picMemo.clear(); picPart = part; }
  let p = picMemo.get(file);
  if (p === undefined) { p = part.picture(existsSync(join(TEX, "small", file)) ? join(TEX, "small", file) : join(TEX, file), file) as string; picMemo.set(file, p); }
  return p;
};
/**
 * Full-size scans with height (houses_scans.py) in place of the game's pictures for brick, stone and stucco: metres per picture, how deep the relief that wall.wgsl draws from
 * the height is (m), and how much its hollows darken. Ashlar is sawn stone in a regular bond (courses of 44 cm, joints of 5 mm), its faces flat: only joints and pits
 * have relief (houses_scans.py, FLAT).
 */
const SCANS: Record<string, { size: number; depth: number; cavity: number }> = {
  brickred: { size: 2.5, depth: 0.012, cavity: 0.3 },
  brickdark: { size: 1.9, depth: 0.012, cavity: 0.3 },
  brickbuff: { size: 2.0, depth: 0.012, cavity: 0.3 },
  brickpaint: { size: 1.8, depth: 0.008, cavity: 0.2 },
  ashlar: { size: 2.2, depth: 0.006, cavity: 0.25 },
  stucco: { size: 3.2, depth: 0.003, cavity: 0.15 },
};
/** Layers whose pictures are others than the game's (houses_granite_cut_tex.py: cut granite with thin joints for the deep dark rustication). */
const LAYER_PICS: Record<string, string> = { granite: "granite_cut" };
/** A tiling layer's colour and detail pictures (not scans). */
const layerPics = (name: string) => ({ color: pic(`${LAYER_PICS[name] ?? name}_c.webp`), detail: pic(`${LAYER_PICS[name] ?? name}_d.png`) });
/** Metres per picture of a layer. */
const sizeOf = (l: number) => SCANS[LAYERS[l].name]?.size ?? LAYERS[l].size;
/**
 * The tiling layers: colour and detail pictures, metres per picture in p[0], how bright a white tint makes them in p[1] (the pictures are grey with a mean of 0.5), the layer in
 * p[2]; for scans also a height, its depth in metres in p[3] and how much its hollows darken in p[4].
 */
const wallMats = new Set<number>();
function layerMat(l: number): number {
  const L = LAYERS[l], S = SCANS[L.name];
  if (S) return asWall(mat(L.name, { family: "wall", color: pic(`${L.name}_sc.webp`), detail: pic(`${L.name}_sd.png`), height: pic(`${L.name}_sh.png`), base: [1, 1, 1], rough: 1, metal: 0, bump: 1, p: [S.size, L.gain, l, S.depth, S.cavity, 0, 0, 0, 0, 0, 0, 0] }));
  if (L.size > 0) return asWall(mat(L.name, { family: "wall", ...layerPics(L.name), base: [1, 1, 1], rough: 1, metal: 0, bump: 1, p: [L.size, L.gain, l, 0, 0, 0, 0, 0, 0, 0, 0, 0] }));
  // doors, garage doors, ornament and the sheets of names: pictures over the whole thing, tinted
  return mat(L.name, { family: "pbr", color: pic(`${L.name}_c.webp`), detail: pic(`${L.name}_d.png`), base: [Math.min(0.85, L.gain * 0.42)].flatMap((g) => [g, g, g]), rough: 1, metal: 0, bump: 1 });
}
const asWall = (m: number) => (wallMats.add(m), m);
const M = {
  metal: () => mat("metal", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.38, metal: 1 }),
  furniture: () => mat("furniture", { family: "pbr", base: [0.8, 0.8, 0.8], rough: 0.6, metal: 0 }),
  glass: () => mat("glass", { family: "pbr", flags: ["glass"], base: [0.96, 0.97, 0.96], rough: 0.02, metal: 0 }),
  // the same glass, dusty and grimy: darker through, the mirror softer
  glassDusty: () => mat("glass dusty", { family: "pbr", flags: ["glass"], base: [0.88, 0.88, 0.86], rough: 0.07, metal: 0 }),
  glassGrimy: () => mat("glass grimy", { family: "pbr", flags: ["glass"], base: [0.76, 0.76, 0.72], rough: 0.14, metal: 0 }),
  /**
   * The same glass in front of a room that is lit at night: it shines by a hundredth of a candela (nothing one sees), so that tools/lumps.ts keeps it glass from 400 m on
   * where it makes every other glass opaque and dark, and the room's shining back wall or blind still shows through it from afar.
   */
  glassLit: (q: number) => mat(["glass lit", "glass dusty lit", "glass grimy lit"][q], { family: "pbr", flags: ["glass"], base: [[0.96, 0.97, 0.96], [0.88, 0.88, 0.86], [0.76, 0.76, 0.72]][q], rough: [0.02, 0.07, 0.14][q], metal: 0, emit: [0.01, 0.01, 0.01] }),
  spandrel: () => mat("spandrel", { family: "pbr", base: [0.5, 0.5, 0.5], rough: 0.08, metal: 0 }),
  sash: () => mat("sash paint", { family: "pbr", base: [0.82, 0.82, 0.82], rough: 0.42, metal: 0 }),
  roomWall: () => mat("room wall", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.85, metal: 0 }),
  roomFloor: () => mat("room floor", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.45, metal: 0 }),
  roomCeiling: () => mat("room ceiling", { family: "pbr", base: [0.82, 0.82, 0.82], rough: 0.9, metal: 0 }),
  behind: () => mat("behind", { family: "pbr", base: [0.12, 0.11, 0.1], rough: 0.9, metal: 0 }),
  // the back of a plain window's box where its room would be lit: dark by day, in the hours of its lamps (timed, x) as bright as a lit room seen through the glass, warm in flats,
  // cooler in offices. No light stands for it: it lights what is near by itself
  // plain's windows laid on the wall (plainWindow, level 2): the pane as glass with nothing lit behind it looks from afar, glossy and dark; lit in the hours of its room's lamps;
  // a blind pulled down over its upper part, opaque
  /** An office's pane laid on the wall (plain, level 2): glossy, with a hint of the room behind it (officeInside). */
  paneOffice: () => mat("pane office", { family: "pbr", color: insidePic(), base: [1, 1, 1], rough: 0.05, metal: 0 }),
  /** The back of an office window's box (plain, level 1): the room as a picture, its panels lit in the floor's hours. */
  backOffice: (kelvin: number) => { const k = kelvin < 3300 ? 3000 : kelvin < 4000 ? 3700 : 4300; return mat(`office back ${k}`, { family: "pbr", flags: ["timed"], color: insidePic(), emissive: insidePic(true), base: [1, 1, 1], rough: 0.9, metal: 0, emit: KELVIN_EMIT[k].map((v) => Math.round(v * 1.6)) }); },
  pane: () => mat("pane far", { family: "pbr", base: [0.035, 0.038, 0.042], rough: 0.05, metal: 0 }),
  // plain's homes: a venetian blind's slats; a pot and a plant on the sill; an air conditioner
  slatsFar: () => mat("venetian far", { family: "pbr", color: slatsPic(), base: [0.85, 0.85, 0.85], rough: 0.6, metal: 0 }),
  slats: () => mat("venetian", { family: "pbr", flags: ["thin"], color: slatsPic(), base: [0.85, 0.85, 0.85], rough: 0.5, metal: 0, p: [0.12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  pot: () => mat("flower pot", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.8, metal: 0 }),
  leaves: () => mat("house plant", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.75, metal: 0 }),
  cooler: () => mat("air conditioner", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.5, metal: 0.2 }),
  shadeFar: () => mat("blind far", { family: "pbr", color: pic("linen_c.webp"), detail: pic("linen_d.png"), base: [0.8, 0.8, 0.8], rough: 0.9, metal: 0, bump: 0.3 }),
  // a run of lit windows of an office floor laid on the wall as one strip (plainStrips): the pane where the mask (pictures made here, by the share of glass in a cell) is,
  // the wall between; neutral white in three steps, or a floor dim with only its corridor lights on
  strip: (share: number, kelvin: number, dim: boolean) => {
    const q = Math.round(share * 16), k = kelvin < 3300 ? 3000 : kelvin < 4000 ? 3700 : 4300, e = KELVIN_EMIT[k].map((v) => Math.round(v * 2.4 * (dim ? 0.3 : 1) * 10) / 10);
    return mat(`pane strip ${k}${dim ? " dim" : ""} ${q}`, { family: "pbr", flags: ["cutout", "timed"], color: maskPic(q), emissive: maskPic(q, true), base: [1, 1, 1], rough: 0.05, metal: 0, emit: e });
  },
  /** The upright of a curtain wall between its panes: anodised aluminium. */
  mullion: () => mat("mullion", { family: "pbr", base: [0.2, 0.2, 0.21], rough: 0.35, metal: 1 }),
  /** The floodlit top of an office tower in the evening. */
  crown: () => mat("crown floodlit", { family: "pbr", flags: ["timed", "nocast"], base: [0.5, 0.48, 0.45], rough: 0.8, metal: 0, emit: [9, 8.2, 7] }),
  /** The red obstruction lamps on the corners of the tallest roofs. */
  beacon: () => mat("aviation red", { family: "pbr", flags: ["timed", "nocast"], base: [0.3, 0.02, 0.02], rough: 0.4, metal: 0, emit: [400, 6, 3] }),
  // the back wall of a lit room, shining a little in the hours of its lamps (ROOM_GLOW cd/m2), so that from afar, where no lamp is drawn, the window still shines; the lamps are
  // made weaker by what it sends out
  roomBackLit: (kelvin: number, home: boolean) => { const k = kelvin < 3300 ? 3000 : kelvin < 4000 ? 3700 : 4300; return mat(`room back lit ${k}${home ? " home" : ""}`, { family: "pbr", flags: ["timed"], base: [0.85, 0.85, 0.85], rough: 0.85, metal: 0, emit: KELVIN_EMIT[k].map((v) => Math.round((v * (home ? ROOM_GLOW_HOME : ROOM_GLOW)) / 34 * 10) / 10) }); },
  // homes' (and hotels', schools'...) lit windows without a room: the glass laid on the wall, the back of a window's box, a blind or curtain lit from behind; homeView's pictures
  paneHome: (tone: number, tier: number) => mat(`pane home lit ${HOME_TONE_K[tone]} ${HOME_NITS[tier]}`, { family: "pbr", flags: ["timed"], emissive: homePic(), base: [0.035, 0.038, 0.042], rough: 0.05, metal: 0, emit: HOME_TONES[tone].map((v) => Math.round(v * HOME_NITS[tier] * 10) / 10) }),
  backHome: (tone: number, tier: number) => mat(`room far lit ${HOME_TONE_K[tone]} ${HOME_NITS[tier]}`, { family: "pbr", flags: ["timed"], emissive: homePic(), base: [0.12, 0.11, 0.1], rough: 0.9, metal: 0, emit: HOME_TONES[tone].map((v) => Math.round(v * HOME_NITS[tier] * 10) / 10) }),
  shadeHome: (tone: number, tier: number) => mat(`blind far lit ${HOME_TONE_K[tone]} ${HOME_NITS[tier]}`, { family: "pbr", flags: ["timed"], emissive: homePic(), base: [0.8, 0.8, 0.8], rough: 0.9, metal: 0, emit: HOME_TONES[tone].map((v) => Math.round(v * HOME_NITS[tier] * 6) / 10) }),
  // what glows where a lamp burns: it has its light in `lights`, so it is `lit`. emit in cd/m² (the shade of a lamp, a panel in a shop's ceiling)
  shade: () => mat("lamp shade", { family: "pbr", flags: ["lit", "thin", "nocast", "timed"], base: [0.8, 0.74, 0.62], rough: 0.8, metal: 0, emit: [900, 700, 430], p: [0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  // behind the panes (thin: light comes through, p[0] of it): curtains of linen or jacquard, sheers, roller shades, the slats of blinds. The pictures are grey with a mean of
  // 0.92 (linen) or 0.55 (jacquard); the vertex colour is the dye. x of their vertices: how far drawn in thousandths | the kind << 16 (DRESS)
  drape: () => mat("curtain linen", { family: "pbr", flags: ["thin"], color: pic("linen_c.webp"), detail: pic("linen_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 0.7, p: [0.28, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  heavy: () => mat("curtain jacquard", { family: "pbr", flags: ["thin"], color: pic("jacquard_c.webp"), detail: pic("jacquard_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 0.8, p: [0.08, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  sheer: () => mat("sheer", { family: "pbr", flags: ["thin"], color: pic("linen_c.webp"), detail: pic("linen_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 0.25, p: [0.7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  roller: () => mat("roller shade", { family: "pbr", flags: ["thin"], color: pic("linen_c.webp"), detail: pic("linen_d.png"), base: [0.85, 0.85, 0.85], rough: 0.95, metal: 0, bump: 0.35, p: [0.3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  slat: () => mat("blind slat", { family: "pbr", flags: ["thin"], base: [0.85, 0.85, 0.85], rough: 0.45, metal: 0, p: [0.04, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  panel: () => mat("ceiling panel", { family: "pbr", flags: ["lit", "nocast", "timed"], base: [0.8, 0.8, 0.8], rough: 0.5, metal: 0, emit: [2600, 2500, 2300] }),
};

// ------------------------------------------------------------------------------------------------ the generator's meshes, converted

type Gen = { name: string; vertexCount: number; attributes: Record<string, { data: ArrayLike<number>; size: number }>; index: Uint32Array; uses?: number[] };
const at = (k: string, m: Gen) => m.attributes[k]?.data as ArrayLike<number>;

/** Walls, trim, roofs: the triangles for the picture (not those that only the sun's maps had), each vertex once. */
function solid(out: Mesh, g: Gen, ox: number, oz: number, boards: Board[] | null = null) {
  const P = at("position", g), N = at("normal", g), U = at("fuv", g), T = at("ftint", g), D = at("fdat", g);
  const count = g.uses ? g.uses[1] : g.index.length, map = new Int32Array(g.vertexCount).fill(-1);
  const n = [0, 0, 0], p = [0, 0, 0], c = [0, 0, 0, 0], took = new Set<number>(), planes = new Set<string>(), strips: [number, string][] = [], from = sidingNow?.length ?? 0;
  for (let t = 0; t < count; t += 3) {
    const v0 = g.index[t], l = D[v0 * 4];
    // the name on a sign board (a decal of the sheets of names) or the lens of a lamp over one: made anew as letters and lamps (signs.ts of this file), where boards are asked for
    if (boards && l >= NAMES0 && l <= NAMES0 + 2 && D[v0 * 4 + 2] >> 5 <= BOARD.lens) {
      const a = Math.min(g.index[t], g.index[t + 1], g.index[t + 2]);
      if (!took.has(a)) {
        took.add(a);
        const q = [0, 1, 2, 3].map((k) => [P[(a + k) * 3] + ox - ORIGIN[0], P[(a + k) * 3 + 1] - ORIGIN[1], P[(a + k) * 3 + 2] + oz - ORIGIN[2]]);
        boards.push({ q, uv: [U[a * 2], U[a * 2 + 1], U[(a + 2) * 2], U[(a + 2) * 2 + 1]], n: [N[a * 4] / 127, 0, N[a * 4 + 2] / 127], name: D[a * 4 + 3], mark: D[a * 4 + 2], tint: [T[a * 4], T[a * 4 + 1], T[a * 4 + 2]] });
      }
      continue;
    }
    const m = l >= FURNITURE ? M.furniture() : l >= METAL ? M.metal() : l < LAYERS.length ? layerMat(l) : M.metal();
    // boards for walls, not for the narrow returns of reveals and boxes; but for narrow strips of a wall too (beside a window), or they stay behind as channels between the boards
    if (sidingNow && (l === LAP || l === DROP)) {
      const a = g.index[t], b = g.index[t + 1], c2 = g.index[t + 2], h = (i: number, k: number) => Math.hypot(P[i * 3] - P[k * 3], P[i * 3 + 2] - P[k * 3 + 2]);
      const nx = N[a * 4] / 127, nz = N[a * 4 + 2] / 127, plane = (e: number) => `${Math.round(nx * 20)} ${Math.round(nz * 20)} ${Math.round((P[a * 3] * nx + P[a * 3 + 2] * nz) * 100) + e}`;
      if (Math.max(h(a, b), h(b, c2), h(a, c2)) >= 0.25) { sidingNow.push(out.idx.n / 3); planes.add(plane(-1)); planes.add(plane(0)); planes.add(plane(1)); } else strips.push([out.idx.n / 3, plane(0)]);
    }
    const vs = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      const v = g.index[t + k];
      if (map[v] < 0) {
        map[v] = out.verts;
        const lv = D[v * 4], size = lv < LAYERS.length ? sizeOf(lv) : 0;
        p[0] = P[v * 3] + ox - ORIGIN[0]; p[1] = P[v * 3 + 1] - ORIGIN[1]; p[2] = P[v * 3 + 2] + oz - ORIGIN[2];
        const nx = N[v * 4] / 127, ny = N[v * 4 + 1] / 127, nz = N[v * 4 + 2] / 127, nl = Math.hypot(nx, ny, nz) || 1;
        n[0] = nx / nl; n[1] = ny / nl; n[2] = nz / nl;
        c[0] = T[v * 4]; c[1] = T[v * 4 + 1]; c[2] = T[v * 4 + 2]; c[3] = D[v * 4 + 3];
        tagNow = T[v * 4 + 3];
        out.vert(p, n, size > 0 ? U[v * 2] / size : U[v * 2], size > 0 ? U[v * 2 + 1] / size : U[v * 2 + 1], c, D[v * 4] | (D[v * 4 + 1] << 8) | (D[v * 4 + 2] << 16) | ((D[v * 4 + 3] >> 1) << 24));
      }
      vs[k] = map[v];
    }
    out.tri(vs[0], vs[1], vs[2], m);
  }
  if (sidingNow && strips.length) { for (const [t, k] of strips) if (planes.has(k)) sidingNow.push(t); sidingNow.push(...sidingNow.splice(from).sort((a, b) => a - b)); }
  tagNow = 0;
}

/**
 * Siding as boards (ring A): the triangles of lap and drop walls (gathered in sidingNow while a house is made) are cut into the rows of boards their picture shows (14 and
 * 9 to a picture of 1.6 m, so the drawn joints fall on the real ones) and stood out of the wall, on the house's street fronts. Clapboard (lap): each board 19 mm proud at
 * its foot, 5 mm at its head, the butt of the next one over it facing down. Drop siding: nearly flat (19 to 12 mm), the step of its channel at each joint. Where a wall stops
 * (an opening, a corner, its top) the boards' ends are closed. Picture, tint and wear as the wall they replace.
 */
const LAP = LAYERS.findIndex((l) => l.name === "lap"), DROP = LAYERS.findIndex((l) => l.name === "drop");
const SIDING: Record<number, { n: number; T: number; t0: number }> = { [LAP]: { n: 14, T: 0.019, t0: 0.005 }, [DROP]: { n: 9, T: 0.019, t0: 0.012 } };
let sidingNow: number[] | null = null;
/** How high over the house's foot walls of siding are boards (m; SLIM's height, out of reach of every eye in the street, BOARDS_HIGH) */
const BOARDS_HIGH = Number(process.env.BOARDS_HIGH ?? SLIM.high);
const sidingStats = { walls: 0, tris: 0, kept: 0, back: 0, high: 0, why: { upright: 0, plane: 0, flat: 0, aslant: 0, uv: 0 } };
function boardUp(out: Mesh, f0: number, list: number[], foot: Foot) {
  if (!list.length) return;
  const P = out.pos.a, I = out.idx.a, Mt = out.mats.a, UV = out.uv.a, C = out.col.a, X = out.x.a, N = out.nrm.a, f1 = out.idx.n / 3;
  const lapM = layerMat(LAP), dropM = layerMat(DROP), q = (v: number) => Math.round(v * 500);
  const pk = (a: number) => `${q(P[a * 3])},${q(P[a * 3 + 1])},${q(P[a * 3 + 2])}`;
  const key = (a: number, b: number) => { const A = pk(a), B = pk(b); return A < B ? A + "|" + B : B + "|" + A; };
  const edges = new Map<string, number>();
  for (const f of list) for (let k = 0; k < 3; k++) { const e = key(I[f * 3 + k], I[f * 3 + (k + 1) % 3]); edges.set(e, (edges.get(e) ?? 0) + 1); }
  // the two triangles of a quad, one after the other, make one polygon: half the boards' triangles
  const polys: { f: number[]; v: number[] }[] = [];
  for (let i = 0; i < list.length; i++) {
    const f = list[i], A = [I[f * 3], I[f * 3 + 1], I[f * 3 + 2]];
    const g = list[i + 1];
    if (g === f + 1 && Mt[g] === Mt[f]) {
      const B = [I[g * 3], I[g * 3 + 1], I[g * 3 + 2]], ka = A.map(pk), kb = B.map(pk), shared = kb.filter((k) => ka.includes(k));
      if (shared.length === 2) {
        const d = B[kb.findIndex((k) => !ka.includes(k))];
        // between the two shared corners, in A's order round
        for (let k = 0; k < 3; k++) {
          const k2 = (k + 1) % 3;
          if (shared.includes(ka[k]) && shared.includes(ka[k2])) { polys.push({ f: [f, g], v: [...A.slice(0, k + 1), d, ...A.slice(k + 1)] }); break; }
        }
        if (polys.length && polys[polys.length - 1].f[0] === f) { i++; continue; }
      }
    }
    polys.push({ f: [f], v: A });
  }
  const gone = new Set<number>();
  for (const { f: fs, v: vi } of polys) {
    const m = Mt[fs[0]], S = SIDING[m === lapM ? LAP : m === dropM ? DROP : -1];
    if (!S) continue;
    const p = vi.map((v) => [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]]);
    const e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]], e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    let g = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const gl = Math.hypot(g[0], g[1], g[2]);
    if (gl < 1e-6 || Math.abs(g[1]) / gl > 0.02) { sidingStats.why.upright++; sidingStats.kept++; continue; }
    g = g.map((v) => v / gl);
    if (g[0] * N[vi[0] * 3] + g[2] * N[vi[0] * 3 + 2] < 0) g = g.map((v) => -v);
    const n = [g[0], 0, g[2]], nl = Math.hypot(n[0], n[2]); n[0] /= nl; n[2] /= nl;
    const t = [-n[2], 0, n[0]], O = p[0];
    const sy = p.map((a) => [(a[0] - O[0]) * t[0] + (a[2] - O[2]) * t[2], a[1]]);
    if (sy.some((a, k) => Math.abs((p[k][0] - O[0]) * n[0] + (p[k][2] - O[2]) * n[2]) > 0.003)) { sidingStats.why.plane++; sidingStats.kept++; continue; }
    // only on the house's street fronts: elsewhere few look, and the triangles go further there
    const cx = p.reduce((a, b) => a + b[0], 0) / p.length, cz = p.reduce((a, b) => a + b[2], 0) / p.length;
    if (foot.kindAt(cx, cz) !== "street") { sidingStats.back++; continue; }
    // uv as an affine function of (s, y), from the first three corners
    const uv = vi.map((v) => [UV[v * 2], UV[v * 2 + 1]]);
    const ds1 = sy[1][0] - sy[0][0], dy1 = sy[1][1] - sy[0][1], ds2 = sy[2][0] - sy[0][0], dy2 = sy[2][1] - sy[0][1], det = ds1 * dy2 - ds2 * dy1;
    if (Math.abs(det) < 1e-8) { sidingStats.why.flat++; sidingStats.kept++; continue; }
    const aff = (k: number) => { const d1 = uv[1][k] - uv[0][k], d2 = uv[2][k] - uv[0][k]; const as = (d1 * dy2 - d2 * dy1) / det, ay = (ds1 * d2 - ds2 * d1) / det; return [as, ay, uv[0][k] - as * sy[0][0] - ay * sy[0][1]]; };
    const au = aff(0), av = aff(1);
    if (Math.abs(av[1]) < 1e-6 || Math.abs(av[0]) > 0.05 * Math.abs(av[1])) { sidingStats.why.aslant++; sidingStats.kept++; continue; }
    if (sy.some((a, k) => Math.abs(au[0] * a[0] + au[1] * a[1] + au[2] - uv[k][0]) > 2e-3 || Math.abs(av[0] * a[0] + av[1] * a[1] + av[2] - uv[k][1]) > 2e-3)) { sidingStats.why.uv++; sidingStats.kept++; continue; }
    const smid = sy.reduce((a, b) => a + b[0], 0) / sy.length, ymid = sy.reduce((a, b) => a + b[1], 0) / sy.length, yOfV = (v: number) => (v - av[2] - av[0] * smid) / av[1];
    const ys = sy.map((a) => a[1]), ymin = Math.min(...ys), ymax = Math.max(...ys);
    const vA = av[0] * smid + av[1] * ymin + av[2], vB = av[0] * smid + av[1] * ymax + av[2];
    const k0 = Math.floor(Math.min(vA, vB) * S.n), k1 = Math.ceil(Math.max(vA, vB) * S.n);
    // above BOARDS_HIGH over the house's foot the wall stays flat, its picture showing the boards: from the first joint over that height, the same on every wall of the house
    const cut = (foot.b?.base ?? -Infinity) + BOARDS_HIGH;
    if (Math.min(yOfV(k0 / S.n), yOfV(k1 / S.n)) >= cut) { sidingStats.high++; continue; }
    let flatFrom = Infinity;
    const col = [C[vi[0] * 4], C[vi[0] * 4 + 1], C[vi[0] * 4 + 2], C[vi[0] * 4 + 3]], x = X[vi[0]];
    const world = (s: number, y: number, w: number) => [O[0] + t[0] * s + n[0] * w, y, O[2] + t[2] * s + n[2] * w];
    const vert = (s: number, y: number, w: number, nn: number[]) => { out.vert(world(s, y, w), nn, au[0] * s + au[1] * y + au[2], av[0] * s + av[1] * y + av[2], col, x); return out.verts - 1; };
    /** Two triangles of a quad, wound to face nn. */
    const quad4 = (c: number[][], nn: number[]) => {
      const W = c.map((a) => world(a[0], a[1], a[2])), a = c.map((cc) => vert(cc[0], cc[1], cc[2], nn));
      const u1 = [W[1][0] - W[0][0], W[1][1] - W[0][1], W[1][2] - W[0][2]], u2 = [W[2][0] - W[0][0], W[2][1] - W[0][1], W[2][2] - W[0][2]];
      const fz = (u1[1] * u2[2] - u1[2] * u2[1]) * nn[0] + (u1[2] * u2[0] - u1[0] * u2[2]) * nn[1] + (u1[0] * u2[1] - u1[1] * u2[0]) * nn[2];
      if (fz > 0) { out.tri(a[0], a[1], a[2], m); out.tri(a[0], a[2], a[3], m); } else { out.tri(a[0], a[2], a[1], m); out.tri(a[0], a[3], a[2], m); }
      sidingStats.tris += 2;
    };
    /** The polygon cut to ya <= y <= yb. */
    const clip = (ya: number, yb: number) => {
      let poly = sy.map((a) => [a[0], a[1]]);
      for (const [lim, up] of [[ya, true], [yb, false]] as const) {
        const o: number[][] = [];
        for (let i = 0; i < poly.length; i++) {
          const A = poly[i], B = poly[(i + 1) % poly.length], ina = up ? A[1] >= lim : A[1] <= lim, inb = up ? B[1] >= lim : B[1] <= lim;
          if (ina) o.push(A);
          if (ina !== inb) { const r = (lim - A[1]) / (B[1] - A[1]); o.push([A[0] + (B[0] - A[0]) * r, lim]); }
        }
        poly = o;
        if (poly.length < 3) return [];
      }
      return poly;
    };
    /** Triangles facing nn (a fan over a convex polygon), wound to face it. */
    const fan = (pts: number[][], w: (y: number) => number, nn: number[]) => {
      const a = pts.map((pp) => vert(pp[0], pp[1], w(pp[1]), nn)), W = pts.map((pp) => world(pp[0], pp[1], w(pp[1])));
      for (let i = 1; i + 1 < a.length; i++) {
        const u1 = [W[i][0] - W[0][0], W[i][1] - W[0][1], W[i][2] - W[0][2]], u2 = [W[i + 1][0] - W[0][0], W[i + 1][1] - W[0][1], W[i + 1][2] - W[0][2]];
        const fz = (u1[1] * u2[2] - u1[2] * u2[1]) * nn[0] + (u1[2] * u2[0] - u1[0] * u2[2]) * nn[1] + (u1[0] * u2[1] - u1[1] * u2[0]) * nn[2];
        if (Math.abs(fz) < 1e-12) continue;
        if (fz > 0) out.tri(a[0], a[i], a[i + 1], m); else out.tri(a[0], a[i + 1], a[i], m);
        sidingStats.tris++;
      }
    };
    const border = vi.map((_, k) => k).filter((k) => edges.get(key(vi[k], vi[(k + 1) % vi.length])) === 1);
    for (let k = k0; k < k1; k++) {
      const ya = yOfV(k / S.n), yb = yOfV((k + 1) / S.n), bLo = Math.min(ya, yb), bHi = Math.max(ya, yb);
      const ca = Math.max(bLo, ymin), cb = Math.min(bHi, ymax);
      if (cb - ca < 1e-5) continue;
      if (bLo >= cut) { flatFrom = Math.min(flatFrom, bLo); continue; }
      // the face: proud T at the board's foot, t0 at its head
      const w = (y: number) => S.T + (S.t0 - S.T) * (y - bLo) / (bHi - bLo), slope = (S.T - S.t0) / (bHi - bLo);
      const nn = [n[0], slope, n[2]], l = Math.hypot(nn[0], nn[1], nn[2]);
      const face = clip(ca, cb);
      if (face.length >= 3) fan(face, w, nn.map((v) => v / l));
      // the ends of the boards where the wall stops
      for (const bk of border) {
        const A = sy[bk], B = sy[(bk + 1) % sy.length];
        let a0 = A, a1 = B;
        if (Math.abs(B[1] - A[1]) < 1e-6) { if (A[1] < ca - 1e-6 || A[1] > cb + 1e-6) continue; }
        else {
          const y0 = Math.max(Math.min(A[1], B[1]), ca), y1 = Math.min(Math.max(A[1], B[1]), cb);
          if (y1 - y0 < 1e-5) continue;
          const at = (y: number) => [A[0] + (B[0] - A[0]) * (y - A[1]) / (B[1] - A[1]), y];
          a0 = at(y0); a1 = at(y1);
        }
        // outwards in the wall's plane: away from the middle of the polygon
        let es = -(a1[1] - a0[1]), ey = a1[0] - a0[0];
        if ((smid - a0[0]) * es + (ymid - a0[1]) * ey > 0) { es = -es; ey = -ey; }
        const el = Math.hypot(es, ey) || 1;
        quad4([[a0[0], a0[1], 0], [a1[0], a1[1], 0], [a1[0], a1[1], w(a1[1])], [a0[0], a0[1], w(a0[1])]], [t[0] * es / el, ey / el, t[2] * es / el]);
      }
      // the butt over the board below: facing down, from its head to this board's foot
      if (bLo > ymin + 1e-4 && bLo < ymax - 1e-4) {
        const seg = clip(bLo - 1e-6, bLo + 1e-6);
        if (seg.length >= 2) {
          const s0 = Math.min(...seg.map((a) => a[0])), s1 = Math.max(...seg.map((a) => a[0]));
          if (s1 - s0 > 1e-4) quad4([[s0, bLo, S.t0], [s1, bLo, S.t0], [s1, bLo, S.T], [s0, bLo, S.T]], [0, -1, 0]);
        }
      }
    }
    if (flatFrom < ymax - 1e-5) {
      const face = clip(Math.max(flatFrom, ymin), ymax);
      if (face.length >= 3) fan(face, () => 0, n);
      // the head of the last board, closed upwards to the flat wall
      if (flatFrom > ymin + 1e-4) {
        const seg = clip(flatFrom - 1e-6, flatFrom + 1e-6);
        if (seg.length >= 2) {
          const s0 = Math.min(...seg.map((a) => a[0])), s1 = Math.max(...seg.map((a) => a[0]));
          if (s1 - s0 > 1e-4) quad4([[s0, flatFrom, 0], [s1, flatFrom, 0], [s1, flatFrom, S.t0], [s0, flatFrom, S.t0]], [0, 1, 0]);
        }
      }
    }
    for (const f of fs) gone.add(f);
  }
  sidingStats.walls += gone.size;
  // the walls the boards replace go: the triangles after f0 close up
  const f2 = out.idx.n / 3, I2 = out.idx.a, M2 = out.mats.a;
  let w = f0;
  for (let f = f0; f < f2; f++) {
    if (f < f1 && gone.has(f)) continue;
    if (w !== f) { I2[w * 3] = I2[f * 3]; I2[w * 3 + 1] = I2[f * 3 + 1]; I2[w * 3 + 2] = I2[f * 3 + 2]; M2[w] = M2[f]; }
    w++;
  }
  out.idx.n = w * 3; out.mats.n = w;
}

/**
 * After a house is made: the vertices of its walls, trim and roofs (family wall) get their height above the pavement in col.a (hagByte), and the walls made here (windows), which
 * have no wear from the generator, the house's own.
 */
const hagLow: number[] = [];
function grounded(out: Mesh, f0: number) {
  const I = out.idx.a, Mt = out.mats.a, P = out.pos.a, C = out.col.a, X = out.x.a, f1 = out.idx.n / 3, ws: number[] = [];
  for (let f = f0; f < f1; f++) if (wallMats.has(Mt[f])) { const w = (X[I[f * 3]] >>> 24) & 127; if (w) ws.push(w); }
  ws.sort((a, b) => a - b);
  const wm = ws.length ? ws[ws.length >> 1] : 40;
  let low = Infinity;
  for (let f = f0; f < f1; f++) {
    if (!wallMats.has(Mt[f])) continue;
    for (let k = 0; k < 3; k++) {
      const v = I[f * 3 + k], h = P[v * 3 + 1] - pavement(P[v * 3], P[v * 3 + 2]);
      C[v * 4 + 3] = hagByte(h);
      if (h < low) low = h;
      if (!((X[v] >>> 24) & 127)) X[v] = ((X[v] & 0x80ffffff) | (wm << 24)) >>> 0;
    }
  }
  if (low < Infinity) hagLow.push(low);
}

/**
 * The years: each house is new (15 %), middling or run down (18 %), and the wear of all its walls moves towards that, so that the dirt, the bleaching, the peeling
 * and the streaks of wall.wgsl differ from house to house. And what hangs over each piece of wall: where a sill, a cornice, a belt course, a bay or an eave stands
 * out right over it, the piece is marked as under a sill (bit 31 of x, byte 2 the height of that underside over the pavement) for the streaks that run down from it.
 */
const yearStats = { houses: [0, 0, 0], drips: 0, pieces: 0 };
/** How a house has aged: kind 0 new, 1 middling, 2 run down, and the wear of its walls (0..1) that goes with it. */
function condOf(hk: number) {
  // Jackson Square and the Financial District are kept clean and dear; Chinatown is old, full and busy
  const q = fh(hk * 0.731 + 0.19), d = fh(hk * 1.913 + 0.07), dst = districtNow;
  const kind = dst === "jackson" ? (q < 0.55 ? 0 : 1) : dst === "fidi" ? (q < 0.45 ? 0 : 1) : dst === "chinatown" ? (q < 0.08 ? 0 : q < 0.7 ? 1 : 2) : q < 0.15 ? 0 : q < 0.82 ? 1 : 2;
  const cond = [0.04 + 0.1 * d, 0.22 + 0.28 * d, 0.62 + 0.33 * d][kind];
  return { kind, cond: dst === "jackson" ? cond * 0.6 : cond };
}
/** The part of town of the house being made. */
let districtNow: District | undefined;
/** The house being made. */
let condNow = { kind: 1, cond: 0.35 };
function years(out: Mesh, f0: number, hk: number) {
  const P = out.pos.a, I = out.idx.a, Mt = out.mats.a, X = out.x.a, f1 = out.idx.n / 3;
  const { kind, cond } = condOf(hk);
  yearStats.houses[kind]++;
  const done = new Set<number>();
  for (let f = f0; f < f1; f++) {
    if (!wallMats.has(Mt[f])) continue;
    for (let k = 0; k < 3; k++) {
      const v = I[f * 3 + k];
      if (done.has(v)) continue;
      done.add(v);
      const w = (X[v] >>> 24) & 127, w2 = Math.round(127 * Math.min(1, Math.max(0, 0.35 * (w / 127) + 0.65 * cond)));
      X[v] = ((X[v] & 0x80ffffff) | (w2 << 24)) >>> 0;
    }
  }
  // undersides: triangles facing down, by cells of half a metre over x, z
  const cell = 0.5, grid = new Map<number, number[]>(), ck = (i: number, j: number) => i * 100003 + j;
  const nrmOf = (f: number) => {
    const a = I[f * 3] * 3, b = I[f * 3 + 1] * 3, c = I[f * 3 + 2] * 3, e1 = [P[b] - P[a], P[b + 1] - P[a + 1], P[b + 2] - P[a + 2]], e2 = [P[c] - P[a], P[c + 1] - P[a + 1], P[c + 2] - P[a + 2]];
    const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]], l = Math.hypot(n[0], n[1], n[2]) || 1;
    return [n[0] / l, n[1] / l, n[2] / l];
  };
  const N = out.nrm.a;
  for (let f = f0; f < f1; f++) {
    const ny = N[I[f * 3] * 3 + 1];
    if (ny > -0.4) continue;
    let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
    for (let k = 0; k < 3; k++) { const v = I[f * 3 + k] * 3; x0 = Math.min(x0, P[v]); x1 = Math.max(x1, P[v]); z0 = Math.min(z0, P[v + 2]); z1 = Math.max(z1, P[v + 2]); }
    if ((x1 - x0) * (z1 - z0) > 400) continue;
    for (let i = Math.floor(x0 / cell); i <= Math.floor(x1 / cell); i++) for (let j = Math.floor(z0 / cell); j <= Math.floor(z1 / cell); j++) { const key = ck(i, j); const l = grid.get(key); if (l) l.push(f); else grid.set(key, [f]); }
  }
  const over = (x: number, z: number, y: number) => {
    let best = Infinity;
    for (const f of grid.get(ck(Math.floor(x / cell), Math.floor(z / cell))) ?? []) {
      const a = I[f * 3] * 3, b = I[f * 3 + 1] * 3, c = I[f * 3 + 2] * 3;
      const d1x = P[b] - P[a], d1z = P[b + 2] - P[a + 2], d2x = P[c] - P[a], d2z = P[c + 2] - P[a + 2], det = d1x * d2z - d2x * d1z;
      if (Math.abs(det) < 1e-9) continue;
      const px = x - P[a], pz = z - P[a + 2], s1 = (px * d2z - d2x * pz) / det, s2 = (d1x * pz - px * d1z) / det;
      if (s1 < 0 || s2 < 0 || s1 + s2 > 1) continue;
      const yy = P[a + 1] + s1 * (P[b + 1] - P[a + 1]) + s2 * (P[c + 1] - P[a + 1]);
      if (yy > y - 0.02 && yy < best) best = yy;
    }
    return best;
  };
  for (let f = f0; f < f1; f++) {
    if (!wallMats.has(Mt[f]) || paintMats.has(Mt[f])) continue;
    const v0 = I[f * 3];
    // already under something, or spray (its byte 2 is its colour)
    if (X[v0] & 0x80000080) continue;
    const n = nrmOf(f);
    if (Math.abs(n[1]) > 0.2) continue;
    // the top edge's middle, a little out from the wall
    const vs = [0, 1, 2].map((k) => I[f * 3 + k] * 3).sort((p, q2) => P[q2 + 1] - P[p + 1]);
    const ytop = P[vs[0] + 1], second = Math.abs(P[vs[1] + 1] - ytop) < 0.02 ? vs[1] : vs[0];
    const n0 = [N[v0 * 3], N[v0 * 3 + 2]], x = (P[vs[0]] + P[second]) / 2 + n0[0] * 0.03, z = (P[vs[0] + 2] + P[second + 2]) / 2 + n0[1] * 0.03;
    yearStats.pieces++;
    const yd = over(x, z, ytop);
    if (yd - ytop > 0.35 || yd === Infinity) continue;
    X[v0] = ((X[v0] & 0x7f00ffff) | (hagByte(yd - pavement(x, z)) << 16) | 0x80000000) >>> 0;
    yearStats.drips++;
  }
}

// ------------------------------------------------------------------------------------------------ years at the street

/** The house's triangles near a stretch of its outline, in that stretch's frame (u along it from a, y up, w out along n), to see what one sees of it straight on. */
class Probe {
  list: { v: number[][]; f: number }[] = [];
  private last: { v: number[][]; f: number } | undefined;
  constructor(readonly out: Mesh, f0: number, f1: number, readonly a: number[], readonly t: number[], readonly n: number[], L: number, y0: number, y1: number) {
    const P = out.pos.a, I = out.idx.a;
    for (let f = f0; f < f1; f++) {
      const v = [0, 1, 2].map((k) => { const q = I[f * 3 + k] * 3, x = P[q] - a[0], z = P[q + 2] - a[1]; return [x * t[0] + z * t[1], P[q + 1], x * n[0] + z * n[1]]; });
      if (Math.max(v[0][2], v[1][2], v[2][2]) < -0.3 || Math.min(v[0][2], v[1][2], v[2][2]) > 1.2) continue;
      if (Math.max(v[0][0], v[1][0], v[2][0]) < -0.2 || Math.min(v[0][0], v[1][0], v[2][0]) > L + 0.2) continue;
      if (Math.max(v[0][1], v[1][1], v[2][1]) < y0 || Math.min(v[0][1], v[1][1], v[2][1]) > y1) continue;
      this.list.push({ v, f });
    }
  }
  /** What is frontmost at (u, y) seen from 1.2 m out: its w, its triangle and the weights of the triangle's corners there. */
  hit(u: number, y: number) {
    let best: { w: number; f: number; b: number[] } | null = null;
    for (const { v, f } of this.list) {
      const d1u = v[1][0] - v[0][0], d1y = v[1][1] - v[0][1], d2u = v[2][0] - v[0][0], d2y = v[2][1] - v[0][1], det = d1u * d2y - d2u * d1y;
      if (Math.abs(det) < 1e-12) continue;
      const pu = u - v[0][0], py = y - v[0][1], s1 = (pu * d2y - d2u * py) / det, s2 = (d1u * py - pu * d1y) / det;
      if (s1 < -1e-6 || s2 < -1e-6 || s1 + s2 > 1 + 1e-6) continue;
      const w = v[0][2] + s1 * (v[1][2] - v[0][2]) + s2 * (v[2][2] - v[0][2]);
      if (w < 1.2 && (!best || w > best.w)) best = { w, f, b: [1 - s1 - s2, s1, s2] };
    }
    return best;
  }
  /** The frontmost depth at (u, y) between lo and hi of a triangle that ok likes, whatever stands in front of it; null where there is none. */
  face(u: number, y: number, lo: number, hi: number, ok: (f: number) => boolean) {
    let best: number | null = null;
    for (const { v, f } of this.list) {
      const d1u = v[1][0] - v[0][0], d1y = v[1][1] - v[0][1], d2u = v[2][0] - v[0][0], d2y = v[2][1] - v[0][1], det = d1u * d2y - d2u * d1y;
      if (Math.abs(det) < 1e-12) continue;
      const pu = u - v[0][0], py = y - v[0][1], s1 = (pu * d2y - d2u * py) / det, s2 = (d1u * py - pu * d1y) / det;
      if (s1 < -1e-6 || s2 < -1e-6 || s1 + s2 > 1 + 1e-6) continue;
      const w = v[0][2] + s1 * (v[1][2] - v[0][2]) + s2 * (v[2][2] - v[0][2]);
      if (w >= lo && w <= hi && (best === null || w > best) && ok(f)) best = w;
    }
    return best;
  }
  /** The weights of triangle f's corners at (u, y), also outside it: its uv and colour carry on over the plane. */
  weights(f: number, u: number, y: number) {
    if (this.last?.f !== f) this.last = this.list.find((q) => q.f === f)!;
    const v = this.last.v;
    const d1u = v[1][0] - v[0][0], d1y = v[1][1] - v[0][1], d2u = v[2][0] - v[0][0], d2y = v[2][1] - v[0][1], det = d1u * d2y - d2u * d1y;
    const pu = u - v[0][0], py = y - v[0][1], s1 = (pu * d2y - d2u * py) / det, s2 = (d1u * py - pu * d1y) / det;
    return [1 - s1 - s2, s1, s2];
  }
}

/** Tie-rod plates of the house being made (building.ts `plates`). */
let platesNow: Anchor[] = [];
const rustStats = { plates: 0, streaks: 0, tris: 0 };
/** Rust runs down the wall from under the plates of tie rods, on worn houses more and further. */
function rusts(out: Mesh, ox: number, oz: number, hk: number) {
  const t0 = out.idx.n / 3;
  platesNow.forEach((o, k) => {
    rustStats.plates++;
    const r = (q: number) => fh(hk * 0.37 + k * 1.91 + q * 5.3);
    if (r(1) > 0.3 + 0.65 * condNow.cond) return;
    const F = o.F, l = o.m.layer, size = sizeOf(l) || 1, wear = Math.round(o.m.wear * 255) >> 1, mt = layerMat(l);
    const tint = [o.m.r, o.m.g, o.m.b].map(Math.round), x = (l | (o.seed << 8) | (wear << 24)) >>> 0, N = [F.nx, 0, F.nz];
    const P = (u: number, v: number, w: number) => [F.x(u, w) + ox - ORIGIN[0], v - ORIGIN[1], F.z(u, w) + oz - ORIGIN[2]];
    // from under the plate down 0.3 to 1.8 m, a little wider below, rust brown and strongest at the plate
    const h = (0.3 + 1.1 * r(2)) * (0.6 + condNow.cond), top = o.v - o.half * 0.5, w0 = o.half * 1.1, w1 = o.half * (1.3 + 0.8 * r(3)), k0 = 0.3 + 0.4 * r(4), dk = [0.6, 0.34, 0.18];
    const nu = 4, nv = 6, v0 = out.verts, lean = (r(5) - 0.5) * 0.06;
    for (let j = 0; j <= nv; j++) {
      const sv = j / nv, half = (w0 + (w1 - w0) * sv) / 2, vv = top - h * sv;
      for (let i = 0; i <= nu; i++) {
        const su = (i / nu) * 2 - 1, uu = o.u + su * half + lean * sv, f = k0 * (1 - Math.abs(su) ** 1.4) * (1 - sv) ** 1.3 * (j === nv ? 0 : 1) * (i === 0 || i === nu ? 0 : 1);
        out.vert(P(uu, vv, 0.0025), N, (uu + o.shift) / size, vv / size, [0, 1, 2].map((q) => Math.round(tint[q] * (1 - f * (1 - dk[q])))).concat(255), x);
      }
    }
    // v runs down: clockwise in (u, v) as built, so each quad is turned
    for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) { const a = v0 + j * (nu + 1) + i, b = a + 1, c = a + nu + 1, d = c + 1; out.tri(a, d, b, mt); out.tri(a, c, d, mt); }
    rustStats.streaks++;
    if (process.env.WALL_LOG) { const q = P(o.u, o.v, 0); console.log("rust", (q[0] + ORIGIN[0]).toFixed(1), q[1].toFixed(1), (q[2] + ORIGIN[2]).toFixed(1), "n", F.nx.toFixed(2), F.nz.toFixed(2), "h", h.toFixed(2)); }
  });
  rustStats.tris += out.idx.n / 3 - t0;
}

/**
 * Tags at the street: on walls that face a street or an open lot, at the height of a hand, names sprayed in a hurry (invented), now and then a throw-up of fat letters
 * filled in a colour and outlined. Fresh ones over the painted out patches of wall.wgsl, older ones under them, some scrubbed to a ghost. They are the wall's own
 * triangles marked as spray (bit 7 of x's first byte, byte 2 the colour, how much is left and whether fresh), so the wall's picture, dirt and soot go on in them.
 * Run down houses get many, new ones hardly any.
 */
const TAG_WORDS = ["kemo", "zeph", "drue", "okus", "smeb", "vyne", "hoax", "tolk", "jayr", "quem", "friz", "lote", "nube", "goby", "pelk", "skoe", "weft", "yolk", "dazr", "tako", "kril", "snub", "blot", "fume", "ruze", "ekos", "mirv", "zola", "pnut", "cobe"];
const TAG_FONTS = ["Pacifico-Regular.ttf", "Lobster-Regular.ttf"], THROW_FONTS = ["Righteous-Regular.ttf", "AlfaSlabOne-Regular.ttf", "BebasNeue-Regular.ttf"];
/**
 * A name written fast: each letter a little bigger or smaller, turned and off the line, the first one big, crowded together, and now and then a swoosh under it all.
 * Shapes in metres round (0, 0), w wide.
 */
function tagText(F: Font, word: string, w: number, tol: number, r: (q: number) => number, wild: number, swoosh: boolean) {
  const glyphsOf: number[][][] = [];
  let x = 0, k = 0;
  for (const ch of word) {
    const g = F.g[ch] ?? F.g["?"];
    if (!g) continue;
    const sc = (k === 0 ? 1.0 + 0.35 * wild : 1 - 0.15 * wild) + 0.3 * wild * r(40 + k), rot = (r(50 + k) - 0.5) * 0.35 * wild, dy = (r(60 + k) - 0.5) * 0.14 * wild, cx = g.adv / 2;
    const cs = Math.cos(rot), sn = Math.sin(rot), x0 = x;
    glyphsOf.push(g.c.map((c) => c.map((_, i) => { const lx = (c[i - (i % 2)] - cx) * sc, ly = c[i - (i % 2) + 1] * sc; return i % 2 ? dy + lx * sn + ly * cs : x0 + cx * sc + lx * cs - ly * sn; })));
    x += g.adv * sc * (0.95 - 0.12 * wild * r(70 + k));
    k++;
  }
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const gl of glyphsOf) for (const c of gl) for (let i = 0; i < c.length; i += 2) { x0 = Math.min(x0, c[i]); x1 = Math.max(x1, c[i]); y0 = Math.min(y0, c[i + 1]); y1 = Math.max(y1, c[i + 1]); }
  const shapes: number[][][] = [], contours: Contour[] = [];
  if (!glyphsOf.length || x1 <= x0) return shapes;
  const kk = w / (x1 - x0), mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  glyphsOf.forEach((gl, gi) => classify(gl.map((c) => simplify(c.map((v, i) => (i % 2 ? (v - my) * kk : (v - mx) * kk)), tol)), shapes, contours, gi));
  if (swoosh) {
    // from under the first letter out past the last, sagging, thick at its start and thin at its end
    const n = 14, top: number[] = [], bot: number[] = [], ys = -((y1 - y0) / 2) * kk - 0.03 * w, sag = 0.05 * w * (r(80) - 0.3), th = 0.035 * w;
    for (let i = 0; i <= n; i++) {
      const s2 = i / n, xx = -w * 0.5 + w * 1.2 * s2, yy = ys - sag * Math.sin(Math.PI * s2) + 0.04 * w * s2 * s2, hw = th * (1 - 0.85 * s2) * Math.min(1, s2 * 6 + 0.3);
      top.push(xx, yy + hw); bot.unshift(xx, yy - hw);
    }
    shapes.push([[...top, ...bot]]);
  }
  return shapes;
}
const tagStats = { fronts: 0, tries: 0, tags: 0, throws: 0, fresh: 0, ghosts: 0, drips: 0, tris: 0 };
function streetTags(out: Mesh, f0: number, foot: Foot, hk: number, fine: boolean) {
  const b = foot.b;
  if (!b) return;
  const f1 = out.idx.n / 3, t0 = f1, M = out.mats.a, X = out.x.a, I = out.idx.a, U = out.uv.a, C = out.col.a, N = out.nrm.a;
  const shopish = b.style === "storefront" || b.style === "commercial_old" || b.style === "warehouse" || b.parts.some((p) => p.edges?.some((e) => e.shop));
  const rate = [0.06, 0.45, 1.5][condNow.kind] * (shopish ? 1.5 : 0.7);
  let left = condNow.kind === 2 ? 6 : 3, k = 0;
  const r = (q: number) => fh(hk * 0.613 + k * 2.17 + q * 5.3);
  b.parts.forEach((p, pi) => {
    const rg = foot.rings[pi], n2 = rg.length / 2;
    for (let e = 0; e < n2 && left > 0; e++) {
      const ed = p.edges?.[e];
      if (!ed || ed.k === "rear") continue;
      const ax = rg[e * 2], az = rg[e * 2 + 1], bx = rg[((e + 1) % n2) * 2], bz = rg[((e + 1) % n2) * 2 + 1], L = Math.hypot(bx - ax, bz - az);
      if (L < 1.5) continue;
      const tx = (bx - ax) / L, tz = (bz - az) / L, mx = (ax + bx) / 2, mz = (az + bz) / 2, o = foot.inside(mx + tz * 0.05, mz - tx * 0.05) ? -1 : 1, n = [tz * o, -tx * o];
      if (foot.inside(mx + n[0] * 0.3, mz + n[1] * 0.3)) continue;
      const g = pavement(mx + n[0] * 0.3, mz + n[1] * 0.3);
      // hidden at the foot by a neighbour
      if (ed.lo !== undefined && ed.lo > g + 0.5) continue;
      k++;
      const want = Math.floor((rate * L) / 10 + r(1));
      if (want <= 0) continue;
      tagStats.fronts++;
      // t so that u runs to the right as seen from outside
      const t = [-n[1], n[0]], a = t[0] * tx + t[1] * tz > 0 ? [ax, az] : [bx, bz];
      const pr = new Probe(out, f0, f1, a, t, n, L, g - 0.2, g + 2.8), placed: number[][] = [];
      for (let c = 0; c < want && left > 0; c++) for (let tr = 0; tr < 10; tr++) {
        k++;
        tagStats.tries++;
        const thrown = r(2) < 0.22 && L > 2.5, font = glyphs()[thrown ? THROW_FONTS[Math.floor(r(3) * THROW_FONTS.length)] : TAG_FONTS[Math.floor(r(3) * TAG_FONTS.length)]];
        const wd = TAG_WORDS[Math.floor(r(4) * TAG_WORDS.length)], word = thrown ? wd.toUpperCase().slice(0, 2 + Math.floor(r(5) * 3)) : r(5) < 0.25 ? title(wd) : wd;
        const tw = thrown ? 0.7 + 0.7 * r(6) : 0.35 + 0.7 * r(6) ** 1.5;
        const txt = { shapes: tagText(font, word, tw, fine ? (thrown ? 0.006 : 0.004) : 0.01, r, thrown ? 0.4 : 0.7 + 0.3 * r(19), !thrown && r(20) < 0.4) };
        if (!txt.shapes.length) break;
        // slant, a little turned, script stretched up
        const sl = thrown ? 0.05 + 0.15 * r(7) : 0.15 + 0.3 * r(7), rot = (r(8) - 0.4) * (thrown ? 0.12 : 0.3), sy = thrown ? 1 : 1.1 + 0.4 * r(9), cr = Math.cos(rot), sr = Math.sin(rot);
        const form = (x: number, y: number) => { const x1 = x + y * sy * sl, y1 = y * sy; return [x1 * cr - y1 * sr, x1 * sr + y1 * cr]; };
        let bx0 = Infinity, bx1 = -Infinity, by0 = Infinity, by1 = -Infinity;
        for (const sh of txt.shapes) for (let i = 0; i < sh[0].length; i += 2) { const q = form(sh[0][i], sh[0][i + 1]); bx0 = Math.min(bx0, q[0]); bx1 = Math.max(bx1, q[0]); by0 = Math.min(by0, q[1]); by1 = Math.max(by1, q[1]); }
        const pad = thrown ? 0.05 : 0.02, wu = bx1 - bx0 + 2 * pad, hy = by1 - by0 + 2 * pad;
        if (wu > L - 0.3) continue;
        const uc = wu / 2 + 0.15 + r(10) * (L - 0.3 - wu) - (bx0 + bx1) / 2, yc = g + 0.45 + hy / 2 + r(11) * Math.max(0, 1.75 - hy) - (by0 + by1) / 2;
        const u0 = uc + bx0 - pad, u1 = uc + bx1 + pad, y0 = yc + by0 - pad, y1 = yc + by1 + pad;
        if (placed.some((q) => u0 < q[1] && u1 > q[0] && y0 < q[3] && y1 > q[2])) continue;
        // all of it on one flat piece of plain wall, nothing in front
        const mid = pr.hit((u0 + u1) / 2, (y0 + y1) / 2);
        if (!mid || !wallMats.has(M[mid.f]) || paintMats.has(M[mid.f])) continue;
        const v0 = I[mid.f * 3], x0 = X[v0], nn = [N[v0 * 3], N[v0 * 3 + 1], N[v0 * 3 + 2]];
        if (x0 & 128 || Math.abs(nn[1]) > 0.1 || nn[0] * n[0] + nn[2] * n[1] < 0.97) continue;
        let ok = true;
        for (let i = 0; i <= 4 && ok; i++) for (let j = 0; j <= 2 && ok; j++) {
          const h = pr.hit(u0 + ((u1 - u0) * i) / 4, y0 + ((y1 - y0) * j) / 2);
          ok = !!h && Math.abs(h.w - mid.w) < 0.012 && (h.f === mid.f || (M[h.f] === M[mid.f] && (X[I[h.f * 3]] & 127) === (x0 & 127)));
        }
        if (!ok) continue;
        placed.push([u0, u1, y0, y1]);
        left--;
        // the wall's uv and tint carried over from the triangle in the middle
        const vs = [I[mid.f * 3], I[mid.f * 3 + 1], I[mid.f * 3 + 2]], mt = M[mid.f];
        const age = r(12), fresh = age < 0.35, lv = fresh ? 6 + Math.floor(r(13) * 2) : age < 0.82 ? 3 + Math.floor(r(13) * 3) : Math.floor(r(13) * 2);
        const sx = (ci: number) => ((x0 & 0x7f00ff7f) | 128 | ((ci | (lv << 4) | (fresh ? 128 : 0)) << 16)) >>> 0;
        let lift = mid.w + 0.004;
        const put = (rings: number[][], du: number, dy: number, x: number, raw = false) => {
          const flat: number[] = [], holes: number[] = [];
          let cnt = 0;
          rings.forEach((rgg, i) => { if (i) holes.push(cnt); for (let q = 0; q < rgg.length; q += 2) { const f2 = raw ? [rgg[q], rgg[q + 1]] : form(rgg[q], rgg[q + 1]); flat.push(uc + f2[0] + du, yc + f2[1] + dy); } cnt += rgg.length / 2; });
          const tri = earcut(flat, holes.length ? holes : undefined, 2);
          if (!tri.length) return;
          const base = out.verts;
          for (let q = 0; q < flat.length; q += 2) {
            const u = flat[q], y = flat[q + 1], wt = pr.weights(mid.f, u, y);
            const uv = [0, 1].map((c2) => wt[0] * U[vs[0] * 2 + c2] + wt[1] * U[vs[1] * 2 + c2] + wt[2] * U[vs[2] * 2 + c2]);
            const col = [0, 1, 2, 3].map((c2) => Math.max(0, Math.min(255, Math.round(wt[0] * C[vs[0] * 4 + c2] + wt[1] * C[vs[1] * 4 + c2] + wt[2] * C[vs[2] * 4 + c2]))));
            out.vert([a[0] + t[0] * u + n[0] * lift, y, a[1] + t[1] * u + n[1] * lift], nn, uv[0], uv[1], col, x);
          }
          for (let q = 0; q < tri.length; q += 3) {
            const p0 = tri[q], p1 = tri[q + 1], p2 = tri[q + 2], cr2 = (flat[p1 * 2] - flat[p0 * 2]) * (flat[p2 * 2 + 1] - flat[p0 * 2 + 1]) - (flat[p2 * 2] - flat[p0 * 2]) * (flat[p1 * 2 + 1] - flat[p0 * 2 + 1]);
            if (cr2 > 0) out.tri(base + p0, base + p1, base + p2, mt); else out.tri(base + p0, base + p2, base + p1, mt);
          }
        };
        if (thrown) {
          // outline: the letters in black (or red or blue) pushed four ways and down to one side, then the fill
          // (no silver and no shadow thrown down to one side: on a wall from near those read as letters of metal standing on it)
          const fill = [7, 10, 5, 3, 8, 1][Math.floor(r(14) * 6)], line = r(15) < 0.75 ? 0 : r(15) < 0.88 ? 3 : 4, d = 0.01 + 0.008 * r(16);
          for (const [du, dy] of [[-d, 0], [d, 0], [0, d], [0, -d]]) for (const s2 of txt.shapes) put(s2, du, dy, sx(line));
          lift += 0.0012;
          for (const s2 of txt.shapes) put(s2, 0, 0, sx(fill));
          tagStats.throws++;
        } else {
          const ci = [0, 0, 0, 0, 0, 2, 2, 3, 4, 1, 5, 6, 9, 8][Math.floor(r(14) * 14)];
          for (const s2 of txt.shapes) put(s2, 0, 0, sx(ci));
          // drips from the lowest points of some strokes
          if (r(15) < 0.45) for (const s2 of txt.shapes) {
            if (r(16 + tagStats.drips % 7) > 0.35) continue;
            let lo = 0;
            for (let q = 0; q < s2[0].length; q += 2) if (form(s2[0][q], s2[0][q + 1])[1] < form(s2[0][lo], s2[0][lo + 1])[1]) lo = q;
            const f2 = form(s2[0][lo], s2[0][lo + 1]), du = f2[0], dl = 0.03 + 0.14 * r(17 + tagStats.drips % 5) ** 2, dw = 0.003 + 0.002 * r(18);
            put([[du - dw, f2[1] + 0.006, du + dw, f2[1] + 0.006, du + dw * 0.4, f2[1] - dl, du - dw * 0.4, f2[1] - dl]], 0, 0, sx(ci), true);
            tagStats.drips++;
          }
        }
        tagStats.tags++;
        if (process.env.WALL_LOG) { const um = (u0 + u1) / 2; console.log("tag", word, thrown ? "thrown" : "", lv, (a[0] + t[0] * um + ORIGIN[0]).toFixed(1), ((y0 + y1) / 2).toFixed(1), (a[1] + t[1] * um + ORIGIN[2]).toFixed(1), "n", n[0].toFixed(2), n[1].toFixed(2), "w", (u1 - u0).toFixed(2)); }
        if (fresh) tagStats.fresh++; else if (lv < 2) tagStats.ghosts++;
        break;
      }
    }
  });
  tagStats.tris += out.idx.n / 3 - t0;
}

/** Hairline cracks drawn from window corners (windows), laid once the house is whole: each piece only where the wall is there under it, flat and plain. */
type Crack = { start: number[]; t: number[]; n: number[]; segs: { p: number[][]; uv: number[]; end: number[] }[]; c: number[]; x: number; m: number };
let cracksNow: Crack[] = [];
const paneStats = { panes: 0, wavy: 0, open: 0 };
const crackStats = { cracks: 0, segments: 0, cut: 0, cutStart: 0, tris: 0 };
function cracks(out: Mesh, f0: number) {
  const f1 = out.idx.n / 3, t0 = f1, M = out.mats.a, N = out.nrm.a, I = out.idx.a, X = out.x.a;
  for (const k of cracksNow) {
    const t2 = [k.t[0], k.t[2]], n2 = [k.n[0], k.n[2]], a = [k.start[0] - t2[0] * 0.8, k.start[2] - t2[1] * 0.8], layer = k.x & 127;
    const pr = new Probe(out, f0, f1, a, t2, n2, 1.6, k.start[1] - 0.8, k.start[1] + 0.8);
    // the wall of the same skin: where the window stands back in it, its face is in front of the window's plane
    const ok = (f: number) => wallMats.has(M[f]) && !paintMats.has(M[f]) && (X[I[f * 3]] & 255) === layer && N[I[f * 3] * 3] * n2[0] + N[I[f * 3] * 3 + 2] * n2[1] > 0.97;
    const uOf = (p: number[]) => (p[0] - a[0]) * t2[0] + (p[2] - a[1]) * t2[1];
    const w0 = pr.face(uOf(k.start), k.start[1], -0.01, 0.35, ok);
    if (w0 === null) { crackStats.cutStart++; continue; }
    let n = 0;
    for (const sg of k.segs) {
      if (pr.face(uOf(sg.end), sg.end[1], w0 - 0.006, w0 + 0.006, ok) === null) { crackStats.cut++; break; }
      out.quad(sg.p.map((p) => [p[0] + n2[0] * w0, p[1], p[2] + n2[1] * w0]), k.n, sg.uv, k.c, k.x, k.m);
      n++;
    }
    if (n) { crackStats.cracks++; crackStats.segments += n; if (process.env.WALL_LOG) console.log("crack", (k.start[0] + ORIGIN[0]).toFixed(1), k.start[1].toFixed(1), (k.start[2] + ORIGIN[2]).toFixed(1), "n", n2[0].toFixed(2), n2[1].toFixed(2), "pieces", n); }
  }
  cracksNow = [];
  crackStats.tris += out.idx.n / 3 - t0;
}
const flips = [0, 0];
let probe: number[][] | null = null;
const inRing = (r: number[], x: number, z: number) => { let o = false; for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) if (r[i + 1] > z !== r[j + 1] > z && x < ((r[j] - r[i]) * (z - r[i + 1])) / (r[j + 1] - r[i + 1]) + r[i]) o = !o; return o; };
const fh = (n: number) => { const s = Math.sin(n * 91.3458) * 47453.5453; return s - Math.floor(s); };
const lin = (c: number) => (c / 255) ** 2.2, srgb = (v: number) => Math.round(Math.min(1, Math.max(0, v)) ** (1 / 2.2) * 255);

/** Paint of a room's walls, its floor and ceiling: what one sees through a window. */
const PAINT = [[0.78, 0.75, 0.68], [0.8, 0.79, 0.75], [0.7, 0.66, 0.58], [0.62, 0.66, 0.62], [0.72, 0.62, 0.52], [0.55, 0.6, 0.66], [0.82, 0.8, 0.74], [0.66, 0.58, 0.5]];
const FLOOR = [[0.32, 0.2, 0.12], [0.42, 0.3, 0.18], [0.22, 0.15, 0.1], [0.35, 0.33, 0.3], [0.5, 0.42, 0.3]];

/**
 * A wall with windows (Sink.window): the pattern of cells the shader drew, as geometry. Corners a .. a+3: lower left, upper left, upper right, lower right.
 * `fine`: rooms and sashes (rings A and B); without, a pane and a dark wall behind it.
 */
/**
 * Plain (SF_FINISH=plain): how a window is made. 0: in full as ring B has it (room, sash, what hangs behind), where a street sees it from near: its outward line meets a
 * street's middle within half the street's width and PLAIN_REACH m, and its sill is at most PLAIN_LOW m over the pavement in front. 1: a street sees it, higher up: reveal, the
 * sash's face, one pane, a closed box behind that glows when its lamps would burn. 2: what no street sees (yards, light wells, walls towards neighbours) and what is over
 * PLAIN_HIGH m: as ring C (the glass, a sheet behind it), the sheet glowing the same way.
 * Its outward line alone isn't enough: whoever walks by sees the walls beside a house's front at an angle, at every corner and through every gap, and their windows were flat pictures without a frame. So a window
 * that no street lies straight before looks out itself (glimpsed): where road, kerb or walk comes within GLIMPSE m on some line that no house stands in, it is a 1.
 */
const PLAIN_REACH = 22, PLAIN_LOW = 12, PLAIN_HIGH = 40, GLIMPSE = 45;
function glimpsed(c: number[], n: number[]): boolean {
  const x0 = c[0] + ORIGIN[0], z0 = c[2] + ORIGIN[2];
  for (let k = -10; k <= 10; k++) {
    const a = (k * 7.8 * Math.PI) / 180, dx = n[0] * Math.cos(a) - n[2] * Math.sin(a), dz = n[0] * Math.sin(a) + n[2] * Math.cos(a);
    for (let d = 0.7; d < GLIMPSE; d += d < 6 ? 0.5 : 0.9) { const g = groundBin(x0 + dx * d, z0 + dz * d); if (!g) break; if (g.kind >= 1 && g.kind <= 3) return true; }
  }
  return false;
}
let streetSegs: Float64Array | null = null;
const plainCount = [0, 0, 0];
function plainLevel(c: number[], n: number[], sill: number): number {
  if (!streetSegs) {
    const a: number[] = [];
    for (const q of ALL_STREETS) for (let k = 0; k + 3 < q.p.length; k += 2) a.push(q.p[k], q.p[k + 1], q.p[k + 2], q.p[k + 3], q.w / 2 + PLAIN_REACH);
    streetSegs = Float64Array.from(a);
  }
  const over = sill - pavement(c[0] + n[0], c[2] + n[2]);
  let lvl = 2;
  if (over <= PLAIN_HIGH) {
    const S = streetSegs, px = c[0], pz = c[2], dx = n[0], dz = n[2];
    for (let k = 0; k < S.length; k += 5) {
      const ax = S[k], az = S[k + 1], ex = S[k + 2] - ax, ez = S[k + 3] - az, den = dx * ez - dz * ex;
      if (Math.abs(den) < 1e-9) continue;
      const t = ((ax - px) * ez - (az - pz) * ex) / den;
      if (t < 0 || t > S[k + 4]) continue;
      const u = ((ax - px) * dz - (az - pz) * dx) / den;
      if (u < 0 || u > 1) continue;
      lvl = over <= PLAIN_LOW ? 0 : 1;
      break;
    }
    if (lvl === 2 && glimpsed(c, n)) lvl = 1;
  }
  plainCount[lvl]++;
  return lvl;
}
function windows(out: Mesh, g: Gen, ox: number, oz: number, fine: boolean, own: boolean, seen: Shops, foot: Foot, far = false) {
  const P = at("position", g), N = at("normal", g), U = at("fuv", g), T = at("ftint", g), D = at("fdat", g), TR = at("ftrim", g), W = at("fwin", g), W2 = at("fwin2", g);
  const slim = fine;
  for (let a = 0; a + 3 < g.vertexCount; a += 4) {
    const use = W2[a * 4 + 3];
    if (use === USE.spill) continue;
    const corner = (v: number) => [P[v * 3] + ox - ORIGIN[0], P[v * 3 + 1] - ORIGIN[1], P[v * 3 + 2] + oz - ORIGIN[2]];
    const c0 = corner(a), c1 = corner(a + 1), c3 = corner(a + 3);
    const U0 = U[a * 2], V0 = U[a * 2 + 1], U1 = U[(a + 3) * 2], V1 = U[(a + 1) * 2 + 1];
    if (!(U1 - U0 > 1e-4 && V1 - V0 > 1e-4)) continue;
    const su = Math.hypot(c3[0] - c0[0], c3[2] - c0[2]) / (U1 - U0), sv = (c1[1] - c0[1]) / (V1 - V0);
    const t = [(c3[0] - c0[0]) / (su * (U1 - U0)), 0, (c3[2] - c0[2]) / (su * (U1 - U0))];
    // outwards as Frame has it (sink.ts): the corners run clockwise as seen from the street
    const n = [t[2], 0, -t[0]];
    if (N[a * 4] * n[0] + N[a * 4 + 2] * n[2] < 0) flips[own ? 1 : 0]++;
    /** A point of the pattern (u, v) at depth w towards the street. */
    const pt = (u: number, v: number, w: number) => [c0[0] + t[0] * (u - U0) * su + n[0] * w, c0[1] + (v - V0) * sv, c0[2] + t[2] * (u - U0) * su + n[2] * w];
    const kb = D[a * 4 + 3], k = kb & 15, sparse = (kb & 32) !== 0, bare = (kb & 64) !== 0, seed = D[a * 4 + 1], layer = own ? 2 : D[a * 4];
    const shop = use === USE.shop, curtain = k === SASH.curtain;
    // plain dresses homes' and hotels' windows of its own (homeDress); air conditioners hang in old blocks' and hotels' windows
    const homeLike = use === USE.home || use === USE.hotel, acLike = homeLike && (use === USE.hotel || ["apartment_old", "commercial_old", "midcentury"].includes(foot.b?.style ?? ""));
    let cw = W[a * 4] * 0.05, ch = W[a * 4 + 1] * 0.025;
    const ow = W[a * 4 + 2] * 0.025, oh = W[a * 4 + 3] * 0.025, sill = W2[a * 4] * 0.025;
    const cas = shop ? 0 : W2[a * 4 + 1] * 0.005, rev = shop ? 0 : W2[a * 4 + 2] * 0.005;
    if (cw < 0.05) cw = U1 - U0;
    if (ch < 0.05) ch = V1 - V0;
    // for an office's lamps (officeLight): the side of the house this wall is on, in quarters of its facing, and the floor a height of the pattern is on, from the house's foot
    const side = (Math.round(Math.atan2(n[2], n[0]) / (Math.PI / 2)) + 4) & 3, floorOf = (v: number) => Math.floor((pt(U0, v, 0)[1] - (foot.b?.base ?? 0)) / Math.max(ch * sv, 2.4) + 0.02);
    const tint = [T[a * 4], T[a * 4 + 1], T[a * 4 + 2], D[a * 4 + 3] || 40], trimC = [TR[a * 4] * 0.75, TR[a * 4 + 1] * 0.75, TR[a * 4 + 2] * 0.75, 40].map(Math.round);
    const sashC = SASH_COLORS[(own ? 0 : TR[a * 4 + 3]) % SASH_COLORS.length].concat(30);
    const wallMat = curtain ? M.spandrel() : layerMat(Math.min(layer, LAYERS.length - 1)), wallX = layer | (seed << 8);
    const size = !curtain && layer < LAYERS.length ? sizeOf(layer) || 1 : 1;
    /** A flat rectangle of the pattern at depth w, facing out. */
    const flat = (u0: number, u1: number, v0: number, v1: number, w: number, c: ArrayLike<number>, m: number, x: number, s: number) =>
      out.quad([pt(u0, v0, w), pt(u0, v1, w), pt(u1, v1, w), pt(u1, v0, w)], n, [u0 * su / s, v0 * sv / s, u0 * su / s, v1 * sv / s, u1 * su / s, v1 * sv / s, u1 * su / s, v0 * sv / s], c, x, m);
    /** A box standing out of the pattern between w0 and w1 (w1 nearer the street): its front and four sides. */
    // which faces (plain leaves out those that lie against the reveal, the frame or the wall): 1 front, 2 top, 4 bottom, 8 left, 16 right
    const box = (u0: number, u1: number, v0: number, v1: number, w0: number, w1: number, c: ArrayLike<number>, m: number, faces = 31) => {
      if (!slim) faces = 31;
      if (faces & 1) flat(u0, u1, v0, v1, w1, c, m, 0, 1);
      const up = [0, 1, 0], dn = [0, -1, 0], lt = [-t[0], 0, -t[2]], rt = t;
      if (faces & 2) out.quad([pt(u0, v1, w0), pt(u0, v1, w1), pt(u1, v1, w1), pt(u1, v1, w0)], up, [0, 0, 0, 1, 1, 1, 1, 0], c, 0, m);
      if (faces & 4) out.quad([pt(u0, v0, w1), pt(u0, v0, w0), pt(u1, v0, w0), pt(u1, v0, w1)], dn, [0, 0, 0, 1, 1, 1, 1, 0], c, 0, m);
      if (faces & 8) out.quad([pt(u0, v0, w0), pt(u0, v0, w1), pt(u0, v1, w1), pt(u0, v1, w0)], lt, [0, 0, 0, 1, 1, 1, 1, 0], c, 0, m);
      if (faces & 16) out.quad([pt(u1, v0, w1), pt(u1, v0, w0), pt(u1, v1, w0), pt(u1, v1, w1)], rt, [0, 0, 0, 1, 1, 1, 1, 0], c, 0, m);
    };
    /**
     * A window of plain that the street sees only from afar or not at all (plainLevel). 1: the reveal, the sash's face flat, one pane, a box 0.6 m deep behind it; 2: the glass
     * 6 cm in and a sheet 0.7 m behind it, wider by 0.3 m all round. The back glows in the hours its room's lamps would burn (roomLight, the same as a room's), and in some
     * a blind or a sheer hangs behind the glass, as one sheet.
     */
    const plainWindow = (x0: number, x1: number, y0: number, y1: number, hh: number, R: number, lvl: number) => {
      const j = Math.floor(((y0 + y1) / 2) / ch), ol = use === USE.office ? officeLight(floorOf((y0 + y1) / 2), side) : null;
      /**
       * How a home's or a hotel's window is dressed: the kind for each household (a floor and 5 m of the wall), how far for each window. A hotel has the same curtains in
       * every room, drawn aside, half shut or shut. Rollers and blinds hang down from the top by `drawn`; curtains are shut by it.
       */
      const homeDress = () => {
        const um = ((x0 + x1) / 2) * su, hk = fh(seed * 1.7 + j * 3.3 + Math.floor(um / 5) * 0.71 + 0.41), wk = fh(seed * 0.37 + j * 1.9 + um * 0.53 + hh * 7.1);
        if (use === USE.hotel) {
          const hc = DYES[Math.floor(fh(seed * 0.91 + 0.3) * DYES.length)];
          return wk < 0.45 ? { kind: DRESS.curtainsSheer, drawn: 0.15 + 0.2 * hh, col: hc, wk } : wk < 0.75 ? { kind: DRESS.curtains, drawn: 0.35 + 0.3 * hh, col: hc, wk } : { kind: DRESS.heavy, drawn: 0.9 + 0.1 * hh, col: hc, wk };
        }
        const kind = hk < 0.16 ? DRESS.none : hk < 0.42 ? DRESS.roller : hk < 0.56 ? DRESS.venetian : hk < 0.8 ? DRESS.curtains : hk < 0.9 ? DRESS.sheer : DRESS.heavy;
        const drawn = kind === DRESS.roller || kind === DRESS.venetian ? (wk < 0.12 ? 1 : wk < 0.3 ? 0.06 : 0.12 + 0.8 * hh) : kind === DRESS.curtains ? 0.15 + 0.35 * hh : kind === DRESS.heavy ? 0.55 + 0.45 * hh : 1;
        const col = kind === DRESS.roller ? SHADES[Math.floor(fh(hk * 9.1) * SHADES.length)] : kind === DRESS.venetian ? SLATS[Math.floor(fh(hk * 5.3) * SLATS.length)] : DYES[Math.floor(fh(hk * 7.7) * DYES.length)];
        return { kind, drawn, col, wk };
      };
      /** An air conditioner in the lower sash of an old block's or a hotel's window, now and then: a box standing out of the wall from w0, its grille to the street. */
      const cooler = (w0: number) => {
        if (!acLike || (y0 - V0) * sv < 2.5 || fh(seed * 2.3 + j * 4.1 + ((x0 + x1) / 2) * su * 0.9 + 0.17) > (use === USE.hotel ? 0.05 : 0.08) || (x1 - x0) * su < 0.75) return;
        const uc = (x0 + x1) / 2, hw = 0.31 / su, top = y0 + 0.38 / sv, gc = col8([0.7, 0.69, 0.66]);
        box(uc - hw, uc + hw, y0 + 0.02 / sv, top, w0, 0.34, gc, M.cooler(), 31);
        flat(uc - hw * 0.85, uc + hw * 0.85, y0 + 0.07 / sv, top - 0.05 / sv, 0.342, col8([0.25, 0.25, 0.24]), M.cooler(), 0, 1);
        plainStats.coolers++;
      };
      const lit = ol ? { kelvin: ol.kelvin, when: ol.when } : roomLight({ key: seed * 7.13 + hh * 131.7 + j * 3.1, use } as Look);
      // lit without a room: one of homeView's pictures, warm as its lamps (now and then at 4000 K), each window as bright as it likes
      const wq = fh(seed * 0.53 + j * 2.9 + ((x0 + x1) / 2) * su * 0.37 + hh * 3.3), tn = !lit ? 0 : fh(wq * 5.7 + 0.2) < 0.1 ? 3 : lit.kelvin < 2850 ? 0 : lit.kelvin < 3100 ? 1 : lit.kelvin < 3400 ? 2 : 3;
      const tier = Math.floor(fh(wq * 3.1 + 0.7) * 4), view = [0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 15, 14][Math.floor(wq * 15)];
      /** Part of the window (qx0..qx1, qy0..qy1) at w with the same part of picture `cell` (v down from the window's top). */
      const cellQuad = (qx0: number, qx1: number, qy0: number, qy1: number, w: number, m: number, cell: number, c: number[]) => {
        const fu = (q: number) => (cell + 0.02 + (0.96 * (q - x0)) / (x1 - x0)) / HOME_VIEWS, fv = (q: number) => (y1 - q) / (y1 - y0);
        out.quad([pt(qx0, qy0, w), pt(qx0, qy1, w), pt(qx1, qy1, w), pt(qx1, qy0, w)], n, [fu(qx0), fv(qy0), fu(qx0), fv(qy1), fu(qx1), fv(qy1), fu(qx1), fv(qy0)], c, hours, m);
      };
      const hours = lit ? (Math.round(lit.when[0] * 100) | (Math.round(lit.when[1] * 100) << 16)) >>> 0 : 0, back = ol ? M.backOffice(ol.kelvin) : lit ? M.backHome(tn, tier) : M.behind(), white = [255, 255, 255, 255];
      let gw = -0.06;
      if (lvl === 1) {
        const rc = cas > 0 ? trimC : tint, rm = cas > 0 ? layerMat(3) : wallMat;
        out.quad([pt(x0, y0, 0), pt(x0, y0, -R), pt(x0, y1, -R), pt(x0, y1, 0)], t, [0, 0, R, 0, R, (y1 - y0), 0, (y1 - y0)], rc, wallX, rm);
        out.quad([pt(x1, y0, -R), pt(x1, y0, 0), pt(x1, y1, 0), pt(x1, y1, -R)], [-t[0], 0, -t[2]], [0, 0, R, 0, R, (y1 - y0), 0, (y1 - y0)], rc, wallX, rm);
        out.quad([pt(x0, y1, 0), pt(x0, y1, -R), pt(x1, y1, -R), pt(x1, y1, 0)], [0, -1, 0], [0, 0, R, 0, R, (x1 - x0), 0, (x1 - x0)], rc, wallX, rm);
        out.quad([pt(x0, y0, -R), pt(x0, y0, 0), pt(x1, y0, 0), pt(x1, y0, -R)], [0, 1, 0], [0, 0, R, 0, R, (x1 - x0), 0, (x1 - x0)], rc, wallX, rm);
        if (!bare && !curtain) {
          const S = SASH_TABLE[k] ?? SASH_TABLE[0], fw = Math.min(S[5], (x1 - x0) / 4, (y1 - y0) / 4), ym = S[4] > 0 && S[4] < 1 ? y0 + (y1 - y0) * S[4] : -1, d1 = -R + 0.045, sm = M.sash();
          flat(x0, x1, y0, y0 + fw, d1, sashC, sm, 0, 1); flat(x0, x1, y1 - fw, y1, d1, sashC, sm, 0, 1);
          flat(x0, x0 + fw, y0 + fw, y1 - fw, d1, sashC, sm, 0, 1); flat(x1 - fw, x1, y0 + fw, y1 - fw, d1, sashC, sm, 0, 1);
          if (ym > 0) flat(x0 + fw, x1 - fw, ym - fw / 2, ym + fw / 2, d1 + 0.01, sashC, sm, 0, 1);
        }
        flat(x0, x1, y0, y1, -R, white, lit ? M.glassLit(0) : M.glass(), 0, 1);
        gw = -R;
        const c = [pt(x0, y0, -R), pt(x0, y1, -R), pt(x1, y1, -R), pt(x1, y0, -R)], bk = c.map((q) => [q[0] - n[0] * 0.6, q[1], q[2] - n[2] * 0.6]), uv = [0, 0, 0, 1, 1, 1, 1, 0], dk = M.behind();
        const cu0 = (view + 0.02) / HOME_VIEWS, cu1 = (view + 0.98) / HOME_VIEWS;
        out.quad(bk, n, ol ? [0, 1, 0, 0, 1, 0, 1, 1] : lit ? [cu0, 1, cu0, 0, cu1, 0, cu1, 1] : uv, white, hours, back);
        out.quad([c[0], bk[0], bk[1], c[1]], t, uv, white, 0, dk);
        out.quad([bk[3], c[3], c[2], bk[2]], [-t[0], 0, -t[2]], uv, white, 0, dk);
        out.quad([c[0], c[3], bk[3], bk[0]], [0, 1, 0], uv, white, 0, dk);
        out.quad([bk[1], bk[2], c[2], c[1]], [0, -1, 0], uv, white, 0, dk);
      } else {
        // laid on the uncut wall: the casing as one plate 1 cm out, the pane 1.5 cm out, dark and glossy (lit in its hours); a blind that is down covers its upper part
        if (cas > 0 && !curtain) flat(x0 - cas, x1 + cas, y0 - cas * 0.8, y1 + cas * 1.5, 0.01, trimC, layerMat(3), 0, 1);
        const pw = 0.015, hq = fh(seed * 0.731 + 0.17), fl = fh(seed * 1.7 + j * 3.3 + 0.41), office = use === USE.office;
        const blind = use !== USE.service && use !== USE.church && use !== USE.lobby && (office ? hq >= 0.35 : use === USE.hotel || fl >= 0.3), drawn = 0.05 + 0.9 * hh * hh;
        const yb = blind ? y1 - (y1 - y0) * drawn : y1;
        // an office's pane: dark and glossy; where its floor burns late, the strip of its run (plainStrips) is its pane, lit in the evening, and the blind hangs in front of that
        if (ol) {
          if (yb > y0 + 0.02 && !ol.late) { const vb = (y1 - yb) / (y1 - y0); out.quad([pt(x0, y0, pw), pt(x0, yb, pw), pt(x1, yb, pw), pt(x1, y0, pw)], n, [0, 1, 0, vb, 1, vb, 1, 1], white, 0, M.paneOffice()); }
          if (blind) flat(x0, x1, Math.max(y0, yb), y1, pw, dye(SHADES[Math.floor(fh(seed * 3.1) * SHADES.length)]), M.shadeFar(), 0, 0.27);
          return;
        }
        if (!homeLike) {
          if (yb > y0 + 0.02) { if (lit) cellQuad(x0, x1, y0, yb, pw, M.paneHome(tn, tier), [0, 3, 5, 9][Math.floor(wq * 4)], white); else flat(x0, x1, y0, yb, pw, white, M.pane(), hours, 1); }
          if (blind) flat(x0, x1, Math.max(y0, yb), y1, pw, dye(SHADES[Math.floor(fh(seed * 3.1 + fl * 7) * SHADES.length)]), M.shadeFar(), 0, 0.27);
          return;
        }
        // a home's or a hotel's: the pane where nothing hangs, a roller or a venetian blind down from the top, curtains drawn to the sides, a sheer over it all
        const d = homeDress(), side2 = d.kind === DRESS.curtains || d.kind === DRESS.curtainsSheer || d.kind === DRESS.heavy, a = side2 ? ((x1 - x0) * Math.min(0.96, d.drawn)) / 2 : 0;
        const yr = d.kind === DRESS.roller || d.kind === DRESS.venetian ? y1 - (y1 - y0) * d.drawn : y1, veiled = d.kind === DRESS.sheer || d.kind === DRESS.curtainsSheer;
        // lit, the glass shows a room (homeView), a sheer, blind or curtain glows as lit from behind, the heavy ones less
        const dim = Math.max(0, tier - (d.kind === DRESS.heavy ? 3 : 1));
        if (yr > y0 + 0.02 && x1 - x0 - 2 * a > 0.02) {
          if (veiled) { if (lit) cellQuad(x0 + a, x1 - a, y0, yr, pw, M.shadeHome(tn, tier), 11, white); else flat(x0 + a, x1 - a, y0, yr, pw, dye([0.6, 0.6, 0.58]), M.shadeFar(), hours, 0.27); }
          else if (lit) cellQuad(x0 + a, x1 - a, y0, yr, pw, M.paneHome(tn, tier), view, white);
          else flat(x0 + a, x1 - a, y0, yr, pw, white, M.pane(), hours, 1);
        }
        if (yr < y1 - 0.02) {
          if (lit) cellQuad(x0, x1, Math.max(y0, yr), y1, pw, M.shadeHome(tn, dim), d.kind === DRESS.venetian ? 13 : 12, dye(d.col));
          else flat(x0, x1, Math.max(y0, yr), y1, pw, dye(d.col), d.kind === DRESS.venetian ? M.slatsFar() : M.shadeFar(), 0, 0.27);
        }
        if (a > 0.005) for (const [p0, p1] of [[x0, x0 + a], [x1 - a, x1]]) { if (lit) cellQuad(p0, p1, y0, y1, pw, M.shadeHome(tn, dim), 10, dye(d.col)); else flat(p0, p1, y0, y1, pw, dye(d.col), M.shadeFar(), 0, 0.27); }
        cooler(0.01);
        return;
      }
      // what hangs behind the glass, chosen as dress() chooses it for a window without a room (one household, one floor, one way)
      if (use === USE.shop || use === USE.service || use === USE.church || use === USE.lobby || y1 - y0 < 0.3) return;
      const w = gw - 0.045;
      if (use === USE.office || !homeLike) {
        const hq = fh(seed * 0.731 + 0.17), fl = fh(seed * 1.7 + j * 3.3 + 0.41), kind = use === USE.office ? (hq < 0.35 ? DRESS.none : DRESS.roller) : fl < 0.3 ? DRESS.none : DRESS.roller;
        if (kind === DRESS.none) return;
        const drawn = 0.05 + 0.9 * hh * hh, xw = (Math.round(drawn * 1000) | (kind << 16)) >>> 0;
        flat(x0 + 0.01, x1 - 0.01, y1 - 0.03 - (y1 - y0 - 0.06) * drawn, y1 - 0.03, w, dye(SHADES[Math.floor(fh(seed * 3.1 + (use === USE.office ? 0 : fl * 7)) * SHADES.length)]), M.roller(), xw, 0.27);
        return;
      }
      const d = homeDress(), xw = (Math.round(Math.min(1, d.drawn) * 1000) | (d.kind << 16)) >>> 0, W = x1 - x0 - 0.02;
      if (d.kind === DRESS.roller || d.kind === DRESS.venetian) { if (d.drawn > 0.03) flat(x0 + 0.01, x1 - 0.01, y1 - 0.03 - (y1 - y0 - 0.06) * d.drawn, y1 - 0.03, w, dye(d.col), d.kind === DRESS.venetian ? M.slats() : M.roller(), xw, 0.27); }
      else if (d.kind === DRESS.sheer) flat(x0 + 0.01, x1 - 0.01, y0 + 0.01, y1 - 0.01, w, dye([0.86, 0.85, 0.82]), M.sheer(), xw, 0.27);
      else if (d.kind !== DRESS.none) {
        // two curtains drawn to the sides (shut by `drawn`), a sheer behind them in a hotel
        const a = (W * Math.min(0.97, d.drawn)) / 2, m = d.kind === DRESS.heavy ? M.heavy() : M.drape();
        for (const [p0, p1] of [[x0 + 0.01, x0 + 0.01 + a], [x1 - 0.01 - a, x1 - 0.01]]) flat(p0, p1, y0 + 0.01, y1 - 0.02, w, dye(d.col), m, xw, 0.27);
        if (d.kind === DRESS.curtainsSheer) flat(x0 + 0.01 + a, x1 - 0.01 - a, y0 + 0.01, y1 - 0.02, w - 0.03, dye([0.86, 0.85, 0.82]), M.sheer(), xw, 0.27);
      }
      // on the sill now and then a plant in its pot; in a lit room a lamp burning in the evening
      const um = (x0 + x1) / 2, dU = 1 / su, dV = 1 / sv, open = d.kind === DRESS.none || d.kind === DRESS.sheer || d.kind === DRESS.curtains || d.kind === DRESS.curtainsSheer;
      if (use !== USE.hotel && open && fh(d.wk * 3.7 + 0.21) < 0.14 && (x1 - x0) * su > 0.5) {
        const uc = x0 + (x1 - x0) * (0.25 + 0.5 * fh(d.wk * 5.1)), leaf = PLANT_GREENS[Math.floor(fh(d.wk * 6.3) * PLANT_GREENS.length)], wb = -R - 0.06;
        box(uc - 0.08 * dU, uc + 0.08 * dU, y0, y0 + 0.15 * dV, wb - 0.16, wb, col8([0.42, 0.2, 0.12]), M.pot(), 27);
        box(uc - (0.13 + 0.06 * fh(d.wk * 8.9)) * dU, uc + (0.13 + 0.06 * fh(d.wk * 9.7)) * dU, y0 + 0.13 * dV, y0 + (0.34 + 0.2 * fh(d.wk * 4.4)) * dV, wb - 0.2, wb + 0.01, col8(leaf), M.leaves(), 27);
        plainStats.plants++;
      }
      if (lit && open && fh(d.wk * 2.9 + 0.63) < 0.3) {
        const uc = x0 + (x1 - x0) * (fh(d.wk * 7.3) < 0.5 ? 0.22 : 0.78), yl = y0 + Math.min(0.35, (y1 - y0) * sv * 0.3) * dV;
        out.quad([pt(uc - 0.13 * dU, yl, -R - 0.32), pt(uc - 0.11 * dU, yl + 0.22 * dV, -R - 0.32), pt(uc + 0.11 * dU, yl + 0.22 * dV, -R - 0.32), pt(uc + 0.13 * dU, yl, -R - 0.32)], n, [0, 0, 0, 1, 1, 1, 1, 0], white, hours, M.shade());
        plainStats.lamps++;
      }
      cooler(-R + 0.02);
    };
    if (far) {
      // far away (ring D) one sheet: the wall, darker by the share of glass in it
      const share = curtain ? 0.9 : Math.min(1, (ow * oh) / Math.max(cw * ch, 1e-3)) * (sparse ? 0.78 : 1), k2 = 1 - 0.75 * share;
      flat(U0, U1, V0, V1, 0, [Math.round(tint[0] * k2), Math.round(tint[1] * k2), Math.round(tint[2] * k2), tint[3]], wallMat, wallX, size);
      continue;
    }
    // the openings, cell by cell
    const ops: number[][] = [];
    if (shop && bare) ops.push([U0, U1, V0, V1, 0]);
    else for (let i = Math.floor(U0 / cw); i * cw < U1 - 1e-4; i++) for (let j = Math.floor(V0 / ch); j * ch < V1 - 1e-4; j++) {
      if (sparse && fh(i * 12.9898 + j * 78.233 + seed * 0.37) < 0.22) continue;
      const x0 = Math.max(U0, i * cw + (cw - ow) / 2), x1 = Math.min(U1, i * cw + (cw + ow) / 2), y0 = Math.max(V0, j * ch + sill), y1 = Math.min(V1, j * ch + sill + oh);
      if (x1 - x0 > 0.08 && y1 - y0 > 0.08) ops.push([x0, x1, y0, y1, fh(i * 3.7 + j * 11.3 + seed * 1.31)]);
    }
    // how near a street sees each (plainLevel), in both finishes: rooms only within 12 m of the pavement where a street sees them from near; those of level 2 are laid on the
    // wall, which runs on behind them uncut. (A run without the city's streets, not one tile, has no streets to ask: every window in full there.)
    for (const o of ops) o.push(fine && !shop && !own && (PLAIN || CELL) ? plainLevel(pt((o[0] + o[1]) / 2, o[2], 0), n, pt(o[0], o[2], 0)[1]) : 0);
    const cut = (o: number[]) => o[5] < 2;
    // the wall around them, in bands. Under a window (not in shop fronts) the wall is marked for the streaks that rain washes off its sill: bit 31 of x, and the height of the
    // sill's underside above the pavement in place of the height byte (wall.wgsl)
    const ys = [...new Set([V0, V1, ...ops.filter(cut).flatMap((o) => [o[2], o[3]])])].sort((p, q) => p - q), xs = [...new Set([U0, U1, ...ops.filter(cut).flatMap((o) => [o[0], o[1]])])].sort((p, q) => p - q);
    /** A piece of wall that boards may replace (siding, ring A). */
    const sided = (f: () => void) => { const t0 = out.idx.n / 3; f(); if (sidingNow && !curtain && (layer === LAP || layer === DROP)) for (let q = t0; q < out.idx.n / 3; q++) sidingNow.push(q); };
    const drips = !shop && !curtain && fine, under = (xm: number, yt: number) => {
      let best = -1;
      if (drips) for (let q = 0; q < ops.length; q++) { const o = ops[q]; if (cut(o) && xm > o[0] && xm < o[1] && o[2] >= yt - 1e-4 && o[2] - yt < 3.5 && (best < 0 || o[2] < ops[best][2])) best = q; }
      return best;
    };
    const xOf = (q: number, xm: number) => {
      if (q < 0) return wallX;
      const p = pt(xm, ops[q][2] - cas * 0.8, 0);
      return (wallX | (hagByte(p[1] - pavement(p[0], p[2])) << 16) | 0x80000000) >>> 0;
    };
    let qm = out.idx.n;
    const mk = (k2: string) => { tb(`${shop ? "shop " : curtain ? "curtain " : ""}${k2}`, (out.idx.n - qm) / 3); qm = out.idx.n; };
    for (let j = 0; j + 1 < ys.length; j++) {
      const ym = (ys[j] + ys[j + 1]) / 2;
      let run = -1, owner = -1;
      for (let i = 0; i + 1 < xs.length; i++) {
        const xm = (xs[i] + xs[i + 1]) / 2, hole = ops.some((o) => cut(o) && xm > o[0] && xm < o[1] && ym > o[2] && ym < o[3]), q = hole ? -1 : under(xm, ys[j + 1]);
        if (run >= 0 && (hole || q !== owner)) { sided(() => flat(xs[run], xs[i], ys[j], ys[j + 1], 0, tint, wallMat, xOf(owner, (xs[run] + xs[i]) / 2), size)); run = -1; }
        if (!hole && run < 0) { run = i; owner = q; }
      }
      if (run >= 0) sided(() => flat(xs[run], xs[xs.length - 1], ys[j], ys[j + 1], 0, tint, wallMat, xOf(owner, (xs[run] + xs[xs.length - 1]) / 2), size));
    }
    mk("wall");
    /**
     * plain: an office's windows of level 2 whose floor burns late (officeLight), in runs of neighbouring cells of a row, each run one strip on the wall: a cutout whose mask
     * (maskPic) has the pane where the windows are and the wall between, 3 mm in front of the casing and behind the blinds. Far off (tools/lumps.ts) only what shines keeps
     * its triangles, and small ones go: a strip of a whole run is big enough to stay, and two triangles for the run in place of two for each pane.
     */
    if (fine && use === USE.office && !shop) {
      const late = ops.filter((o) => o[5] === 2).map((o) => ({ o, i: Math.floor((o[0] + o[1]) / 2 / cw), l: officeLight(floorOf((o[2] + o[3]) / 2), side) })).filter((q) => q.l.late);
      late.sort((p, q) => p.o[2] - q.o[2] || p.i - q.i);
      for (let a = 0; a < late.length; ) {
        let b = a + 1;
        while (b < late.length && Math.abs(late[b].o[2] - late[a].o[2]) < 1e-3 && Math.abs(late[b].o[3] - late[a].o[3]) < 1e-3 && late[b].i === late[b - 1].i + 1) b++;
        const o0 = late[a].o, o1 = late[b - 1].o, l = late[a].l, hours = (Math.round(l.when[0] * 100) | (Math.round(l.when[1] * 100) << 16)) >>> 0, u0 = o0[0] / (8 * cw), u1 = o1[1] / (8 * cw);
        out.quad([pt(o0[0], o0[2], 0.012), pt(o0[0], o0[3], 0.012), pt(o1[1], o0[3], 0.012), pt(o1[1], o0[2], 0.012)], n, [u0, 1, u0, 0, u1, 0, u1, 1], [255, 255, 255, 255], hours, M.strip(Math.min(1, ow / cw), l.kelvin, l.dim));
        stripCount.runs++; stripCount.windows += b - a;
        a = b;
      }
      for (const o of ops) if (o[5] === 2) stripCount.all++;
      mk("plain strips");
    }
    // the floodlit top of an office tower: a band over the top 3 m of the walls of its top floor (1.5 m where the wall is lower; under the parapet, which is the generator's).
    // 3 m, so that the band is still there in the far levels from 1200 m (simplified at 1.44 m)
    if (towerNow.crown && pt(U0, V1, 0)[1] > towerNow.top - 2.5 && (V1 - V0) * sv > 1.6) {
      const vb = V1 - ((V1 - V0) * sv > 3.2 ? 3 : 1.5) / sv;
      out.quad([pt(U0, vb, 0.03), pt(U0, V1, 0.03), pt(U1, V1, 0.03), pt(U1, vb, 0.03)], n, [0, 0, 0, 1, 1, 1, 1, 0], [255, 255, 255, 255], (1800 | (100 << 16)) >>> 0, M.crown());
      stripCount.crowns++;
    }
    // plain: a curtain wall whose panes lie on it (level 2) gets its uprights, 6 cm wide and 4 cm out, the whole height of the wall at every border of its cells
    if (fine && curtain && ops.some((o) => o[5] === 2)) {
      const hw = 0.03 / su, m = M.mullion(), mc = [255, 255, 255, 255];
      for (let i = Math.ceil(U0 / cw + 1e-3); i * cw < U1 - 1e-3; i++) { box(i * cw - hw, i * cw + hw, V0, V1, 0, 0.04, mc, m, 25); stripCount.mullions++; }
    }
    for (const [x0, x1, y0, y1, hh, lvl] of ops) {
      const R = rev > 0 ? rev : shop ? 0.02 : 0.05;
      if (lvl === 2) { plainWindow(x0, x1, y0, y1, hh, R, 2); mk("plain unseen"); continue; }
      // casing: a flat frame standing 2.5 cm out
      if (cas > 0 && !curtain && (!fine || lvl)) {
        // from 120 m on a band on the wall is enough
        const m = layerMat(3);
        flat(x0 - cas, x0, y0 - cas * 0.8, y1 + cas * 1.5, 0.012, trimC, m, 0, 1); flat(x1, x1 + cas, y0 - cas * 0.8, y1 + cas * 1.5, 0.012, trimC, m, 0, 1);
        flat(x0, x1, y0 - cas * 0.8, y0, 0.012, trimC, m, 0, 1); flat(x0, x1, y1, y1 + cas * 1.5, 0.012, trimC, m, 0, 1);
      } else if (cas > 0 && !curtain) {
        const m = layerMat(3);
        box(x0 - cas, x0, y0 - cas * 0.8, y1 + cas * 1.5, 0, 0.025, trimC, m); box(x1, x1 + cas, y0 - cas * 0.8, y1 + cas * 1.5, 0, 0.025, trimC, m);
        box(x0, x1, y0 - cas * 0.8, y0, 0, 0.025, trimC, m, 7); box(x0, x1, y1, y1 + cas * 1.5, 0, 0.025, trimC, m, 7);
      }
      mk("casing");
      // hairline cracks from the corners of the opening, out and up from the head or down from the sill, in stucco and concrete; more on worn houses. Laid once the house
      // is whole (cracks), where the wall is there to hold them
      if (fine && !lvl && !shop && !curtain && (layer === STUCCO || layer === CONCRETE) && fh(hh * 7.31 + seed * 0.13) < 0.04 + 0.42 * condNow.cond) {
        const ck = hh * 13.7 + seed * 0.71, cc = [Math.round(tint[0] * 0.42), Math.round(tint[1] * 0.42), Math.round(tint[2] * 0.42), tint[3]];
        const corners = [[x0 - cas, y1 + cas * 1.5, -1, 1], [x1 + cas, y1 + cas * 1.5, 1, 1], [x0 - cas, y0 - cas * 0.8, -1, -1], [x1 + cas, y0 - cas * 0.8, 1, -1]];
        corners.forEach(([cu, cv, du, dv], ci) => {
          if (fh(ck + ci * 3.1) > (dv > 0 ? 0.55 : 0.22)) return;
          let ang = 0.6 + 0.55 * fh(ck + ci * 5.7), pu = cu + (du * 0.006) / su, pv = cv + (dv * 0.006) / sv;
          const len = 0.1 + 0.5 * fh(ck + ci * 7.9) ** 1.5, ns = 3 + Math.floor(4 * fh(ck + ci * 2.3)), st = len / ns, segs: Crack["segs"] = [];
          for (let s2 = 0; s2 < ns; s2++) {
            ang += (fh(ck + ci * 11.1 + s2 * 1.7) - 0.5) * 0.7;
            // in metres: a step along, and half the width across
            const mu = du * Math.cos(ang) * st, mv = dv * Math.sin(ang) * st, qu = pu + mu / su, qv = pv + mv / sv;
            if (ops.some((o) => qu > o[0] - cas - 0.01 && qu < o[1] + cas + 0.01 && qv > o[2] - cas && qv < o[3] + cas * 1.6)) break;
            const hw = 0.0009 * (1 - (0.55 * s2) / ns), ou = ((-mv / st) * hw) / su, ov = ((mu / st) * hw) / sv, hw2 = hw * 0.85, ou2 = (ou * hw2) / hw, ov2 = (ov * hw2) / hw;
            const qs = [[pu - ou, pv - ov], [pu + ou, pv + ov], [qu + ou2, qv + ov2], [qu - ou2, qv - ov2]];
            segs.push({ p: qs.map((q) => pt(q[0], q[1], 0.0015)), uv: qs.flatMap((q) => [(q[0] * su) / size, (q[1] * sv) / size]), end: pt(qu, qv, 0) });
            pu = qu; pv = qv;
          }
          if (segs.length) cracksNow.push({ start: pt(cu + (du * 0.006) / su, cv + (dv * 0.006) / sv, 0), t, n, segs, c: cc, x: wallX, m: wallMat });
        });
      }
      if (!fine) {
        flat(x0, x1, y0, y1, -0.06, [255, 255, 255, 255], M.glass(), 0, 1);
        flat(x0 - 0.3, x1 + 0.3, y0 - 0.3, y1 + 0.3, -1.3, [255, 255, 255, 255], M.behind(), 0, 1);
        mk("glass and behind");
        continue;
      }
      if (lvl) { plainWindow(x0, x1, y0, y1, hh, R, lvl); mk(lvl === 1 ? "plain street high" : "plain unseen"); continue; }
      // reveal: the sides of the hole, to the pane
      const rc = cas > 0 ? trimC : tint, rm = cas > 0 ? layerMat(3) : wallMat;
      out.quad([pt(x0, y0, 0), pt(x0, y0, -R), pt(x0, y1, -R), pt(x0, y1, 0)], t, [0, 0, R, 0, R, (y1 - y0), 0, (y1 - y0)], rc, wallX, rm);
      out.quad([pt(x1, y0, -R), pt(x1, y0, 0), pt(x1, y1, 0), pt(x1, y1, -R)], [-t[0], 0, -t[2]], [0, 0, R, 0, R, (y1 - y0), 0, (y1 - y0)], rc, wallX, rm);
      out.quad([pt(x0, y1, 0), pt(x0, y1, -R), pt(x1, y1, -R), pt(x1, y1, 0)], [0, -1, 0], [0, 0, R, 0, R, (x1 - x0), 0, (x1 - x0)], rc, wallX, rm);
      out.quad([pt(x0, y0, -R), pt(x0, y0, 0), pt(x1, y0, 0), pt(x1, y0, -R)], [0, 1, 0], [0, 0, R, 0, R, (x1 - x0), 0, (x1 - x0)], rc, wallX, rm);
      mk("reveal");
      // sash and bars in front of the panes, unless the generator made them (BARE) or it is a shop or curtain wall
      const S = SASH_TABLE[k] ?? SASH_TABLE[0], drawSash = fine && !bare && !shop && !curtain, sm = M.sash(), d0 = -R, d1 = -R + 0.045;
      const fw = drawSash ? Math.min(S[5], (x1 - x0) / 4, (y1 - y0) / 4) : 0, mw = S[6], ym = drawSash && S[4] > 0 && S[4] < 1 ? y0 + (y1 - y0) * S[4] : -1;
      // a hung window open by a hand's breadth or more: its lower sash raised behind the upper one
      const hung = drawSash && ym > 0 && (k === SASH.hung || k === SASH.hung2 || k === SASH.hungMulti);
      const lift = hung && fh(hh * 5.13 + seed * 0.29) < 0.06 ? Math.min((ym - y0) * 0.8, 0.07 + 0.2 * fh(hh * 2.7 + seed * 0.53) ** 2) : 0, back = lift ? 0.045 : 0;
      // the panes: old glass is wavy, so each pane is tilted by 0.1 to 0.4 degrees and bent a little (its corners' normals apart), and the reflections break from pane to
      // pane; some panes are dustier or grimier than others, more on worn houses
      const year = foot.b?.year, wavy = fine && !curtain && (!year || year < 1950), wd = fh(hh * 9.7 + seed * 0.37);
      // whether the room behind will burn at night (the same look as the room's below)
      const litBehind = !own && !!roomLight({ use, key: seed * 7.13 + hh * 131.7 + Math.floor(((y0 + y1) / 2) / ch) * 3.1, fl: floorOf((y0 + y1) / 2), side } as Look);
      const pane = (u0: number, u1: number, v0: number, v1: number, w: number) => {
        const q1 = fh(u0 * 7.13 + v0 * 5.31 + seed * 0.117 + hh), q2 = fh(u1 * 3.71 + v1 * 9.13 + seed * 0.71 + hh), q3 = fh(u0 * 2.9 + v1 * 4.7 + hh * 3.1);
        const ang = wavy ? ((0.1 + 0.3 * q1) * Math.PI) / 180 : 0, ax = Math.tan(ang) * Math.cos(q2 * 6.283), ay = Math.tan(ang) * Math.sin(q2 * 6.283), uc = (u0 + u1) / 2, vc = (v0 + v1) / 2;
        const dirt = wd * 0.6 + q3 * 0.4, dq = !fine ? 0 : dirt > 0.97 - 0.12 * condNow.cond ? 2 : dirt > 0.78 - 0.2 * condNow.cond ? 1 : 0;
        const gm = litBehind ? M.glassLit(dq) : [M.glass, M.glassDusty, M.glassGrimy][dq]();
        const nt = [n[0] - t[0] * ax, -ay, n[2] - t[2] * ax], v00 = out.verts;
        [[u0, v0], [u0, v1], [u1, v1], [u1, v0]].forEach(([u, v], ci) => {
          const e1 = wavy ? (fh(q1 * 13.1 + ci * 1.7) - 0.5) * 0.007 : 0, e2 = wavy ? (fh(q2 * 11.3 + ci * 2.9) - 0.5) * 0.007 : 0;
          const nn = [nt[0] + t[0] * e1, nt[1] + e2, nt[2] + t[2] * e1], l = Math.hypot(nn[0], nn[1], nn[2]);
          out.vert(pt(u, v, w + ax * (u - uc) * su + ay * (v - vc) * sv), nn.map((z) => z / l), ci === 2 || ci === 3 ? 1 : 0, ci === 1 || ci === 2 ? 1 : 0, [255, 255, 255, 255], 0);
        });
        // corners lower left, upper left, upper right, lower right: clockwise seen from the street (Frame), so (0, 2, 1) faces n
        const e1 = [pt(u0, v1, 0), pt(u0, v0, 0), pt(u1, v0, 0)], c1 = [e1[0][0] - e1[1][0], e1[0][1] - e1[1][1], e1[0][2] - e1[1][2]], c2 = [e1[2][0] - e1[1][0], e1[2][1] - e1[1][1], e1[2][2] - e1[1][2]];
        const f = (c1[1] * c2[2] - c1[2] * c2[1]) * n[0] + (c1[2] * c2[0] - c1[0] * c2[2]) * n[1] + (c1[0] * c2[1] - c1[1] * c2[0]) * n[2];
        if (f > 0) { out.tri(v00, v00 + 1, v00 + 2, gm); out.tri(v00, v00 + 2, v00 + 3, gm); } else { out.tri(v00, v00 + 2, v00 + 1, gm); out.tri(v00, v00 + 3, v00 + 2, gm); }
        paneStats.panes++;
        if (wavy) paneStats.wavy++;
      };
      /** The panes of one sash between its bars, from x0 to x1 and v0 to v1 (the bars between b0 and b1), at depth w. */
      const panesOf = (cols: number, rows: number, v0: number, v1: number, b0: number, b1: number, w: number) => {
        const xs2 = [x0, ...Array.from({ length: cols - 1 }, (_, q) => x0 + fw + ((x1 - x0 - 2 * fw) * (q + 1)) / cols), x1], ys2 = [v0, ...Array.from({ length: rows - 1 }, (_, q) => b0 + ((b1 - b0) * (q + 1)) / rows), v1];
        for (let a2 = 0; a2 < cols; a2++) for (let b2 = 0; b2 < rows; b2++) pane(xs2[a2], xs2[a2 + 1], ys2[b2], ys2[b2 + 1], w);
      };
      const bars = (cols: number, rows: number, b0: number, b1: number, w: number) => {
        for (let q = 1; q < cols; q++) { const u = x0 + fw + ((x1 - x0 - 2 * fw) * q) / cols; box(u - mw / 2, u + mw / 2, b0, b1, w, w + 0.03, sashC, sm, 25); }
        for (let q = 1; q < rows; q++) { const v = b0 + ((b1 - b0) * q) / rows; box(x0 + fw, x1 - fw, v - mw / 2, v + mw / 2, w, w + 0.03, sashC, sm, 7); }
      };
      if (!drawSash) pane(x0, x1, y0, y1, -R);
      else if (lift) {
        paneStats.open++;
        if (process.env.WALL_LOG) { const q = pt((x0 + x1) / 2, y0, 0); console.log("open", (q[0] + ORIGIN[0]).toFixed(1), q[1].toFixed(1), (q[2] + ORIGIN[2]).toFixed(1), "n", n[0].toFixed(2), n[2].toFixed(2), "lift", lift.toFixed(2)); }
        // the frame and the upper sash where they were; of the lower part only the jambs and the sill
        box(x0, x1, y1 - fw, y1, d0, d1, sashC, sm);
        box(x0, x0 + fw, ym - fw / 2, y1 - fw, d0, d1, sashC, sm); box(x1 - fw, x1, ym - fw / 2, y1 - fw, d0, d1, sashC, sm);
        box(x0 + fw, x1 - fw, ym - fw / 2, ym + fw / 2, d0, d1 + 0.01, sashC, sm);
        box(x0, x0 + 0.025, y0, ym - fw / 2, d0, d1, sashC, sm); box(x1 - 0.025, x1, y0, ym - fw / 2, d0, d1, sashC, sm);
        box(x0, x1, y0, y0 + 0.02, d0, d1, sashC, sm);
        bars(S[0], S[1], ym + fw / 2, y1 - fw, d0);
        panesOf(S[0], S[1], ym, y1, ym + fw / 2, y1 - fw, d0);
        // the lower sash, raised by lift and one sash deeper
        const l0 = y0 + lift, lt = ym + lift, b0 = d0 - back, b1 = d1 - back;
        box(x0 + 0.025, x1 - 0.025, l0, l0 + fw, b0, b1, sashC, sm);
        box(x0 + 0.025, x0 + fw, l0 + fw, lt - fw / 2, b0, b1, sashC, sm); box(x1 - fw, x1 - 0.025, l0 + fw, lt - fw / 2, b0, b1, sashC, sm);
        box(x0 + fw, x1 - fw, lt - fw / 2, lt + fw / 2, b0, b1, sashC, sm);
        bars(S[2], S[3], l0 + fw, lt - fw / 2, b0);
        panesOf(S[2], S[3], l0 + fw * 0.5, lt, l0 + fw, lt - fw / 2, b0);
      } else {
        box(x0, x1, y0, y0 + fw, d0, d1, sashC, sm, 3); box(x0, x1, y1 - fw, y1, d0, d1, sashC, sm, 5);
        box(x0, x0 + fw, y0 + fw, y1 - fw, d0, d1, sashC, sm, 17); box(x1 - fw, x1, y0 + fw, y1 - fw, d0, d1, sashC, sm, 9);
        if (ym > 0) {
          box(x0 + fw, x1 - fw, ym - fw / 2, ym + fw / 2, d0, d1 + 0.01, sashC, sm, 7);
          bars(S[0], S[1], ym + fw / 2, y1 - fw, d0); bars(S[2], S[3], y0 + fw, ym - fw / 2, d0);
          panesOf(S[0], S[1], ym, y1, ym + fw / 2, y1 - fw, d0); panesOf(S[2], S[3], y0, ym, y0 + fw, ym - fw / 2, d0);
        } else { bars(S[0], S[1], y0 + fw, y1 - fw, d0); panesOf(S[0], S[1], y0, y1, y0 + fw, y1 - fw, d0); }
      }
      mk("sash and panes");
      // behind it: a room
      const i = Math.floor(((x0 + x1) / 2) / cw), j = Math.floor(((y0 + y1) / 2) / ch);
      let ry0 = Math.min(j * ch + 0.02, y0 - 0.02), ry1 = Math.max(j * ch + ch - 0.32, y1 + 0.05);
      const off = (W2[a * 4 + 1] - 128) * 0.1, wide = W2[a * 4 + 2] * 0.1, together = shop && wide >= x1 - x0 - 0.05 && Math.abs(off) <= wide / 2 + 0.05;
      if (shop) { ry0 = y0 - (bare ? 0.05 : 0.6); ry1 = Math.max(y1 + 0.4, y0 + 3.2); }
      const C = pt((x0 + x1) / 2, (y0 + y1) / 2, -R), b0 = pt(x0, ry0, -R), b1 = pt(x1, ry0, -R);
      // (a gym only behind big windows: one sees into it from the street)
      const fl = floorOf((y0 + y1) / 2), gym = gymHere(use, fl) && pt(x0, y1, 0)[1] - pt(x0, y0, 0)[1] >= 1.4 && (x1 - x0) * su >= 0.9;
      const look = { paint: PAINT[Math.floor(fh(seed + hh * 7) * PAINT.length)], floor: FLOOR[Math.floor(fh(seed * 2.1 + hh) * FLOOR.length)], depth: shop ? 7 + 6 * hh : gym ? 4.5 + 2 * hh : 3 + 2 * hh, y0: pt(x0, ry0, 0)[1], y1: pt(x0, ry1, 0)[1], use, key: seed * 7.13 + hh * 131.7 + j * 3.1, house: seed, storey: j, fl, side, gym };
      if (foot.inside(C[0] - n[0] * 0.3, C[2] - n[2] * 0.3) && !own) {
        // a window in a wall: the room square to it, as wide as its cell (or the shop), as deep as the house lets it be
        const lo = together ? (x0 + x1) / 2 - off - wide / 2 : Math.max(i * cw, x0 - 1.2), hi = together ? lo + wide : Math.min((i + 1) * cw, x1 + 1.2);
        // the panes of one shop share its room: the first of them makes it (or finds that none fits), the others look it up
        const s0 = pt(lo, 0, 0), was = together ? seen.find((q) => Math.abs(q.x - s0[0]) < 0.4 && Math.abs(q.z - s0[2]) < 0.4 && Math.abs(q.wide - wide) < 0.3 && Math.abs(q.y0 - look.y0) < 0.3) : undefined;
        const glassAt = { c: [pt(x0, y0, -R), pt(x0, y1, -R), pt(x1, y1, -R), pt(x1, y0, -R)], n }, o = pt((x0 + x1) / 2, 0, -R), hw = (x1 - x0) / 2;
        // a shop whose first pane found the room of another frontage right behind it (a corner shop's second front) has that room: a later pane of it that room is not
        // behind (it reaches only part of the shop's width) gets a room of its own, or the dark
        const alone = !!was?.cover && !behindRoom(was.cover, [o[0], o[2]], t, n, -hw, hw, -0.12);
        if (!alone) {
          if (was?.k !== undefined) shopRoomsNow[was.k].panes.push([...pt(x0, y0, -R), ...pt(x1, y0, -R), pt(x0, y1, 0)[1]]);
          if (was?.fr) was.fr.panes.push(glassAt);
          if (was?.room) continue;
        }
        coveredNow = false; coverNow = null;
        const got = was && !alone ? null : alone ? room(out, foot, [o[0], o[2]], t, n, -hw - 0.05, hw + 0.05, -0.12, look, probe, -hw, hw, [pt(x0, y0, 0)[1], pt(x0, y1, 0)[1]]) : room(out, foot, [o[0], o[2]], t, n, lo - (x0 + x1) / 2 + 0.03, hi - (x0 + x1) / 2 - 0.03, -0.12, look, probe, -hw, hw, [pt(x0, y0, 0)[1], pt(x0, y1, 0)[1]]), made = !!got;
        mk("room");
        if (got && lastFront) lastFront.panes.push(glassAt);
        if (alone) { roomsAlone++; if (got && !coveredNow && (ringNow === "A" || ringNow === "B")) shopRoomsNow.push({ o, t, n, got, panes: [[...pt(x0, y0, -R), ...pt(x1, y0, -R), pt(x0, y1, 0)[1]]], inside: lastInside, fr: lastFront }); }
        if (together && !was) seen.push({ x: s0[0], z: s0[2], wide, y0: look.y0, room: made, fr: got ? lastFront : null, cover: got && coveredNow ? coverNow ?? undefined : undefined, k: got && shop && !coveredNow && (ringNow === "A" || ringNow === "B") ? shopRoomsNow.push({ o, t, n, got, panes: [], inside: lastInside, fr: lastFront }) - 1 : undefined });
        // the shop's first pane, for items: where its glass runs
        const sk = together && !was ? seen[seen.length - 1]?.k : undefined;
        if (sk !== undefined) shopRoomsNow[sk].panes.push([...pt(x0, y0, -R), ...pt(x1, y0, -R), pt(x0, y1, 0)[1]]);
        // what hangs behind it
        const Pw = (q: number, y: number, w: number) => [o[0] + t[0] * q + n[0] * w, y, o[2] + t[2] * q + n[2] * w];
        if (!shop && !(gym && got)) dress(out, Pw, t, n, hw, pt(x0, y0, 0)[1], pt(x0, y1, 0)[1], got, use, seed, j, hh, !got, lift > 0);
        mk("dress");
        if (made) continue;
        if (!was || alone) roomsLeft++;
        dark(out, [pt(x0, y0, -R), pt(x0, y1, -R), pt(x1, y1, -R), pt(x1, y0, -R)], n);
        mk("dark");
      } else {
        // a bay, or a shop pane at an angle: the room stands square to the outer wall nearest to it, and the bay's floor and ceiling close the space in front of that wall
        const e = foot.nearest(C[0], C[2], -1, n, shop);
        bays.push({ pane: [pt(x0, y0, -R), pt(x0, y1, -R), pt(x1, y1, -R), pt(x1, y0, -R)], n, e, a: [b0, b1].map((p) => (p[0] - e.o[0]) * e.t[0] + (p[2] - e.o[1]) * e.t[2]), d: [b0, b1].map((p) => (p[0] - e.o[0]) * e.n[0] + (p[2] - e.o[1]) * e.n[2]), look,
          shop: together ? { mid: (C[0] - e.o[0]) * e.t[0] + (C[2] - e.o[1]) * e.t[2] - off, wide } : null });
      }
    }
  }
}

type Edge = { o: number[]; t: number[]; n: number[]; k: number };
type Shops = { x: number; z: number; wide: number; y0: number; room: boolean; k?: number; fr?: FrontRoom | null; cover?: ShopRoom }[];
type Look = { paint: number[]; floor: number[]; depth: number; y0: number; y1: number; use: number; key: number; house: number; storey: number; fl?: number; side?: number; /** a gym's window (gymHere) */ gym?: boolean; /** the trade whose light the room gets (TRADE_LIGHT) */ trade?: number };
const bays: { pane: number[][]; n: number[]; e: Edge; a: number[]; d: number[]; look: Look; shop: { mid: number; wide: number } | null }[] = [];

/** Where no room fits behind a pane: a dark wall 0.6 m behind it, closed at the sides, all within the pane's own outline. Corners lower left, upper left, upper right, lower right. */
function dark(out: Mesh, c: number[][], n: number[]) {
  const b = c.map((p) => [p[0] - n[0] * 0.6, p[1], p[2] - n[2] * 0.6]), col = [255, 255, 255, 255], m = M.behind(), uv = [0, 0, 0, 1, 1, 1, 1, 0];
  const t = [c[3][0] - c[0][0], 0, c[3][2] - c[0][2]], l = Math.hypot(t[0], t[2]) || 1, tt = [t[0] / l, 0, t[2] / l];
  out.quad(b, n, uv, col, 0, m);
  out.quad([c[0], b[0], b[1], c[1]], tt, uv, col, 0, m);
  out.quad([b[3], c[3], c[2], b[2]], [-tt[0], 0, -tt[2]], uv, col, 0, m);
  out.quad([c[0], c[3], b[3], b[0]], [0, 1, 0], uv, col, 0, m);
  out.quad([b[1], b[2], c[2], c[1]], [0, -1, 0], uv, col, 0, m);
  darks++;
}
let darks = 0;

/**
 * What hangs behind a pane: per household (a house and floor) a way of dressing its windows, per window how far it is drawn. A frame for the pane: P(a, y, w) with a along the wall
 * from the pane's middle, y the scene's height, w towards the street from the pane (negative: indoors); `half` its half width, yb and yt its bottom and top. `room`: floor and
 * ceiling, from and to along the wall, of the room behind; null where there is none (a dark wall at 0.6 m) and for a bay's panes: then only what hangs right behind the glass.
 */
/** Plain hangs its curtains in folds this much wider than ring B's. */
const FOLD = PLAIN ? 1.6 : 1;
const DRESS = { none: 0, sheer: 1, roller: 2, venetian: 3, curtains: 4, curtainsSheer: 5, heavy: 6 };
const DRESS_NAMES = ["none", "sheer", "roller", "venetian", "curtains", "curtains and sheer", "heavy curtains"];
/** How far behind the glass the first thing that hangs there is, metres (none: nothing). drawn: rollers and blinds down from the top by that share, curtains closed by it. */
const DRESS_AT = [null, 0.13, 0.045, 0.06, 0.16, 0.13, 0.16];
// dyes, linear reflectance before the pictures: linen and cotton, greys, sand, slate blue, sage, oxblood, ochre, charcoal, white
const DYES = [[0.78, 0.74, 0.66], [0.62, 0.6, 0.56], [0.5, 0.52, 0.5], [0.58, 0.5, 0.4], [0.33, 0.39, 0.48], [0.42, 0.47, 0.39], [0.36, 0.14, 0.12], [0.6, 0.47, 0.2], [0.24, 0.23, 0.22], [0.83, 0.82, 0.79]];
// rollers: few of them white; cream, sand, greys, a dark grey blackout, slate and sage
const SHADES = [[0.8, 0.79, 0.75], [0.7, 0.66, 0.56], [0.62, 0.62, 0.6], [0.52, 0.48, 0.42], [0.42, 0.42, 0.41], [0.24, 0.24, 0.23], [0.4, 0.44, 0.48], [0.46, 0.5, 0.42], [0.74, 0.7, 0.62]];
const SLATS = [[0.84, 0.84, 0.82], [0.62, 0.63, 0.64], [0.42, 0.29, 0.18], [0.8, 0.77, 0.7]];
/** A dye as a vertex colour: the picture (mean 0.92) and the base (0.85) make about 0.78 of it. */
const dye = (c: number[]) => [...c.map((v) => srgb(Math.min(1, v / 0.78))), 255];
const dressed = [0, 0, 0, 0, 0, 0, 0], dressCuts = { crooked: 0, tied: 0, cafe: 0, valance: 0, sheet: 0 };
let ringNow = "A";
/**
 * For part items, who puts goods in the shops and things on the inner sills (rings A and B): the shop rooms as made, with their glass, door and free walls, and the upper
 * windows with their sills and what hangs behind them. Scene coordinates (world minus ORIGIN), y up. Written to work/houses/rooms_for_items.json.
 */
const FOR_ITEMS = { shops: [] as Record<string, unknown>[], windows: [] as Record<string, unknown>[] };
type Inside = { kind: number | null; fixed: Record<string, unknown>[]; backDoor: Record<string, unknown> | null; floor: string; walls: string; ceiling: string; second: boolean };
type ShopRoom = { o: number[]; t: number[]; n: number[]; got: number[]; panes: number[][]; w0?: number; inside?: Inside | null; fr?: FrontRoom | null };
/** A room as made (frame o (x, z), along t, outwards n; got as room() returns it; w0 its front), its finish, the lowest a door's glass in front of it may reach, and the panes in front of it (corners lower left, upper left, upper right, lower right; outward normal): closeFront closes what lies between. */
type FrontRoom = { o: number[]; t: number[]; n: number[]; got: number[]; w0: number; fin: NonNullable<typeof lastFinish>; low: number; panes: { c: number[][]; n: number[] }[] };
let frontsNow: FrontRoom[] = [], lastFront: FrontRoom | null = null;
let ringTrueNow = "A";
let houseNow = "", shopRoomsNow: ShopRoom[] = [], spotsNow: { spot: ShopSpot; ox: number; oz: number }[] = [];
const r3 = (v: number) => Math.round(v * 1000) / 1000;
function dress(out: Mesh, P: (a: number, y: number, w: number) => number[], t: number[], n: number[], half: number, yb: number, yt: number, room: number[] | null, use: number, house: number, floor: number, h: number, hide = !room, push = false) {
  if (use === USE.shop || use === USE.service || use === USE.church || use === USE.lobby || yt - yb < 0.3) return;
  const office = use === USE.office, hotel = use === USE.hotel, hh = fh(house * 0.731 + 0.17), fl = fh(house * 1.7 + floor * 3.3 + 0.41), fine = ringNow === "A";
  let kind: number;
  // one household, one way: offices the same blinds on every floor, flats per floor
  if (office) kind = hh < 0.35 ? DRESS.none : fine && hh < 0.7 ? DRESS.venetian : DRESS.roller;
  else if (hotel) kind = hh < 0.5 ? DRESS.heavy : DRESS.curtainsSheer;
  else kind = fl < 0.14 ? DRESS.none : fl < 0.3 ? DRESS.sheer : fl < 0.55 ? DRESS.roller : fl < 0.66 ? (fine ? DRESS.venetian : DRESS.roller) : fl < 0.84 ? DRESS.curtains : DRESS.curtainsSheer;
  // without a room (or in a bay) only what hangs right behind the glass; where it hides a dark wall, drawn far
  if (!room) kind = kind === DRESS.venetian ? DRESS.venetian : kind === DRESS.none && !hide ? DRESS.none : kind === DRESS.sheer || kind === DRESS.none ? DRESS.sheer : DRESS.roller;
  // a window open at the foot (windows, lift): its lower sash stands where shades and blinds would hang
  if (push && (kind === DRESS.roller || kind === DRESS.venetian || (!room && kind === DRESS.sheer))) kind = room ? DRESS.curtains : DRESS.none;
  // how this household hangs it: blinds crooked, curtains tied back, cafe curtains, a valance, a sheet tacked up
  const cut = fh(house * 8.31 + floor * 1.93 + 0.6), cut2 = fh(house * 2.17 + floor * 5.1 + h * 3.7);
  const drawn = hide ? 0.8 + 0.2 * h : kind === DRESS.heavy ? 0.3 + 0.7 * h : 0.05 + 0.9 * h * h;
  const x = (Math.round(drawn * 1000) | (kind << 16)) >>> 0;
  dressed[kind]++;
  // the stool inside: a board at the foot of the opening, from the glass to the face of the wall inside, its top 2 cm over the bottom of the glass
  const ledge = room && (ringNow === "A" || ringNow === "B") ? 0.115 : 0;
  if (ledge) {
    const sc = [214, 208, 196, 255], sm = M.sash(), a0 = -half - 0.04, a1 = half + 0.04;
    out.quad([P(a0, yb + 0.02, -0.002), P(a0, yb + 0.02, -ledge), P(a1, yb + 0.02, -ledge), P(a1, yb + 0.02, -0.002)], [0, 1, 0], [0, 0, 0, 1, 1, 1, 1, 0], sc, 0, sm);
    out.quad([P(a0, yb - 0.01, -ledge), P(a0, yb + 0.02, -ledge), P(a1, yb + 0.02, -ledge), P(a1, yb - 0.01, -ledge)], [-n[0], 0, -n[2]], [0, 0, 0, 1, 1, 1, 1, 0], sc, 0, sm);
    out.quad([P(a0, yb - 0.01, -0.002), P(a0, yb - 0.01, -ledge), P(a1, yb - 0.01, -ledge), P(a1, yb - 0.01, -0.002)], [0, -1, 0], [0, 0, 0, 1, 1, 1, 1, 0], sc, 0, sm);
  }
  if (ringNow === "A" || ringNow === "B") {
    const c = P(0, (yb + yt) / 2, 0);
    FOR_ITEMS.windows.push({ house: houseNow, ring: ringTrueNow, c: c.map(r3), w: r3(half * 2), sill: r3(yb), top: r3(yt), n: [r3(n[0]), r3(n[2])], ledge: r3(ledge), ledgeTop: r3(yb + 0.02), depth: room ? r3(-0.12 - room[4]) : null,
      dress: DRESS_NAMES[kind], drawn: r3(drawn), hangsAt: DRESS_AT[kind] });
  }
  // now and then a cat on the inner sill, between the glass and the curtains, looking out
  if (room && ledge && half > 0.3 && yt - yb > 0.7 && (kind === DRESS.none || kind === DRESS.curtains || kind === DRESS.heavy) && fh(house * 13.71 + floor * 7.13 + h * 29.3) < 0.0045) {
    const ca = (fh(house * 3.3 + h) - 0.5) * (half - 0.2) * 1.4;
    cat(out, P, ca, yb + 0.02, -0.075, fh(house * 7.7 + floor));
    (FOR_ITEMS.windows[FOR_ITEMS.windows.length - 1] as Record<string, unknown>).cat = [r3(ca - 0.12), r3(ca + 0.12)];
  }
  if (kind === DRESS.none) return;
  const lo = room ? Math.max(room[2] + 0.03, -half - 0.16) : -half + 0.005, hi = room ? Math.min(room[3] - 0.03, half + 0.16) : half - 0.005;
  const bar = (a0: number, a1: number, y0: number, y1: number, w0: number, w1: number, c: number[], m: number) => {
    out.quad([P(a0, y0, w1), P(a0, y1, w1), P(a1, y1, w1), P(a1, y0, w1)], n, [0, 0, 0, 1, 1, 1, 1, 0], c, x, m);
    out.quad([P(a0, y1, w0), P(a0, y1, w1), P(a1, y1, w1), P(a1, y1, w0)], [0, 1, 0], [0, 0, 0, 1, 1, 1, 1, 0], c, x, m);
    out.quad([P(a0, y0, w1), P(a0, y0, w0), P(a1, y0, w0), P(a1, y0, w1)], [0, -1, 0], [0, 0, 0, 1, 1, 1, 1, 0], c, x, m);
  };
  const H = yt - yb;
  if (kind === DRESS.roller) {
    // a roller shade in the opening, 4.5 cm behind the glass: pulled down by `drawn`, a bar at its hem, the roll in its case at the top
    const c = dye(SHADES[Math.floor(fh(house * 3.1 + (office ? 0 : fl * 7)) * SHADES.length)]), yh = Math.max(yb + (ledge ? 0.04 : 0) + 0.03, yt - 0.06 - (H - 0.06) * drawn), a0 = -half + 0.01, a1 = half - 0.01;
    // crooked in some flats: rolled up unevenly, the hem lower on one side
    const sk = !office && cut < 0.3 && yh > yb + 0.08 ? (cut2 - 0.5) * Math.min(0.07, (yh - yb) * 0.5) : 0, yl = yh - sk, yr2 = yh + sk;
    out.quad([P(a0, yl, -0.045), P(a0, yt - 0.03, -0.045), P(a1, yt - 0.03, -0.045), P(a1, yr2, -0.045)], n, [a0 / 0.27, (yt - yl) / 0.27, a0 / 0.27, 0.1, a1 / 0.27, 0.1, a1 / 0.27, (yt - yr2) / 0.27], c, x, M.roller());
    if (sk) { out.quad([P(a0, yl - 0.018, -0.04), P(a0, yl, -0.04), P(a1, yr2, -0.04), P(a1, yr2 - 0.018, -0.04)], n, [0, 0, 0, 1, 1, 1, 1, 0], dye([0.7, 0.7, 0.7]), x, M.metal()); dressCuts.crooked++; }
    else bar(a0, a1, yh - 0.018, yh, -0.055, -0.04, dye([0.7, 0.7, 0.7]), M.metal());
    bar(-half + 0.005, half - 0.005, yt - 0.06, yt - 0.005, -0.08, -0.03, c, M.slat());
    return;
  }
  if (kind === DRESS.venetian) {
    // slats 5 cm wide every 4.5 cm, turned as the household likes, from the head rail down by `drawn`; those drawn up lie stacked under the head
    const c = dye(SLATS[Math.floor(fh(house * 5.3) * SLATS.length)]), tilt = office ? 0.35 : 0.15 + 1.1 * fh(house * 2.9 + fl), cs = Math.cos(tilt) * 0.025, sn = Math.sin(tilt) * 0.025, m = M.slat();
    const top = yt - 0.05, low = Math.max(yb + (ledge ? 0.04 : 0.02), top - (H - 0.08) * drawn), wc = -0.06, nrm = [n[0] * Math.sin(tilt), Math.cos(tilt), n[2] * Math.sin(tilt)], a0 = -half + 0.012, a1 = half - 0.012;
    bar(-half + 0.005, half - 0.005, top, yt - 0.005, -0.09, -0.03, c, m);
    // crooked in some flats: one cord pulled further than the other, the slats sloping more the lower they hang, a few bent or gone
    const slope = !office && cut < 0.35 ? (cut2 - 0.5) * Math.min(0.16, (top - low) * 0.3) : 0, worn = slope !== 0 && cut2 > 0.3;
    if (slope) dressCuts.crooked++;
    let si = 0;
    for (let y = top - 0.03; y > low; y -= 0.045, si++) {
      const f = (top - y) / Math.max(0.05, top - low), dl = -slope * f, dr = slope * f, q = fh(house * 0.37 + si * 1.71 + floor);
      if (worn && q < 0.05) continue;
      const bend = worn && q > 0.95 ? -0.035 : 0;
      out.quad([P(a0, y + sn + dl, wc - cs), P(a0, y - sn + dl, wc + cs), P(a1, y - sn + dr + bend, wc + cs), P(a1, y + sn + dr + bend, wc - cs)], nrm, [0, 0, 0, 1, 1, 1, 1, 0], c, x, m);
    }
    if (drawn < 0.97) bar(a0, a1, top - 0.02 - 0.12 * (1 - drawn), top, -0.085, -0.035, c, m);
    if (slope) out.quad([P(a0, low - 0.02 + slope * -1, -0.035), P(a0, low + slope * -1, -0.035), P(a1, low + slope, -0.035), P(a1, low - 0.02 + slope, -0.035)], n, [0, 0, 0, 1, 1, 1, 1, 0], c, x, m);
    else bar(a0, a1, low - 0.02, low, -0.085, -0.035, c, m);
    return;
  }
  if (kind === DRESS.sheer || kind === DRESS.curtainsSheer) {
    // a sheer over the whole opening, gathered a little, from the rod to under the sill
    const yr = room ? Math.min(yt + 0.1, room[1] - 0.05) : yt - 0.01, y0 = room ? Math.max(yb - 0.08, room[0] + 0.02) : yb + 0.01, w = room ? -0.14 : -0.04;
    pleats(out, P, n, t, room ? lo : -half + 0.01, room ? hi : half - 0.01, y0, yr, w, 0.022, fine ? 0.2 : 0.32 * FOLD, dye([0.86, 0.85, 0.82]), M.sheer(), x, yt);
    if (kind === DRESS.sheer) return;
  }
  // two curtains on a rod above the opening: each from its end of the rod in towards the middle, the further the less they are drawn open; to the floor or the sill
  const heavy = kind === DRESS.heavy, c = dye(DYES[Math.floor(fh(house * 4.7 + fl * 3) * DYES.length)]), m = heavy ? M.heavy() : M.drape();
  const yr = Math.min(yt + 0.14, room![1] - 0.04), toFloor = heavy || fh(house * 6.1 + fl) < 0.6, y0 = toFloor ? room![0] + 0.015 : Math.max(room![0] + 0.02, yb - 0.1);
  const open = 1 - drawn, reach = (hi - lo) / 2, each = Math.min(reach, 0.14 + (reach - 0.14) * drawn);
  const flat = !office && !hotel && !heavy;
  if (flat && cut >= 0.6 && cut < 0.68) {
    // a sheet or a throw tacked over the opening at a few points, sagging between them, hanging to the sill
    const tacks = 3 + Math.floor(cut2 * 2), dropTo = Math.max(yb - 0.05, room![0] + 0.02), m2 = M.drape(), v0 = out.verts, cols = tacks * 2, rows = 3, a0 = -half - 0.06, a1 = half + 0.06;
    for (let j = 0; j <= rows; j++) for (let i = 0; i <= cols; i++) {
      const sa = i / cols, sag = (i % 2) * (0.04 + 0.03 * cut2) * (1 - j / rows), y = yt + 0.04 - sag - ((yt + 0.04 - dropTo) * j) / rows, a = a0 + (a1 - a0) * sa;
      out.vert(P(a, y, -0.035 - 0.012 * (i % 2) - 0.02 * fh(i * 1.3 + j * 7.1 + house)), n, a / 0.27, (yt - y) / 0.27, c, x);
    }
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) { const p = v0 + j * (cols + 1) + i; out.tri(p, p + 1, p + cols + 2, m2); out.tri(p, p + cols + 2, p + cols + 1, m2); }
    dressCuts.sheet++;
    return;
  }
  if (flat && cut >= 0.3 && cut < 0.45 && H > 1) {
    // cafe curtains: the lower half on a rod across the middle of the window, the top left open or with a valance
    const ymid = yb + H * (0.45 + 0.1 * cut2), yl = Math.max(yb - 0.02, room![0] + 0.02);
    bar(-half - 0.03, half + 0.03, ymid + 0.01, ymid + 0.025, -0.07, -0.055, dye([0.5, 0.48, 0.45]), M.metal());
    pleats(out, P, n, t, -half, half, yl, ymid, -0.065, 0.025, fine ? 0.11 : 0.18 * FOLD, c, m, x, yt);
    if (cut2 < 0.5) pleats(out, P, n, t, lo, hi, yt - 0.02, yt + 0.22, -0.2, 0.035, fine ? 0.09 : 0.15 * FOLD, c, m, x, yt);
    dressCuts.cafe++;
    if (process.env.WALL_LOG) { const q = P(0, yb, 1.2); console.log("cafe", (q[0] + ORIGIN[0]).toFixed(1), yb.toFixed(1), (q[2] + ORIGIN[2]).toFixed(1), "n", n[0].toFixed(2), n[2].toFixed(2), "H", H.toFixed(2)); }
    return;
  }
  bar(lo - 0.02, hi + 0.02, yr + 0.01, yr + 0.035, -0.2, -0.175, dye([0.5, 0.48, 0.45]), M.metal());
  if (flat && cut < 0.3 && yr - y0 > 1.3) {
    // tied back: each curtain gathered at a tie a third of the way up, to its side, and flaring below
    const yTie = Math.min(yr - 0.5, Math.max(y0 + 0.5, yb + H * (0.3 + 0.15 * cut2)));
    tied(out, P, n, t, lo, lo + Math.max(each, reach * 0.8), lo + 0.1, y0, yr, yTie, -0.19, fine ? 0.13 : 0.2 * FOLD, c, m, x, yt);
    tied(out, P, n, t, hi, hi - Math.max(each, reach * 0.8), hi - 0.1, y0, yr, yTie, -0.19, fine ? 0.13 : 0.2 * FOLD, c, m, x, yt);
    dressCuts.tied++;
    if (process.env.WALL_LOG) { const q = P(0, yb, 1.2); console.log("tied", (q[0] + ORIGIN[0]).toFixed(1), yb.toFixed(1), (q[2] + ORIGIN[2]).toFixed(1), "n", n[0].toFixed(2), n[2].toFixed(2), "H", H.toFixed(2)); }
  } else {
    pleats(out, P, n, t, lo, lo + each, y0, yr, -0.19, 0.03 + 0.03 * open, fine ? 0.13 : 0.2 * FOLD, c, m, x, yt);
    pleats(out, P, n, t, hi - each, hi, y0, yr, -0.19, 0.03 + 0.03 * open, fine ? 0.13 : 0.2 * FOLD, c, m, x, yt);
  }
  // a valance over it all in some
  if (flat && cut >= 0.45 && cut < 0.6) { pleats(out, P, n, t, lo - 0.03, hi + 0.03, yr - 0.26 - 0.08 * cut2, yr + 0.03, -0.215, 0.04, fine ? 0.08 : 0.14 * FOLD, c, m, x, yt); dressCuts.valance++; }
}

/**
 * A cat sitting on a sill, looking out: a pear of a body, a head with two ears, the tail round its feet. In the frame of a window (a along the wall, w towards the street),
 * at a, standing on y, its middle at depth w. Black, grey tabby, ginger, white, or black with a white front.
 */
const catStats = { cats: 0, tris: 0 };
function cat(out: Mesh, P: (a: number, y: number, w: number) => number[], a: number, y: number, w: number, k: number) {
  const t0 = out.idx.n / 3, m = mat("cat fur", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.95, metal: 0 });
  const coat = [[0.03, 0.028, 0.026], [0.22, 0.2, 0.18], [0.55, 0.28, 0.1], [0.72, 0.71, 0.68], [0.03, 0.028, 0.026]][Math.floor(k * 5)], front = Math.floor(k * 5) === 4 ? [0.72, 0.71, 0.68] : coat;
  const o = P(0, 0, 0), ta = [P(1, 0, 0)[0] - o[0], 0, P(1, 0, 0)[2] - o[2]], na = [P(0, 0, 1)[0] - o[0], 0, P(0, 0, 1)[2] - o[2]];
  /** An ellipsoid round (a, y, w) with radii along a, up and w; `fr` colours what faces the street below its middle. */
  const blob = (ca: number, cy: number, cw: number, ra: number, ry: number, rw: number, nu: number, nv: number, fr: boolean) => {
    const v0 = out.verts;
    for (let j = 0; j <= nv; j++) {
      const th = (j / nv) * Math.PI, sy = -Math.cos(th), r = Math.sin(th);
      for (let i = 0; i <= nu; i++) {
        const ph = (i / nu) * Math.PI * 2, sa = Math.cos(ph) * r, sw = Math.sin(ph) * r;
        const nl = [sa / ra, sy / ry, sw / rw], l = Math.hypot(nl[0], nl[1], nl[2]) || 1, nn = [(ta[0] * nl[0] + na[0] * nl[2]) / l, nl[1] / l, (ta[2] * nl[0] + na[2] * nl[2]) / l];
        const c = fr && sw > 0.35 && sy < 0.3 ? front : coat;
        out.vert(P(ca + sa * ra, cy + sy * ry, cw + sw * rw), nn, i / nu, j / nv, [...c.map((v) => srgb(Math.min(1, v / 0.85))), 255], 0);
      }
    }
    for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) { const p = v0 + j * (nu + 1) + i, q = p + nu + 1; out.tri(p, p + 1, q + 1, m); out.tri(p, q + 1, q, m); }
  };
  blob(a, y + 0.12, w, 0.085, 0.125, 0.075, 10, 6, true);
  blob(a, y + 0.05, w + 0.01, 0.1, 0.05, 0.085, 10, 4, true);
  blob(a, y + 0.275, w + 0.012, 0.055, 0.05, 0.052, 8, 5, true);
  // ears: two small pyramids on the head
  for (const s of [-1, 1]) {
    const b0 = P(a + s * 0.035, y + 0.305, w + 0.022), b1 = P(a + s * 0.012, y + 0.31, w + 0.016), b2 = P(a + s * 0.03, y + 0.305, w - 0.012), tip = P(a + s * 0.034, y + 0.35, w + 0.006), v0 = out.verts;
    const cc = [...coat.map((v) => srgb(Math.min(1, v / 0.85))), 255];
    for (const p of [b0, b1, b2, tip]) out.vert(p, [na[0] * 0.8, 0.6, na[2] * 0.8], 0, 0, cc, 0);
    out.tri(v0, v0 + 1, v0 + 3, m); out.tri(v0 + 1, v0 + 2, v0 + 3, m); out.tri(v0 + 2, v0, v0 + 3, m);
  }
  // the tail: round the front of its feet on the sill
  const v0 = out.verts, segs = 7, sides = 5, cc = [...coat.map((v) => srgb(Math.min(1, v / 0.85))), 255];
  for (let i = 0; i <= segs; i++) {
    const f = i / segs, an = -0.4 + f * 2.4, ca = a + Math.cos(an) * 0.12, cw = w + Math.sin(an) * 0.08, cy = y + 0.015, r = 0.018 * (1 - 0.5 * f);
    for (let j = 0; j <= sides; j++) {
      const ph = (j / sides) * Math.PI * 2, nu = [-Math.sin(an) * Math.cos(ph), Math.sin(ph), Math.cos(an) * Math.cos(ph)], nn = [ta[0] * nu[0] + na[0] * nu[2], nu[1], ta[2] * nu[0] + na[2] * nu[2]], l = Math.hypot(nn[0], nn[1], nn[2]) || 1;
      out.vert(P(ca + nu[0] * r, cy + nu[1] * r, cw + nu[2] * r), nn.map((z) => z / l), f, j / sides, cc, 0);
    }
  }
  for (let i = 0; i < segs; i++) for (let j = 0; j < sides; j++) { const p = v0 + i * (sides + 1) + j, q = p + sides + 1; out.tri(p, q, q + 1, m); out.tri(p, q + 1, p + 1, m); }
  catStats.cats++;
  if (process.env.WALL_LOG) { const q = P(a, y, w + 0.6); console.log("cat", (q[0] + ORIGIN[0]).toFixed(1), y.toFixed(1), (q[2] + ORIGIN[2]).toFixed(1), "n", na[0].toFixed(2), na[2].toFixed(2)); }
  catStats.tris += out.idx.n / 3 - t0;
}

/**
 * A curtain tied back: from its end of the rod (aOut) across to aIn at the rod, gathered to aTie at yTie, flaring below to the floor or sill. Folds deeper where it is
 * gathered. Rows at the rod, above the tie, at the tie and at the foot.
 */
function tied(out: Mesh, P: (a: number, y: number, w: number) => number[], n: number[], t: number[], aOut: number, aIn: number, aTie: number, y0: number, yr: number, yTie: number, w: number, fold: number, c: number[], m: number, x: number, yt: number) {
  const span = Math.abs(aIn - aOut), q = Math.max(2, Math.round(span / (fold / 2))), ys = [y0, yTie - 0.12, yTie, yTie + 0.2, yr], v = out.verts;
  const inner = (y: number) => {
    if (y >= yTie + 0.2) { const f = (y - yTie - 0.2) / Math.max(0.01, yr - yTie - 0.2); return aTie + (aIn - aTie) * Math.sqrt(Math.max(0, Math.min(1, f))); }
    if (y >= yTie) return aTie + (aIn - aTie) * 0.06;
    const f = (yTie - y) / Math.max(0.01, yTie - y0); return aTie + (aIn - aTie) * (0.05 + 0.35 * f);
  };
  for (const y of ys) {
    const ai = inner(y), wide = Math.abs(ai - aOut), deep = Math.min(0.09, 0.03 + (0.06 * (span - wide)) / Math.max(0.01, span));
    for (let i = 0; i <= q; i++) {
      const a = aOut + ((ai - aOut) * i) / q, d = (i % 2 ? 1 : -1) * deep * 0.5, s = i === 0 || i === q ? 0 : i % 2 ? -1 : 1;
      const nn = [n[0] + t[0] * s * 0.6, 0, n[2] + t[2] * s * 0.6], l = Math.hypot(nn[0], nn[2]);
      out.vert(P(a, y, w + d), [nn[0] / l, 0, nn[2] / l], (i * fold) / 2 / 0.27, (yt - y) / 0.27, c, x);
    }
  }
  for (let r2 = 0; r2 + 1 < ys.length; r2++) for (let i = 0; i < q; i++) {
    const p = v + r2 * (q + 1) + i, up = p + q + 1;
    // wound for either side (aIn left or right of aOut)
    if (aIn > aOut) { out.tri(p, up, up + 1, m); out.tri(p, up + 1, p + 1, m); } else { out.tri(p, up + 1, up, m); out.tri(p, p + 1, up + 1, m); }
  }
}

/** A gathered sheet of cloth: folds across it from a0 to a1, `deep` from front to back, `fold` apart, hanging from yr to y0 at depth w. uv in units of the linen picture. */
function pleats(out: Mesh, P: (a: number, y: number, w: number) => number[], n: number[], t: number[], a0: number, a1: number, y0: number, yr: number, w: number, deep: number, fold: number, c: number[], m: number, x: number, yt: number) {
  const q = Math.max(2, Math.round((a1 - a0) / (fold / 2))), v = out.verts;
  let along = 0;
  for (let i = 0; i <= q; i++) {
    const a = a0 + ((a1 - a0) * i) / q, d = (i % 2 ? 1 : -1) * deep * 0.5, s = i === 0 || i === q ? 0 : i % 2 ? -1 : 1;
    if (i) along += Math.hypot((a1 - a0) / q, deep);
    const nn = [n[0] + t[0] * s * 0.6, 0, n[2] + t[2] * s * 0.6], l = Math.hypot(nn[0], nn[2]);
    for (const y of [y0, yr]) out.vert(P(a, y, w + d), [nn[0] / l, 0, nn[2] / l], along / 0.27, (yt - y) / 0.27, c, x);
  }
  for (let i = 0; i < q; i++) { const p = v + i * 2; out.tri(p, p + 1, p + 3, m); out.tri(p, p + 3, p + 2, m); }
}

/** The footprint of a house in the scene's coordinates: is a point inside, and the outer wall nearest to a point (o, along t, outwards n). */
class Foot {
  rings: number[][];
  holes: number[][][];
  ys: number[][];
  constructor(readonly b: Building | null, ox: number, oz: number) {
    const mv = (r: number[]) => r.map((v, k) => v + (k % 2 ? oz - ORIGIN[2] : ox - ORIGIN[0]));
    this.rings = b ? b.parts.map((p) => mv(p.ring)) : []; this.holes = b ? b.parts.map((p) => (p.holes ?? []).map(mv)) : []; this.ys = b ? b.parts.map((p) => [p.y0, p.y1]) : [];
  }
  /** The parts of the house a point stands in. */
  parts(x: number, z: number) { const r: number[] = []; this.rings.forEach((g, i) => { if (inRing(g, x, z) && !this.holes[i].some((h) => inRing(h, x, z))) r.push(i); }); return r; }
  inside(x: number, z: number) { return this.rings.some((r, i) => inRing(r, x, z) && !this.holes[i].some((h) => inRing(h, x, z))); }
  /** Inside, or in a crack between two parts of the house up to 3 cm wide (their shared walls do not meet exactly): inside 3 cm to both sides along x or along z. */
  solid(x: number, z: number, d = 0.03) { return this.inside(x, z) || (this.inside(x - d, z) && this.inside(x + d, z)) || (this.inside(x, z - d) && this.inside(x, z + d)); }
  /** The kind of the outline's edge nearest to (x, z): street, side, rear or party (the tiles' edges of each part, in the order of the rings). */
  kindAt(x: number, z: number) {
    const k = this.nearest(x, z).k;
    let i = 0;
    // nearest's edge k runs from the corner before k to corner k; the tiles' edge e from corner e to e + 1
    for (const p of this.b?.parts ?? []) { const n = p.ring.length / 2; if (k < i + n) return p.edges?.[(k - i - 1 + n) % n]?.k ?? ""; i += n; }
    return "";
  }
  /** `want`: no edge that faces away from it (by more than 110 degrees), for a pane that faces that way; an edge between two parts of the house, inside on both sides, is turned.
   * `square`: nor one more than 60 degrees off it that the point stands in front of (a shop's pane at the corner, out beyond the other front's line, is not that front's; the
   * side panes of its door's recess stand behind it) */
  nearest(x: number, z: number, skip = -1, want?: number[], square = false): Edge {
    let best = Infinity, e: Edge = { o: [x, z], t: [1, 0, 0], n: [0, 0, -1], k: -1 }, k = 0;
    for (const r of this.rings) for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2, k++) {
      const ax = r[j], az = r[j + 1], dx = r[i] - ax, dz = r[i + 1] - az, l = Math.hypot(dx, dz);
      if (l < 0.3 || k === skip) continue;
      const s = Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / (l * l))), d = Math.hypot(ax + dx * s - x, az + dz * s - z);
      if (d < best) {
        const tx = dx / l, tz = dz / l, mx = ax + dx / 2, mz = az + dz / 2;
        // outwards: the side of the edge that is not inside
        let out = this.inside(mx + tz * 0.05, mz - tx * 0.05) ? -1 : 1;
        if (want) {
          const along = (o: number) => tz * o * want[0] - tx * o * want[2];
          if (along(out) < -0.34 && this.inside(mx - tz * 0.05, mz + tx * 0.05) && this.inside(mx + tz * 0.05, mz - tx * 0.05)) out = -out;
          if (along(out) < -0.34) continue;
          if (square && along(out) < 0.5 && (x - ax) * tz * out - (z - az) * tx * out > 0.1) continue;
        }
        best = d;
        e = { o: [ax, az], t: [tx, 0, tz], n: [tz * out, 0, -tx * out], k };
      }
    }
    if (want && e.k < 0) return square ? this.nearest(x, z, skip, want) : this.nearest(x, z, skip);
    return e;
  }
  /** How far one can go from (x, z) along -n before leaving the house (from where one first is inside), at most `most`. */
  reach(x: number, z: number, n: number[], most: number) {
    let was = false;
    for (let s = 0.1; s <= most; s += 0.2) { const q = this.inside(x - n[0] * s, z - n[2] * s); if (q) was = true; else if (was) return s - 0.15; }
    return most;
  }
}

// ------------------------------------------------------------------------------------------------ the insides of shops

/** Pictures for the insides of shops (houses_rooms_tex.py): metres per picture across and down, and a clear coat for what is polished. */
const ROOM_TEX: Record<string, { size: number[]; coat: number; tint?: boolean }> = {
  in_checker: { size: [1.2, 1.2], coat: 0.5 }, in_hex: { size: [0.5, 0.51962], coat: 0.15 }, in_vct: { size: [1.2, 1.2], coat: 0.35, tint: true }, in_oak: { size: [1.83, 1.83], coat: 0.35, tint: true },
  in_terrazzo: { size: [0.8, 0.8], coat: 0.6 }, in_concrete: { size: [2, 2], coat: 0.3 }, in_subway: { size: [0.6, 0.6], coat: 0, tint: true }, in_plaster: { size: [3.2, 3.2], coat: 0, tint: true },
  in_brick: { size: [1, 1], coat: 0 }, in_bead: { size: [1.83, 1.83], coat: 0.2, tint: true }, in_beadp: { size: [1.83, 1.83], coat: 0, tint: true }, in_tin: { size: [0.61, 0.61], coat: 0, tint: true },
  in_marble: { size: [1, 1], coat: 0.6 },
};
const RM = (name: string) => mat(name, { family: "pbr", color: pic(`${name}_c.webp`), detail: pic(`${name}_d.png`), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 1, p: [0, ROOM_TEX[name].coat, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] });
const IM = {
  paint: () => mat("shop paint", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.5, metal: 0 }),
  gloss: () => mat("shop gloss paint", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.25, metal: 0, p: [0, 0.4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  steel: () => mat("stainless steel", { family: "pbr", base: [0.68, 0.67, 0.65], rough: 0.3, metal: 1 }),
  brass: () => mat("brass", { family: "pbr", base: [0.82, 0.62, 0.35], rough: 0.25, metal: 1 }),
  laminate: () => mat("laminate top", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.35, metal: 0, p: [0, 0.2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  granite: () => mat("black granite top", { family: "pbr", base: [0.04, 0.04, 0.04], rough: 0.15, metal: 0, p: [0, 0.8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
};
/** By kind of shop (SHOP_KIND_NAMES): the floors it may have, its wainscots, how likely bare brick is, its paints (linear) and its counter. */
const SHOP_LOOK: { floors: string[]; wains: (string | null)[]; brick: number; paints: number[][]; counter: string | null }[] = [
  { floors: ["in_vct", "in_vct", "in_oak", "in_terrazzo", "in_concrete"], wains: [null, null, "in_beadp"], brick: 0.1, paints: [[0.78, 0.76, 0.7], [0.72, 0.74, 0.7], [0.8, 0.8, 0.78]], counter: "front" },
  { floors: ["in_oak", "in_oak", "in_concrete", "in_terrazzo"], wains: [null, null, "in_beadp"], brick: 0.3, paints: [[0.8, 0.8, 0.78], [0.74, 0.7, 0.64], [0.3, 0.33, 0.3], [0.62, 0.6, 0.56]], counter: "front" },
  { floors: ["in_hex", "in_hex", "in_checker", "in_oak", "in_terrazzo", "in_concrete"], wains: ["in_subway", "in_subway", "in_bead", "in_beadp", null], brick: 0.35, paints: [[0.78, 0.74, 0.64], [0.2, 0.3, 0.24], [0.66, 0.7, 0.66], [0.8, 0.79, 0.75], [0.6, 0.42, 0.28]], counter: "cafe" },
  { floors: ["in_hex", "in_checker", "in_oak", "in_oak", "in_terrazzo"], wains: ["in_subway", "in_bead", null, null], brick: 0.4, paints: [[0.42, 0.12, 0.1], [0.74, 0.68, 0.56], [0.22, 0.3, 0.26], [0.78, 0.74, 0.66]], counter: "back" },
  { floors: ["in_vct", "in_terrazzo", "in_checker"], wains: ["in_subway", null], brick: 0.05, paints: [[0.7, 0.78, 0.8], [0.8, 0.8, 0.76], [0.78, 0.74, 0.56]], counter: "fold" },
  { floors: ["in_checker", "in_checker", "in_hex", "in_vct"], wains: ["in_subway", "in_subway", "in_beadp"], brick: 0.15, paints: [[0.8, 0.8, 0.78], [0.3, 0.42, 0.4], [0.66, 0.7, 0.72]], counter: "desk" },
  { floors: ["in_concrete", "in_concrete", "in_oak"], wains: [null], brick: 0.15, paints: [[0.82, 0.82, 0.8]], counter: "desk" },
  { floors: ["in_vct", "in_vct", "in_checker", "in_terrazzo"], wains: [null, "in_beadp", "in_subway"], brick: 0.05, paints: [[0.8, 0.8, 0.76], [0.74, 0.78, 0.72], [0.78, 0.72, 0.6]], counter: "front" },
  { floors: ["in_oak", "in_oak", "in_hex", "in_checker", "in_concrete"], wains: ["in_bead", null, null], brick: 0.5, paints: [[0.1, 0.14, 0.12], [0.3, 0.06, 0.06], [0.06, 0.06, 0.07], [0.46, 0.36, 0.26]], counter: "bar" },
  { floors: ["in_oak", "in_oak", "in_vct", "in_concrete"], wains: [null, "in_bead"], brick: 0.25, paints: [[0.72, 0.66, 0.54], [0.3, 0.36, 0.3], [0.78, 0.76, 0.7]], counter: "front" },
  { floors: ["in_concrete", "in_oak", "in_vct"], wains: [null], brick: 0.2, paints: [[0.8, 0.8, 0.78], [0.74, 0.72, 0.68]], counter: null },
];
const VCT_TINTS = [[1, 1, 1], [0.96, 0.92, 0.82], [0.86, 0.9, 0.84], [0.84, 0.88, 0.94], [0.9, 0.86, 0.86]], OAK_TINTS = [[1, 1, 1], [1, 1, 1], [0.78, 0.68, 0.6], [0.62, 0.52, 0.46]];
const DOOR_PAINT = [[0.06, 0.14, 0.09], [0.04, 0.04, 0.04], [0.28, 0.05, 0.04], [0.78, 0.78, 0.74], [0.38, 0.4, 0.4], [0.12, 0.2, 0.32]];
const COUNTER_FRONT = ["in_bead", "in_beadp", "in_subway", "paint", "in_bead"];
let lastInside: Inside | null = null;
/** Over a bar's counter (shopInside), where its pendants hang (lamps): across at a, from wA to wB. */
let barLineNow: { a: number; wA: number; wB: number } | null = null;
/** The floor and wall finish of the room made last (material, picture for planar uv or null, tint): what closes the space between it and its panes (closeFront) is made of. */
let lastFinish: { floor: [number, string | null, number[]]; wall: [number, string | null, number[]] } | null = null;
const insideCount = { rooms: 0, counters: 0, doors: 0, second: 0, tris: 0 }, insideFloors: Record<string, number> = {};
/** The shop front nearest to a point (scene coordinates, within 3 m), with the world-to-scene shift of its tile. */
function spotNear(x: number, z: number) {
  let best: (typeof spotsNow)[number] | null = null, bd = 3;
  for (const q of spotsNow) { const u = (q.spot.u0 + q.spot.u1) / 2, d = Math.hypot(q.spot.F.x(u, 0) + q.ox - ORIGIN[0] - x, q.spot.F.z(u, 0) + q.oz - ORIGIN[2] - z); if (d < bd) { bd = d; best = q; } }
  return best;
}
/**
 * The inside of a shop's room (frame P: along t, outwards n; a0..a1 across, w0 behind the glass to w1 at the back, floor y0, ceiling y1): a floor of tiles, boards, terrazzo or
 * concrete by the kind of shop; walls painted over plaster, with a wainscot of tiles or beadboard and a rail, or bare brick; a pressed tin ceiling in old houses; skirting and a
 * crown strip; a door in the back wall in line with the street door; and a counter where the kind of shop has one (listed for items, who keep 0.9 m in front of it clear).
 * Where a corner shop's second room overlaps the first (one per frontage), it gets walls only.
 */
function shopInside(out: Mesh, P: (a: number, y: number, w: number) => number[], t: number[], n: number[], a0: number, a1: number, w0: number, w1: number, y0: number, y1: number, k: Look): Inside {
  const tri0 = out.idx.n, r = (q: number) => fh(k.key * 0.613 + q * 7.31), pick = <T,>(xs: T[], q: number) => xs[Math.floor(r(q) * xs.length) % xs.length];
  const fr = P((a0 + a1) / 2, 0, w0), sp = spotNear(fr[0], fr[2]), kind = sp ? sp.spot.kind : null, L = SHOP_LOOK[kind ?? 0] ?? SHOP_LOOK[0];
  const W = a1 - a0, D = w0 - w1, nt = [-t[0], 0, -t[2]], nn = [-n[0], 0, -n[2]];
  // a corner shop's second room: its middle inside a room this house has already made
  const C2 = P((a0 + a1) / 2, 0, (w0 + w1) / 2), second = shopRoomsNow.some((q) => {
    const [, , b0, b1, wb] = q.got, wa = q.w0 ?? -0.12, d = [C2[0] - q.o[0], C2[2] - q.o[2]], a = d[0] * q.t[0] + d[1] * q.t[2], w = d[0] * q.n[0] + d[1] * q.n[2];
    return a > b0 - 0.3 && a < b1 + 0.3 && w < wa + 0.3 && w > wb - 0.3;
  });
  /** One face in the room's frame: the corners as (a, y, w), facing nrm, uv planar in metres over the picture's size. */
  const face = (cs: number[][], nrm: number[], m: number, name: string | null, col: number[], plane: "aw" | "ay" | "wy") => {
    const sz = name ? ROOM_TEX[name].size : [1, 1], uv: number[] = [];
    for (const c of cs) { const u = plane === "ay" ? c[0] : c[2], v = plane === "aw" ? c[2] : y0 - c[1]; uv.push(plane === "aw" ? c[0] / sz[0] : u / sz[0], v / sz[1]); }
    out.quad(cs.map((c) => P(c[0], c[1], c[2])), nrm, uv, col, 0, m);
  };
  const box = (ba0: number, ba1: number, by0: number, by1: number, bw0: number, bw1: number, m: number, name: string | null, col: number[], skip = "") => {
    // bw0 the nearer the street (larger w)
    if (!skip.includes("t")) face([[ba0, by1, bw1], [ba1, by1, bw1], [ba1, by1, bw0], [ba0, by1, bw0]], [0, 1, 0], m, name, col, "aw");
    if (!skip.includes("f")) face([[ba0, by0, bw0], [ba1, by0, bw0], [ba1, by1, bw0], [ba0, by1, bw0]], n, m, name, col, "ay");
    if (!skip.includes("b")) face([[ba0, by0, bw1], [ba1, by0, bw1], [ba1, by1, bw1], [ba0, by1, bw1]], nn, m, name, col, "ay");
    if (!skip.includes("l")) face([[ba0, by0, bw0], [ba0, by0, bw1], [ba0, by1, bw1], [ba0, by1, bw0]], nt, m, name, col, "wy");
    if (!skip.includes("r")) face([[ba1, by0, bw0], [ba1, by0, bw1], [ba1, by1, bw1], [ba1, by1, bw0]], t, m, name, col, "wy");
    if (skip.includes("u")) return;
    face([[ba0, by0, bw1], [ba1, by0, bw1], [ba1, by0, bw0], [ba0, by0, bw0]], [0, -1, 0], m, name, col, "aw");
  };
  const tint = (c: number[]) => [...c.map((v) => srgb(Math.min(1, v))), 255], white = [255, 255, 255, 255];
  // the floor
  const floor = pick(L.floors, 1), ftint = floor === "in_vct" ? pick(VCT_TINTS, 2) : floor === "in_oak" ? pick(OAK_TINTS, 2) : [1, 1, 1];
  insideFloors[floor] = (insideFloors[floor] ?? 0) + 1;
  face([[a0, y0, w0], [a1, y0, w0], [a1, y0, w1], [a0, y0, w1]], [0, 1, 0], RM(floor), floor, tint(ftint), "aw");
  lastFinish = { floor: [RM(floor), floor, tint(ftint)], wall: [RM("in_plaster"), "in_plaster", tint(pick(L.paints, 5))] };
  // the ceiling: pressed tin in two of three old shops, painted
  const tin = r(3) < 0.62, ctint = kind === 8 && r(4) < 0.5 ? [0.24, 0.08, 0.06] : r(4) < 0.7 ? [0.86, 0.85, 0.8] : [0.8, 0.76, 0.66];
  face([[a0, y1, w1], [a1, y1, w1], [a1, y1, w0], [a0, y1, w0]], [0, -1, 0], RM(tin ? "in_tin" : "in_plaster"), tin ? "in_tin" : "in_plaster", tint(ctint), "aw");
  // the walls: back, left, right; one of them may be bare brick, the others painted with or without a wainscot
  const paint = pick(L.paints, 5), wain = pick(L.wains, 6), wtint = wain === "in_subway" ? pick([[1, 1, 1], [1, 1, 1], [0.32, 0.5, 0.4], [0.06, 0.06, 0.06], [0.7, 0.8, 0.86]], 7) : wain === "in_beadp" ? pick([[0.86, 0.85, 0.8], [0.22, 0.32, 0.26], [0.7, 0.74, 0.7]], 7) : [1, 1, 1];
  const brickWall = r(8) < L.brick ? Math.floor(r(9) * 3) : -1, wh = Math.min(1.25, (y1 - y0) * 0.36), rail = tint(wain === "in_bead" ? [0.5, 0.36, 0.22] : wain === "in_subway" ? wtint.map((v) => v * 0.9) : wtint.map((v) => v * 0.96));
  const walls: [number[][], number[], "ay" | "wy"][] = [
    [[[a0, 0, w1], [a1, 0, w1]], n, "ay"], [[[a0, 0, w0], [a0, 0, w1]], t, "wy"], [[[a1, 0, w1], [a1, 0, w0]], nt, "wy"],
  ];
  walls.forEach(([[p, q], nrm, plane], i) => {
    const quad = (ya: number, yb: number, m: number, name: string | null, col: number[]) => face([[p[0], ya, p[2]], [q[0], ya, q[2]], [q[0], yb, q[2]], [p[0], yb, p[2]]], nrm, m, name, col, plane);
    if (i === brickWall) { quad(y0, y1, RM("in_brick"), "in_brick", white); return; }
    if (wain) {
      quad(y0, y0 + wh, RM(wain), wain, tint(wtint));
      quad(y0 + wh, y1, RM("in_plaster"), "in_plaster", tint(paint));
    } else quad(y0, y1, RM("in_plaster"), "in_plaster", tint(paint));
  });
  // skirting, the rail over a wainscot and a crown strip under the ceiling, round the three walls
  const trimc = tint(wain === "in_bead" || paint[0] < 0.35 ? [0.32, 0.22, 0.14] : paint.map((v) => v * 0.92)), crown = tint(ctint.map((v) => v * 0.97));
  const strips: [number, number, number, number[], number][] = [[y0, y0 + 0.12, 0.015, trimc, IM.gloss()], [y1 - 0.09, y1, 0.05, crown, IM.paint()]];
  if (wain) strips.push([y0 + wh - 0.01, y0 + wh + 0.045, 0.03, rail, IM.gloss()]);
  for (const [ya, yb, d, col, m] of strips) {
    if (brickWall !== 0) box(a0, a1, ya, yb, w1 + d, w1, m, null, col, "bu");
    if (brickWall !== 1) box(a0, a0 + d, ya, yb, w0, w1 + d, m, null, col, "lfu");
    if (brickWall !== 2) box(a1 - d, a1, ya, yb, w0, w1 + d, m, null, col, "rfu");
  }
  // where the street door is, across: the back door goes in line with it, the counter to the other side
  let da = (a0 + a1) / 2 + (r(10) - 0.5) * W * 0.4;
  if (sp && sp.spot.door > 0) { const q = [sp.spot.F.x(sp.spot.door, 0) + sp.ox - ORIGIN[0], sp.spot.F.z(sp.spot.door, 0) + sp.oz - ORIGIN[2]], o = P(0, 0, 0); da = (q[0] - o[0]) * t[0] + (q[1] - o[2]) * t[2]; }
  const dw = 0.86, dh = Math.min(2.05, y1 - y0 - 0.25);
  da = Math.min(a1 - dw / 2 - 0.25, Math.max(a0 + dw / 2 + 0.25, da));
  const inside: Inside = { kind, fixed: [], backDoor: null, floor, walls: brickWall >= 0 ? `brick ${["back", "left", "right"][brickWall]}, ${wain ?? "plain"}` : wain ?? "plain", ceiling: tin ? "pressed tin" : "plaster", second };
  let doorSpan: number[] | null = null, ctrInfo: FitCtx["ctr"] = null;
  barLineNow = null;
  if (!second && W > dw + 0.6 && D > 2.5) {
    // the door at the back: a leaf with two raised panels, its casing, a knob and a kick plate
    const dc = tint(pick(DOOR_PAINT, 11)), cas = 0.07, l0 = da - dw / 2, l1 = da + dw / 2;
    box(l0 - cas, l1 + cas, y0, y0 + dh + cas, w1 + 0.022, w1, IM.gloss(), null, trimc, "bu");
    box(l0, l1, y0, y0 + dh, w1 + 0.03, w1 + 0.022, IM.gloss(), null, dc, "bu");
    for (const [pa, pb] of [[y0 + 0.95, y0 + dh - 0.12], [y0 + 0.14, y0 + 0.78]]) box(l0 + 0.12, l1 - 0.12, pa, pb, w1 + 0.038, w1 + 0.03, IM.gloss(), null, dc, "bu");
    box(l0 + 0.02, l1 - 0.02, y0 + 0.01, y0 + 0.22, w1 + 0.032, w1 + 0.03, IM.steel(), null, white, "bu");
    const ka = da < (a0 + a1) / 2 ? l1 - 0.07 : l0 + 0.07;
    box(ka - 0.025, ka + 0.025, y0 + 0.93, y0 + 0.98, w1 + 0.09, w1 + 0.03, IM.brass(), null, white, "b");
    const g = P(da, 0, w1);
    inside.backDoor = { centre: [r3(g[0]), r3(g[2])], width: r3(dw + 2 * cas), height: r3(dh), keepClear: 0.9 };
    doorSpan = [l0 - cas, l1 + cas];
    insideCount.doors++;
  }
  // the counter: along the side away from the street door, by kind
  const kindC = second ? null : L.counter, cd = kindC === "desk" ? 0.55 : kindC === "fold" ? 0.7 : 0.64;
  if (kindC && W >= 2.6 && D >= 3.5) {
    // a bar's counter stands out from the wall where the room is wide enough: a back bar (tradeFit) and an aisle behind it, 1.35 m
    const bb = kindC === "bar" && W >= 3.4 ? 1.35 : 0, right = da < (a0 + a1) / 2, ca0 = right ? a1 - bb - cd : a0 + bb, ca1 = right ? a1 - bb : a0 + bb + cd, ws = bb > 0 ? "" : right ? "r" : "l";
    const span: Record<string, number[]> = {
      front: [w0 - 1.0, w0 - 1.0 - Math.min(2.2, D * 0.3)], desk: [w0 - 1.2, w0 - 1.2 - Math.min(1.4, D * 0.22)], cafe: [w0 - 1.4, w0 - 1.4 - Math.min(4.2, D * 0.5)],
      bar: [w0 - 1.8, Math.max(w1 + 1.0, w0 - 1.8 - 9)], back: [w1 + 0.9 + Math.min(3.2, D * 0.35), w1 + 0.9], fold: [w1 + 0.9 + Math.min(3, D * 0.4), w1 + 0.9],
    };
    const [cw0, cw1] = span[kindC], ch = kindC === "bar" ? 1.07 : kindC === "fold" ? 0.9 : kindC === "desk" ? 0.98 : 1.0;
    if (cw0 - cw1 >= 0.9 && cw1 > w1 + 0.3) {
      const front = kindC === "fold" ? "paint" : pick(COUNTER_FRONT, 12), top = kindC === "bar" ? pick(["in_oak", "in_oak", "in_marble", "granite"], 13) : kindC === "fold" ? "laminate" : pick(["in_marble", "in_oak", "granite", "laminate", "steel"], 13);
      const fm = front === "paint" ? IM.gloss() : RM(front), fcol = front === "paint" ? tint(pick(DOOR_PAINT, 14)) : front === "in_beadp" ? tint(pick([[0.86, 0.85, 0.8], [0.22, 0.32, 0.26], [0.12, 0.12, 0.12]], 14)) : front === "in_subway" ? tint(wtint) : white;
      const tm = top === "granite" ? IM.granite() : top === "laminate" ? IM.laminate() : top === "steel" ? IM.steel() : RM(top), tcol = top === "laminate" ? tint(pick([[0.8, 0.8, 0.76], [0.5, 0.12, 0.1], [0.3, 0.3, 0.3]], 15)) : white;
      // body (a kick recessed 7 cm at the foot on the customer's side), then the top overhanging 3 cm
      const inner = right ? ca0 : ca1, s = right ? 1 : -1;
      box(right ? ca0 + 0.07 : ca0, right ? ca1 : ca1 - 0.07, y0, y0 + 0.1, cw0, cw1, IM.paint(), null, tint([0.06, 0.06, 0.06]), "tu" + ws);
      box(ca0, ca1, y0 + 0.1, y0 + ch - 0.04, cw0, cw1, fm, front === "paint" ? null : front, fcol, "tu" + ws);
      box(right ? inner - 0.03 : ca0 - (bb ? 0.03 : 0), right ? ca1 + (bb ? 0.03 : 0) : inner + 0.03, y0 + ch - 0.04, y0 + ch, cw0 + 0.03, cw1 - 0.03, tm, tm === IM.granite() || tm === IM.laminate() || tm === IM.steel() ? null : top, tcol, ws);
      if (kindC === "bar") box(right ? inner - 0.22 : inner + 0.18, right ? inner - 0.18 : inner + 0.22, y0 + 0.2, y0 + 0.24, cw0, cw1, IM.brass(), null, white, "");
      const c = P((ca0 + ca1) / 2, 0, (cw0 + cw1) / 2);
      inside.fixed.push({ what: kindC === "bar" ? "bar counter" : kindC === "fold" ? "folding counter" : kindC === "desk" ? "desk" : "counter", centre: [r3(c[0]), r3(c[2])], along: [r3(n[0]), r3(n[2])], width: r3(cw0 - cw1), depth: r3(cd + 0.03), height: r3(ch), customerSide: [r3(-s * t[0]), r3(-s * t[2])] });
      insideCount.counters++;
      ctrInfo = { right, a0: ca0, a1: ca1, w0: cw0, w1: cw1, bb };
      if (kindC === "bar") barLineNow = { a: (ca0 + ca1) / 2, wA: cw0 - 0.3, wB: cw1 + 0.3 };
    }
  }
  if (!second && (kind === 4 || kind === 8 || kind === 9)) tradeFit({ out, P, t, n, a0, a1, w0, w1, y0, y1, kind, key: k.key, ctr: ctrInfo, door: doorSpan, fixed: inside.fixed });
  insideCount.rooms++; if (second) insideCount.second++;
  insideCount.tris += (out.idx.n - tri0) / 3;
  return inside;
}

/**
 * A room behind a wall: the wall's frame (a point o on it, along t, outwards n), from a0 to a1 along it, from depth w0 inwards as deep as look says. It never leaves the outline of its
 * house: points every 5 cm along every side (and every 2 cm on it), on it and 8 cm further out (the thickness of a wall), are tested against the footprint; it gets shallower first
 * (down to 0.6 m), then narrower, down to the panes it is for (p0..p1 along t). Nor does it stand out of the top of a lower part of the house it reaches into (a bay, a back
 * wing): its ceiling comes down to 12 cm under the lowest roof over it, as long as that is above the top of its window (win: bottom and top of the panes). Returns the floor and
 * ceiling it got, or null when nothing fits: then whoever asked puts a dark wall behind the pane instead.
 */
/**
 * Whether shop room q stands right behind the panes p0..p1 (along t from o, a point of the wall as x, z; n outwards; w0 where the front of a room for them would be): right behind
 * them all along them (within the room's width, in front of its back wall), not only at a corner (that room stands behind other panes), and not with the panes deep inside it (a
 * pane that stands in that room, whose front is further out, has nothing of it before it).
 */
function behindRoom(q: ShopRoom, o: number[], t: number[], n: number[], p0: number, p1: number, w0: number) {
  const qf = q.w0 ?? -0.12, at = (p: number[]) => [(p[0] - q.o[0]) * q.t[0] + (p[2] - q.o[2]) * q.t[2], (p[0] - q.o[0]) * q.n[0] + (p[2] - q.o[2]) * q.n[2]];
  for (let i = 0; i <= 4; i++) {
    const a = p0 + ((p1 - p0) * i) / 4, p = [o[0] + t[0] * a + n[0] * (w0 - 0.15), 0, o[1] + t[2] * a + n[2] * (w0 - 0.15)], [qa, qw] = at(p);
    if (qa < q.got[2] - 0.05 || qa > q.got[3] + 0.05 || qw < q.got[4] + 0.05) return false;
    if (qw > qf) continue;
    const [ua, uw] = at([p[0] + n[0] * 0.45, 0, p[2] + n[2] * 0.45]);
    if (ua > q.got[2] && ua < q.got[3] && uw > q.got[4] && uw < qf) return false;
  }
  return true;
}
function room(out: Mesh, foot: Foot, o: number[], t: number[], n: number[], a0: number, a1: number, w0: number, k: Look, probe: number[][] | null, p0 = a0, p1 = a1, win = [k.y0 + 0.3, k.y1 - 0.3]): number[] | null {
  lastFinish = null; lastFront = null;
  // returns floor, ceiling, from and to along the wall, and the depth of the back wall
  const P = (a: number, y: number, w: number) => [o[0] + t[0] * a + n[0] * w, y, o[1] + t[2] * a + n[2] * w];
  const fits = (b0: number, b1: number, wb: number, step: number, ...insets: number[]) => {
    const am = (b0 + b1) / 2, na = Math.max(2, Math.ceil((b1 - b0) / step)), nw = Math.max(2, Math.ceil((w0 - wb) / step));
    // an inset > 0 moves the test point into the room, < 0 out of it: sideways on the sides, backwards on the back; the front side (w0) stands behind the pane, and is only tested a
    // hair inside the room
    const test = (a: number, w: number) => insets.every((i) => { const q = P(a + Math.sign(am - a) * i, 0, w === w0 ? w - 0.002 : w === wb ? w + i : w); return foot.solid(q[0], q[2]); });
    for (let i = 0; i <= na; i++) { const a = b0 + ((b1 - b0) * i) / na; if (!test(a, w0) || !test(a, wb)) return false; }
    for (let i = 1; i < nw; i++) { const w = w0 + ((wb - w0) * i) / nw; if (!test(b0, w) || !test(b1, w)) return false; }
    return true;
  };
  /** Floor and ceiling the room can have over b0..b1 to depth wb: under the lowest top (12 cm under it, or 3 cm over the window's head and 2 cm under the top where the window
   * reaches that high) and over the highest base of the parts any of it stands in. */
  const span = (b0: number, b1: number, wb: number) => {
    let lo = k.y0, hi = k.y1;
    const na = Math.max(2, Math.ceil((b1 - b0) / 0.25)), nw = Math.max(2, Math.ceil((w0 - wb) / 0.25));
    for (let i = 0; i <= na; i++) for (let j = 0; j <= nw; j++) {
      const q = P(b0 + 0.01 + ((b1 - b0 - 0.02) * i) / na, 0, w0 - 0.01 + ((wb - w0 + 0.02) * j) / nw);
      for (const p of foot.parts(q[0], q[2])) { hi = Math.min(hi, Math.max(foot.ys[p][1] - 0.12, Math.min(win[1] + 0.03, foot.ys[p][1] - 0.02))); lo = Math.max(lo, foot.ys[p][0]); }
    }
    return [lo, hi];
  };
  const depths: number[] = [];
  for (let d = k.depth; d > 0.6 + 1e-6; d -= 0.3) depths.push(d);
  depths.push(0.6);
  let depth = 0, y0 = k.y0, y1 = k.y1;
  out: for (const s of [1, 0.75, 0.5, 0.3, 0]) {
    const b0 = a0 + (p0 - 0.05 - a0) * (1 - s), b1 = a1 + (p1 + 0.05 - a1) * (1 - s);
    if (s < 1 && b1 - b0 > a1 - a0 - 0.05) continue;
    for (const d of depths) {
      if (!fits(b0, b1, w0 - d, 0.05, 0.002, -0.04, -0.08) || !fits(b0, b1, w0 - d, 0.02, 0.001)) continue;
      // a shop's room stops short of the shop rooms the house has already made (from another frontage); one that overlaps them even at its shallowest is a corner shop's second
      if (k.use === USE.shop && d > 0.6 + 1e-6 && shopRoomsNow.some((q) => overlaps(rectOf(o, t, n, b0, b1, w0, w0 - d), rectOf([q.o[0], q.o[2]], q.t, q.n, q.got[2], q.got[3], q.w0 ?? -0.12, q.got[4])))) continue;
      const [lo, hi] = span(b0, b1, w0 - d);
      if (hi < win[1] + 0.02 || lo > win[0] - 0.01 || hi - lo < 1.8) continue;
      // nor into the recess of a front door beside it, where its floor would lie over the landing
      if (inRecess(rectOf(o, t, n, b0, b1, w0, w0 - d), lo, hi)) continue;
      depth = d; a0 = b0; a1 = b1; y0 = lo; y1 = hi;
      break out;
    }
  }
  if (!depth) { if (process.env.RECESS_LOG && inRecess(rectOf(o, t, n, a0, a1, w0, w0 - 0.6), k.y0, k.y1)) { const q = P((a0 + a1) / 2, k.y0, w0); console.log("room given up for a recess", (q[0] + ORIGIN[0]).toFixed(1), k.y0.toFixed(1), (q[2] + ORIGIN[2]).toFixed(1), "n", n[0].toFixed(2), n[2].toFixed(2), "use", k.use, "w0", w0, "a", a0.toFixed(2), a1.toFixed(2)); } return null; }
  // a shop's pane (a door's glass, a sidelight) whose room would stand in a shop room already made: that room is behind it, nothing is made. Behind it means right behind the
  // panes, all along them (within the room's width, in front of its back wall), not only at a corner (that room stands behind other panes), and not with the pane deep
  // inside it (a pane that stands in that room, whose front is further out, has nothing of it before it)
  const cover = k.use === USE.shop ? shopRoomsNow.find((q) => overlaps(rectOf(o, t, n, a0, a1, w0, w0 - depth), rectOf([q.o[0], q.o[2]], q.t, q.n, q.got[2], q.got[3], q.w0 ?? -0.12, q.got[4])) && behindRoom(q, o, t, n, p0, p1, w0)) : undefined;
  coveredNow = !!cover; coverNow = cover ?? null;
  if (coveredNow) { roomsCovered++; lastInside = null; lastFront = cover!.fr ?? null; return [y0, y1, a0, a1, w0 - depth]; }
  roomsMade++;
  if (y1 < k.y1 - 0.01) roomsLowered++;
  const w1 = w0 - depth;
  const pc = [...k.paint.map((v) => srgb(v / 0.85)), 255], fc = [...k.floor.map((v) => srgb(v / 0.85)), 255], cc = [245, 244, 240, 255];
  // the count that has to stay at nothing: a finer test than the one above, nearer to the walls, and no part under the room lower than its ceiling
  if (probe) {
    const [lo, hi] = span(a0, a1, w1);
    if (!fits(a0, a1, w1, 0.01, 0.0005) || hi < y1 - 0.11 || lo > y0 + 1e-6) { const q = P((a0 + a1) / 2, y0, w0 - depth / 2); probe.push([q[0] + ORIGIN[0], q[2] + ORIGIN[2], w0, depth, a1 - a0, 0, y0]); }
  }
  // back, sides, floor, ceiling, all facing into the room; a shop near the block gets floor, walls, ceiling, a counter and a door at the back of its own (shopInside)
  lastInside = null;
  const gym = !!k.gym && w0 - w1 >= 2;
  if (k.use === USE.shop && (ringNow === "A" || ringNow === "B")) lastInside = shopInside(out, P, t, n, a0, a1, w0, w1, y0, y1, k);
  else if (gym) gymInside(out, P, t, n, a0, a1, w0, w1, y0, y1, k);
  else {
    lastFinish = { floor: [M.roomFloor(), null, fc], wall: [M.roomWall(), null, pc] };
    // lit, its back wall shines a little in its lamps' hours: one flat quad that the far levels keep (tools/lumps.ts keeps what shines), and seen through the glass from afar
    // (homes' and hotels' at ROOM_GLOW_HOME: from near a camera set for the street takes some 15 cd/m2 for white)
    const lit = roomLight(k), hours = lit ? (Math.round(Math.round(lit.when[0] * 100) / 100 * 100) | (Math.round(Math.round(lit.when[1] * 100) / 100 * 100) << 16)) >>> 0 : 0, home = k.use === USE.home || k.use === USE.hotel;
    out.quad([P(a0, y0, w1), P(a1, y0, w1), P(a1, y1, w1), P(a0, y1, w1)], n, [0, 0, 1, 0, 1, 1, 0, 1], pc, hours, lit ? M.roomBackLit(lit.kelvin, home) : M.roomWall());
    if (lit) { glowLm = Math.PI * (home ? ROOM_GLOW_HOME : ROOM_GLOW) * (a1 - a0) * (y1 - y0); roomGlow.rooms++; }
    out.quad([P(a0, y0, w0), P(a0, y0, w1), P(a0, y1, w1), P(a0, y1, w0)], t, [0, 0, 1, 0, 1, 1, 0, 1], pc, 0, M.roomWall());
    out.quad([P(a1, y0, w1), P(a1, y0, w0), P(a1, y1, w0), P(a1, y1, w1)], [-t[0], 0, -t[2]], [0, 0, 1, 0, 1, 1, 0, 1], pc, 0, M.roomWall());
    out.quad([P(a0, y0, w0), P(a1, y0, w0), P(a1, y0, w1), P(a0, y0, w1)], [0, 1, 0], [0, 0, 1, 0, 1, 1, 0, 1], fc, 0, M.roomFloor());
    out.quad([P(a0, y1, w1), P(a1, y1, w1), P(a1, y1, w0), P(a0, y1, w0)], [0, -1, 0], [0, 0, 1, 0, 1, 1, 0, 1], cc, 0, M.roomCeiling());
  }
  // an empty shop stays dark
  // its lamps by its trade: a shop's kind, a gym
  const trade = k.use === USE.shop ? lastInside?.kind ?? undefined : gym ? GYM : undefined;
  if (!(k.use === USE.shop && lastInside?.kind === 10)) lamps(out, P, a0, a1, w0, w1, { ...k, y0, y1, trade }, glowLm);
  glowLm = 0;
  if (lastFinish) frontsNow.push((lastFront = { o: [o[0], o[1]], t, n, got: [y0, y1, a0, a1, w1], w0, fin: lastFinish, low: k.y0 + 0.3, panes: [] }));
  return [y0, y1, a0, a1, w1];
}
let roomsMade = 0, roomsLeft = 0, roomsLowered = 0, roomsCovered = 0, coveredNow = false, coverNow: ShopRoom | null = null, roomsByDoors = 0, roomsAlone = 0;
/** Does a room's plan (scene x, z) between floor lo and ceiling hi reach into the recess of one of the house's front doors? */
function inRecess(R: number[][], lo: number, hi: number) {
  for (const { o: e, ox, oz } of doorsNow) {
    if (hi < e.y + 0.05 || lo > e.head - 0.05) continue;
    const F = e.F, o2 = [F.x(0, 0) + ox - ORIGIN[0], F.z(0, 0) + oz - ORIGIN[2]];
    if (overlaps(R, rectOf(o2, [F.tx, 0, F.tz], [F.nx, 0, F.nz], e.u0, e.u1, 0, -e.D))) { roomsByDoors++; return true; }
  }
  return false;
}
/** A room's plan: its four corners (x, z), from a frame (o, along t, outwards n), across a0..a1, from wa behind the wall back to wb. */
const rectOf = (o: number[], t: number[], n: number[], a0: number, a1: number, wa: number, wb: number) =>
  [[a0, wa], [a1, wa], [a1, wb], [a0, wb]].map(([a, w]) => [o[0] + t[0] * a + n[0] * w, o[1] + t[2] * a + n[2] * w]);
/** Do two convex plans overlap by more than 5 cm (separating axes)? */
function overlaps(A: number[][], B: number[][]) {
  for (const P of [A, B]) for (let i = 0; i < P.length; i++) {
    const j = (i + 1) % P.length, ax = -(P[j][1] - P[i][1]), az = P[j][0] - P[i][0], l = Math.hypot(ax, az) || 1;
    const pa = A.map((p) => (p[0] * ax + p[1] * az) / l), pb = B.map((p) => (p[0] * ax + p[1] * az) / l);
    if (Math.max(...pa) < Math.min(...pb) + 0.05 || Math.max(...pb) < Math.min(...pa) + 0.05) return false;
  }
  return true;
}
let quadsTurned = 0;

/**
 * The lamps that part items puts in shops (pendants, groups of lamps, lit counters, fridges): a shop room with 600 lm or more of them in it gets no ceiling panels from here; with
 * less (a lit counter, a fridge) it keeps its own. By squares of 4 m, in the scene's coordinates: position and lumens.
 */
const theirLamps = new Map<string, number[][]>();
{
  // part items, or in a tile theirs of the tile and its neighbours (items@i_j, fine where there is one, else plain)
  const files = !CELL ? [join(PARTS, "items", "part.json")] : [-1, 0, 1].flatMap((di) => [-1, 0, 1].map((dj) => ROOTS.map((r) => join(r, `items@${CELL[0] + di}_${CELL[1] + dj}`, "part.json")).find((f) => existsSync(f)) ?? ""));
  for (const f of files) if (f && existsSync(f)) for (const l of (JSON.parse(readFileSync(f, "utf8")).lights ?? []) as { pos: number[]; lumens: number }[]) {
    if (!(l.lumens > 0)) continue;
    const key = `${Math.floor(l.pos[0] / 4)},${Math.floor(l.pos[2] / 4)}`;
    theirLamps.set(key, [...(theirLamps.get(key) ?? []), [...l.pos, l.lumens]]);
  }
}
let shopsLitByItems = 0, floorLamps = 0;
function litByItems(P: (a: number, y: number, w: number) => number[], a0: number, a1: number, w0: number, w1: number, y0: number, y1: number) {
  const o = P(0, 0, 0), t = [P(1, 0, 0)[0] - o[0], P(1, 0, 0)[2] - o[2]], n = [P(0, 0, 1)[0] - o[0], P(0, 0, 1)[2] - o[2]];
  const cs = [P(a0, 0, w0), P(a1, 0, w0), P(a0, 0, w1), P(a1, 0, w1)], x0 = Math.min(...cs.map((c) => c[0])), x1 = Math.max(...cs.map((c) => c[0])), z0 = Math.min(...cs.map((c) => c[2])), z1 = Math.max(...cs.map((c) => c[2]));
  let lm = 0;
  for (let i = Math.floor(x0 / 4); i <= Math.floor(x1 / 4); i++) for (let j = Math.floor(z0 / 4); j <= Math.floor(z1 / 4); j++) for (const p of theirLamps.get(`${i},${j}`) ?? []) {
    const a = (p[0] - o[0]) * t[0] + (p[2] - o[2]) * t[1], w = (p[0] - o[0]) * n[0] + (p[2] - o[2]) * n[1];
    if (a > a0 - 0.2 && a < a1 + 0.2 && w < w0 + 0.3 && w > w1 - 0.2 && p[1] > y0 && p[1] < y1 + 0.3) lm += p[3];
  }
  return lm >= 600;
}

/**
 * The lamps of a room, when it has any: in a flat a pendant under the ceiling with its shade, on from dusk until bedtime by household; in an office panels that burn through the working
 * day and, in some, late; in a shop panels in the ceiling while it is open. The light stands in `lights`, the shade or panel glows as `lit`.
 */
/**
 * When the lamps of an office burn, by floor (fl, counted from the house's foot) and side (its wall's facing in quarters): on most floors from the morning to between half past
 * five and half past seven; on some the cleaners or a late team keep them on till ten or later, the whole floor round (cleaners) or one side of it (a team). So at nine in the
 * evening some 15 to 35 % of a tower's windows burn (the share is the house's), in whole runs of a floor. Neutral white mostly (3500 to 4500 K), one floor in ten warm; one late
 * floor in seven dim (only its corridor lights). The same for a room's panels (lamps) and for plain's windows, strips and glowing backs.
 */
function officeLight(fl: number, side: number): { kelvin: number; when: [number, number]; late: boolean; dim: boolean } {
  const H = houseKeyNow, L = 0.15 + 0.2 * fh(H * 0.917 + 0.3), f = fh(H * 1.31 + fl * 7.77 + 0.11), s = fh(H * 2.07 + fl * 3.91 + side * 1.73 + 0.57), g = fh(H * 0.53 + fl * 5.13 + 0.91);
  // a hospital: wards and corridors burn all night on most floors, in a cool white, one in four of them dimmed to the corridor's; its clinics and offices close in the evening
  if (houseUseNow === "hospital") {
    const all = f < 0.7, kelvin = Math.round((3800 + 1000 * fh(H * 1.7 + fl * 2.9 + 0.6)) / 100) * 100;
    return { kelvin, when: all ? [0, 24] : [7 + g, 19 + 3 * s], late: true, dim: all && s < 0.25 };
  }
  // a school: classes from the morning to the middle of the afternoon; one floor in eight has an evening class or the cleaners
  if (houseUseNow === "school") {
    const late = f < 0.12, kelvin = Math.round((3500 + 1000 * fh(H * 1.7 + fl * 2.9 + 0.6)) / 100) * 100;
    return { kelvin, when: late ? [7, 19.5 + 1.5 * g] : [7 + 0.6 * g, 15.5 + 1.5 * s], late, dim: false };
  }
  const whole = f < 0.6 * L, team = !whole && s < 0.5 * L, late = whole || team;
  const kelvin = fh(H * 3.3 + fl * 1.9 + 0.4) < 0.1 ? 3000 : Math.round((3500 + 1000 * fh(H * 1.7 + fl * 2.9 + 0.6)) / 100) * 100;
  const when: [number, number] = whole ? [7.5, 22 + 1.5 * g] : team ? [8, 21.4 + 2 * g] : [7 + g, 17.5 + 2 * s];
  return { kelvin, when, late, dim: late && fh(H * 4.1 + fl * 2.3 + 0.7) < 0.15 };
}
/** A number of the house being made (from houseNow), for what goes by house. */
let houseKeyNow = 0;
/** The use of the house being made (the map's: hospital, school, office...), for its hours (officeLight). */
let houseUseNow = "";
/** Whether the lamps of a room burn at all, and when and how warm (lamps; plain windows without a room glow by the same). */
function roomLight(k: Look): { kelvin: number; when: [number, number] } | null {
  // an office by its floor and side (officeLight); a lobby all day and all evening
  if (k.use === USE.office && k.fl !== undefined) { const o = officeLight(k.fl, k.side ?? 0); return { kelvin: o.kelvin, when: o.when }; }
  if (k.use === USE.lobby) return { kelvin: Math.round((3300 + 700 * fh(houseKeyNow * 0.37 + 0.2)) / 50) * 50, when: [5.5, 24] };
  const h = [fh(k.key), fh(k.key * 1.37 + 5.1), fh(k.key * 0.71 + 9.3), fh(k.key * 2.3 + 1.7)];
  const office = k.use === USE.office || k.use === USE.lobby, shop = k.use === USE.shop, hotel = k.use === USE.hotel;
  if (!office && !shop && h[0] < 0.3) return null;   // nobody lives here, or they are away
  if (k.use === USE.service || k.use === USE.church) return null;
  const kelvin = Math.round((office || shop ? 3500 + 500 * h[1] : 2700 + 800 * h[1] * h[1]) / 50) * 50;
  const when: [number, number] = office ? (h[2] < 0.25 ? [7.5, 22 + 1.5 * h[3]] : [7 + h[3], 17.5 + 2 * h[2]]) : shop ? [8 + 2 * h[2], Math.min(23.9, 18 + 4 * h[3])] : [Math.max(16.5, 17.2 + 1.6 * h[2] - 0.6), Math.min(23.9, 21.5 + 2.8 * h[3] + (hotel ? 0.5 : 0))];
  return { kelvin, when };
}
/** Lumens the room being made sends out from its shining back wall, to be taken from its lamps. */
let glowLm = 0, officeLampless = 0;
/** `minus`: lumens its back wall sends out (ROOM_GLOW), taken from its lamps, each keeping at least a third of its own. */
function lamps(out: Mesh, P: (a: number, y: number, w: number) => number[], a0: number, a1: number, w0: number, w1: number, k: Look, minus = 0) {
  if (!part || k.y1 - k.y0 < 2) return;
  const less = (lm: number, share: number) => { const v = Math.round(Math.max(lm / 3, lm - minus * share)); roomGlow.lumens += lm - v; return v; };
  const h = [fh(k.key), fh(k.key * 1.37 + 5.1), fh(k.key * 0.71 + 9.3), fh(k.key * 2.3 + 1.7)], am = (a0 + a1) / 2, wm = (w0 + w1) / 2;
  const office = k.use === USE.office || k.use === USE.lobby, shop = k.use === USE.shop, hotel = k.use === USE.hotel;
  const lit = roomLight(k);
  if (!lit) return;
  const { kelvin, when } = lit, r2 = (v: number) => Math.round(v * 100) / 100;
  const why = office ? "office" : shop ? "shop" : hotel ? "hotel room" : "flat", hours = (Math.round(r2(when[0]) * 100) | (Math.round(r2(when[1]) * 100) << 16)) >>> 0;
  if (shop && litByItems(P, a0, a1, w0, w1, k.y0, k.y1)) { shopsLitByItems++; return; }
  if (office || shop) {
    // by trade (TRADE_LIGHT) where the room has one (a shop's kind, a gym): its fixtures, colour and hours; else panels in the ceiling, one for every three metres or so of the
    // room's width, and of a shop's depth one row for every four and a half
    const TL = k.trade !== undefined ? tradeLit(k.trade, k.key) : null, fix: Fixture = TL?.fix ?? "panel", kel = TL?.kelvin ?? kelvin, wh = TL ? TL.when : when.map(r2), hrs = TL?.hours ?? hours, gain = TL?.gain ?? 1;
    const Wd = a1 - a0, Dp = w0 - w1, step = fix === "panel" ? 3 : fix === "tube" ? 2 : 1.6, n = Math.max(1, Math.round(Wd / step));
    // rows of fixtures (panels every 4.5 m of a shop's depth, tubes every 2.6, the small ones every 2.4) and of lights (one for every 4.5 m)
    const lrows = shop || TL ? Math.max(1, Math.round(Dp / 4.5)) : 1, frows = shop || TL ? Math.max(lrows, Math.round(Dp / (fix === "panel" ? 4.5 : fix === "tube" ? 2.6 : 2.4))) : 1, y = k.y1 - 0.01;
    // one light for each row of lights, as long as its fixtures (a tile holds some 4,000 lights at most: an office floor of panels would be thousands alone)
    const t = [P(1, 0, 0)[0] - P(0, 0, 0)[0], 0, P(1, 0, 0)[2] - P(0, 0, 0)[2]], n3 = [P(0, 0, 1)[0] - P(0, 0, 0)[0], 0, P(0, 0, 1)[2] - P(0, 0, 0)[2]];
    // offices over the ground floor keep their panels and the glowing back wall but no lamp: from the pavement one sees their ceiling and back wall, not the floor the lamp
    // lights, and they were half of a tile's lights downtown (a gym keeps its lamps)
    const out1 = P(am, 0, w0 + 1), lampless = office && !TL && k.y0 - pavement(out1[0], out1[2]) > 4.5;
    if (lampless) officeLampless++;
    const tone = Math.floor(h[2] * 4), bar = shop && k.trade === 8 ? barLineNow : null;
    const lms = new Array<number>(lrows).fill(0), ys = new Array<number>(lrows).fill(y);
    for (let j = 0; j < frows; j++) {
      const wq = frows > 1 ? w0 + ((w1 - w0) * (j + 0.5)) / frows : wm, li = Math.min(lrows - 1, Math.floor(((j + 0.5) / frows) * lrows));
      if (fix === "track") trackRail(out, P, a0, a1, wq, k.y1);
      for (let q = 0; q < n; q++) {
        const a = a0 + (Wd * (q + 0.5)) / n;
        // over a bar's counter its own row of pendants hangs (below): none of the room's there
        if (bar && Math.abs(a - bar.a) < 0.6 && wq < bar.wA + 0.3 && wq > bar.wB - 0.3) continue;
        const f = fixtureAt(out, P, t, n3, fix, a, wq, a0, a1, k.y0, k.y1, kel, hrs, h[(q + j + 1) % 4], tone);
        lms[li] += f.lm; ys[li] = Math.min(ys[li], f.y);
      }
    }
    const along = fix === "tube" ? 1.22 : fix === "panel" ? 0.6 : 0.4, across = Math.max(0.4, (Wd * (n - 1)) / n + along * (fix === "tube" ? 0.15 : 1));
    for (let li = 0; li < lrows && !lampless; li++) {
      if (lms[li] <= 0) continue;
      const wq = lrows > 1 ? w0 + ((w1 - w0) * (li + 0.5)) / lrows : wm, c = P(am, ys[li] - 0.005, wq), len = Math.max(along, (Dp / lrows) * (frows > lrows ? 0.7 : 0.15) + along * 0.5);
      part.light({ kind: "rect", pos: c.map(r2), dir: [0, -1, 0], size: [r2(across), r2(Math.min(len, Dp - 0.2))], right: t.map(r2), lumens: less(lms[li] * gain, 1 / lrows), kelvin: kel, when: wh, inside: true, why });
    }
    // a bar's pendants in a row over its counter, warm and low, one light along them
    if (bar && TL) {
      const nb = Math.max(1, Math.floor((bar.wA - bar.wB) / 1.1));
      let lm = 0, yb = y;
      for (let q = 0; q < nb; q++) { const f = fixtureAt(out, P, t, n3, "pendant", bar.a, bar.wA - ((bar.wA - bar.wB) * (q + 0.5)) / nb, a0, a1, k.y0, k.y1, kel, hrs, h[q % 4], tone + 1); lm += f.lm; yb = f.y; }
      part.light({ kind: "rect", pos: P(bar.a, yb - 0.005, (bar.wA + bar.wB) / 2).map(r2), dir: [0, -1, 0], size: [0.4, r2(Math.max(0.4, bar.wA - bar.wB - 0.6))], right: t.map(r2), lumens: Math.round(lm * 0.6), kelvin: kel, when: wh, inside: true, why: "bar pendants" });
    }
    if (shop) barLineNow = null;
    return;
  }
  // in some flats a floor lamp by the window instead: a drum shade on a stem, a round foot
  const lampy = !hotel && k.use === USE.home && fh(k.key * 3.7 + 0.29) < 0.35 && a1 - a0 > 1.4 && w0 - w1 > 1.6 && k.y1 - k.y0 > 2.3;
  if (lampy) {
    const side = fh(k.key * 1.9) < 0.5 ? -1 : 1, la = side < 0 ? a0 + 0.3 : a1 - 0.3, lw = w0 - 0.38, ys = k.y0 + 1.32 + 0.12 * h[2], R2 = 0.19 + 0.04 * h[1], H2 = 0.28, seg = 12, m = M.shade();
    const tone = [255, Math.round(236 - 30 * h[1]), Math.round(205 - 50 * h[1]), 255], base = P(la, k.y0, lw), v = out.verts;
    for (let q = 0; q <= seg; q++) {
      const an = (q / seg) * Math.PI * 2, cx = Math.cos(an), cz = Math.sin(an);
      for (const y of [ys, ys + H2]) out.vert([base[0] + cx * R2, y, base[2] + cz * R2], [cx, 0, cz], q / seg, y > ys ? 1 : 0, tone, hours);
    }
    for (let q = 0; q < seg; q++) { const p = v + q * 2; out.tri(p, p + 2, p + 3, m); out.tri(p, p + 3, p + 1, m); }
    const mm = M.metal(), dk = [70, 66, 60, 255], v2 = out.verts;
    for (let q = 0; q <= 6; q++) { const an = (q / 6) * Math.PI * 2, cx = Math.cos(an), cz = Math.sin(an); for (const y of [k.y0 + 0.02, ys + 0.12]) out.vert([base[0] + cx * 0.011, y, base[2] + cz * 0.011], [cx, 0, cz], 0, 0, dk, 0); }
    for (let q = 0; q < 6; q++) { const p = v2 + q * 2; out.tri(p, p + 2, p + 3, mm); out.tri(p, p + 3, p + 1, mm); }
    const v3 = out.verts;
    out.vert([base[0], k.y0 + 0.022, base[2]], [0, 1, 0], 0, 0, dk, 0);
    for (let q = 0; q <= 10; q++) { const an = (q / 10) * Math.PI * 2; out.vert([base[0] + Math.cos(an) * 0.14, k.y0 + 0.012, base[2] + Math.sin(an) * 0.14], [0, 1, 0], 0, 0, dk, 0); }
    for (let q = 0; q < 10; q++) out.tri(v3, v3 + 2 + q, v3 + 1 + q, mm);
    part.light({ kind: "point", pos: [base[0], ys + H2 * 0.45, base[2]].map(r2), radius: 0.04, lumens: less(1100 + 900 * h[3], 1), kelvin, when: when.map(r2), inside: true, why: "floor lamp" });
    floorLamps++;
    return;
  }
  // a pendant: a shade open at both ends, the bulb in it, 0.45 m under the ceiling
  const c = P(am + (a1 - a0) * 0.1 * (h[3] - 0.5), k.y1 - 0.45, wm), R = 0.17 + 0.06 * h[2], H = 0.2, seg = 10, m = M.shade(), tone = [255, Math.round(236 - 30 * h[1]), Math.round(205 - 50 * h[1]), 255];
  const v = out.verts;
  for (let q = 0; q <= seg; q++) {
    const an = (q / seg) * Math.PI * 2, cx = Math.cos(an), cz = Math.sin(an);
    for (const [y, rr] of [[c[1] - H * 0.5, R], [c[1] + H * 0.5, R * 0.7]] as const) out.vert([c[0] + cx * rr, y, c[2] + cz * rr], [cx, 0.3, cz].map((x, i, a) => x / Math.hypot(a[0], a[1], a[2])), q / seg, y > c[1] ? 1 : 0, tone, hours);
  }
  for (let q = 0; q < seg; q++) { const p = v + q * 2; out.tri(p, p + 2, p + 3, m); out.tri(p, p + 3, p + 1, m); }
  part.light({ kind: "point", pos: c.map(r2), radius: 0.04, lumens: less(1500 + 1500 * h[3], 1), kelvin, when: when.map(r2), inside: true, why });
}

/**
 * What lies between the panes in front of a room and the room's front (w0, in the frame of its wall), closed so that no look through a pane goes down into nothing: a floor
 * from the glass back to the room (a shop's display behind its window, the floor under the door between the panes of its recess); where a pane reaches lower than the room's
 * floor (the pavement falls along the front, or a door's glass), that floor lies under the pane's foot and a riser goes up to the room's floor, with steps between
 * neighbours at different heights; at the room's ends a wall from the room to the glass (also with no floor to make, where a low pane ends so near the room's end that a look
 * slanting along the wall would get past its corner, unless another room goes on there); the part of a pane beside the room gets a dark box behind it. Only what a look
 * through a pane can reach (down at most 4 in 1 behind the glass) is made: behind most windows of a wall that is nothing. Each room's front and both its ends are such a
 * side; every pane goes to the side it stands in front of and faces (its own room's first, a room made from the other street sometimes).
 */
function closeFront(out: Mesh, fronts: FrontRoom[]) {
  // each room's front and its two ends, each as a front of its own (o, along, outwards, the wall's line, the room's extent along it)
  type Side = { f: FrontRoom; o: number[]; t: number[]; n: number[]; w0: number; r0: number; r1: number };
  const sidesOf = (f: FrontRoom): Side[] => {
    const [, , a0, a1, w1] = f.got, { o, t, n } = f, at = (a: number) => [o[0] + t[0] * a, o[1] + t[2] * a];
    return [{ f, o, t, n, w0: f.w0, r0: a0, r1: a1 }, { f, o: at(a0), t: n, n: [-t[0], 0, -t[2]], w0: 0, r0: w1, r1: f.w0 }, { f, o: at(a1), t: [-n[0], 0, -n[2]], n: t, w0: 0, r0: -f.w0, r1: -w1 }];
  };
  const all = fronts.map(sidesOf), by = new Map<Side, FrontRoom["panes"]>(), seen = new Set<string>();
  for (const [fi, f] of fronts.entries()) for (const p of f.panes) {
    const key = p.c.flatMap((q) => q.map((v) => Math.round(v * 50))).join(",");
    if (seen.has(key)) continue;
    seen.add(key);
    // the front of a room it looks at most squarely and stands right in front of, over the most of its width, or an end of its own room: the room it was made with is not
    // always that (a shop's pane at a corner put with the other front; one whose room was made from the other street looks at its end); else the side of its own room it faces
    // most, if any
    let best: Side | null = null, most = 0.02, near = Infinity;
    const foot = Math.min(p.c[0][1], p.c[3][1]), head = Math.max(p.c[1][1], p.c[2][1]), wide = Math.hypot(p.c[3][0] - p.c[0][0], p.c[3][2] - p.c[0][2]);
    // its own room first: where that one has it in front of its front or an end over half its width, it stays
    for (const [fj, sides] of [fi, ...all.keys()].map((k) => [k, all[k]] as const)) for (const [si, s] of sides.entries()) {
      if (fj !== fi && best && best.f === f && most > 0.5 * wide) break;
      if ((si && fj !== fi) || p.n[0] * s.n[0] + p.n[2] * s.n[2] < 0.7 || foot > s.f.got[1] || foot < s.f.got[0] - 3) continue;
      const A = (q: number[]) => (q[0] - s.o[0]) * s.t[0] + (q[2] - s.o[1]) * s.t[2], D = (q: number[]) => (q[0] - s.o[0]) * s.n[0] + (q[2] - s.o[1]) * s.n[2];
      // (of rooms as near, the one whose floor and ceiling the pane's middle is between)
      const a = [A(p.c[0]), A(p.c[3])], d = Math.max(D(p.c[0]), D(p.c[3])) - s.w0, over = Math.min(Math.max(...a), s.r1) - Math.max(Math.min(...a), s.r0), mid = (foot + head) / 2;
      const far = d + Math.max(0, s.f.got[0] - mid, mid - s.f.got[1]);
      if (d < 0.005 || d > (si ? 1 : 1.7) || over < most - 1e-3 || (over < most + 1e-3 && far >= near)) continue;
      best = s; most = over; near = far;
    }
    if (!best) { const own = all[fi], dots = own.map((s) => p.n[0] * s.n[0] + p.n[2] * s.n[2]), b = dots.indexOf(Math.max(...dots)); if (dots[b] >= 0.3) best = own[b]; }
    if (best) by.set(best, [...(by.get(best) ?? []), p]);
  }
  for (const [s, panes] of by) closeSide(out, s.f, s.o, s.t, s.n, s.w0, s.r0, s.r1, panes, fronts);
}
/** Whether scene point c lies in the room of front g (between its floor and ceiling, its ends, its back and its front). */
const inBox = (g: FrontRoom, c: number[]) => {
  const x = c[0] - g.o[0], z = c[2] - g.o[1], a = x * g.t[0] + z * g.t[2], w = x * g.n[0] + z * g.n[2];
  return c[1] >= g.got[0] && c[1] <= g.got[1] && a >= g.got[2] && a <= g.got[3] && w >= g.got[4] && w <= g.w0;
};
/** closeFront for one side of the room: o, t, n its frame (n outwards), w0 the room's wall on it, ra0 to ra1 the room's extent along it. */
function closeSide(out: Mesh, f: FrontRoom, o: number[], t: number[], n: number[], w0: number, ra0: number, ra1: number, panes: FrontRoom["panes"], fronts: FrontRoom[]) {
  const { got, fin, low } = f, [y0, y1] = got, SMAX = 4;
  const P = (a: number, y: number, w: number) => [o[0] + t[0] * a + n[0] * w, y, o[1] + t[2] * a + n[2] * w], nt = [-t[0], 0, -t[2]];
  const face = (cs: number[][], nrm: number[], [m, name, col]: [number, string | null, number[]], plane: "aw" | "ay" | "wy") => {
    const sz = name ? ROOM_TEX[name].size : [1, 1];
    out.quad(cs.map((c) => P(c[0], c[1], c[2])), nrm, cs.flatMap((c) => [(plane === "wy" ? c[2] : c[0]) / sz[0], (plane === "aw" ? c[2] : y0 - c[1]) / sz[1]]), col, 0, m);
  };
  const A = (q: number[]) => (q[0] - o[0]) * t[0] + (q[2] - o[1]) * t[2], D = (q: number[]) => (q[0] - o[0]) * n[0] + (q[2] - o[1]) * n[2];
  // the panes' feet as one line from left to right: each pane once (a sash's two glasses are one), turned so that it goes on from where the one before it ended
  const seen = new Map<string, { a: number[]; d: number[]; foot: number }>();
  for (const p of panes) {
    const a = [A(p.c[0]), A(p.c[3])], d = [D(p.c[0]), D(p.c[3])], foot = Math.min(p.c[0][1], p.c[3][1]);
    if (Math.max(...d) < w0 + 0.005) continue;
    const key = [a[0], d[0], a[1], d[1]].map((v) => Math.round(v * 50)).join(","), was = seen.get(key);
    if (was) was.foot = Math.min(was.foot, foot); else seen.set(key, { a, d, foot });
  }
  // panes over one another (a door and the transom over it, a sash's two glasses a little apart) are one column, with the lower foot: the line goes on from left to right
  const cols: { a: number[]; d: number[]; foot: number }[] = [];
  for (const p of [...seen.values()].sort((p, q) => Math.min(...p.a) - Math.min(...q.a))) {
    const lo = Math.min(...p.a), hi = Math.max(...p.a), dm = (p.d[0] + p.d[1]) / 2;
    const was = hi - lo > 0.05 ? cols.find((q) => { const l = Math.min(...q.a), h = Math.max(...q.a); return h - l > 0.05 && Math.min(h, hi) - Math.max(l, lo) > 0.5 * Math.min(h - l, hi - lo) && Math.abs((q.d[0] + q.d[1]) / 2 - dm) < 0.15; }) : undefined;
    if (!was) { cols.push({ a: [...p.a], d: [...p.d], foot: p.foot }); continue; }
    // the wider ends of the two, each with its depth
    const ends = [[p.a[0], p.d[0]], [p.a[1], p.d[1]], [was.a[0], was.d[0]], [was.a[1], was.d[1]]].sort((u, v) => u[0] - v[0]), up = was.a[1] >= was.a[0];
    const L = ends[0], R = ends[3];
    was.a = up ? [L[0], R[0]] : [R[0], L[0]]; was.d = up ? [L[1], R[1]] : [R[1], L[1]]; was.foot = Math.min(was.foot, p.foot);
  }
  const order = cols.sort((p, q) => p.a[0] + p.a[1] - (q.a[0] + q.a[1])), line: { a: number; d: number; foot: number; own: boolean; gap?: number }[] = [];
  for (const p of order) {
    let e = p.a[1] < p.a[0] ? [1, 0] : [0, 1];
    const last = line[line.length - 1];
    if (Math.abs(p.a[1] - p.a[0]) < 0.05) e = last ? (Math.hypot(p.a[1] - last.a, p.d[1] - last.d) < Math.hypot(p.a[0] - last.a, p.d[0] - last.d) ? [1, 0] : [0, 1]) : p.d[1] > p.d[0] ? [1, 0] : [0, 1];
    // a gap to the pane before (a door, a pier) takes the lower foot of the two, and no higher than a door's glass would reach
    const a0 = p.a[e[0]], d0 = p.d[e[0]];
    line.push({ a: a0, d: d0, foot: p.foot, own: false, gap: last && Math.hypot(a0 - last.a, d0 - last.d) > 0.3 ? Math.min(last.foot, p.foot, low) : undefined }, { a: p.a[e[1]], d: p.d[e[1]], foot: p.foot, own: true });
  }
  if (!line.length) return;
  // as far as a look through a pane gets sideways before it is down at the floor or in the room
  const deep = Math.max(...line.map((q) => q.d)) - w0, reach = SMAX * deep, aMin = Math.min(...line.map((q) => q.a)) - reach, aMax = Math.max(...line.map((q) => q.a)) + reach;
  // the room's ends, or a hand's breadth beyond them where a pane goes on past them (the end's wall stands at the pane's end then)
  const lim0 = Math.max(ra0 - 0.1, Math.min(ra0, ...line.map((q) => q.a - 0.005))), lim1 = Math.min(ra1 + 0.1, Math.max(ra1, ...line.map((q) => q.a + 0.005)));
  const slabs: { aL: number; aR: number; dL: number; dR: number; h: number; foot: number }[] = [];
  const add = (aL: number, dL: number, aR: number, dR: number, foot: number) => {
    const l = Math.max(aL, lim0, aMin), r = Math.min(aR, lim1, aMax);
    if (r - l < 1e-3) return;
    // (the ends out to the room's ends, from or to an infinity, keep their depth)
    const at = (a: number) => (!(aR - aL < Infinity) || aR - aL < 1e-6 ? dL : dL + ((dR - dL) * (a - aL)) / (aR - aL));
    slabs.push({ aL: l, aR: r, dL: Math.max(w0, at(l) - 0.01), dR: Math.max(w0, at(r) - 0.01), h: Math.min(y0, foot - 0.03), foot });
  };
  add(-Infinity, line[0].d, line[0].a, line[0].d, line[0].foot);
  for (let i = 0; i + 1 < line.length; i++) { const q = line[i + 1]; add(line[i].a, line[i].d, q.a, q.d, q.own ? q.foot : q.gap ?? Math.min(line[i].foot, q.foot)); }
  const end = line[line.length - 1];
  add(end.a, end.d, Infinity, end.d, end.foot);
  slabs.sort((p, q) => p.aL - q.aL);
  // a slab no look reaches before it is in the room: none (the room's floor is there, at the same height)
  const needed = (q: (typeof slabs)[0]) => q.h < y0 - 0.005 || (q.foot - q.h) / SMAX < Math.max(q.dL, q.dR) - w0;
  const made = slabs.filter((q) => Math.max(q.dL, q.dR) > w0 + 0.005 && needed(q));
  const dAt = (q: (typeof slabs)[0], a: number) => (q.aR - q.aL < 1e-6 ? q.dL : q.dL + ((q.dR - q.dL) * (Math.min(Math.max(a, q.aL), q.aR) - q.aL)) / (q.aR - q.aL));
  for (const [i, q] of made.entries()) {
    const { aL, aR, dL, dR, h } = q;
    // 3 cm on under the room's floor (a hair under it where the two are level), so that no look slips through the seam where they meet
    const hs = h > y0 - 0.005 ? y0 - 0.002 : h;
    face([[aL, hs, dL], [aR, hs, dR], [aR, hs, w0 - 0.03], [aL, hs, w0 - 0.03]], [0, 1, 0], fin.floor, "aw");
    if (h < y0 - 0.005 && Math.min(aR, ra1) > Math.max(aL, ra0)) face([[Math.max(aL, ra0), h, w0], [Math.min(aR, ra1), h, w0], [Math.min(aR, ra1), y0, w0], [Math.max(aL, ra0), y0, w0]], n, fin.floor, "ay");
    // beyond the room's end (where a pane goes on past it) a wall at the room's front line, up to its ceiling
    for (const [l, r] of [[aL, Math.min(aR, ra0)], [Math.max(aL, ra1), aR]]) if (r - l > 1e-3) face([[l, h, w0], [r, h, w0], [r, y1, w0], [l, y1, w0]], n, fin.wall, "ay");
    // at each end: at the room's end a wall up to its ceiling (and a little under the floor, so that no look slips through the corner); elsewhere, where what lies beside
    // it is higher (a slab over it, as under a recess's splayed side, or the room's floor where none was needed), a step up to that
    for (const [a, d, nrm, end] of [[aL, dL, t, aL <= lim0 + 1e-3], [aR, dR, nt, aR >= lim1 - 1e-3]] as const) {
      if (d < w0 + 0.005) continue;
      if (end) { face([[a, h - 0.1, w0], [a, h - 0.1, d + 0.01], [a, y1, d + 0.01], [a, y1, w0]], nrm, fin.wall, "wy"); continue; }
      let top = -Infinity, fd = d;
      for (const [j, o] of made.entries()) if (j !== i && o.aL - 0.01 <= a && a <= o.aR + 0.01) { top = Math.max(top, o.h); fd = Math.min(fd, Math.max(w0, dAt(o, a))); }
      if (top === -Infinity) top = y0;
      if (top > h + 0.005 && fd > w0 + 0.005) face([[a, h - 0.05, w0], [a, h - 0.05, fd], [a, top, fd], [a, top, w0]], nrm, fin.floor, "wy");
    }
  }
  // an end no slab reaches, where a pane ends near it: a look slanting along the wall from the pavement gets past the room's corner, between the glass and the room's front, before
  // it is in the room. A wall there from the front to the glass, for panes low enough to be looked down through from the pavement
  const dm = Math.max(...line.map((q) => q.d)), fm = Math.min(...line.map((q) => q.foot)), am = (line[0].a + end.a) / 2;
  if (dm - w0 > 0.005) {
    const bot = Math.min(y0, ...made.map((q) => q.h)) - 0.1, pm = paveAt(P(am, 0, dm + 1.2), Infinity);
    for (const [lim, q, nrm, left] of [[lim0, line[0], t, true], [lim1, end, nt, false]] as const) {
      // (low enough: the panes' lowest foot against the pavement before their middle, or the end pane's against the pavement before it, where the street climbs along them)
      if (fm >= pm + 1.8 && q.foot >= paveAt(P(q.a, 0, q.d + 1.2), Infinity) + 1.8) continue;
      if (made.some((s) => (left ? s.aL <= lim0 + 1e-3 : s.aR >= lim1 - 1e-3) && (left ? s.dL : s.dR) > w0 + 0.005)) continue;
      const lo = Math.min(...line.map((p) => p.a)), hi = Math.max(...line.map((p) => p.a));
      if ((left ? lo - lim : lim - hi) > SMAX * (dm - w0) || q.d < w0 + 0.005) continue;
      // none where another room of the house goes on beyond the corner, right behind the room's front: the look ends in that one
      const y = Math.max(y0 + 0.05, fm), other = (c: number[]) => fronts.some((g) => g !== f && inBox(g, c));
      if (!other(P(lim + (left ? -0.03 : 0.03), y, w0 - 0.03))) { face([[lim, bot, w0], [lim, bot, q.d + 0.01], [lim, y1, q.d + 0.01], [lim, y1, w0]], nrm, fin.wall, "wy"); closedJambs++; }
      // where the pane goes on a little past the room's end, the strip between that end and the wall here, at the room's front line: a steep look gets in behind it
      const [l, r] = left ? [lim, ra0] : [ra1, lim];
      if (r - l > 1e-3 && !other(P((l + r) / 2, y, w0 - 0.02))) face([[l, bot, w0], [r, bot, w0], [r, y1, w0], [l, y1, w0]], n, fin.wall, "ay");
    }
  }
  if (made.length) closedFronts++;
  // the part of a pane beside the room: dark behind it
  for (const p of panes) {
    const a = [A(p.c[0]), A(p.c[3])], al = Math.min(...a), ar = Math.max(...a);
    if (ar - al < 0.05 || Math.max(D(p.c[0]), D(p.c[3])) < w0 + 0.005) continue;
    const [l, r] = a[0] <= a[1] ? [0, 3] : [3, 0], up = p.c[1][1] - p.c[0][1];
    const cut = (x: number) => { const s = (x - al) / (ar - al); return [0, 1, 2].map((q) => p.c[l][q] + (p.c[r][q] - p.c[l][q]) * s); };
    for (const [x0, x1] of [[al, Math.min(ar, lim0 - 0.005)], [Math.max(al, lim1 + 0.005), ar]]) {
      if (x1 - x0 < 0.02) continue;
      const b0 = cut(x0), b1 = cut(x1);
      dark(out, [b0, [b0[0], b0[1] + up, b0[2]], [b1[0], b1[1] + up, b1[2]], b1], p.n);
      closedBeside++;
    }
  }
}
let closedFronts = 0, closedBeside = 0, closedJambs = 0, baySides = 0;
/** plain's strips of lit office windows (runs, the windows in them, of all office windows of level 2), floodlit crowns, aviation lamps. */
const stripCount = { runs: 0, windows: 0, all: 0, crowns: 0, beacons: 0, mullions: 0 };
/**
 * Red obstruction lamps on a house whose roof stands more than 90 m over its foot: at up to four corners of its highest part (the furthest out towards each diagonal), 0.6 m
 * in from the edge and 0.8 m over the roof, a glowing box of 1 m (bigger than the lamp itself, so that its faces outlast the far levels' simplification at 0.48 m, from 400 m),
 * burning from dusk to dawn.
 */
function beacons(out: Mesh, b: Building, ox: number, oz: number) {
  const top = Math.max(...b.parts.map((p) => p.y1));
  if (top - b.base < 90) return;
  const p = b.parts.find((q) => q.y1 === top)!, r: number[][] = [];
  for (let k = 0; k < p.ring.length; k += 2) r.push([p.ring[k] + ox - ORIGIN[0], p.ring[k + 1] + oz - ORIGIN[2]]);
  const c = [r.reduce((a, q) => a + q[0], 0) / r.length, r.reduce((a, q) => a + q[1], 0) / r.length], at: number[][] = [];
  for (const [dx, dz] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    const q = r.reduce((best, x) => (x[0] * dx + x[1] * dz > best[0] * dx + best[1] * dz ? x : best));
    if (at.some((e) => Math.hypot(e[0] - q[0], e[1] - q[1]) < 3)) continue;
    const l = Math.hypot(c[0] - q[0], c[1] - q[1]) || 1;
    at.push([q[0] + ((c[0] - q[0]) / l) * 0.6, q[1] + ((c[1] - q[1]) / l) * 0.6]);
  }
  const m = M.beacon(), s = 0.5, white = [255, 255, 255, 255], hours = (1750 | (750 << 16)) >>> 0, uv = [0, 0, 0, 1, 1, 1, 1, 0];
  for (const [x, z] of at) {
    const y0 = top + 0.9 - s, y1 = top + 0.9 + s, P = (dx: number, y: number, dz: number) => [x + dx * s, y, z + dz * s];
    out.quad([P(-1, y0, 1), P(-1, y1, 1), P(1, y1, 1), P(1, y0, 1)], [0, 0, 1], uv, white, hours, m);
    out.quad([P(1, y0, -1), P(1, y1, -1), P(-1, y1, -1), P(-1, y0, -1)], [0, 0, -1], uv, white, hours, m);
    out.quad([P(1, y0, 1), P(1, y1, 1), P(1, y1, -1), P(1, y0, -1)], [1, 0, 0], uv, white, hours, m);
    out.quad([P(-1, y0, -1), P(-1, y1, -1), P(-1, y1, 1), P(-1, y0, 1)], [-1, 0, 0], uv, white, hours, m);
    out.quad([P(-1, y1, 1), P(-1, y1, -1), P(1, y1, -1), P(1, y1, 1)], [0, 1, 0], uv, white, hours, m);
    stripCount.beacons++;
  }
}
// ------------------------------------------------------------------------------------------------ what stands on flat roofs
/**
 * Flat roofs, for the views from the hills and the towers: homes have skylights, vent pipes, now and then a deck of boards with a rail, or solar panels in rows facing south;
 * blocks, hotels, offices and works a stair head, a lift's room over six floors, air handlers, exhaust vents, a wooden water tank on some old ones, skylights in rows on works
 * and stores; towers a screened plant room. Chinatown's roofs have sheds and plants in pots, North Beach's and the hill's more decks. Boxes of few triangles, in colours that
 * stay in the far levels (L4, L5) when the boxes are gone. Nothing within 0.7 m of the edge (the parapet), under a higher part of the house, or near a billboard on the roof.
 */
const RT = {
  struct: () => mat("roof structure", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.9, metal: 0 }),
  unit: () => mat("air handler", { family: "pbr", base: [0.72, 0.72, 0.7], rough: 0.45, metal: 0.4 }),
  grille: () => mat("fan grille", { family: "pbr", base: [0.05, 0.05, 0.05], rough: 0.6, metal: 0.5 }),
  galv: () => mat("roof vent", { family: "pbr", base: [0.56, 0.57, 0.58], rough: 0.45, metal: 1 }),
  sky: () => mat("skylight", { family: "pbr", base: [0.07, 0.08, 0.09], rough: 0.08, metal: 0 }),
  dome: () => mat("skylight dome", { family: "pbr", base: [0.62, 0.64, 0.64], rough: 0.25, metal: 0 }),
  deck: () => mat("roof deck", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.85, metal: 0 }),
  rail: () => mat("deck rail", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.6, metal: 0 }),
  solar: () => mat("solar panel", { family: "pbr", color: solarPic(), base: [1, 1, 1], rough: 0.12, metal: 0 }),
  tank: () => mat("water tank", { family: "pbr", base: [0.4, 0.29, 0.2], rough: 0.85, metal: 0 }),
  louvre: () => mat("plant screen", { family: "pbr", base: [0.32, 0.33, 0.34], rough: 0.5, metal: 0.6 }),
  shed: () => mat("roof shed", { family: "pbr", base: [0.6, 0.6, 0.58], rough: 0.55, metal: 0.5 }),
};
/** Solar cells, 6 x 6 to the metre: dark blue, thin silver lines between, a frame. */
function solarPic() {
  return madePic("solar_cells.png", () => {
    const W = 96, px = new Uint8Array(W * W * 4);
    for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) { const line = x % 16 === 0 || y % 16 === 0, frame = x < 2 || y < 2; px.set(frame ? [150, 152, 155, 255] : line ? [120, 126, 136, 255] : [18 + (x * 7 + y * 3) % 5, 26, 52 + (y % 16), 255], (y * W + x) * 4); }
    return png(W, W, px);
  });
}
const roofStats = { roofs: 0, skylights: 0, vents: 0, decks: 0, solar: 0, stairs: 0, lifts: 0, units: 0, tanks: 0, sheds: 0, pots: 0, tris: 0 };
/** Billboards on roofs (round7 billboards.json, scene coordinates): nothing of ours stands within their width of them. */
const ROOF_BOARDS: { x: number; z: number; r: number }[] = (() => { try { return (JSON.parse(readFileSync(join(R7, "data/billboards.json"), "utf8")) as { x: number; z: number; w: number; on: string }[]).filter((q) => q.on === "roof").map((q) => ({ x: q.x, z: q.z, r: q.w / 2 + 3 })); } catch { return []; } })();
function roofTops(out: Mesh, b: Building, ox: number, oz: number, hk: number) {
  const t0 = out.idx.n / 3, r = (q: number) => fh(hk * 0.613 + q * 2.71), st = b.style, district = b.district, top0 = Math.max(...b.parts.map((p) => p.y1)), tall = top0 - b.base;
  const res = ["victorian", "edwardian", "marina", "midcentury", "modern_res"].includes(st) || (st === "apartment_old" && b.stories <= 4), tower = st === "tower_glass" || tall > 50;
  const works = st === "warehouse" || st === "storefront" || b.use === "industrial" || b.use === "retail", old = !b.year || b.year < 1940;
  const rings = b.parts.map((p) => { const q: number[][] = []; for (let k = 0; k < p.ring.length; k += 2) q.push([p.ring[k] + ox - ORIGIN[0], p.ring[k + 1] + oz - ORIGIN[2]]); return q; });
  const inR = (R: number[][], x: number, z: number) => { let c = false; for (let i = 0, j = R.length - 1; i < R.length; j = i++) if (R[i][1] > z !== R[j][1] > z && x < R[i][0] + ((z - R[i][1]) / (R[j][1] - R[i][1])) * (R[j][0] - R[i][0])) c = !c; return c; };
  const edge = (R: number[][], x: number, z: number) => { let m = Infinity; for (let i = 0, j = R.length - 1; i < R.length; j = i++) { const ax = R[j][0], az = R[j][1], dx = R[i][0] - ax, dz = R[i][1] - az, l2 = dx * dx + dz * dz || 1, t = Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / l2)); m = Math.min(m, Math.hypot(x - ax - t * dx, z - az - t * dz)); } return m; };
  let k = 0;
  b.parts.forEach((p, pi) => {
    const flatTop = !p.roof || p.roof.type === "flat" || !(p.roof.ridge! > p.y1 + 0.25);
    if (!flatTop || p.roof?.type === "dome" || p.y0 > b.base + 0.5 && b.parts.every((q) => q.y0 > b.base + 0.5)) return;
    const R = rings[pi];
    let area = 0;
    for (let i = 0, j = R.length - 1; i < R.length; j = i++) area += R[j][0] * R[i][1] - R[i][0] * R[j][1];
    area = Math.abs(area) / 2;
    if (area < 25 || R.length < 3) return;
    const higher = rings.filter((_, qi) => qi !== pi && b.parts[qi].y1 > p.y1 + 0.3 && b.parts[qi].y0 < p.y1 + 0.3);
    // the roof's own frame: along its longest side, and square to it
    let best = 0, t = [1, 0];
    for (let i = 0, j = R.length - 1; i < R.length; j = i++) { const dx = R[i][0] - R[j][0], dz = R[i][1] - R[j][1], l = Math.hypot(dx, dz); if (l > best) { best = l; t = [dx / l, dz / l]; } }
    const nn = [-t[1], t[0]], S = R.map((q) => q[0] * t[0] + q[1] * t[1]), D = R.map((q) => q[0] * nn[0] + q[1] * nn[1]);
    const s0 = Math.min(...S), s1 = Math.max(...S), d0 = Math.min(...D), d1 = Math.max(...D), y = p.y1 - ORIGIN[1], placed: number[][] = [];
    const AX = [t[0], 0, t[1]], AY = [0, 1, 0], AZ = [nn[0], 0, nn[1]];
    /** A free place for something hx along by hz across, tried n times: its middle, or null. */
    const spot = (hx: number, hz: number, n: number): number[] | null => {
      for (let i = 0; i < n; i++) {
        const s = s0 + hx + 0.8 + r(k++) * Math.max(0, s1 - s0 - 2 * hx - 1.6), d = d0 + hz + 0.8 + r(k++) * Math.max(0, d1 - d0 - 2 * hz - 1.6);
        const x = t[0] * s + nn[0] * d, z = t[1] * s + nn[1] * d, rad = Math.hypot(hx, hz);
        const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, c]) => [x + t[0] * hx * a + nn[0] * hz * c, z + t[1] * hx * a + nn[1] * hz * c]);
        if (!corners.every((q) => inR(R, q[0], q[1]) && edge(R, q[0], q[1]) > 0.7) || !inR(R, x, z)) continue;
        if (higher.some((H) => inR(H, x, z) || corners.some((q) => inR(H, q[0], q[1])) || edge(H, x, z) < rad + 0.3)) continue;
        if (placed.some((q) => Math.hypot(q[0] - x, q[1] - z) < q[2] + rad + 0.4) || ROOF_BOARDS.some((q) => Math.hypot(q.x - x, q.z - z) < q.r + rad)) continue;
        placed.push([x, z, rad]);
        return [x, y, z];
      }
      return null;
    };
    const box = (c: number[], hx: number, hy: number, hz: number, col: number[], m: number) => fbox(out, [c[0], c[1] + hy, c[2]], AX, AY, AZ, hx, hy, hz, col, m, 1 << 2);
    const grey = (v: number) => col8([v, v, v * 0.97]);
    roofStats.roofs++;
    if (tower && p.y1 >= top0 - 0.5) {
      // a tower's plant room behind louvred screens, set in from the edges, and an air handler or two beside it
      const hx = Math.min(12, (s1 - s0) * (0.2 + 0.12 * r(1))), hz = Math.min(10, (d1 - d0) * (0.2 + 0.12 * r(2))), c = spot(hx, hz, 12);
      if (c) { box(c, hx, 2 + 1.2 * r(3), hz, grey(0.75), RT.louvre()); roofStats.lifts++; }
      for (let i = 0; i < 2; i++) { const c2 = spot(1.4, 0.9, 6); if (c2) { box(c2, 1.4, 0.65, 0.9, grey(0.85), RT.unit()); roofStats.units++; } }
      return;
    }
    if (res) {
      // the big things first, while the roof is empty: a deck, solar panels; then skylights and vents round them
      const deckChance = district === "hill" || district === "northbeach" ? 0.28 : 0.12;
      if (area > 45 && r(20) < deckChance) {
        const hx = Math.min(2.4, (s1 - s0) * 0.3), hz = Math.min(2, (d1 - d0) * 0.3), c = spot(hx, hz, 12);
        if (c && hx > 1 && hz > 1) {
          const wood = r(21) < 0.6 ? col8([0.5, 0.36, 0.25]) : col8([0.46, 0.44, 0.4]), rc = r(22) < 0.5 ? col8([0.05, 0.05, 0.05]) : col8([0.8, 0.8, 0.78]);
          box(c, hx, 0.08, hz, wood, RT.deck());
          // the rail: posts at the corners and a top rail round it
          for (const [a, e] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) box([c[0] + t[0] * hx * a * 0.97 + nn[0] * hz * e * 0.97, c[1] + 0.16, c[2] + t[1] * hx * a * 0.97 + nn[1] * hz * e * 0.97], 0.04, 0.48, 0.04, rc, RT.rail());
          for (const [a, e, lx, lz] of [[0, -1, hx, 0.03], [0, 1, hx, 0.03], [-1, 0, 0.03, hz], [1, 0, 0.03, hz]]) fbox(out, [c[0] + t[0] * hx * a * 0.97 + nn[0] * hz * e * 0.97, c[1] + 1.12, c[2] + t[1] * hx * a * 0.97 + nn[1] * hz * e * 0.97], AX, AY, AZ, lx, 0.025, lz, rc, RT.rail());
          roofStats.decks++;
        }
      }
      if (area > 30 && r(30) < (st === "victorian" ? 0.06 : 0.12)) solarRows(Math.min(3, 1 + Math.floor(r(31) * 3)), Math.min(3.5, (s1 - s0) * 0.35));
      const ns = r(10) < 0.6 ? 1 + Math.floor(r(11) * 2.5) : 0, bubble = r(12) < 0.4;
      for (let i = 0; i < ns; i++) {
        const c = spot(0.45, 0.6, 6);
        if (!c) continue;
        box(c, 0.45, 0.14, 0.6, grey(0.8), RT.galv());
        if (bubble) box([c[0], c[1] + 0.28, c[2]], 0.38, 0.07, 0.53, grey(0.9), RT.dome());
        else fbox(out, [c[0], c[1] + 0.285, c[2]], AX, AY, AZ, 0.43, 0.005, 0.58, grey(0.9), RT.sky(), 0b110111);
        roofStats.skylights++;
      }
      for (let i = 0, nv = 1 + Math.floor(r(13) * 3); i < nv; i++) { const c = spot(0.05, 0.05, 4); if (c) { box(c, 0.05, 0.25 + 0.2 * r(14 + i), 0.05, grey(0.7), RT.galv()); roofStats.vents++; } }
      if (district === "chinatown") chinatown();
      return;
    }
    // blocks, hotels, offices, works
    if (area > 110 && r(40) < 0.85) {
      const c = spot(1.3, 1.6, 10);
      if (c) {
        box(c, 1.3, 1.3, 1.6, grey(0.78), RT.struct()); roofStats.stairs++;
        if (b.stories >= 6 && r(41) < 0.65) { const c2 = spot(1.6, 1.5, 8); if (c2) { box(c2, 1.6, 1.6 + 0.3 * r(42), 1.5, grey(0.76), RT.struct()); roofStats.lifts++; } }
      }
    }
    const nu = works && b.use !== "retail" ? Math.min(3, Math.floor(area / 400)) : Math.min(6, Math.round(area / 160 * (0.5 + r(43))));
    for (let i = 0; i < nu; i++) {
      const hx = 0.7 + 0.7 * r(44 + i), hz = 0.5 + 0.35 * r(50 + i), c = spot(hx, hz, 6);
      if (!c) continue;
      const hy = 0.5 + 0.25 * r(56 + i);
      box(c, hx, hy, hz, grey(0.82 + 0.1 * r(60 + i)), RT.unit());
      fbox(out, [c[0], c[1] + 2 * hy + 0.004, c[2]], AX, AY, AZ, Math.min(hx, hz) * 0.7, 0.004, Math.min(hx, hz) * 0.7, grey(0.3), RT.grille(), 0b110111);
      roofStats.units++;
    }
    for (let i = 0, nv = 2 + Math.floor(r(66) * 3); i < nv; i++) { const c = spot(0.25, 0.25, 4); if (c) { box(c, 0.25, 0.3 + 0.2 * r(67 + i), 0.25, grey(0.7), RT.galv()); roofStats.vents++; } }
    if (old && b.stories >= 6 && r(70) < 0.1) {
      const c = spot(1.6, 1.6, 8);
      if (c) {
        for (const [a, e] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) box([c[0] + t[0] * a * 1.1 + nn[0] * e * 1.1, c[1], c[2] + t[1] * a * 1.1 + nn[1] * e * 1.1], 0.08, 1.2, 0.08, grey(0.3), RT.galv());
        fcyl(out, [c[0], c[1] + 2.4, c[2]], [0, 1, 0], [AX[0], 0, AX[2]], 1.55, 3.2, 10, col8([0.4, 0.29, 0.2]), RT.tank());
        fcyl(out, [c[0], c[1] + 5.6, c[2]], [0, 1, 0], [AX[0], 0, AX[2]], 1.6, 0.25, 10, col8([0.35, 0.33, 0.3]), RT.tank());
        roofStats.tanks++;
      }
    }
    if (works && area > 200) {
      // skylights in a row down the middle of a works' or a store's roof
      const n = Math.min(6, Math.floor((s1 - s0) / 6));
      for (let i = 0; i < n; i++) { const c = spot(0.9, 1.2, 3); if (c) { box(c, 0.9, 0.18, 1.2, grey(0.8), RT.galv()); fbox(out, [c[0], c[1] + 0.365, c[2]], AX, AY, AZ, 0.87, 0.005, 1.17, grey(0.9), RT.sky(), 0b110111); roofStats.skylights++; } }
      if (r(80) < 0.15) solarRows(Math.min(6, Math.floor((d1 - d0) / 3)), Math.min(8, (s1 - s0) * 0.35));
    }
    if (district === "chinatown") chinatown();

    /** Rows of solar panels on frames, facing south, tilted 12 degrees. */
    function solarRows(n: number, hx: number) {
      // the panels' face: up, leaning 12 degrees to the south (the scene's -z)
      const face = [0, Math.cos(0.21), -Math.sin(0.21)];
      let made = 0;
      for (let i = 0; i < n; i++) {
        const c = spot(hx, 0.9, 6);
        if (!c) continue;
        // along the roof's side that runs most nearly east and west
        const ew = Math.abs(t[0]) > Math.abs(t[1]) ? [Math.sign(t[0]) || 1, 0, 0] : [1, 0, 0];
        fbox(out, [c[0], c[1] + 0.35, c[2]], ew, face, cross3(ew, face), hx, 0.025, 0.85, [255, 255, 255, 255], RT.solar(), 1 << 2);
        made++;
      }
      if (made) roofStats.solar++;
    }
    /** Chinatown's roofs: a shed of corrugated sheet, plants in pots and tubs along the parapet. */
    function chinatown() {
      if (r(90) < 0.35) { const c = spot(1.1, 1.0, 6); if (c) { box(c, 1.1, 1.1, 1.0, grey(0.75), RT.shed()); roofStats.sheds++; } }
      for (let i = 0, n = r(91) < 0.5 ? 3 + Math.floor(r(92) * 5) : 0; i < n; i++) {
        const c = spot(0.25, 0.25, 4);
        if (!c) continue;
        box(c, 0.22, 0.16, 0.22, col8([0.42, 0.2, 0.12]), M.pot());
        box([c[0], c[1] + 0.32, c[2]], 0.28, 0.2 + 0.15 * r(93 + i), 0.28, col8(PLANT_GREENS[Math.floor(r(100 + i) * PLANT_GREENS.length)]), M.leaves());
        roofStats.pots++;
      }
    }
  });
  roofStats.tris += out.idx.n / 3 - t0;
}
/** The house being made as a tower: its top (y), whether its top is floodlit in the evening (an office over 50 m, two in three). */
let towerNow = { top: 0, crown: false };

/** The bays and turned shop panes of one house: per outer wall and floor one room behind the wall, and the bay's floor and ceiling out to its panes. */
function bayRooms(out: Mesh, foot: Foot, probe: number[][] | null) {
  const groups = new Map<string, typeof bays>();
  for (const p of bays) { const key = `${p.e.k},${Math.round(p.look.y0 * 2)},${p.shop ? Math.round(p.shop.mid * 2) : "b"}`; groups.set(key, [...(groups.get(key) ?? []), p]); }
  for (const g of groups.values()) {
    const e = g[0].e, k = { ...g[0].look, y0: Math.min(...g.map((p) => p.look.y0)), y1: Math.max(...g.map((p) => p.look.y1)) };
    const sh = g[0].shop, lo = sh ? sh.mid - sh.wide / 2 : Math.min(...g.flatMap((p) => p.a)) - 0.25, hi = sh ? sh.mid + sh.wide / 2 : Math.max(...g.flatMap((p) => p.a)) + 0.25;
    // a shop's room begins behind its deepest pane: in front of them is the recess of its door, outdoors
    const win = [Math.min(...g.map((p) => p.pane[0][1])), Math.max(...g.map((p) => p.pane[1][1]))], w0 = sh ? Math.min(0, ...g.flatMap((p) => p.d)) - 0.12 : -0.02;
    // the room for all the panes; where that does not fit (a bay round a corner, a shop's front on a cut corner), for as many of them side by side as fit, the others dark
    const order = [...g].sort((p, q) => Math.min(...p.a) - Math.min(...q.a)), A0 = (p: (typeof g)[0]) => Math.min(...p.a), A1 = (p: (typeof g)[0]) => Math.max(...p.a);
    let got: number[] | null = null, keep = order, fr: FrontRoom | null = null;
    coveredNow = false;
    const ownRoom = new Set<(typeof g)[0]>();
    for (let len = order.length; len >= 1 && !got; len--) for (let i = 0; i + len <= order.length && !got; i++) {
      const sub = order.slice(i, i + len), all = len === order.length, b0 = all ? lo : A0(sub[0]) - 0.25, b1 = all ? hi : A1(sub[len - 1]) + 0.25;
      got = room(out, foot, e.o, e.t, e.n, b0 + 0.03, b1 - 0.03, w0, k, probe, A0(sub[0]), A1(sub[len - 1]), win);
      if (got) { keep = sub; fr = lastFront; }
    }
    if (sh && got && !coveredNow && (ringNow === "A" || ringNow === "B")) shopRoomsNow.push({ o: [e.o[0], 0, e.o[1]], t: e.t, n: e.n, got, w0, panes: keep.map((p) => [...p.pane[0], ...p.pane[3], p.pane[1][1]]), inside: lastInside, fr });
    // (a bay that gets a floor and ceiling of its own out to its panes needs nothing more)
    const fan = !sh && keep.length === g.length && !g.some((p) => p.d.some((d) => d > 1.5));
    if (got && fr && !fan) for (const p of keep) fr.panes.push({ c: p.pane, n: p.n });
    // a pane left over (the slanted one of a bay on a corner): a room of its own against the other wall it faces, else dark
    for (const p of g) {
      if (got && keep.includes(p)) continue;
      const C = [(p.pane[0][0] + p.pane[2][0]) / 2, (p.pane[0][2] + p.pane[2][2]) / 2], e2 = foot.nearest(C[0], C[1], e.k);
      const along = (q: number[]) => (q[0] - e2.o[0]) * e2.t[0] + (q[2] - e2.o[1]) * e2.t[2], a2 = [along(p.pane[0]), along(p.pane[3])].sort((u, v) => u - v);
      const own = e2.k >= 0 && e2.n[0] * p.n[0] + e2.n[2] * p.n[2] > 0.2 &&
        room(out, foot, e2.o, e2.t, e2.n, a2[0] - 0.22, a2[1] + 0.22, sh ? Math.min(0, ...[p.pane[0], p.pane[3]].map((q) => (q[0] - e2.o[0]) * e2.n[0] + (q[2] - e2.o[1]) * e2.n[2])) - 0.12 : -0.02, k, probe, a2[0], a2[1], win);
      if (own) { ownRoom.add(p); lastFront?.panes.push({ c: p.pane, n: p.n }); continue; }
      if (!got) { roomsLeft++; got = null; }
      dark(out, p.pane, p.n);
    }
    const ok = !!got && keep.length === g.length;
    // what hangs behind the panes of a bay: right behind the glass, one for each column of panes (a sash's upper and lower glass are one column)
    const cols = new Map<string, { ll: number[]; lr: number[]; yb: number; yt: number; n: number[]; hide: boolean; h: number }>();
    for (const p of g) {
      const key = [p.pane[0][0], p.pane[0][2], p.pane[3][0], p.pane[3][2]].map((v) => Math.round(v * 20)).join(","), was = cols.get(key);
      const hide = !(got && keep.includes(p)) && !ownRoom.has(p);
      if (was) { was.yb = Math.min(was.yb, p.pane[0][1]); was.yt = Math.max(was.yt, p.pane[1][1]); was.hide &&= hide; }
      else cols.set(key, { ll: p.pane[0], lr: p.pane[3], yb: p.pane[0][1], yt: p.pane[1][1], n: p.n, hide, h: fh(p.look.key * 0.37 + 1.3) });
    }
    for (const c of cols.values()) {
      const o = [(c.ll[0] + c.lr[0]) / 2, (c.ll[2] + c.lr[2]) / 2], l = Math.hypot(c.lr[0] - c.ll[0], c.lr[2] - c.ll[2]) || 1, t = [(c.lr[0] - c.ll[0]) / l, 0, (c.lr[2] - c.ll[2]) / l];
      const Pb = (q: number, y: number, w: number) => [o[0] + t[0] * q + c.n[0] * w, y, o[1] + t[2] * q + c.n[2] * w];
      dress(out, Pb, t, c.n, l / 2, c.yb, c.yt, null, k.use, g[0].look.house, g[0].look.storey, c.h, c.hide);
    }
    // a bay stands out a metre and a half at the most: anything further means the wall it was put against is not its own
    if (sh || !ok || g.some((p) => p.d.some((d) => d > 1.5))) continue;
    // its floor and ceiling stay within its panes' height (under the sills, over the heads): the bay's own walls and roof are round that, its room's floor and ceiling may not be
    k.y0 = Math.max(got![0], win[0] - 0.03); k.y1 = Math.min(got![1], win[1] + 0.03);
    // floor and ceiling of the bay: from the wall line out to the bottoms of its panes, a fan from the middle of the wall line
    const pts = g.flatMap((p) => [[p.a[0], p.d[0]], [p.a[1], p.d[1]]]).filter((q) => q[1] > 0.01).sort((p, q) => p[0] - q[0]);
    if (!pts.length) continue;
    // one fan for each bay of the group, from the wall line under its outermost panes: one over all of them closed the wall between two bays too, standing out of it.
    // Bays are told apart by the wall between their panes (more than 0.3 m where no pane is), not by the distance between corners: a wide pane has its two far apart.
    // A pier between two front panes of one bay (both corners out at the front, less than a metre apart) is no such wall: the bay's floor goes on behind it.
    const spans = g.map((p) => [Math.min(...p.a), Math.max(...p.a)]).sort((u, v) => u[0] - v[0]), cuts: number[] = [], dMax = Math.max(...pts.map((q) => q[1]));
    const depthAt = (a: number) => Math.min(...pts.filter((q) => Math.abs(q[0] - a) < 0.02).map((q) => q[1]), Infinity);
    for (let q = 1, reach = spans[0][1]; q < spans.length; q++) {
      const gap = spans[q][0] - reach, pier = gap < 1 && depthAt(reach) > 0.6 * dMax && depthAt(spans[q][0]) > 0.6 * dMax;
      if (gap > 0.3 && !pier) cuts.push((spans[q][0] + reach) / 2);
      reach = Math.max(reach, spans[q][1]);
    }
    const each: number[][][] = cuts.map(() => []).concat([[]]);
    for (const q of pts) each[cuts.filter((c) => q[0] > c).length].push(q);
    const P = (q: number[], y: number) => [e.o[0] + e.t[0] * q[0] + e.n[0] * q[1], y, e.o[1] + e.t[2] * q[0] + e.n[2] * q[1]];
    const fc = [...k.floor.map((v) => srgb(v / 0.85)), 255], cc = [245, 244, 240, 255];
    for (const one of each.filter((o) => o.length)) {
      const a0 = one[0][0], a1 = one[one.length - 1][0], c = [(a0 + a1) / 2, 0];
      // round the middle of the wall line from one end to the other (corners at one a, such as a side pane's, in the order they are met)
      one.sort((p, q) => Math.atan2(q[1], q[0] - c[0]) - Math.atan2(p[1], p[0] - c[0]));
      const ring = [[a0, 0], ...one, [a1, 0]];
      for (let q = 0; q + 1 < ring.length; q++) {
        for (const [y, nn, col, m] of [[k.y0, [0, 1, 0], fc, M.roomFloor()], [k.y1, [0, -1, 0], cc, M.roomCeiling()]] as const) {
          const v = out.verts;
          for (const p of [c, ring[q], ring[q + 1]]) out.vert(P(p, y), nn, 0, 0, col, 0);
          out.tri(v, v + 1, v + 2, m);
        }
      }
      // its sides where no pane closes them (glass in one plane out in front of the wall): a wall from behind the wall line out to the glass, down to the room's floor, so
      // that a look slanting through the end of a pane does not get into the wall beside it
      const pc = [...k.paint.map((v) => srgb(v / 0.85)), 255], yb = Math.min(got![0], k.y0) - 0.05, uv = [0, 0, 1, 0, 1, 1, 0, 1];
      for (const [p, q, left] of [[ring[0], ring[1], true], [ring[ring.length - 1], ring[ring.length - 2], false]] as const) {
        if (Math.abs(q[0] - p[0]) > 0.05 || q[1] < 0.05) continue;
        const a = q[0], d = q[1] + 0.01, wl = -0.03;
        out.quad(left ? [P([a, d], yb), P([a, wl], yb), P([a, wl], k.y1), P([a, d], k.y1)] : [P([a, wl], yb), P([a, d], yb), P([a, d], k.y1), P([a, wl], k.y1)], left ? e.t : [-e.t[0], 0, -e.t[2]], uv, pc, 0, M.roomWall());
        baySides++;
      }
    }
  }
  bays.length = 0;
}

// ------------------------------------------------------------------------------------------------ sign boards: letters, light boxes, neon

const NAMES0 = LAYERS.findIndex((l) => l.name === "names0");
const BOARD = { plain: 0, lamps: 1, box: 2, letters: 3, halo: 4, neon: 5, lens: 6, band: 7 } as const;
/** A name decal of the generator, or the lens of a lamp over a board: corners (lower left, upper left, upper right, lower right), uv at the first and third, which name, how it shines. */
type Board = { q: number[][]; uv: number[]; n: number[]; name: number; mark: number; tint: number[] };
/** The 96 invented names of the shops, in the order of the sheets of names (blender/facades/build_textures.py, SIGNS), and how they were set there. */
const SIGN_NAMES = [
  "Spanner & Daughters Hardware|HERB & ROOT|The Button Drawer|PAINT & GLASS|LAMPS LAMPS LAMPS|KITCHEN WARES|The Paper Heron|TOYS|VITAMINS|HOUSEWARES|DRY GOODS|PHARMACY|Wobbly Wheel Variety|LOCKSMITH  KEYS|Wag & Whistle Pet Supply|Tall Order Shelving",
  "Velvet Moth|Stitch & Bobbin|SHOES|Hat Trick Hats|Little Socks|BRIDAL|THRIFT|SECOND HAND CLOTHING|TAILOR & ALTERATIONS|STARCHED CLEANERS",
  "COFFEE|Little Crumb Bakery|Slow Drip Society|MORNING LOAF|TEA ANNEX|Gelato Piccino|Donut Parliament|JUICE|BOBA BUREAU|Crepe Errant|Teacup & Saucer|PIE",
  "Taqueria Ola Chica|Forno Nonna Pia|PHO LANTERN|Jade Kettle|SUSHI NAMIKO|Thai Basil Boat|NOODLE HOUSE|The Briny Pail|Patty Parade|El Comal Azul|SALT & EMBER|KIKU RAMEN|Mama Odile|TIN SPOON DINER|Saffron Cart|DUMPLINGS|Trattoria Zitta|SMOKE ALLEY BBQ|Curry Leaf Lane|Crab & Lemon",
  "SUDS & SPIN LAUNDROMAT|WASH DRY FOLD|Bubble Time Laundry|COIN LAUNDRY|LAUNDROMAT",
  "BARBER SHOP|NAILS & SPA|Shear Mischief Salon|Beard & Brothers|HAIR|INKWELL TATTOO|Skin & Lash",
  "Gallery Oblique|FLOWERS|OPTICIAN|FRAMES & PRINTS|Blue Door Ceramics|Small Hours Gallery|POSTERS & PRINTS|PLANTS|Room for Lamps",
  "TIDEWRACK LIQUORS|ALCOVE MARKET|FRESH PRODUCE|LIQUOR & DELI|CORNER GROCERY|7 DAY MARKET|Mercado Girasol|TOBACCO  NEWS|Sunny Side Produce",
  "WINE BAR|The Barnacle Tap|NIGHT HERON|COCKTAILS|Low Tide Lounge",
  "The Crooked Spine Books|USED BOOKS",
  "FOR LEASE",
].flatMap((g) => g.split("|"));
type Font = { asc: number; desc: number; cap: number; g: Record<string, { adv: number; c: number[][] }> };
let GLYPHS: Record<string, Font> | null = null;
/** The sheets' twelve fonts, and the signs' own (houses_glyphs.py --fonts: glyphs_signs.json) where it is there. */
const glyphs = () => (GLYPHS ??= { ...(JSON.parse(readFileSync(join(TEX, "glyphs.json"), "utf8")) as Record<string, Font>), ...(existsSync(join(TEX, "glyphs_signs.json")) ? (JSON.parse(readFileSync(join(TEX, "glyphs_signs.json"), "utf8")) as Record<string, Font>) : {}) });
/**
 * The type a board is set in, by its kind (BOARD): neon in thin scripts and round letters, lit and halo letters in strong sans, painted boards in serifs, slabs and
 * show cards, the Mission's in its own bold display faces, gold leaf in classic capitals. Null where the signs' fonts are not there (the sheets' then).
 */
const TYPE = {
  neon: ["Sacramento-Regular.ttf", "Yellowtail-Regular.ttf", "Pacifico-Regular.ttf", "Lobster-Regular.ttf", "Righteous-Regular.ttf", "KaushanScript-Regular.ttf"],
  letters: ["Oswald-SemiBold.ttf", "Montserrat-Bold.ttf", "ArchivoBlack-Regular.ttf", "BebasNeue-Regular.ttf", "Anton-Regular.ttf", "Poppins-SemiBold.ttf", "Staatliches-Regular.ttf"],
  painted: ["Cinzel-Bold.ttf", "PlayfairDisplay-Bold.ttf", "AbrilFatface-Regular.ttf", "Rye-Regular.ttf", "Sancreek-Regular.ttf", "AlfaSlabOne-Regular.ttf", "Limelight-Regular.ttf", "Oswald-SemiBold.ttf", "Lobster-Regular.ttf"],
  mission: ["Shrikhand-Regular.ttf", "LilitaOne-Regular.ttf", "Bungee-Regular.ttf", "KaushanScript-Regular.ttf", "Sancreek-Regular.ttf", "AlfaSlabOne-Regular.ttf", "Rye-Regular.ttf", "ArchivoBlack-Regular.ttf"],
  gold: ["Cinzel-Bold.ttf", "PlayfairDisplay-Bold.ttf", "AbrilFatface-Regular.ttf", "Limelight-Regular.ttf"],
  vinyl: ["Montserrat-Bold.ttf", "Oswald-SemiBold.ttf", "Poppins-SemiBold.ttf", "BebasNeue-Regular.ttf"],
};
function typeFor(set: keyof typeof TYPE, q: number): Font | null {
  const g = glyphs(), list = TYPE[set].filter((f) => g[f]);
  return list.length > 4 || set === "gold" || set === "vinyl" ? g[list[Math.floor(q * list.length) % list.length]] ?? null : null;
}
const SCRIPTS = ["Lobster-Regular.ttf", "Pacifico-Regular.ttf", "Sacramento-Regular.ttf", "Yellowtail-Regular.ttf", "KaushanScript-Regular.ttf", "Shrikhand-Regular.ttf"];
/** A name in the case its font wants: title case in scripts. */
const cased = (F: Font, s: string) => (SCRIPTS.some((f) => glyphs()[f] === F) ? title(s).replace("Bbq", "BBQ").replace(/'S\b/g, "'s") : s);
const title = (s: string) => s.toLowerCase().replace(/(^|[^a-z])([a-z])/g, (_, a: string, b: string) => a + b.toUpperCase());
/** The font and the spelling a name was set in on the sheets (as build_textures.py chose them). */
function signFont(name: number): [Font, string] {
  const files = Object.keys(glyphs()).sort(), c = Math.floor(name / 32), i = name % 32;
  let f = files[(i * 7 + c * 5) % files.length], s = SIGN_NAMES[name] ?? "OPEN";
  if (f.includes("Monoton")) f = files.filter((q) => /Righteous|Limelight|Abril/.test(q))[i % 3];
  if (s === s.toUpperCase() && /[A-Z]/.test(s) && /Lobster|Pacifico/.test(f)) s = title(s).replace("Bbq", "BBQ");
  return [glyphs()[f], s];
}

/** A closed outline with fewer points: none further than tol from the line it is dropped from (Douglas and Peucker, on the ring cut at its farthest pair). */
function simplify(c: number[], tol: number): number[] {
  const n = c.length / 2;
  if (n <= 4) return c;
  let far = 0, fd = -1;
  for (let i = 1; i < n; i++) { const d = (c[i * 2] - c[0]) ** 2 + (c[i * 2 + 1] - c[1]) ** 2; if (d > fd) { fd = d; far = i; } }
  const keep = new Uint8Array(n);
  const dp = (a: number, b: number) => {
    const ax = c[a * 2], ay = c[a * 2 + 1], bx = c[(b % n) * 2], by = c[(b % n) * 2 + 1], l = Math.hypot(bx - ax, by - ay) || 1e-9;
    let best = -1, bd = tol;
    for (let i = a + 1; i < b; i++) { const d = Math.abs((bx - ax) * (ay - c[(i % n) * 2 + 1]) - (ax - c[(i % n) * 2]) * (by - ay)) / l; if (d > bd) { bd = d; best = i; } }
    if (best < 0) return;
    keep[best % n] = 1; dp(a, best); dp(best, b);
  };
  keep[0] = keep[far] = 1; dp(0, far); dp(far, n);
  const out: number[] = [];
  for (let i = 0; i < n; i++) if (keep[i]) out.push(c[i * 2], c[i * 2 + 1]);
  return out.length >= 6 ? out : c;
}
const area = (c: number[]) => { let a = 0; for (let i = 0, j = c.length - 2; i < c.length; j = i, i += 2) a += (c[j] - c[i]) * (c[j + 1] + c[i + 1]); return a / 2; };
const inC = (c: number[], x: number, y: number) => { let o = false; for (let i = 0, j = c.length - 2; i < c.length; j = i, i += 2) if (c[i + 1] > y !== c[j + 1] > y && x < ((c[j] - c[i]) * (y - c[i + 1])) / (c[j + 1] - c[i + 1]) + c[i]) o = !o; return o; };

/** A word set in a font to fit w x h metres, centred on 0, 0: per letter its shapes, each an outline and the holes in it. tol: metres a simplified outline may stray. */
type Contour = { c: number[]; hole: boolean; g?: number };
function setText(F: Font, str: string, w: number, h: number, tol: number): { shapes: number[][][]; contours: Contour[] } {
  const raw: { x: number; c: number[][] }[] = [];
  let x = 0, x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const ch of str) {
    const g = F.g[ch] ?? F.g["?"];
    if (!g) continue;
    if (g.c.length) raw.push({ x, c: g.c });
    for (const c of g.c) for (let i = 0; i < c.length; i += 2) { x0 = Math.min(x0, c[i] + x); x1 = Math.max(x1, c[i] + x); y0 = Math.min(y0, c[i + 1]); y1 = Math.max(y1, c[i + 1]); }
    x += g.adv;
  }
  const shapes: number[][][] = [], contours: Contour[] = [];
  if (!raw.length) return { shapes, contours };
  const k = Math.min(w / (x1 - x0), h / (y1 - y0)), mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  raw.forEach((g, gi) => classify(g.c.map((c) => simplify(c.map((v, i) => (i % 2 ? (v - my) * k : (v + g.x - mx) * k)), tol)), shapes, contours, gi));
  return { shapes, contours };
}
/** The outlines of one letter (number g in its text) sorted into shapes: a hole lies in an odd number of the letter's other outlines and belongs to the smallest outline round it. */
function classify(all: number[][], shapes: number[][][], contours: Contour[], g = 0) {
  const cs = all.filter((c) => c.length >= 6 && Math.abs(area(c)) > 1e-7);
  const hole = cs.map((c, i) => cs.filter((d, j) => j !== i && inC(d, c[0], c[1])).length % 2 === 1);
  cs.forEach((c, i) => contours.push({ c, hole: hole[i], g }));
  for (let i = 0; i < cs.length; i++) {
    if (hole[i]) continue;
    const shape = [cs[i]];
    for (let j = 0; j < cs.length; j++) if (hole[j] && inC(cs[i], cs[j][0], cs[j][1])) {
      const owner = cs.map((d, o) => (!hole[o] && inC(d, cs[j][0], cs[j][1]) ? o : -1)).filter((o) => o >= 0).sort((a, b) => Math.abs(area(cs[a])) - Math.abs(area(cs[b])))[0];
      if (owner === i) shape.push(cs[j]);
    }
    shapes.push(shape);
  }
}
/** One capital at k metres per em, centred across on its own width and up and down on the height of the capitals; its width in metres. */
function capital(F: Font, ch: string, k: number, tol: number) {
  const g = F.g[ch] ?? F.g["?"], shapes: number[][][] = [], contours: Contour[] = [];
  if (!g?.c.length) return { shapes, contours, w: 0 };
  let x0 = Infinity, x1 = -Infinity;
  for (const c of g.c) for (let i = 0; i < c.length; i += 2) { x0 = Math.min(x0, c[i]); x1 = Math.max(x1, c[i]); }
  const cap = capOf(F), mx = (x0 + x1) / 2;
  classify(g.c.map((c) => simplify(c.map((v, i) => (i % 2 ? (v - cap / 2) * k : (v - mx) * k)), tol)), shapes, contours);
  return { shapes, contours, w: (x1 - x0) * k };
}
/** Height of the capitals in em, from the H itself (one font's table has it wrong). */
const capOf = (F: Font) => { const H = F.g.H; let y = 0; for (const c of H?.c ?? []) for (let i = 1; i < c.length; i += 2) y = Math.max(y, c[i]); return y || F.cap; };

/** Colours of light, by the tone in a board's mark as the generator has them (F_TONES, shader.ts): red, orange, warm white, pink, sky blue, blue, green, cool white; brightest channel 1. */
const TONES = [[1, 0.07, 0.035], [1, 0.27, 0.04], [1, 0.72, 0.43], [1, 0.13, 0.36], [0.1, 0.72, 1], [0.1, 0.22, 1], [0.08, 1, 0.3], [0.92, 0.97, 1]];
const TONE_LUM = TONES.map((c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]);
const SIGN_HOURS = [17.5, 23.5];
/** Neon in cd/m² by tone: white tubes 2000, deep reds and blues a little more, so that the boards behind don't burn out. */
const NEON_EMIT = TONE_LUM.map((l) => 2000 + 500 * (1 - l));

/**
 * The letters of a text, for the lights that stand for them (a thin tube or a small face is found by a ray only by luck): by letter (g of its outlines) the outlines,
 * their length, the box round them and the area of the face.
 */
function byLetter(contours: Contour[]) {
  const L = new Map<number, { cs: number[][]; len: number; box: number[]; area: number }>();
  for (const { c, hole, g = 0 } of contours) {
    const e = L.get(g) ?? L.set(g, { cs: [], len: 0, box: [Infinity, Infinity, -Infinity, -Infinity], area: 0 }).get(g)!;
    e.cs.push(c); e.area += Math.abs(area(c)) * (hole ? -1 : 1);
    for (let i = 0, j = c.length - 2; i < c.length; j = i, i += 2) {
      e.len += Math.hypot(c[i] - c[j], c[i + 1] - c[j + 1]);
      e.box = [Math.min(e.box[0], c[i]), Math.min(e.box[1], c[i + 1]), Math.max(e.box[2], c[i]), Math.max(e.box[3], c[i + 1])];
    }
  }
  return [...L.values()].filter((e) => e.len > 0);
}
/** n points spread evenly by length along closed outlines (pairs), at the middle of each n-th. */
function along(cs: number[][], len: number, n: number) {
  const out: number[][] = [];
  let s = 0, k = 0;
  for (const c of cs) for (let i = 0; i < c.length; i += 2) {
    const j = (i + 2) % c.length, l = Math.hypot(c[j] - c[i], c[j + 1] - c[i + 1]);
    for (; k < n && ((k + 0.5) / n) * len <= s + l; k++) { const f = l > 0 ? (((k + 0.5) / n) * len - s) / l : 0; out.push([c[i] + (c[j] - c[i]) * f, c[i + 1] + (c[j + 1] - c[i + 1]) * f]); }
    s += l;
  }
  return out;
}
let signLights = [0, 0, 0, 0];
/**
 * Point lights along neon: for a letter 2 or 3 along its strokes (1 for a dot), for a rim one every 40 cm, at the hours of the tube; P gives a place from a point of the outline.
 * A tube d across that shows L cd/m² sends out L·π²·d lumens per metre (L the luminance of its emit: the engine weighs a light's colour by its luminance); each lamp its share.
 */
const neonPerMetre = (tone: number, d: number) => NEON_EMIT[tone] * TONE_LUM[tone] * Math.PI * Math.PI * d;
/**
 * The points wait here, by the face they shine from (neonFace), and are drawn together at the end of the tile (neonFlush): points of one face that lie close are one lamp of
 * their summed lumens at their weighted middle, closer as the tile has room under LIGHT_BUDGET (Chinatown alone held some 4,000 points of neon).
 */
const neonPend: { g: number; p: number[]; lm: number; tone: number; rim: boolean }[] = [];
let neonFaceId = 0;
const neonFace = () => ++neonFaceId;
function neonLights(cs: number[][], len: number, P: (a: number, b: number) => number[], tone: number, d: number, rim: boolean, g = neonFace()) {
  const n = rim ? Math.max(1, Math.round(len / 0.4)) : len < 0.15 ? 1 : len < 1.2 ? 2 : 3;
  for (const [a, b] of along(cs, len, n)) neonPend.push({ g: rim ? -g : g, p: P(a, b), lm: (neonPerMetre(tone, d) * len) / n, tone, rim });
}
/** At most this many lights a tile (the engine's lights are drawn from a list per tile). */
const LIGHT_BUDGET = 4000;
function neonMerge(R: number) {
  const out: { g: number; p: number[]; lm: number; tone: number; rim: boolean }[] = [];
  const at = new Map<string, number[]>();
  for (const q of neonPend) {
    const key = q.g + "|" + q.tone, list = at.get(key) ?? [];
    let hit = -1;
    for (const i of list) { const c = out[i]; if (Math.hypot(c.p[0] - q.p[0], c.p[1] - q.p[1], c.p[2] - q.p[2]) < R) { hit = i; break; } }
    if (hit < 0) { list.push(out.length); at.set(key, list); out.push({ ...q, p: q.p.slice() }); continue; }
    const c = out[hit], w = c.lm + q.lm;
    for (let k = 0; k < 3; k++) c.p[k] = (c.p[k] * c.lm + q.p[k] * q.lm) / w;
    c.lm = w;
  }
  return out;
}
const neonStats = { points: 0, lamps: 0, reach: 0 };
function neonFlush() {
  if (!part) return;
  const room = Math.max(200, LIGHT_BUDGET - part.json.lights.length);
  let R = 0.5, got = neonMerge(R);
  for (const r of [0.8, 1.2, 1.8, 2.6, 3.6]) { if (got.length <= room) break; R = r; got = neonMerge(r); }
  for (const c of got) part.light({ kind: "point", pos: c.p.map(r3), radius: 0.02, lumens: Math.max(1, Math.round(c.lm)), color: TONES[c.tone], when: "night", why: c.rim ? "neon round a sign" : "neon letter" });
  neonStats.points = neonPend.length; neonStats.lamps = got.length; neonStats.reach = R;
  signLights[0] = got.length;
}
/** The box round letters (x0, y0, x1, y1) and their summed area, or null for none. */
function wordBox(es: { box: number[]; area: number }[]): number[] | null {
  if (!es.length) return null;
  const u = [Infinity, Infinity, -Infinity, -Infinity, 0];
  for (const e of es) { u[0] = Math.min(u[0], e.box[0]); u[1] = Math.min(u[1], e.box[1]); u[2] = Math.max(u[2], e.box[2]); u[3] = Math.max(u[3], e.box[3]); u[4] += e.area; }
  return u;
}
/** A flat glowing face (a lit letter, a light box, the back of a halo letter) as a rect light: centre c, facing d, w along t, h up; luminance in cd/m² over area a, colour col. */
function faceLight(c: number[], d: number[], t: number[], w: number, h: number, lum: number, a: number, col: number[], why: string, k: number) {
  if (!(a > 0)) return;
  const mx = Math.max(...col, 1e-3);
  part?.light({ kind: "rect", pos: c.map(r3), dir: d.map(r3), right: t.map(r3), size: [r3(Math.max(0.01, w)), r3(Math.max(0.01, h))], lumens: Math.max(1, Math.round(Math.PI * lum * a)), color: col.map((v) => r3(v / mx)), when: SIGN_HOURS, why });
  signLights[k]++;
}
const SM = {
  paint: () => mat("sign paint", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.5, metal: 0 }),
  gold: () => mat("gold leaf", { family: "pbr", base: [0.85, 0.62, 0.3], rough: 0.22, metal: 1 }),
  ret: () => mat("letter returns", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.45, metal: 0 }),
  face: (t: number) => mat(`lit letters ${t}`, { family: "pbr", flags: ["lit"], base: [0.75, 0.75, 0.75], rough: 0.3, metal: 0, emit: TONES[t].map((v) => Math.round(v * 900)), when: SIGN_HOURS }),
  neon: (t: number) => mat(`neon ${t}`, { family: "pbr", flags: ["lit", "nocast"], base: [0.8, 0.8, 0.8], rough: 0.08, metal: 0, emit: TONES[t].map((v) => Math.round(v * NEON_EMIT[t])), when: "night" }),
  halo: (t: number) => mat(`halo light ${t}`, { family: "pbr", flags: ["lit"], base: [0.7, 0.7, 0.7], rough: 0.4, metal: 0, emit: TONES[t].map((v) => Math.round(v * 1500)), when: SIGN_HOURS }),
  steel: () => mat("brushed steel", { family: "pbr", base: [0.62, 0.6, 0.58], rough: 0.32, metal: 1 }),
  box: (c: number[]) => { const l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] || 1; return mat(`light box ${c.map((v) => v.toFixed(2)).join(" ")}`, { family: "pbr", flags: ["lit"], base: [0.8, 0.8, 0.8], rough: 0.4, metal: 0, emit: c.map((v) => Math.round((v / l) * 300)), when: SIGN_HOURS }); },
  lens: (t: number) => mat(`sign lamp lens ${t}`, { family: "pbr", flags: ["lit", "nocast"], base: [0.8, 0.8, 0.8], rough: 0.2, metal: 0, emit: TONES[t].map((v) => Math.round(v * 20000)), when: SIGN_HOURS }),
};
let signCount = [0, 0, 0, 0, 0, 0, 0], signTris = 0, signTrisBy = [0, 0, 0, 0, 0, 0, 0];

/** The boards of one house: each name made as letters for the way its board shines (BOARD in the generator's mark), lenses of its lamps lit. */
function signs(out: Mesh, boards: Board[], fine: boolean) {
  const t0 = out.idx.n;
  for (const b of boards) {
    let kind = b.mark >> 5;
    const tone = (b.mark >> 2) & 7;
    // on Columbus and Broadway near the corner many painted boards are neon instead
    if ((kind === BOARD.plain || kind === BOARD.lamps) && STREETS.length) {
      const cx = (b.q[0][0] + b.q[2][0]) / 2, cz = (b.q[0][2] + b.q[2][2]) / 2, st = street(cx, cz);
      if (Math.hypot(cx - CROSS[0], cz - CROSS[1]) < 110 && st.d < st.s.w / 2 + 9 && fh(b.name * 0.917 + cx * 0.31 + cz * 0.17) < 0.45) kind = BOARD.neon;
    }
    signCount[kind]++;
    const tk = out.idx.n;
    if (kind === BOARD.lens) {
      const c = [0, 1, 2].map((k) => (b.q[0][k] + b.q[2][k]) / 2);
      out.quad(b.q, [0, -1, 0], [0, 0, 0, 1, 1, 1, 1, 0], [255, 255, 255, 255], 0, SM.lens(tone));
      part?.light({ kind: "point", pos: [c[0], c[1] - 0.02, c[2]].map((v) => Math.round(v * 100) / 100), radius: 0.04, lumens: 600, kelvin: tone === 7 ? 4000 : 2700, when: SIGN_HOURS, why: "lamp over a sign or a door" });
      continue;
    }
    const [ll, ul, ur, lr] = b.q, W = Math.hypot(lr[0] - ll[0], lr[2] - ll[2]), H = ul[1] - ll[1];
    if (W < 0.2 || H < 0.08) continue;
    const t = [(lr[0] - ll[0]) / W, 0, (lr[2] - ll[2]) / W], nl = Math.hypot(b.n[0], b.n[2]) || 1, n = [b.n[0] / nl, 0, b.n[2] / nl];
    const C = [0, 1, 2].map((k) => (ll[k] + ur[k]) / 2), [s0, v0, s1, v1] = b.uv;
    const cw = W / Math.max(1e-3, s1 - s0), ch = H / Math.max(1e-3, v1 - v0);
    const Q = (x: number, y: number, w: number) => [C[0] + t[0] * x + n[0] * w, C[1] + y, C[2] + t[2] * x + n[2] * w];
    const [F0, str0] = signFont(b.name), bq = fh(b.name * 0.77 + C[0] * 0.031 + C[2] * 0.017);
    const lumB = 0.2126 * lin(b.tint[0]) + 0.7152 * lin(b.tint[1]) + 0.0722 * lin(b.tint[2]);
    const F = (districtNow === "chinatown" ? null : kind === BOARD.neon ? typeFor("neon", bq) : kind === BOARD.letters || kind === BOARD.halo || kind === BOARD.box ? typeFor("letters", bq)
      : districtNow === "mission" && bq < 0.75 ? typeFor("mission", bq / 0.75) : lumB < 0.08 && bq < 0.5 ? typeFor("gold", bq * 2) : typeFor("painted", bq)) ?? F0;
    // the shop's own name (houses_names.ts), unless its part of town names it (districtName) or the board is too small for one
    const titled = CELL && b.name !== 95 && districtNow !== "chinatown" ? shopTitle(b.name, districtNow, b.name * 13.1 + houseKeyNow, C[0] + ORIGIN[0], C[2] + ORIGIN[2]) : null;
    const str = titled ? cased(F, titled) : F === F0 ? str0 : cased(F, SIGN_NAMES[b.name] ?? "OPEN");
    // how far a simplified outline may stray: a share of the letters' height, finer for tubes of light (a kink in a glowing line shows)
    const th = Math.min(ch * 0.656, H * 0.8), tol = Math.max(0.0012, th * (fine ? 0.008 : 0.02) * (kind === BOARD.neon ? 1.2 : 1));
    // in Chinatown most boards carry an invented name in Chinese, and under it in English where the board is high enough
    const china = districtNow === "chinatown" && fh(b.name * 3.7 + C[0] * 0.13 + C[2] * 0.07) < 0.8;
    const own = china || titled ? null : districtName(districtNow, b.name * 0.531 + C[0] * 0.017 + C[2] * 0.011, F);
    const { shapes, contours } = china ? chinaBoard(b.name * 0.371 + C[0] * 0.013, F, Math.min(cw * 0.88, W - 0.08), th, H, tol) : setText(F, own ?? str, Math.min(cw * 0.88, W - 0.08), th, tol);
    const lum = 0.2126 * lin(b.tint[0]) + 0.7152 * lin(b.tint[1]) + 0.0722 * lin(b.tint[2]);
    const face = (w: number, nrm: number[], col: number[], m: number, x = 0) => {
      for (const sh of shapes) {
        const flatPts = sh.flat(), holes: number[] = [];
        let k = 0;
        for (let i = 0; i < sh.length - 1; i++) { k += sh[i].length / 2; holes.push(k); }
        const tri = earcut(flatPts, holes, 2), v = out.verts;
        for (let i = 0; i < flatPts.length; i += 2) out.vert(Q(flatPts[i], flatPts[i + 1], w), nrm, flatPts[i], flatPts[i + 1], col, x);
        for (let i = 0; i < tri.length; i += 3) out.tri(v + tri[i], v + tri[i + 1], v + tri[i + 2], m);
      }
    };
    const sides = (w0: number, w1: number, col: number[], m: number) => {
      for (const { c, hole } of contours) {
        const sg = (area(c) > 0 ? 1 : -1) * (hole ? -1 : 1);
        for (let i = 0, j = c.length - 2; i < c.length; j = i, i += 2) {
          const dx = c[i] - c[j], dy = c[i + 1] - c[j + 1], l = Math.hypot(dx, dy) || 1, nx = (sg * dy) / l, ny = (-sg * dx) / l;
          out.quad([Q(c[j], c[j + 1], w0), Q(c[j], c[j + 1], w1), Q(c[i], c[i + 1], w1), Q(c[i], c[i + 1], w0)], [t[0] * nx, ny, t[2] * nx], [0, 0, 0, 1, 1, 1, 1, 0], col, 0, m);
        }
      }
    };
    const tubes = (w: number, r: number, m: number) => {
      for (const { c } of contours) {
        const k = c.length / 2, v = out.verts;
        for (let i = 0; i < k; i++) {
          const a = (i + k - 1) % k, z = (i + 1) % k, tx = c[z * 2] - c[a * 2], ty = c[z * 2 + 1] - c[a * 2 + 1], l = Math.hypot(tx, ty) || 1, px = -ty / l, py = tx / l;
          // the half towards the street: its back is never seen against the board, three rows of vertices with round normals
          for (let q = 0; q < 3; q++) {
            const ca = Math.cos((q * Math.PI) / 2), sa = Math.sin((q * Math.PI) / 2), off = [px * ca * r, py * ca * r], nrm = [t[0] * px * ca + n[0] * sa, py * ca, t[2] * px * ca + n[2] * sa];
            out.vert(Q(c[i * 2] + off[0], c[i * 2 + 1] + off[1], w + sa * r), nrm, i / k, q / 2, [255, 255, 255, 255], 0);
          }
        }
        for (let i = 0; i < k; i++) for (let q = 0; q < 2; q++) {
          const a = v + i * 3 + q, b2 = v + i * 3 + q + 1, c2 = v + ((i + 1) % k) * 3 + q + 1, d = v + ((i + 1) % k) * 3 + q;
          out.tri(a, b2, c2, m); out.tri(a, c2, d, m);
        }
      }
    };
    if (kind === BOARD.box) {
      // a light box: its face glows in the board's colour, the name on it in dark film
      out.quad([Q(-W / 2, -H / 2, 0.001), Q(-W / 2, H / 2, 0.001), Q(W / 2, H / 2, 0.001), Q(W / 2, -H / 2, 0.001)], n, [0, 0, 0, 1, 1, 1, 1, 0], [...b.tint.slice(0, 3), 255], 0, SM.box(b.tint.map(lin)));
      face(0.003, n, lum > 0.4 ? [40, 36, 34, 255] : [236, 232, 224, 255], SM.paint());
      faceLight(Q(0, 0, 0.002), n, t, W, H, 300, W * H, b.tint.slice(0, 3).map(lin), "light box", 3);
    } else if (kind === BOARD.letters) {
      // channel letters: faces of lit acrylic, returns of painted metal, 5 cm deep, 1.5 cm off the board
      face(0.065, n, [255, 255, 255, 255], SM.face(tone));
      if (fine) sides(0.015, 0.065, [46, 44, 42, 255], SM.ret());
      // one light for the word, as wide as its letters, of their summed area: a light for each letter made Chinatown's tiles hold thousands
      { const u = wordBox(byLetter(contours)); if (u) faceLight(Q((u[0] + u[2]) / 2, (u[1] + u[3]) / 2, 0.066), n, t, u[2] - u[0], u[3] - u[1], 900 * TONE_LUM[tone], u[4], TONES[tone], "lit letter", 1); }
    } else if (kind === BOARD.halo) {
      // letters of steel lit from behind: their backs glow onto the board
      face(0.07, n, [255, 255, 255, 255], SM.steel());
      if (fine) sides(0.03, 0.07, [255, 255, 255, 255], SM.steel());
      face(0.03, [-n[0], 0, -n[2]], [255, 255, 255, 255], SM.halo(tone));
      { const u = wordBox(byLetter(contours)); if (u) faceLight(Q((u[0] + u[2]) / 2, (u[1] + u[3]) / 2, 0.028), [-n[0], 0, -n[2]], t, u[2] - u[0], u[3] - u[1], 1500 * TONE_LUM[tone], u[4], TONES[tone], "halo of a letter", 2); }
    } else if (kind === BOARD.neon) {
      // neon tubes along the letters, 4 cm off the board
      const tr = fine ? 0.006 : 0.008;
      tubes(0.04, tr, SM.neon(tone));
      const g = neonFace();
      for (const e of byLetter(contours)) neonLights(e.cs, e.len, (a, q) => Q(a, q, 0.04), tone, 2 * tr, false, g);
    } else {
      // painted by hand: gold leaf on dark boards now and then, else a paint that stands out from the board
      const gold = lum < 0.08 && fh(b.name * 1.7 + C[0]) < 0.45;
      face(0.0015, n, gold ? [255, 255, 255, 255] : lum > 0.35 ? [[38, 34, 32], [92, 24, 22], [22, 46, 38], [26, 32, 64]][tone & 3].concat(255) : [[238, 230, 212], [236, 196, 92], [226, 226, 222], [244, 220, 170]][tone & 3].concat(255), gold ? SM.gold() : SM.paint());
    }
    signTrisBy[kind] += (out.idx.n - tk) / 3;
  }
  signTris += (out.idx.n - t0) / 3;
}

// ------------------------------------------------------------------------------------------------ empty shops

/**
 * Shops that stand empty (kind 10, FOR LEASE): their glass is papered from inside with sheets of brown or white paper that overlap, taped at the edges, creased, short
 * of the frame here and there, a corner torn and hanging; or whitened with a rag in swirls (whitewash_c, cutout); or left clear. A broker's sign stands against the glass
 * (invented firms, 555 numbers). The room behind is dark (no lamps), with a stepladder, buckets, a drop cloth, sheets of drywall against a wall and the mail on the floor.
 * Pictures: houses_shop_tex.py.
 */
const EM = {
  paper: () => mat("shop paper", { family: "pbr", flags: ["thin"], color: pic("paper_c.webp"), detail: pic("paper_d.png"), base: [0.85, 0.85, 0.85], rough: 0.85, metal: 0, bump: 0.9, p: [0.12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  tape: () => mat("masking tape", { family: "pbr", flags: ["thin"], base: [0.8, 0.8, 0.8], rough: 0.55, metal: 0, p: [0.3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  wash: () => mat("whitewashed glass", { family: "pbr", flags: ["cutout", "thin"], color: pic("whitewash_c.webp"), base: [0.85, 0.85, 0.85], rough: 0.9, metal: 0, p: [0.35, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  cloth: () => mat("drop cloth", { family: "pbr", color: pic("linen_c.webp"), detail: pic("linen_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 0.8 }),
  plastic: () => mat("bucket plastic", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.45, metal: 0 }),
  alu: () => mat("aluminium ladder", { family: "pbr", base: [0.74, 0.75, 0.76], rough: 0.4, metal: 1 }),
  board: () => mat("sign board", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.4, metal: 0 }),
};
const BROKERS = ["HARROW & FINCH", "BAYLINE COMMERCIAL", "VELLACOURT REALTY", "ORMANDINE PROPERTIES", "BRISWAY LEASING", "PELLUCID REAL ESTATE", "ALDER & STONE", "QUILLON GROUP"];
/** Boards: the board, the big words, the small words. */
const BROKER_LOOKS = [[[0.5, 0.04, 0.03], [0.82, 0.8, 0.76], [0.82, 0.8, 0.76]], [[0.8, 0.79, 0.75], [0.5, 0.04, 0.03], [0.04, 0.05, 0.12]], [[0.04, 0.12, 0.35], [0.82, 0.8, 0.76], [0.75, 0.62, 0.2]], [[0.8, 0.79, 0.75], [0.04, 0.12, 0.35], [0.04, 0.04, 0.04]], [[0.75, 0.6, 0.06], [0.03, 0.03, 0.03], [0.03, 0.03, 0.03]], [[0.06, 0.22, 0.12], [0.82, 0.8, 0.76], [0.82, 0.8, 0.76]]];
const emptyStats = { shops: 0, paper: 0, wash: 0, clear: 0, sheets: 0, torn: 0, gaps: 0, signs: 0, ladders: 0, tris: 0 };
const col8 = (c: number[]) => [...c.map((v) => srgb(Math.min(1, v / 0.85))), 255];
function emptyShops(out: Mesh) {
  for (const sr of shopRoomsNow) {
    if (sr.inside?.kind !== 10 || sr.inside.second) continue;
    const t0 = out.idx.n / 3, [y0, y1, a0, a1, w1] = sr.got, w0 = sr.w0 ?? -0.12, key = Math.abs(Math.round(sr.o[0] * 13 + sr.o[2] * 7)), r = (q: number) => fh(key * 0.377 + q * 3.91);
    const o = sr.o, t = sr.t, n = sr.n, P = (a: number, y: number, w: number) => [o[0] + t[0] * a + n[0] * w, y, o[2] + t[2] * a + n[2] * w];
    emptyStats.shops++;
    const how = r(1) < 0.5 ? "paper" : r(1) < 0.75 ? "wash" : "clear";
    emptyStats[how]++;
    if (process.env.WALL_LOG) { const c = P((a0 + a1) / 2, y0, w0); console.log("empty", how, (c[0] + ORIGIN[0]).toFixed(1), y0.toFixed(1), (c[2] + ORIGIN[2]).toFixed(1), "n", n[0].toFixed(2), n[2].toFixed(2), "W", (a1 - a0).toFixed(1)); }
    const W = a1 - a0, D = w0 - w1;
    /** A flat polygon (rings in a 2d frame, earcut), mapped by f to the scene, facing nrm. */
    const poly = (rings: number[][], f: (u: number, v: number) => number[], nrm: number[], uvk: number, c: number[], m: number) => {
      const flat: number[] = [], holes: number[] = [];
      let cnt = 0;
      rings.forEach((g, i) => { if (i) holes.push(cnt); flat.push(...g); cnt += g.length / 2; });
      const tri = earcut(flat, holes.length ? holes : undefined, 2), v0 = out.verts;
      if (!tri.length) return;
      for (let q = 0; q < flat.length; q += 2) out.vert(f(flat[q], flat[q + 1]), nrm, flat[q] * uvk, flat[q + 1] * uvk, c, 0);
      for (let q = 0; q < tri.length; q += 3) {
        const p0 = tri[q], p1 = tri[q + 1], p2 = tri[q + 2], cr = (flat[p1 * 2] - flat[p0 * 2]) * (flat[p2 * 2 + 1] - flat[p0 * 2 + 1]) - (flat[p2 * 2] - flat[p0 * 2]) * (flat[p1 * 2 + 1] - flat[p0 * 2 + 1]);
        if (cr > 0) out.tri(v0 + p0, v0 + p1, v0 + p2, m); else out.tri(v0 + p0, v0 + p2, v0 + p1, m);
      }
    };
    /** A box from its middle along three directions with half sizes. */
    const obox = (c: number[], ax: number[], ay: number[], az: number[], hx: number, hy: number, hz: number, col: number[], m: number) => {
      const p = (i: number, j: number, k: number) => [0, 1, 2].map((q) => c[q] + ax[q] * hx * i + ay[q] * hy * j + az[q] * hz * k);
      for (const [d, e1, e2] of [[ax, ay, az], [ay, az, ax], [az, ax, ay]] as number[][][]) for (const sgn of [-1, 1]) {
        const id = (v: number[]) => (v === ax ? 0 : v === ay ? 1 : 2), h = [hx, hy, hz], s = [0, 0, 0];
        const corner = (a: number, b: number) => { s[id(d)] = sgn; s[id(e1)] = a; s[id(e2)] = b; return p(s[0], s[1], s[2]); };
        out.quad([corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)], d.map((x) => x * sgn), [0, 0, h[id(e1)] * 2, 0, h[id(e1)] * 2, h[id(e2)] * 2, 0, h[id(e2)] * 2], col, 0, m);
      }
    };
    // ---- the glass
    let signPane = -1, bestW = 0;
    sr.panes.forEach((pn, pi) => { const wd = Math.hypot(pn[3] - pn[0], pn[5] - pn[2]); if (wd > bestW && pn[6] - pn[1] > 1.2) { bestW = wd; signPane = pi; } });
    sr.panes.forEach((pn, pi) => {
      const p0 = [pn[0], pn[1], pn[2]], wp = Math.hypot(pn[3] - pn[0], pn[5] - pn[2]), yb = pn[1], yt = pn[6], hp = yt - yb;
      if (wp < 0.3 || hp < 0.4) return;
      const e = [(pn[3] - pn[0]) / wp, 0, (pn[5] - pn[2]) / wp];
      let np = [e[2], 0, -e[0]];
      if (np[0] * n[0] + np[2] * n[2] < 0) np = np.map((x) => -x);
      /** On the pane: u along it from its left corner, v up from its foot, d inwards from the glass. */
      const G = (u: number, v: number, d: number) => [p0[0] + e[0] * u - np[0] * d, yb + v, p0[2] + e[2] * u - np[2] * d];
      const kp = (q: number) => r(q + pi * 17.3);
      if (how === "paper") {
        const white = kp(2) < 0.22, vert = hp > wp * 0.7 || kp(3) < 0.75, tones = white ? [[0.72, 0.71, 0.67], [0.7, 0.69, 0.66]] : [[0.45, 0.32, 0.2], [0.5, 0.37, 0.23], [0.4, 0.29, 0.18], [0.47, 0.35, 0.23]];
        const sw = vert ? 0.61 + (kp(4) < 0.5 ? 0.3 : 0) : 0.76 + (kp(4) < 0.5 ? 0.15 : 0), along = vert ? wp : hp, across = vert ? hp : wp, ns = Math.ceil((along + 0.04) / (sw - 0.05));
        const step = (along + 0.04 - sw) / Math.max(1, ns - 1);
        const tape = kp(5) < 0.7 ? col8([0.72, 0.64, 0.46]) : col8([0.2, 0.42, 0.72]);
        for (let s = 0; s < ns; s++) {
          if (ns > 2 && kp(10 + s) < 0.06) { emptyStats.gaps++; continue; }
          // one sheet: s0..s1 along the pane, l0..l1 across it (short of the frame now and then), in a grid that creases and bellies away from the glass between the tape
          let s0 = -0.02 + step * s + (kp(20 + s) - 0.5) * 0.02, s1 = s0 + sw;
          if (kp(30 + s) < 0.12) { s1 -= 0.05 + 0.12 * kp(31 + s); emptyStats.gaps++; }
          s0 = Math.max(-0.01, s0); s1 = Math.min(along + 0.01, s1);
          const l0 = kp(40 + s) < 0.15 ? 0.04 + 0.18 * kp(41 + s) : -0.01, l1 = across + 0.01 - (kp(42 + s) < 0.15 ? 0.03 + 0.2 * kp(43 + s) : 0);
          if (s1 - s0 < 0.1 || l1 - l0 < 0.2) continue;
          const nu = 3, nl = Math.max(2, Math.ceil((l1 - l0) / 0.4)), d0 = 0.008 + 0.004 * s, c = col8(tones[Math.floor(kp(50 + s) * tones.length)]), m = EM.paper(), v0 = out.verts;
          const torn = kp(60 + s) < 0.22, tc = Math.floor(kp(61 + s) * 2), tw = 0.08 + 0.12 * kp(62 + s), th = 0.08 + 0.15 * kp(63 + s);
          const at = (i: number, j: number) => {
            let sa = s0 + ((s1 - s0) * i) / nu, la = l0 + ((l1 - l0) * j) / nl;
            const su = i / nu, sl = j / nl;
            // a torn corner at the top (across end): its corner pulled in along the tear
            if (torn && j === nl && i === (tc ? nu : 0)) { sa += tc ? -tw : tw; la -= th; }
            const d = d0 + 0.012 * Math.sin(Math.PI * su) * Math.sin(Math.PI * Math.min(1, sl * 1.4)) * (0.5 + kp(70 + s)) + 0.004 * fh(sa * 7.1 + la * 3.3 + s);
            return vert ? G(sa, la, d) : G(la, sa, d);
          };
          for (let j = 0; j <= nl; j++) for (let i = 0; i <= nu; i++) out.vert(at(i, j), np, (vert ? s0 + ((s1 - s0) * i) / nu : l0 + ((l1 - l0) * j) / nl), (vert ? l0 + ((l1 - l0) * j) / nl : s0 + ((s1 - s0) * i) / nu), c, 0);
          for (let j = 0; j < nl; j++) for (let i = 0; i < nu; i++) { const a = v0 + j * (nu + 1) + i, b = a + 1, cc = a + nu + 1, dd = cc + 1; out.tri(a, b, dd, m); out.tri(a, dd, cc, m); }
          emptyStats.sheets++;
          if (torn) {
            // the corner folded down into the room: a triangle from the ends of the tear, its tip hanging
            const ca = tc ? s1 : s0, sg = tc ? -1 : 1, A = [ca + sg * tw, l1], B = [ca, l1 - th], tip = [ca + sg * tw * 0.7, l1 - th - 0.12 - 0.1 * kp(64 + s)];
            const map = (q: number[], d: number) => (vert ? G(q[0], q[1], d) : G(q[1], q[0], d));
            out.quad([map(A, d0), map(B, d0), map(tip, d0 + 0.05), map(tip, d0 + 0.05)], np, [0, 0, 0.1, 0, 0.1, 0.1, 0, 0.1], c, 0, m);
            emptyStats.torn++;
          }
          // tape at the corners and on the edges, on the glass side of the paper
          const tapes: number[][] = [[s0, l0 + 0.06], [s1, l0 + 0.06], [s0, l1 - 0.06], [s1, l1 - 0.06]];
          if (l1 - l0 > 1.3) tapes.push([s0, (l0 + l1) / 2], [s1, (l0 + l1) / 2]);
          for (const [ts, tl] of tapes) {
            if (kp(80 + ts * 9 + tl * 5) < 0.18) continue;
            const ang = (kp(81 + ts * 7 + tl * 3) - 0.5) * 0.6, tlen = 0.09 + 0.06 * kp(82 + ts + tl), hw = 0.024, ca2 = Math.cos(ang), sa2 = Math.sin(ang);
            const cs = [[-hw, -tlen / 2], [hw, -tlen / 2], [hw, tlen / 2], [-hw, tlen / 2]].map(([x, y]) => [ts + x * ca2 - y * sa2, tl + x * sa2 + y * ca2]);
            out.quad(cs.map((q) => (vert ? G(q[0], q[1], 0.003) : G(q[1], q[0], 0.003))), np, [0, 0, 1, 0, 1, 1, 0, 1], tape, 0, EM.tape());
          }
        }
      } else if (how === "wash") {
        const m0 = 0.015 + 0.04 * kp(2), ou = kp(3) * 3, ov = kp(4) * 3;
        out.quad([G(m0, m0, 0.004), G(wp - m0, m0, 0.004), G(wp - m0, hp - m0, 0.004), G(m0, hp - m0, 0.004)], np, [m0 / 1.2 + ou, m0 / 1.2 + ov, (wp - m0) / 1.2 + ou, m0 / 1.2 + ov, (wp - m0) / 1.2 + ou, (hp - m0) / 1.2 + ov, m0 / 1.2 + ou, (hp - m0) / 1.2 + ov], [255, 255, 255, 255], 0, EM.wash());
      }
      // the broker's board against the glass, facing out
      if (pi === signPane && r(5) < 0.8) {
        const big = wp > 1.6 && r(6) < 0.5, bw = big ? 0.91 : 0.61, bh = big ? 0.61 : 0.46, look = BROKER_LOOKS[Math.floor(r(7) * BROKER_LOOKS.length)];
        const cu = Math.min(wp - bw / 2 - 0.08, Math.max(bw / 2 + 0.08, wp * (0.3 + 0.4 * r(8)))), cv = Math.min(hp - bh / 2 - 0.1, 0.95 + 0.5 * r(9)), tilt = (r(10) - 0.5) * 0.05;
        if (cv - bh / 2 < 0.05) return;
        const B2 = (x: number, y: number, d: number) => { const xx = x * Math.cos(tilt) - y * Math.sin(tilt), yy = x * Math.sin(tilt) + y * Math.cos(tilt); return G(cu + xx, cv + yy, d); };
        const out1 = np;
        poly([[-bw / 2, -bh / 2, bw / 2, -bh / 2, bw / 2, bh / 2, -bw / 2, bh / 2]], (x, y) => B2(x, y, 0.0025), out1, 1, col8(look[0]), EM.board());
        // its back, seen from the room
        poly([[-bw / 2, -bh / 2, bw / 2, -bh / 2, bw / 2, bh / 2, -bw / 2, bh / 2]], (x, y) => B2(x, y, 0.0035), out1.map((x) => -x), 1, col8([0.75, 0.74, 0.7]), EM.board());
        const fl = glyphs()["Anton-Regular.ttf"], fs = glyphs()["Poppins-SemiBold.ttf"];
        const sqft = Math.round((W * D * 10.764) / 50) * 50, lines: [Font, string, number, number, number][] = [
          [fl, "FOR LEASE", bh * 0.27, bh * 0.22, 1],
          [fs, `RETAIL  ${sqft.toLocaleString("en-US")} SF`, bh * 0.08, bh * -0.04, 2],
          [fs, BROKERS[Math.floor(r(11) * BROKERS.length)], bh * 0.1, bh * -0.19, 1],
          [fs, `415.555.01${String(Math.floor(r(12) * 100)).padStart(2, "0")}`, bh * 0.09, bh * -0.34, 2],
        ];
        for (const [F2, str, h, y, ci] of lines) {
          const txt = setText(F2, str, bw * 0.86, h, 0.0015);
          for (const sh of txt.shapes) poly(sh.map((ring) => ring.map((v, q) => (q % 2 ? v + y : v))), (x, yy) => B2(x, yy, 0.0018), out1, 1, col8(look[ci]), SM.paint());
        }
        emptyStats.signs++;
      }
    });
    // ---- the room: what was left by whoever works on it
    if (W < 1.6 || D < 2.2) { emptyStats.tris += out.idx.n / 3 - t0; continue; }
    const up = [0, 1, 0], ta = [t[0], 0, t[2]], na = [n[0], 0, n[2]];
    const fixed = sr.inside.fixed;
    // a drop cloth on the floor, creased
    {
      const cw = Math.min(W - 0.4, 2.2 + 1.2 * r(20)), cd = Math.min(D - 1, 1.6 + 1.2 * r(21)), ca = a0 + 0.2 + r(22) * (W - 0.4 - cw), cwf = w0 - 0.6 - r(23) * Math.max(0, D - 1.2 - cd), rot = (r(24) - 0.5) * 0.5;
      const nu = 6, nv = 5, v0 = out.verts, m = EM.cloth(), base = [0.66, 0.62, 0.55];
      for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) {
        const lu = (i / nu - 0.5) * cw, lv = (j / nv) * cd, cu2 = lu * Math.cos(rot) - lv * Math.sin(rot), cv2 = lu * Math.sin(rot) + lv * Math.cos(rot);
        const hh = (i === 0 || i === nu || j === 0 || j === nv ? 0.003 : 0.006 + 0.05 * fh(i * 3.1 + j * 7.7 + key) ** 3), spot = fh(i * 9.1 + j * 2.3 + key * 0.1) < 0.12;
        out.vert(P(ca + cw / 2 + cu2, y0 + hh, cwf - cv2), up, lu / 1.2, lv / 1.2, col8(spot ? [0.78, 0.76, 0.7] : base.map((x) => x * (0.92 + 0.12 * fh(i + j * 5 + key)))), 0);
      }
      for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) { const a = v0 + j * (nu + 1) + i, b = a + 1, c = a + nu + 1, d = c + 1; out.tri(a, d, b, m); out.tri(a, c, d, m); }
      fixed.push({ what: "drop cloth", centre: P(ca + cw / 2, y0, cwf - cd / 2).filter((_, q) => q !== 1).map(r3), size: [r3(cw), r3(cd)] });
    }
    // a stepladder, open
    {
      const la = a0 + 0.5 + r(30) * (W - 1), lw = w0 - 1.0 - r(31) * Math.max(0, D - 2.2), lh = 1.5 + 0.35 * r(32), spread = 0.32 * lh, yaw = (r(33) - 0.5) * 1.2, alu = r(34) < 0.6;
      const m = alu ? EM.alu() : EM.plastic(), c = alu ? [255, 255, 255, 255] : col8(r(35) < 0.5 ? [0.75, 0.5, 0.05] : [0.7, 0.22, 0.04]), cs = Math.cos(yaw), sn = Math.sin(yaw);
      const dir = [ta[0] * cs + na[0] * sn, 0, ta[2] * cs + na[2] * sn], fwd = [-dir[2], 0, dir[0]], base = P(la, y0, lw), hw = 0.24;
      const leg = (side: number, back: boolean) => {
        const foot = [base[0] + dir[0] * hw * side + fwd[0] * (back ? -spread : spread) * 0.5, y0, base[2] + dir[2] * hw * side + fwd[2] * (back ? -spread : spread) * 0.5];
        const top = [base[0] + dir[0] * (hw - 0.04) * side, y0 + lh, base[2] + dir[2] * (hw - 0.04) * side], mid = [0, 1, 2].map((q) => (foot[q] + top[q]) / 2), len = Math.hypot(top[0] - foot[0], top[1] - foot[1], top[2] - foot[2]);
        // square axes: along the leg, across it level, and the third
        const ax = [(top[0] - foot[0]) / len, (top[1] - foot[1]) / len, (top[2] - foot[2]) / len], cr = [ax[1] * fwd[2] - ax[2] * fwd[1], ax[2] * fwd[0] - ax[0] * fwd[2], ax[0] * fwd[1] - ax[1] * fwd[0]], cl = Math.hypot(cr[0], cr[1], cr[2]) || 1;
        const ay = cr.map((x) => x / cl), az = [ay[1] * ax[2] - ay[2] * ax[1], ay[2] * ax[0] - ay[0] * ax[2], ay[0] * ax[1] - ay[1] * ax[0]];
        obox(mid, ax, ay, az, len / 2, 0.012, 0.03, c, m);
      };
      for (const s of [-1, 1]) for (const b of [false, true]) leg(s, b);
      for (let k = 1; k <= 4; k++) {
        const f = (k / 5) * lh, off = spread * 0.5 * (1 - f / lh), wd = hw - 0.04 * (f / lh);
        obox([base[0] + fwd[0] * off, y0 + f, base[2] + fwd[2] * off], dir, up, fwd, wd, 0.012, 0.045, c, m);
      }
      obox([base[0], y0 + lh + 0.02, base[2]], dir, up, fwd, hw, 0.025, 0.09, col8([0.12, 0.12, 0.12]), EM.plastic());
      fixed.push({ what: "stepladder", centre: [r3(base[0]), r3(base[2])], height: r3(lh), keepClear: 0.6 });
      emptyStats.ladders++;
    }
    // buckets, a few together, some with lids
    {
      const nb = 2 + Math.floor(r(40) * 3), ba = a0 + 0.4 + r(41) * (W - 0.8), bw2 = w1 + 0.4 + r(42) * Math.min(1.5, D - 1);
      for (let k = 0; k < nb; k++) {
        const c0 = P(ba + (k % 2) * 0.34 + (r(43 + k) - 0.5) * 0.05, y0, bw2 + Math.floor(k / 2) * 0.34), R2 = 0.15, H = 0.36, sides = 12, m = EM.plastic(), c = col8(r(50 + k) < 0.55 ? [0.8, 0.79, 0.76] : r(50 + k) < 0.8 ? [0.72, 0.3, 0.05] : [0.3, 0.32, 0.34]);
        const v0 = out.verts;
        for (let q = 0; q <= sides; q++) {
          const an = (q / sides) * Math.PI * 2, cx = Math.cos(an), cz = Math.sin(an);
          out.vert([c0[0] + cx * R2 * 0.88, y0, c0[2] + cz * R2 * 0.88], [cx, 0, cz], q / sides, 0, c, 0);
          out.vert([c0[0] + cx * R2, y0 + H, c0[2] + cz * R2], [cx, 0, cz], q / sides, 1, c, 0);
        }
        for (let q = 0; q < sides; q++) { const a = v0 + q * 2; out.tri(a, a + 2, a + 3, m); out.tri(a, a + 3, a + 1, m); }
        const lid = r(60 + k) < 0.6, ly = lid ? y0 + H + 0.012 : y0 + H - 0.05, cap = out.verts;
        out.vert([c0[0], ly, c0[2]], up, 0.5, 0.5, lid ? c : col8([0.7, 0.68, 0.62]), 0);
        for (let q = 0; q <= sides; q++) { const an = (q / sides) * Math.PI * 2; out.vert([c0[0] + Math.cos(an) * R2 * (lid ? 1.02 : 0.96), ly, c0[2] + Math.sin(an) * R2 * (lid ? 1.02 : 0.96)], up, 0, 0, lid ? c : col8([0.7, 0.68, 0.62]), 0); }
        for (let q = 0; q < sides; q++) out.tri(cap, cap + 2 + q, cap + 1 + q, m);
      }
      fixed.push({ what: "buckets", centre: P(ba + 0.17, y0, bw2 + 0.17).filter((_, q) => q !== 1).map(r3), size: [0.7, 0.7] });
    }
    // sheets of drywall leaning on a side wall
    if (r(70) < 0.6 && D > 3) {
      const side = r(71) < 0.5 ? -1 : 1, wa = side < 0 ? a0 : a1, wm = w1 + 0.8 + r(72) * Math.max(0, D - 3), lean = 0.12, hy = 1.22, len = 1.22;
      const foot = side < 0 ? wa + 0.35 : wa - 0.35, cx = (foot + wa - side * 0.02) / 2, top = y0 + Math.cos(lean) * 2.44;
      const ax = na, ay = [ta[0] * side * Math.sin(lean), Math.cos(lean), ta[2] * side * Math.sin(lean)].map((x) => x), az = [ay[1] * ax[2] - ay[2] * ax[1], ay[2] * ax[0] - ay[0] * ax[2], ay[0] * ax[1] - ay[1] * ax[0]];
      obox(P(cx, (y0 + top) / 2, wm), ax, ay, az, len / 2, hy, 0.03, col8([0.78, 0.77, 0.74]), EM.board());
      fixed.push({ what: "drywall", centre: P(cx, y0, wm).filter((_, q) => q !== 1).map(r3), size: [0.4, 1.22] });
    }
    // the mail, pushed through the door and never picked up
    for (let k = 0; k < 6 + Math.floor(r(80) * 10); k++) {
      const ma = (a0 + a1) / 2 + (r(81 + k) - 0.5) * Math.min(1.6, W - 0.4), mw = w0 - 0.15 - 0.6 * r(90 + k) ** 2, an = r(100 + k) * Math.PI, ww = 0.1 + 0.08 * r(110 + k), hh = 0.22 + 0.06 * r(120 + k);
      const c = P(ma, y0 + 0.003 + k * 0.0012, mw), e1 = [ta[0] * Math.cos(an) + na[0] * Math.sin(an), 0, ta[2] * Math.cos(an) + na[2] * Math.sin(an)], e2 = [-e1[2], 0, e1[0]];
      const tone = r(130 + k), mc = col8(tone < 0.5 ? [0.8, 0.79, 0.75] : tone < 0.7 ? [0.72, 0.6, 0.38] : tone < 0.85 ? [0.6, 0.66, 0.72] : [0.7, 0.3, 0.25]);
      out.quad([[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, z]) => [c[0] + e1[0] * x * ww / 2 + e2[0] * z * hh / 2, c[1], c[2] + e1[2] * x * ww / 2 + e2[2] * z * hh / 2]), up, [0, 0, 1, 0, 1, 1, 0, 1], mc, 0, EM.board());
    }
    emptyStats.tris += out.idx.n / 3 - t0;
  }
}

// ------------------------------------------------------------------------------------------------ front doors

/**
 * Front doors: what the generator's entries (facade.ts `doorways`) and shop fronts (`shopProbe`) leave bare, made here for the house in rings A and B.
 * The landing in a house's recess and the floor of a shop's are laid in tile: white hexagons, square mosaic, the flower hexagons, checks, terrazzo or marble, framed by a
 * border (a Greek key, a black band with a white line, a rug of diamonds, charcoal terrazzo between brass strips) and dark with dirt along the walls; now and then a shop's
 * name is set in it. A door's brass threshold is worn bright where feet go and dark at its ends; old houses have a marble step before it, hollowed in the middle. Many doors
 * have a mat, coir, rubber or carpet, now and then askew or with a corner curled up. House numbers are the city's (houses_addr.py; letters after the last where a lot has
 * more doors than numbers): gold leaf on the transom, metal figures on the wall beside or over the door, on a shop's transom or door.
 * In ring A also bells (a button, a plate of buttons with name cards, or a call box with a keypad), letter slots in doors with a rail at the height of a hand, mailboxes
 * where there is no slot or there are many flats, and the folding gates of shops pushed together at the ends of their track, a padlock hanging from one.
 * Pictures: houses_entry_tex.py.
 */
const ENT = {
  hex: () => mat("entry hexagon mosaic", { family: "pbr", color: pic("ent_hex_c.webp"), detail: pic("ent_hex_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 1, p: [0, 0.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  sq: () => mat("entry square mosaic", { family: "pbr", color: pic("ent_sq_c.webp"), detail: pic("ent_sq_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 1, p: [0, 0.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  band: () => mat("entry border", { family: "pbr", color: pic("ent_band_c.webp"), detail: pic("ent_band_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 1, p: [0, 0.12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  mats: () => mat("door mat", { family: "pbr", color: pic("ent_mats_c.webp"), detail: pic("ent_mats_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 1 }),
  brass: () => mat("worn brass", { family: "pbr", base: [0.82, 0.62, 0.35], rough: 0.3, metal: 1 }),
  dark: () => mat("slot shadow", { family: "pbr", base: [0.02, 0.02, 0.02], rough: 0.9, metal: 0 }),
  enamel: () => mat("enamel", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.3, metal: 0, p: [0, 0.3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  paint: () => mat("gate paint", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.5, metal: 0 }),
  galv: () => mat("galvanized steel", { family: "pbr", base: [0.6, 0.61, 0.62], rough: 0.45, metal: 1 }),
  chrome: () => mat("satin chrome", { family: "pbr", base: [0.62, 0.62, 0.62], rough: 0.25, metal: 1 }),
  card: () => mat("name card", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.85, metal: 0 }),
  lcd: () => mat("call box glass", { family: "pbr", base: [0.02, 0.025, 0.03], rough: 0.05, metal: 0, p: [0, 0.8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
};
/** Fields of tile: material, metres per picture across and down, the borders that go with it (rows of ent_band; 3 with brass strips; -1 none). */
const FIELDS: Record<string, { m: () => number; size: number[]; bands: number[] }> = {
  hex: { m: ENT.hex, size: [0.4839, 0.4826], bands: [0, 1, 1, 2, -1] },
  flower: { m: () => RM("in_hex"), size: [0.5, 0.51962], bands: [1, 1, 0, -1] },
  sq: { m: ENT.sq, size: [0.4853, 0.4853], bands: [0, 1, 2, 2, -1] },
  checker: { m: () => RM("in_checker"), size: [1.2, 1.2], bands: [1, 1, -1] },
  terrazzo: { m: () => RM("in_terrazzo"), size: [0.8, 0.8], bands: [3, 3, -1] },
  marble: { m: () => RM("in_marble"), size: [1, 1], bands: [-1, -1, 3] },
};
function pickField(st: string, hall: boolean, shop: boolean, q: number): string {
  const T: [string, number][] = shop ? [["hex", 30], ["flower", 12], ["sq", 20], ["terrazzo", 25], ["checker", 5], ["marble", 8]]
    : hall ? [["terrazzo", 45], ["marble", 25], ["hex", 15], ["sq", 15]]
    : st === "midcentury" || st === "modern_res" ? [["terrazzo", 70], ["sq", 30]]
    : st === "marina" ? [["sq", 30], ["terrazzo", 20], ["checker", 15], ["hex", 20], ["marble", 15]]
    : [["hex", 35], ["flower", 20], ["sq", 15], ["checker", 10], ["marble", 20]];
  let at = q * T.reduce((s, t) => s + t[1], 0);
  for (const [f, w] of T) { if (at < w) return f; at -= w; }
  return T[0][0];
}
const entStats = { marquees: 0, doors: 0, halls: 0, shops: 0, floors: 0, bands: 0, names: 0, steps: 0, thresholds: 0, mats: 0, curled: 0, gold: 0, figures: 0, numberPlates: 0, numbersDown: 0, shopNumbers: 0, unnumbered: 0, buttons: 0, plates: 0, callboxes: 0, slots: 0, mailboxes: 0, gates: 0, locks: 0, tris: 0 };
/** Front doors of the house being made (facade.ts `doorways`). */
let doorsNow: { o: Doorway; ox: number; oz: number }[] = [];
/** Roofs over the doors of the house being made (hall.ts `marquees`). */
let marqueesNow: { o: { F: Frame; u0: number; u1: number; v: number; h: number; D: number }; ox: number; oz: number }[] = [];
/** The city's numbers by building (houses_addr.py): first, last, street. */
const ADDR: Record<string, [number, number, string]> = (() => { const f = join(HOME, "scratch-ref/sf-drive/work/houses/addresses.json"); return existsSync(f) ? JSON.parse(readFileSync(f, "utf8")) : {}; })();

const cross3 = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit3 = (a: number[]) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
/** p + a·i + b·j + c·k */
const at3 = (p: number[], a: number[], i: number, b: number[] = a, j = 0, c: number[] = a, k = 0) => [0, 1, 2].map((q) => p[q] + a[q] * i + b[q] * j + c[q] * k);
/** A triangle of three vertices made already, wound to face the way the first one's normal points. */
function faceTri(out: Mesh, a: number, b: number, c: number, m: number) {
  const P = out.pos.a, N = out.nrm.a, e1 = [P[b * 3] - P[a * 3], P[b * 3 + 1] - P[a * 3 + 1], P[b * 3 + 2] - P[a * 3 + 2]], e2 = [P[c * 3] - P[a * 3], P[c * 3 + 1] - P[a * 3 + 1], P[c * 3 + 2] - P[a * 3 + 2]], cr = cross3(e1, e2);
  if (cr[0] * N[a * 3] + cr[1] * N[a * 3 + 1] + cr[2] * N[a * 3 + 2] < 0) out.tri(a, c, b, m); else out.tri(a, b, c, m);
}
/** A flat polygon (rings in a 2d frame, earcut), mapped by f to the scene, facing nrm; uv the 2d coordinates times uvk. */
function fpoly(out: Mesh, rings: number[][], f: (u: number, v: number) => number[], nrm: number[], uvk: number, c: number[], m: number) {
  const flat: number[] = [], holes: number[] = [];
  let cnt = 0;
  rings.forEach((g, i) => { if (i) holes.push(cnt); flat.push(...g); cnt += g.length / 2; });
  const tri = earcut(flat, holes.length ? holes : undefined, 2), v0 = out.verts;
  if (!tri.length) return;
  for (let q = 0; q < flat.length; q += 2) out.vert(f(flat[q], flat[q + 1]), nrm, flat[q] * uvk, flat[q + 1] * uvk, c, 0);
  for (let q = 0; q < tri.length; q += 3) faceTri(out, v0 + tri[q], v0 + tri[q + 1], v0 + tri[q + 2], m);
}
/** A box from its middle along three square directions with half sizes; skip: faces left out, bit 2·axis for the minus side and 2·axis + 1 for the plus side. */
function fbox(out: Mesh, c: number[], ax: number[], ay: number[], az: number[], hx: number, hy: number, hz: number, col: number[], m: number, skip = 0) {
  const A = [ax, ay, az], H = [hx, hy, hz];
  for (let d = 0; d < 3; d++) for (const sg of [-1, 1]) {
    if (skip & (1 << (d * 2 + (sg > 0 ? 1 : 0)))) continue;
    const e1 = (d + 1) % 3, e2 = (d + 2) % 3, p = (a: number, b: number) => at3(c, A[d], H[d] * sg, A[e1], H[e1] * a, A[e2], H[e2] * b);
    out.quad([p(-1, -1), p(1, -1), p(1, 1), p(-1, 1)], A[d].map((v) => v * sg), [0, 0, H[e1] * 2, 0, H[e1] * 2, H[e2] * 2, 0, H[e2] * 2], col, 0, m);
  }
}
/** fbox without the face against the wall (the minus side of its third axis). */
const BACK = 1 << 4;
/** A short cylinder standing out of a wall: from c along a (unit) by len, radius r, n sides, with its cap. */
function fcyl(out: Mesh, c: number[], a: number[], e1: number[], r: number, len: number, n: number, col: number[], m: number) {
  const e2 = cross3(a, e1), v0 = out.verts;
  for (let i = 0; i <= n; i++) { const t = (i / n) * Math.PI * 2, d = at3([0, 0, 0], e1, Math.cos(t), e2, Math.sin(t)); out.vert(at3(c, d, r), d, i / n, 0, col, 0); out.vert(at3(c, d, r, a, len), d, i / n, 1, col, 0); }
  for (let i = 0; i < n; i++) { const q = v0 + i * 2; faceTri(out, q, q + 2, q + 3, m); faceTri(out, q, q + 3, q + 1, m); }
  const v1 = out.verts, top = at3(c, a, len);
  out.vert(top, a, 0.5, 0.5, col, 0);
  for (let i = 0; i < n; i++) { const t = (i / n) * Math.PI * 2; out.vert(at3(top, e1, r * Math.cos(t), e2, r * Math.sin(t)), a, 0.5 + 0.5 * Math.cos(t), 0.5 + 0.5 * Math.sin(t), col, 0); }
  for (let i = 0; i < n; i++) faceTri(out, v1, v1 + 1 + i, v1 + 1 + ((i + 1) % n), m);
}
/** Figures or letters in font F fitted to w x h round c on the plane of ex (along) and ey (up the letters), facing nrm; thick > 0: standing that far out, with sides. */
function lettering(out: Mesh, F: Font, str: string, w: number, h: number, c: number[], ex: number[], ey: number[], nrm: number[], thick: number, col: number[], m: number, uvk = 0, tol = 0.0008) {
  const { shapes } = setText(F, str, w, h, tol), P = (x: number, y: number, d: number) => at3(c, ex, x, ey, y, nrm, d);
  for (const sh of shapes) {
    fpoly(out, sh, (x, y) => P(x, y, thick), nrm, uvk, col, m);
    if (thick <= 0) continue;
    sh.forEach((ring, ri) => {
      const ccw = area(ring) > 0, hole = ri > 0;
      for (let i = 0; i < ring.length; i += 2) {
        const j = (i + 2) % ring.length, x0 = ring[i], y0 = ring[i + 1], x1 = ring[j], y1 = ring[j + 1], l = Math.hypot(x1 - x0, y1 - y0);
        if (l < 1e-5) continue;
        // away from the solid: right of the way round for an outline that runs counter-clockwise or a hole that runs clockwise
        const s = ccw === hole ? -1 : 1, nx = ((y1 - y0) / l) * s, ny = (-(x1 - x0) / l) * s;
        out.quad([P(x0, y0, 0), P(x1, y1, 0), P(x1, y1, thick), P(x0, y0, thick)], at3([0, 0, 0], ex, nx, ey, ny), [0, 0, l, 0, l, thick, 0, thick], col, 0, m);
      }
    });
  }
}
/** A frame of the generator in scene coordinates: P(u, v, w), along T and out N. */
type Fr = { P: (u: number, v: number, w: number) => number[]; T: number[]; N: number[] };
const frOf = (F: Frame, ox: number, oz: number): Fr => ({ P: (u, v, w) => [F.x(u, w) + ox - ORIGIN[0], v - ORIGIN[1], F.z(u, w) + oz - ORIGIN[2]], T: [F.tx, 0, F.tz], N: [F.nx, 0, F.nz] });
/** The house's triangles in front of the plane of F at depth w from u0 to u1: Probe's u from u0, its w out from that plane. */
const probeFront = (out: Mesh, f0: number, F: Frame, ox: number, oz: number, u0: number, u1: number, w: number, y0: number, y1: number) =>
  new Probe(out, f0, out.idx.n / 3, [F.x(u0, w) + ox - ORIGIN[0], F.z(u0, w) + oz - ORIGIN[2]], [F.tx, F.tz], [F.nx, F.nz], u1 - u0, y0, y1);
/** The same for the side wall of a recess at u: Probe's u runs in from the front (w = 0), its w away from the wall (side 1 for the wall at the left end, -1 at the right). */
const probeSide = (out: Mesh, f0: number, F: Frame, ox: number, oz: number, u: number, side: number, D: number, y0: number, y1: number) =>
  new Probe(out, f0, out.idx.n / 3, [F.x(u, 0) + ox - ORIGIN[0], F.z(u, 0) + oz - ORIGIN[2]], [-F.nx, -F.nz], [F.tx * side, F.tz * side], D, y0, y1);
/** The frontmost depth of what pr sees at the corners and middle of a rectangle, if they agree within tol (a flat piece of one wall), else null. */
function flatAt(pr: Probe, u: number, y: number, hu: number, hy: number, lo: number, hi: number, ok: (f: number) => boolean, tol = 0.006) {
  let a = Infinity, b = -Infinity;
  for (const [du, dy] of [[0, 0], [-1, -1], [1, -1], [1, 1], [-1, 1]]) { const w = pr.face(u + du * hu, y + dy * hy, lo, hi, ok); if (w === null) return null; a = Math.min(a, w); b = Math.max(b, w); }
  return b - a <= tol ? b : null;
}
const NOT_ON = /glass|garage|doors|pane|lit|neon/;
const solidOf = (out: Mesh) => (f: number) => !NOT_ON.test(mats[out.mats.a[f]].name);

/** Tiles over the quadrilateral q (u, w corners in order round it) of fr at yOf(u, w) + 2 mm: a field in a border (band of ent_band, -1 none), dirty along the walls. */
function tileFloor(out: Mesh, fr: Fr, q: number[][], yOf: (u: number, w: number) => number, field: string, band: number, dirt: number, r: (k: number) => number) {
  const Fd = FIELDS[field], bw = band >= 0 ? 0.12 : 0, m = Fd.m();
  let ar = 0;
  for (let i = 0; i < 4; i++) { const a = q[i], b = q[(i + 1) % 4]; ar += a[0] * b[1] - b[0] * a[1]; }
  const sg = ar > 0 ? 1 : -1;
  const edges = q.map((a, i) => { const b = q[(i + 1) % 4], dx = b[0] - a[0], dw = b[1] - a[1], l = Math.hypot(dx, dw) || 1; return { a, b, l, d: [dx / l, dw / l], n: [(-dw / l) * sg, (dx / l) * sg] }; });
  // inner corners: each edge moved in by bw, where neighbours meet
  const inner = q.map((_, i) => {
    const A = edges[(i + 3) % 4], B = edges[i], pa = [A.a[0] + A.n[0] * bw, A.a[1] + A.n[1] * bw], pb = [B.a[0] + B.n[0] * bw, B.a[1] + B.n[1] * bw], det = A.d[0] * B.d[1] - A.d[1] * B.d[0];
    if (Math.abs(det) < 1e-6) return pb;
    const t = ((pb[0] - pa[0]) * B.d[1] - (pb[1] - pa[1]) * B.d[0]) / det;
    return [pa[0] + A.d[0] * t, pa[1] + A.d[1] * t];
  });
  const off = [r(61) * 3, r(62) * 3], tone = 0.96 + 0.06 * r(63);
  const shade = (u: number, w: number) => {
    let e = 9;
    for (const E of edges) e = Math.min(e, (u - E.a[0]) * E.n[0] + (w - E.a[1]) * E.n[1]);
    return tone * (1 - Math.exp(-Math.max(0, e) / 0.09) * (0.2 + 0.3 * dirt) - (fh(u * 7.3 + w * 3.1 + off[0]) - 0.5) * 0.05);
  };
  const col = (k: number) => col8([0.85 * Math.min(1, k), 0.85 * Math.min(1, k), 0.84 * Math.min(1, k)]);
  const nrmAt = (u: number, w: number) => { const y = yOf(u, w), du = (yOf(u + 0.05, w) - y) / 0.05, dw = (yOf(u, w + 0.05) - y) / 0.05; return unit3([-du * fr.T[0] - dw * fr.N[0], 1, -du * fr.T[2] - dw * fr.N[2]]); };
  const lerp2 = (a: number[], b: number[], t: number) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  const nu = Math.max(2, Math.min(8, Math.round(Math.hypot(inner[1][0] - inner[0][0], inner[1][1] - inner[0][1]) / 0.25))), nv = Math.max(2, Math.min(6, Math.round(Math.hypot(inner[3][0] - inner[0][0], inner[3][1] - inner[0][1]) / 0.25)));
  const v0 = out.verts;
  for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) {
    const p = lerp2(lerp2(inner[0], inner[1], i / nu), lerp2(inner[3], inner[2], i / nu), j / nv);
    out.vert(fr.P(p[0], yOf(p[0], p[1]) + 0.002, p[1]), nrmAt(p[0], p[1]), p[0] / Fd.size[0] + off[0], p[1] / Fd.size[1] + off[1], col(shade(p[0], p[1])), 0);
  }
  for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) { const a = v0 + j * (nu + 1) + i; faceTri(out, a, a + 1, a + nu + 2, m); faceTri(out, a, a + nu + 2, a + nu + 1, m); }
  if (band < 0) return;
  const mb = ENT.band(), vo = band / 4 + 0.004, vi = (band + 1) / 4 - 0.004;
  edges.forEach((E, i) => {
    const ia = inner[i], ib = inner[(i + 1) % 4], s = (p: number[]) => (p[0] - E.a[0]) * E.d[0] + (p[1] - E.a[1]) * E.d[1], b0 = out.verts;
    for (const [p, v, k] of [[E.a, vo, 0.8], [E.b, vo, 0.8], [ib, vi, 1], [ia, vi, 1]] as [number[], number, number][]) out.vert(fr.P(p[0], yOf(p[0], p[1]) + 0.002, p[1]), nrmAt(p[0], p[1]), (s(p) + off[0]) / 0.48, v, col(shade(p[0], p[1]) * k + (1 - k) * 0.1), 0);
    faceTri(out, b0, b0 + 1, b0 + 2, mb); faceTri(out, b0, b0 + 2, b0 + 3, mb);
    if (band !== 3) return;
    // brass strips between the border and the field
    const L = Math.hypot(ib[0] - ia[0], ib[1] - ia[1]), d = [(ib[0] - ia[0]) / L, (ib[1] - ia[1]) / L], st = [ia[0] + d[0] * 0.006, ia[1] + d[1] * 0.006], b1 = out.verts;
    for (const p of [st, ib, [ib[0] + E.n[0] * 0.006, ib[1] + E.n[1] * 0.006], [st[0] + E.n[0] * 0.006, st[1] + E.n[1] * 0.006]]) out.vert(fr.P(p[0], yOf(p[0], p[1]) + 0.0026, p[1]), nrmAt(p[0], p[1]), 0, 0, col8([0.7, 0.62, 0.5]), 0);
    faceTri(out, b1, b1 + 1, b1 + 2, IM.brass()); faceTri(out, b1, b1 + 2, b1 + 3, IM.brass());
  });
}

/** Brass worn bright in the middle and dark at the ends: a strip from u0 to u1 and w0 to w1 at yOf. */
function brassWear(out: Mesh, fr: Fr, u0: number, u1: number, w0: number, w1: number, yOf: (u: number, w: number) => number, dirt: number, seed: number) {
  const n = 8, v0 = out.verts, m = ENT.brass(), up = [0, 1, 0];
  for (let i = 0; i <= n; i++) for (const w of [w0, w1]) {
    const u = u0 + ((u1 - u0) * i) / n, s = i / n, k = Math.exp(-(((s - 0.5) / 0.24) ** 2)) * (0.75 + 0.25 * fh(seed + i * 1.7)), dull = 0.28 + 0.1 * (1 - dirt);
    out.vert(fr.P(u, yOf(u, w), w), up, s, w === w0 ? 0 : 1, col8([0.85 * (dull + (1 - dull) * k), 0.85 * (dull * 1.05 + (1 - dull * 1.05) * k), 0.85 * (dull * 1.1 + (1 - dull * 1.1) * k)]), 0);
  }
  for (let i = 0; i < n; i++) { const a = v0 + i * 2; faceTri(out, a, a + 2, a + 3, m); faceTri(out, a, a + 3, a + 1, m); }
}

/** A marble step before a door from u0 to u1 and w0 (at the door) to w1, h high on y0, hollowed by the feet of a century where the leaves are. */
function marbleStep(out: Mesh, fr: Fr, u0: number, u1: number, w0: number, w1: number, y0: number, h: number, walks: number[], dirt: number, fine: boolean) {
  const m = RM("in_marble"), nu = fine ? 12 : 4, nt = fine ? 3 : 1;
  const dip = (u: number, w: number) => (fine ? 0.0055 : 0) * walks.reduce((s, c) => s + Math.exp(-(((u - c) / 0.21) ** 2)), 0) * (0.55 + 0.45 * Math.sin((Math.PI * (w - w0)) / (w1 - w0)));
  const y = (u: number, w: number) => y0 + h - dip(u, w);
  const cl = (u: number, w: number) => { const e = Math.min(u - u0, u1 - u, Math.abs(w - w0)), k = 1 - Math.exp(-e / 0.04) * (0.14 + 0.2 * dirt) + Math.min(0.04, dip(u, w) * 8); return col8([0.83 * k, 0.82 * k, 0.8 * k]); };
  const v0 = out.verts;
  for (let j = 0; j <= nt; j++) for (let i = 0; i <= nu; i++) {
    const u = u0 + ((u1 - u0) * i) / nu, w = w0 + ((w1 - w0) * j) / nt, du = (y(u + 0.01, w) - y(u - 0.01, w)) / 0.02, dw = (y(u, w + 0.01) - y(u, w - 0.01)) / 0.02;
    out.vert(fr.P(u, y(u, w), w), unit3([-du * fr.T[0] - dw * fr.N[0], 1, -du * fr.T[2] - dw * fr.N[2]]), u, w, cl(u, w), 0);
  }
  for (let j = 0; j < nt; j++) for (let i = 0; i < nu; i++) { const a = v0 + j * (nu + 1) + i; faceTri(out, a, a + 1, a + nu + 2, m); faceTri(out, a, a + nu + 2, a + nu + 1, m); }
  // its front toward the street and its ends
  const sgn = Math.sign(w1 - w0), f0 = out.verts, nf = fr.N.map((v) => v * sgn);
  for (let i = 0; i <= nu; i++) { const u = u0 + ((u1 - u0) * i) / nu; out.vert(fr.P(u, y(u, w1), w1), nf, u, h, cl(u, w1), 0); out.vert(fr.P(u, y0, w1), nf, u, 0, cl(u, w0), 0); }
  for (let i = 0; i < nu; i++) { const a = f0 + i * 2; faceTri(out, a, a + 2, a + 3, m); faceTri(out, a, a + 3, a + 1, m); }
  for (const [u, s] of [[u0, -1], [u1, 1]]) out.quad([fr.P(u, y0, w0), fr.P(u, y0, w1), fr.P(u, y(u, w1), w1), fr.P(u, y(u, w0), w0)], fr.T.map((v) => v * s), [w0, 0, w1, 0, w1, h, w0, h], cl(u, w0), 0, m);
}

/**
 * A door mat with its middle at uc, wc of fr, L along T and Dp across, turned by yaw, on the floor at y: design is a cell of ent_mats (front edge toward the street),
 * curl lifts one corner.
 */
function doorMat(out: Mesh, fr: Fr, uc: number, wc: number, L: number, Dp: number, yaw: number, y: number, design: number, curl: boolean, dirt: number, r: (k: number) => number) {
  const m = ENT.mats(), th = design === 3 || design === 4 || design === 5 || design === 7 ? 0.009 : 0.018, ca = Math.cos(yaw), sa = Math.sin(yaw);
  const a = [fr.T[0] * ca + fr.N[0] * sa, 0, fr.T[2] * ca + fr.N[2] * sa], b = [fr.N[0] * ca - fr.T[0] * sa, 0, fr.N[2] * ca - fr.T[2] * sa], C = fr.P(uc, y, wc);
  const sx = r(40) < 0.5 ? -1 : 1, sz = r(41) < 0.5 ? -1 : 1, cx = design % 2, cy = design >> 1, nu = 6, nv = 3;
  const lift = (x: number, z: number) => (curl ? 0.034 * Math.max(0, (x * sx + z * sz - 1.1) / 0.9) ** 2 : 0);
  const hgt = (x: number, z: number, top: boolean) => 0.0025 + lift(x, z) + (top ? th + (Math.abs(x) < 0.99 && Math.abs(z) < 0.99 ? (fh(x * 3.1 + z * 7.7 + uc) - 0.5) * 0.002 : 0) : 0);
  const pos = (x: number, z: number, top: boolean) => { const p = at3(C, a, (x * L) / 2, b, (z * Dp) / 2); p[1] += hgt(x, z, top); return p; };
  const uvOf = (x: number, z: number) => [(cx + 0.0025 + ((x + 1) / 2) * 0.995) / 2, (cy + 1 - (0.005 + ((1 - z) / 2) * 0.99)) / 4];
  const nrmOf = (x: number, z: number, s: number) => { const e = 0.02, gx = (lift(x + e, z) - lift(x - e, z)) / (e * L), gz = (lift(x, z + e) - lift(x, z - e)) / (e * Dp); return unit3([(-gx * a[0] - gz * b[0]) * s, s, (-gx * a[2] - gz * b[2]) * s]); };
  const tint = 0.88 + 0.12 * r(42) - 0.18 * dirt * r(43), cl = col8([0.85 * tint, 0.85 * tint, 0.85 * tint]);
  const sheet = (top: boolean) => {
    const v0 = out.verts;
    for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) { const x = (i / nu) * 2 - 1, z = (j / nv) * 2 - 1, uv = uvOf(x, z); out.vert(pos(x, z, top), nrmOf(x, z, top ? 1 : -1), uv[0], uv[1], cl, 0); }
    for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) { const q = v0 + j * (nu + 1) + i; faceTri(out, q, q + 1, q + nu + 2, m); faceTri(out, q, q + nu + 2, q + nu + 1, m); }
  };
  sheet(true);
  if (curl) sheet(false);
  // edges: from the top down to the floor, or to the underside where it is lifted
  const side = (pts: number[][], n: number[]) => {
    const v0 = out.verts;
    for (const [x, z] of pts) { const uv = uvOf(x, z); out.vert(pos(x, z, true), n, uv[0], uv[1], cl, 0); out.vert(pos(x, z, false), n, uv[0], uv[1], cl, 0); }
    for (let i = 0; i + 1 < pts.length; i++) { const q = v0 + i * 2; faceTri(out, q, q + 2, q + 3, m); faceTri(out, q, q + 3, q + 1, m); }
  };
  const xs = Array.from({ length: nu + 1 }, (_, i) => (i / nu) * 2 - 1), zs = Array.from({ length: nv + 1 }, (_, j) => (j / nv) * 2 - 1);
  side(xs.map((x) => [x, -1]), b.map((v) => -v)); side(xs.map((x) => [x, 1]), b);
  side(zs.map((z) => [-1, z]), a.map((v) => -v)); side(zs.map((z) => [1, z]), a);
  entStats.mats++;
  if (curl) entStats.curled++;
}

/** A place on a wall near a door: its middle on the wall, the wall's normal and the way along it. */
type Spot = { c: number[]; n: number[]; ex: number[] };
/** The first flat place w x h of the tries on the back wall of a recess (u, y) or a side wall of it (u: how far in from the front); null where none is. */
function wallSpot(out: Mesh, f0: number, o: Doorway, ox: number, oz: number, fr: Fr, tries: { kind: "back" | "left" | "right"; u: number; y: number }[], w: number, h: number): Spot | null {
  const ok = solidOf(out), up = [0, 1, 0];
  let back: Probe | null = null;
  const side: Record<string, Probe> = {};
  for (const t of tries) {
    if (t.kind === "back") {
      if (t.u - w / 2 < o.u0 + 0.04 || t.u + w / 2 > o.u1 - 0.04) continue;
      back ??= probeFront(out, f0, o.F, ox, oz, o.u0, o.u1, -o.D, o.y + 0.5, o.y + 2.2);
      const d = flatAt(back, t.u - o.u0, t.y, w / 2, h / 2, -0.03, 0.2, ok);
      if (d !== null) return { c: fr.P(t.u, t.y, -o.D + d), n: fr.N, ex: fr.T };
    } else {
      const s = t.kind === "left" ? 1 : -1, u = s > 0 ? o.u0 : o.u1;
      if (t.u - w / 2 < 0.05 || t.u + w / 2 > o.D - 0.05) continue;
      side[t.kind] ??= probeSide(out, f0, o.F, ox, oz, u, s, o.D, o.y + 0.5, o.y + 2.2);
      const d = flatAt(side[t.kind], t.u, t.y, w / 2, h / 2, -0.03, 0.3, ok);
      if (d === null) continue;
      const n = fr.T.map((v) => v * s);
      return { c: fr.P(u + s * d, t.y, -t.u), n, ex: unit3(cross3(n, up)) };
    }
  }
  return null;
}

/** Bells beside a door: one button, a plate of n with name cards, or a call box with a keypad. */
function bells(out: Mesh, sp: Spot, n: number, kind: "button" | "plate" | "box", old: boolean, r: (k: number) => number) {
  const up = [0, 1, 0], { c, n: nn, ex } = sp;
  const brass = old && r(50) < 0.7, plateM = brass ? IM.brass() : ENT.chrome(), plateC = brass ? col8([0.6 + 0.2 * r(51), 0.55 + 0.2 * r(51), 0.45 + 0.2 * r(51)]) : [255, 255, 255, 255];
  const btnC = r(52) < 0.5 ? col8([0.8, 0.77, 0.68]) : col8([0.04, 0.04, 0.04]);
  if (kind === "button") {
    fcyl(out, c, nn, ex, 0.024, 0.005, 12, plateC, plateM);
    fcyl(out, at3(c, nn, 0.005), nn, ex, 0.008, 0.005, 10, r(53) < 0.4 ? plateC : btnC, r(53) < 0.4 ? plateM : ENT.enamel());
    entStats.buttons++;
    return;
  }
  if (kind === "box") {
    const m = ENT.chrome();
    fbox(out, at3(c, nn, 0.0125), ex, up, nn, 0.065, 0.135, 0.0125, [255, 255, 255, 255], m, BACK);
    fbox(out, at3(c, up, 0.085, nn, 0.0252), ex, up, nn, 0.045, 0.018, 0.0002, [255, 255, 255, 255], ENT.lcd(), BACK);
    for (let i = 0; i < 4; i++) fbox(out, at3(c, up, 0.115 - i * 0.006, nn, 0.0252), ex, up, nn, 0.028, 0.0012, 0.0002, [255, 255, 255, 255], ENT.dark(), BACK);
    for (let j = 0; j < 4; j++) for (let i = 0; i < 3; i++) fbox(out, at3(c, ex, (i - 1) * 0.026, up, 0.03 - j * 0.03, nn, 0.0265), ex, up, nn, 0.0095, 0.0085, 0.0015, col8([0.7, 0.7, 0.7]), m, BACK);
    fcyl(out, at3(c, up, 0.06, ex, 0.04, nn, 0.025), nn, ex, 0.004, 0.002, 6, col8([0.02, 0.02, 0.02]), ENT.enamel());
    entStats.callboxes++;
    return;
  }
  const cols = n > 6 ? 2 : 1, rows = Math.ceil(n / cols), pw = 0.075 * cols, speaker = r(54) < 0.5, ph = 0.03 + rows * 0.03 + (speaker ? 0.045 : 0), top = ph / 2;
  fbox(out, at3(c, nn, 0.003), ex, up, nn, pw / 2, ph / 2, 0.003, plateC, plateM, BACK);
  if (speaker) fcyl(out, at3(c, up, top - 0.03, nn, 0.006), nn, ex, 0.015, 0.0008, 10, col8([0.03, 0.03, 0.03]), ENT.dark());
  for (let k = 0; k < n; k++) {
    const ci = Math.floor(k / rows), ri = k % rows, x0 = -pw / 2 + ci * 0.075, y = top - (speaker ? 0.05 : 0.015) - (ri + 0.5) * 0.03;
    fcyl(out, at3(c, ex, x0 + 0.016, up, y, nn, 0.006), nn, ex, 0.0055, 0.004, 8, btnC, ENT.enamel());
    const cc = at3(c, ex, x0 + 0.047, up, y, nn, 0.0063);
    out.quad([at3(cc, ex, -0.02, up, -0.008), at3(cc, ex, 0.02, up, -0.008), at3(cc, ex, 0.02, up, 0.008), at3(cc, ex, -0.02, up, 0.008)], nn, [0, 0, 1, 0, 1, 1, 0, 1], col8(r(55 + k) < 0.7 ? [0.82, 0.8, 0.74] : [0.78, 0.72, 0.56]), 0, ENT.card());
    if (r(70 + k) < 0.75) {
      // a name written on the card
      const wl = 0.012 + 0.012 * r(80 + k), cd = at3(cc, nn, 0.0003, ex, -0.014 + wl / 2);
      out.quad([at3(cd, ex, -wl / 2, up, -0.0018), at3(cd, ex, wl / 2, up, -0.0018), at3(cd, ex, wl / 2, up, 0.0018), at3(cd, ex, -wl / 2, up, 0.0018)], nn, [0, 0, 1, 0, 1, 1, 0, 1], col8(r(90 + k) < 0.6 ? [0.03, 0.03, 0.05] : [0.04, 0.06, 0.25]), 0, SM.paint());
    }
  }
  entStats.plates++;
}

/** Leaves (relief.ts LEAF) with a rail where a letter slot goes: its height and its middle across the leaf, as parts of the leaf; null for none. */
const SLOT_AT: (number[] | null)[] = [[0.405, 0.5], [0.45, 0.25], null, [0.4375, 0.38], null, [0.37, 0.5], [0.42, 0.5], [0.505, 0.5]];
/** A letter slot: a plate with a flap hinged at its top over the opening, a dark line where the flap meets the plate. */
function letterSlot(out: Mesh, sp: Spot, m: number, col: number[]) {
  const up = [0, 1, 0], { c, n, ex } = sp;
  fbox(out, at3(c, n, 0.0015), ex, up, n, 0.13, 0.036, 0.0015, col, m, BACK);
  out.quad([at3(c, ex, -0.1, up, -0.018, n, 0.0031), at3(c, ex, 0.1, up, -0.018, n, 0.0031), at3(c, ex, 0.1, up, -0.013, n, 0.0031), at3(c, ex, -0.1, up, -0.013, n, 0.0031)], n, [0, 0, 1, 0, 1, 1, 0, 1], col8([0.02, 0.02, 0.02]), 0, ENT.dark());
  fbox(out, at3(c, n, 0.0042, up, 0.003), ex, up, n, 0.105, 0.017, 0.0012, col, m, BACK);
  fbox(out, at3(c, n, 0.0058, up, 0.021), ex, up, n, 0.108, 0.0028, 0.0028, col, m, BACK);
  entStats.slots++;
}
/** A row of k mailboxes on a wall, round the spot's middle along ex. */
function mailboxes(out: Mesh, sp: Spot, k: number, r: (q: number) => number) {
  const up = [0, 1, 0], { n, ex } = sp, tone = r(56), col = col8(tone < 0.5 ? [0.03, 0.03, 0.03] : tone < 0.75 ? [0.16, 0.1, 0.06] : tone < 0.85 ? [0.75, 0.74, 0.7] : [0.55, 0.42, 0.22]), m = tone >= 0.85 ? IM.brass() : ENT.enamel();
  for (let i = 0; i < k; i++) {
    const c = at3(sp.c, ex, (i - (k - 1) / 2) * 0.26);
    fbox(out, at3(c, n, 0.045), ex, up, n, 0.12, 0.16, 0.045, col, m, BACK);
    fbox(out, at3(c, up, 0.165, n, 0.047), ex, up, n, 0.124, 0.012, 0.049, col, m, BACK);
    out.quad([at3(c, ex, -0.08, up, 0.11, n, 0.0905), at3(c, ex, 0.08, up, 0.11, n, 0.0905), at3(c, ex, 0.08, up, 0.122, n, 0.0905), at3(c, ex, -0.08, up, 0.122, n, 0.0905)], n, [0, 0, 1, 0, 1, 1, 0, 1], col8([0.02, 0.02, 0.02]), 0, ENT.dark());
    if (r(57 + i) < 0.7) out.quad([at3(c, ex, -0.03, up, -0.1, n, 0.0905), at3(c, ex, 0.03, up, -0.1, n, 0.0905), at3(c, ex, 0.03, up, -0.082, n, 0.0905), at3(c, ex, -0.03, up, -0.082, n, 0.0905)], n, [0, 0, 1, 0, 1, 1, 0, 1], col8([0.82, 0.8, 0.74]), 0, ENT.card());
    entStats.mailboxes++;
  }
}

const OLD_FONTS = ["AbrilFatface-Regular.ttf", "AbrilFatface-Regular.ttf", "Limelight-Regular.ttf", "Rye-Regular.ttf"], NEW_FONTS = ["Poppins-SemiBold.ttf", "BebasNeue-Regular.ttf", "Anton-Regular.ttf", "Staatliches-Regular.ttf", "AlfaSlabOne-Regular.ttf"];
/** Two numbers of one entry as they are put over a pair of doors: 1423-25. */
const pairOf = (a: string, b: string | null) => (!b ? a : a.length === b.length && a.slice(0, -2) === b.slice(0, -2) ? `${a}-${b.slice(-2)}` : `${a}-${b}`);

/** An entry of a house: threshold and marble step, tile, mat, numbers; in ring A bells, letter slots and mailboxes. */
function doorway(out: Mesh, f0: number, o: Doorway, ox: number, oz: number, fine: boolean, numberOf: () => string | null) {
  const F = o.F, fr = frOf(F, ox, oz), { P, T, N } = fr, up = [0, 1, 0], c0 = P((o.u0 + o.u1) / 2, o.y, -o.D), hs = Math.abs(Math.round(c0[0] * 13.1 + c0[2] * 7.7)), r = (q: number) => fh(hs * 0.377 + q * 3.91);
  const old = o.style === "victorian" || o.style === "edwardian" || o.style === "apartment_old", modern = o.style === "midcentury" || o.style === "modern_res";
  const W = o.u1 - o.u0, land = o.D - o.inn, dirt = condNow.cond, ok = solidOf(out);
  entStats.doors++;
  if (o.hall) entStats.halls++;
  const leaves = o.hall ? o.leaves.slice(0, 1) : o.leaves;
  if (!leaves.length) return;
  const span = [Math.min(...leaves.map((l) => l.u - l.w / 2)), Math.max(...leaves.map((l) => l.u + l.w / 2))], feat: string[] = [];
  // ---- before the door: the threshold worn bright where feet go, a marble step hollowed by them
  let free = -o.D + (fine ? 0.09 : 0.1);
  if (!o.hall) for (const lf of leaves) {
    if (fine) brassWear(out, fr, lf.u - lf.w / 2 + 0.006, lf.u + lf.w / 2 - 0.006, -o.D + 0.022, -o.D + 0.082, () => o.y + 0.0226, dirt, hs);
    else {
      out.quad([P(lf.u - lf.w / 2, o.y, -o.D + 0.1), P(lf.u + lf.w / 2, o.y, -o.D + 0.1), P(lf.u + lf.w / 2, o.y + 0.016, -o.D + 0.1), P(lf.u - lf.w / 2, o.y + 0.016, -o.D + 0.1)], N, [0, 0, 1, 0, 1, 1, 0, 1], col8([0.45, 0.4, 0.3]), 0, ENT.brass());
      brassWear(out, fr, lf.u - lf.w / 2, lf.u + lf.w / 2, -o.D + 0.03, -o.D + 0.1, () => o.y + 0.016, dirt, hs);
    }
    entStats.thresholds++;
  }
  if (old && !o.hall && !o.wood && land > 0.6 && r(1) < 0.45) {
    const sd = 0.12 + 0.05 * r(2);
    marbleStep(out, fr, Math.max(o.u0 + 0.01, span[0] - 0.06), Math.min(o.u1 - 0.01, span[1] + 0.06), free, free + sd, o.y, 0.02, leaves.map((l) => l.u), dirt, fine);
    free += sd;
    entStats.steps++;
    feat.push("step");
  }
  // ---- the landing in tile
  const tileP = o.wood ? 0 : o.hall ? 0.7 : old ? 0.62 : o.style === "marina" ? 0.6 : modern ? 0.35 : 0.3;
  if (W >= 0.9 && land >= 0.45 && r(3) < tileP) {
    const field = pickField(o.style, o.hall, false, r(4)), bands = FIELDS[field].bands, band = land > 0.75 && W > 1.15 ? bands[Math.floor(r(5) * bands.length)] : -1;
    tileFloor(out, fr, [[o.u0, -o.D], [o.u1, -o.D], [o.u1, -o.inn], [o.u0, -o.inn]], () => o.y, field, band, dirt, r);
    feat.push(`tile:${field}/${band}`);
    entStats.floors++;
    if (band >= 0) entStats.bands++;
  }
  // ---- a mat before the door
  const matP = o.hall ? 0.5 : 0.45 + (condNow.kind === 0 ? 0.1 : condNow.kind === 2 ? -0.12 : 0);
  if (r(6) < matP) {
    const design = o.hall ? [4, 4, 7, 3, 5][Math.floor(r(7) * 5)] : r(7) < 0.8 ? [0, 0, 0, 1, 2, 6][Math.floor(r(8) * 6)] : r(8) < 0.5 ? 3 : [5, 7, 4][Math.floor(r(9) * 3)];
    const wide = o.hall || (leaves.length > 1 && r(10) < 0.5), L = o.hall ? Math.min(1.5, span[1] - span[0]) : wide ? Math.min(1.25, span[1] - span[0]) : 0.76 + 0.14 * Math.floor(r(11) * 2), Dp = o.hall ? 0.75 : L * (0.55 + 0.05 * r(12));
    const yaw = r(13) < 0.08 ? (r(14) - 0.5) * 0.5 : (r(14) - 0.5) * 0.08, ca = Math.abs(Math.cos(yaw)), sa = Math.abs(Math.sin(yaw)), eu = (ca * L) / 2 + (sa * Dp) / 2, ew = (sa * L) / 2 + (ca * Dp) / 2;
    const uc = (wide ? (span[0] + span[1]) / 2 : leaves[0].u) + (r(15) - 0.5) * 0.06, wc = free + 0.006 + 0.03 * r(16) + ew;
    if (uc - eu > o.u0 + 0.02 && uc + eu < o.u1 - 0.02 && wc + ew < -o.inn - 0.01) { doorMat(out, fr, uc, wc, L, Dp, yaw, o.y, design, r(17) < 0.12 && design !== 3, dirt, r); feat.push(`mat:${design}`); }
  }
  // ---- numbers
  const nums = leaves.map(() => numberOf());
  if (!nums[0]) entStats.unnumbered++;
  let placed = false;
  if (nums[0] && o.transom && !o.hall && (old || r(18) < 0.3) && r(19) < 0.7) {
    const [v0, v1] = o.transom, pr = probeFront(out, f0, F, ox, oz, o.u0, o.u1, -o.D, v0 - 0.05, v1 + 0.05), font = glyphs()[OLD_FONTS[Math.floor(r(20) * OLD_FONTS.length)]], shadow = fine && r(21) < 0.4;
    leaves.forEach((lf, i) => {
      const ww = lf.w - 0.08, h = Math.min(0.13, (v1 - v0) * 0.55), yc = (v0 + v1) / 2;
      if (h < 0.06 || !nums[i]) return;
      let wg = Infinity;
      for (const [du, dy] of [[0, 0], [-0.25, 0], [0.25, 0], [0, -0.3], [0, 0.3], [-0.12, 0.15], [0.12, -0.15]]) { const w = pr.face(lf.u - o.u0 + du * ww, yc + dy * (v1 - v0), -0.08, 0.15, () => true); if (w !== null) wg = Math.min(wg, w); }
      if (!Number.isFinite(wg)) return;
      // bars of the transom in front of the glass would cross the figures: then they go on the wall
      for (let gi = 0; gi < 7; gi++) for (let gj = 0; gj < 3; gj++) { const w = pr.face(lf.u - o.u0 + (gi / 6 - 0.5) * ww * 0.66, yc + (gj / 2 - 0.5) * h * 0.9, -0.08, 0.15, () => true); if (w !== null && w > wg + 0.004) return; }
      const c = P(lf.u, yc, -o.D + wg + 0.0015);
      if (shadow) lettering(out, font, nums[i]!, ww * 0.72, h, at3(c, T, 0.004, up, -0.004, N, -0.0005), T, up, N, 0, col8([0.02, 0.02, 0.02]), SM.paint());
      lettering(out, font, nums[i]!, ww * 0.72, h, c, T, up, N, 0, col8([0.85, 0.85, 0.85]), SM.gold());
      placed = true;
      entStats.gold++;
      feat.push("gold");
    });
  }
  if (nums[0] && !placed) {
    const str = o.hall ? nums[0] : pairOf(nums[0], nums[1] ?? null), h = o.hall ? 0.16 : 0.1 + 0.03 * r(22), tw = Math.min(0.75, h * 0.62 * str.length), uc = (o.u0 + o.u1) / 2;
    const font = glyphs()[(old ? OLD_FONTS : NEW_FONTS)[Math.floor(r(23) * (old ? OLD_FONTS.length : NEW_FONTS.length))]];
    const pr = probeFront(out, f0, F, ox, oz, o.u0 - 1.6, o.u1 + 1.6, 0, o.y + 0.6, o.head + 0.9);
    // the kind: figures on the wall; on a plate (0 white enamel with a blue edge and blue figures, 1 a glazed tile, 2 a painted board with gilt figures: old houses' and the
    // Marina's and the fifties' tiles); or one under the other down the casing beside an old door
    const kq = r(29), plate = o.hall ? -1 : o.style === "marina" || modern ? (kq < 0.4 ? 1 : -1) : old ? (kq < 0.12 ? 0 : kq < 0.22 ? 2 : -1) : kq < 0.1 ? 0 : -1;
    const down = plate < 0 && !o.hall && old && str.length <= 4 && kq > 0.86, step = h * 1.08, cw = h * 0.7, sh = str.length * step;
    const pw = plate === 1 ? Math.max(tw + 0.05, h * 1.5) : tw + 0.09, ph = h + (plate === 1 ? 0.05 : 0.065), th = plate === 2 ? 0.016 : 0.008;
    const hu = down ? cw / 2 + 0.03 : plate >= 0 ? pw / 2 + 0.02 : tw / 2 + 0.03, hv = down ? sh / 2 + 0.03 : plate >= 0 ? ph / 2 + 0.02 : h / 2 + 0.03;
    const above = [uc, o.head + 0.1 + hv], right = [o.u1 + 0.27 + hu, o.y + (down ? 1.5 : 1.6)], left = [o.u0 - 0.27 - hu, o.y + (down ? 1.5 : 1.6)];
    for (const [u, y] of down ? [right, left] : o.hall || r(24) < 0.4 ? [above, right, left] : [right, left, above]) {
      // over the door out to 1.2 m: figures there behind the front of a canopy over it would not be seen
      const d = flatAt(pr, u - (o.u0 - 1.6), y, hu, hv, -0.12, u === above[0] && y === above[1] ? 1.2 : 0.45, ok, 0.008);
      if (d === null) continue;
      const tone = r(25), brass = old ? tone < 0.5 : tone < 0.2, steel = !old && tone > 0.6 && tone < 0.8, m = brass ? IM.brass() : steel ? ENT.chrome() : ENT.enamel();
      const col = brass ? col8([0.62 + 0.2 * r(26), 0.6 + 0.2 * r(26), 0.55 + 0.2 * r(26)]) : steel ? [255, 255, 255, 255] : col8(tone > 0.85 ? [0.8, 0.8, 0.78] : [0.025, 0.025, 0.025]);
      if (plate >= 0) {
        const navy = col8([0.035, 0.07, 0.2]), q = r(30);
        const face = plate === 0 ? navy : plate === 1 ? col8([0.92, 0.89, 0.8]) : col8(q < 0.4 ? [0.06, 0.13, 0.09] : q < 0.75 ? [0.03, 0.03, 0.035] : [0.28, 0.06, 0.05]);
        const ink = plate === 0 ? navy : plate === 1 ? col8(q < 0.6 ? [0.05, 0.12, 0.42] : [0.46, 0.16, 0.07]) : col8([0.85, 0.85, 0.85]);
        const pm = plate === 2 ? SM.paint() : ENT.enamel();
        fbox(out, P(u, y, d + th / 2), T, up, N, pw / 2, ph / 2, th / 2, face, pm, BACK);
        // the enamel's white field inside its blue edge
        if (plate === 0) fbox(out, P(u, y, d + th + 0.0005), T, up, N, pw / 2 - 0.009, ph / 2 - 0.009, 0.0005, col8([0.9, 0.9, 0.88]), pm, BACK);
        lettering(out, font, str, tw, h, P(u, y, d + th + 0.0025), T, up, N, 0, ink, plate === 2 ? SM.gold() : pm, 0, fine ? 0.0008 : 0.002);
        entStats.numberPlates++;
        feat.push(`plate:${plate}`);
      } else if (down) {
        for (let k = 0; k < str.length; k++) lettering(out, font, str[k], cw, h, P(u, y + sh / 2 - (k + 0.5) * step, d + 0.0015), T, up, N, fine ? 0.006 : 0, col, m, 0, fine ? 0.0008 : 0.002);
        entStats.numbersDown++;
        feat.push("figures down");
      } else lettering(out, font, str, tw, h, P(u, y, d + 0.0015), T, up, N, fine ? 0.006 : 0, col, m, 0, fine ? 0.0008 : 0.002);
      placed = true;
      entStats.figures++;
      feat.push(u === above[0] && y === above[1] ? "figures above" : "figures beside");
      break;
    }
  }
  if (process.env.WALL_LOG) console.log("door", (c0[0] + ORIGIN[0]).toFixed(1), c0[1].toFixed(1), (c0[2] + ORIGIN[2]).toFixed(1), "n", F.nx.toFixed(2), F.nz.toFixed(2), o.style, o.hall ? "hall" : "", "number", nums.join("/"), feat.join(" "));
  if (!fine) return;
  // ---- bells, slots and mailboxes, ring A
  const per = Math.max(1, Math.round(o.units / leaves.length)), yb = o.y + 1.36;
  leaves.forEach((lf, i) => {
    const n = o.hall ? Math.min(16, Math.max(2, o.units)) : leaves.length > 1 ? 1 : Math.min(6, per);
    const kind = o.hall ? (old && r(27) < 0.5 ? "plate" : "box") : n === 1 ? "button" : modern && n >= 4 && r(28) < 0.6 ? "box" : "plate";
    if (kind === "button" && r(29 + i) > 0.7) return;
    const pw = kind === "button" ? 0.05 : kind === "box" ? 0.13 : 0.075 * (n > 6 ? 2 : 1), ph = kind === "button" ? 0.05 : kind === "box" ? 0.27 : 0.03 + Math.ceil(n / (n > 6 ? 2 : 1)) * 0.03 + 0.045, s = r(30 + i) < 0.5 ? 1 : -1, off = lf.w / 2 + 0.075 + 0.03 + pw / 2;
    const sp = wallSpot(out, f0, o, ox, oz, fr, [{ kind: "back", u: lf.u + s * off, y: yb }, { kind: "back", u: lf.u - s * off, y: yb }, { kind: s > 0 ? "right" : "left", u: o.D - 0.3, y: yb }, { kind: s > 0 ? "left" : "right", u: o.D - 0.3, y: yb }], pw, ph);
    if (sp) bells(out, sp, n, kind, old, (q) => r(q + i * 37));
    if (sp && process.env.WALL_LOG) console.log("bell", kind, n, (sp.c[0] + ORIGIN[0]).toFixed(2), sp.c[1].toFixed(2), (sp.c[2] + ORIGIN[2]).toFixed(2), "n", sp.n[0].toFixed(2), sp.n[2].toFixed(2));
  });
  if (o.hall) return;
  let boxes = 0;
  leaves.forEach((lf, i) => {
    const at = SLOT_AT[o.kind] ?? null;
    if (at && per <= 2 && r(31 + i) < 0.8) {
      const u = lf.u - lf.w / 2 + at[1] * lf.w, y = o.y + 0.01 + at[0] * lf.h, pr = probeFront(out, f0, F, ox, oz, o.u0, o.u1, -o.D, y - 0.2, y + 0.2), d = flatAt(pr, u - o.u0, y, 0.13, 0.034, -0.02, 0.12, ok, 0.004);
      if (d !== null) {
        const tone = r(32), brass = old ? tone < 0.65 : tone < 0.3, chrome = !brass && !old && tone < 0.7, m = brass ? IM.brass() : chrome ? ENT.chrome() : ENT.enamel();
        if (process.env.WALL_LOG) { const c = P(u, y, -o.D + d); console.log("slot", (c[0] + ORIGIN[0]).toFixed(2), c[1].toFixed(2), (c[2] + ORIGIN[2]).toFixed(2), "n", N[0].toFixed(2), N[2].toFixed(2)); }
        letterSlot(out, { c: P(u, y, -o.D + d), n: N, ex: T }, m, brass ? col8([0.6 + 0.25 * r(33), 0.58 + 0.25 * r(33), 0.5 + 0.25 * r(33)]) : chrome ? [255, 255, 255, 255] : col8([0.03, 0.03, 0.03]));
        return;
      }
    }
    boxes += per >= 3 ? Math.min(per, 6) : r(34 + i) < 0.6 ? 1 : 0;
  });
  if (boxes) {
    const k = Math.min(boxes, Math.max(1, Math.floor((o.D - 0.2) / 0.26))), s = r(35) < 0.5 ? "left" : "right", wd = k * 0.26;
    const sp = wallSpot(out, f0, o, ox, oz, fr, [{ kind: s, u: o.D - 0.12 - wd / 2, y: o.y + 1.25 }, { kind: s === "left" ? "right" : "left", u: o.D - 0.12 - wd / 2, y: o.y + 1.25 }], wd, 0.36);
    if (sp) mailboxes(out, sp, k, r);
    if (sp && process.env.WALL_LOG) console.log("mailbox", k, (sp.c[0] + ORIGIN[0]).toFixed(2), sp.c[1].toFixed(2), (sp.c[2] + ORIGIN[2]).toFixed(2), "n", sp.n[0].toFixed(2), sp.n[2].toFixed(2));
  }
}

/**
 * How many shops of each part of town have a roll-down shutter (its box in the top of the opening, its guides at the sides): most along Mission Street and 24th, many South
 * of Market and in Chinatown, few in the Marina ("": elsewhere).
 */
const SHUTTERS: Record<string, number> = { mission: 0.55, soma: 0.45, chinatown: 0.4, strip: 0.3, richmond: 0.3, castro: 0.15, northbeach: 0.15, hayes: 0.1, jackson: 0.06, fidi: 0.08, hill: 0.06, marina: 0.05, "": 0.14 };
const shutStats = { boxes: 0, down: 0, murals: 0, painted: 0, galvanized: 0 };
const SHUT = {
  galv: () => mat("shutter galvanized", { family: "pbr", base: [0.66, 0.67, 0.66], rough: 0.42, metal: 1 }),
  paint: () => mat("shutter paint", { family: "pbr", base: [1, 1, 1], rough: 0.55, metal: 0 }),
  mural: (name: string) => mat(`shutter mural ${name}`, { family: "pbr", color: pic(`mural_${name}.webp`), base: [1, 1, 1], rough: 0.6, metal: 0 }),
};
/**
 * A roll-down shutter over a shop front: the box it rolls into across the top of the opening (30 cm, in front of the glass), a guide down each side, and on some shops, shut
 * for the day or for good, the curtain itself down to the floor: galvanized slats, or painted, or in the Mission often a mural. Its slats as a strip of shallow ribs, 7.5 cm
 * apart (one flat sheet for ring B). True when the shop has one (no folding gate then).
 */
function shopShutter(out: Mesh, sp: ShopSpot, ox: number, oz: number, fine: boolean): boolean {
  const { P, T, N } = frOf(sp.F, ox, oz), up = [0, 1, 0], c0 = P(sp.u0, sp.floor, 0), hs = Math.abs(Math.round(c0[0] * 7.1 + c0[2] * 13.3)), r = (q: number) => fh(hs * 0.377 + q * 3.17);
  const empty = sp.kind === 10;
  if (r(1) >= (SHUTTERS[districtNow ?? ""] ?? 0.14) + (empty ? 0.2 : 0)) return false;
  const u0 = sp.u0 + 0.005, u1 = sp.u1 - 0.005, hb = 0.3, y1 = sp.head - 0.005, yb = y1 - hb, y0 = sp.floor + 0.005;
  if (u1 - u0 < 1.2 || yb - y0 < 1.9) return false;
  const down = r(2) < (empty ? 0.6 : 0.2), tone = r(3), mission = districtNow === "mission";
  const muralOn = down && !empty && r(4) < (mission ? 0.45 : districtNow === "soma" ? 0.2 : 0.06), galv = !muralOn && tone < 0.55;
  const paint = [[0.32, 0.33, 0.33], [0.06, 0.2, 0.12], [0.4, 0.07, 0.05], [0.08, 0.14, 0.3], [0.55, 0.52, 0.46], [0.05, 0.05, 0.05]][Math.floor(r(5) * 6)];
  const box = galv ? SHUT.galv() : SHUT.paint(), bc = galv ? [255, 255, 255, 255] : col8(paint);
  // the box, and a guide each side (a channel 4 cm wide, 5 cm deep)
  fbox(out, P((u0 + u1) / 2, (yb + y1) / 2, -0.078), T, up, N, (u1 - u0) / 2, hb / 2, 0.072, bc, box);
  for (const u of [u0 + 0.02, u1 - 0.02]) fbox(out, P(u, (y0 + yb) / 2, -0.03), T, up, N, 0.02, (yb - y0) / 2, 0.025, bc, box);
  shutStats.boxes++;
  if (!down) return true;
  // the curtain between the guides
  const a = u0 + 0.03, b = u1 - 0.03, H = yb - y0;
  let m = box, cu = [0, (b - a) / 1.5, 0, H / 1.5];
  if (muralOn) {
    const [name, asp] = muralFor(fh(hs * 0.13 + 0.7), mission), [su, sv, fw, fhh] = muralCrop(fh(hs * 0.29 + 0.1), (b - a) / H, asp);
    m = SHUT.mural(name); cu = [su, su + fw, sv + fhh, sv];
    shutStats.murals++;
  } else if (galv) shutStats.galvanized++; else shutStats.painted++;
  const cc = muralOn ? [255, 255, 255, 255] : bc, uv = (u: number, y: number) => [cu[0] + ((u - a) / (b - a)) * (cu[1] - cu[0]), muralOn ? cu[2] + ((y - y0) / H) * (cu[3] - cu[2]) : ((y - y0) / H) * cu[3]];
  const n = fine ? Math.max(8, Math.round(H / 0.075)) : 1, p = H / n;
  for (let k = 0; k < n; k++) {
    const ya = y0 + k * p, ym = ya + p / 2, yt = ya + p;
    if (!fine) { out.quad([P(a, ya, -0.035), P(a, yt, -0.035), P(b, yt, -0.035), P(b, ya, -0.035)], N, [...uv(a, ya), ...uv(a, yt), ...uv(b, yt), ...uv(b, ya)], cc, 0, m); continue; }
    // the lower half of a slat leans out, the upper half back in: a shallow rib that catches the light from above
    const nl = unit3([N[0], -0.13, N[2]]), nu = unit3([N[0], 0.13, N[2]]);
    out.quad([P(a, ya, -0.04), P(a, ym, -0.032), P(b, ym, -0.032), P(b, ya, -0.04)], nu, [...uv(a, ya), ...uv(a, ym), ...uv(b, ym), ...uv(b, ya)], cc, 0, m);
    out.quad([P(a, ym, -0.032), P(a, yt, -0.04), P(b, yt, -0.04), P(b, ym, -0.032)], nl, [...uv(a, ym), ...uv(a, yt), ...uv(b, yt), ...uv(b, ym)], cc, 0, m);
  }
  // the bottom bar, its two locks at the floor
  fbox(out, P((a + b) / 2, y0 + 0.03, -0.036), T, up, N, (b - a) / 2, 0.03, 0.012, galv || muralOn ? [200, 200, 196, 255] : bc, galv || muralOn ? SHUT.galv() : box);
  if (fine) for (const u of [a + 0.35, b - 0.35]) fbox(out, P(u, y0 + 0.05, -0.02), T, up, N, 0.035, 0.045, 0.012, [255, 255, 255, 255], ENT.chrome());
  shutStats.down++;
  return true;
}
/** The second line on a shop's glass, by group of trades (houses_names.ts TRADES), and in Spanish in the Mission. */
const GLASS_LINES: string[][] = [["OPEN 7 DAYS", "SINCE 1958", "KEYS CUT", "EST. 1972", "FAMILY OWNED"], ["ALTERATIONS", "NEW & USED", "EST. 1964", "OPEN DAILY"],
  ["ESPRESSO - PASTRY", "FRESH DAILY", "SINCE 1961", "OPEN 6 AM"], ["OPEN LATE", "TAKE OUT", "LUNCH & DINNER", "DELIVERY"], ["WASH - DRY - FOLD", "OPEN 6AM - 10PM", "SELF SERVICE", "ATTENDANT ON DUTY"],
  ["WALK INS WELCOME", "SINCE 1971", "BY APPOINTMENT"], ["OPEN WED - SUN", "FINE ART", "CUSTOM FRAMING", "EYE EXAMS"], ["OPEN 7 DAYS", "BEER - WINE - LIQUOR", "LOTTO", "ATM INSIDE"],
  ["HAPPY HOUR 4 - 7", "OPEN DAILY", "POOL - DARTS"], ["BOUGHT & SOLD", "NEW & USED", "SINCE 1969"], []];
const GLASS_LINES_ES = ["ABIERTO", "SE HABLA ESPANOL", "ABIERTO 7 DIAS", "DESDE 1979", "COMIDA PARA LLEVAR", "ENVIOS DE DINERO"];
const glassStats = { gold: 0, vinyl: 0, blades: 0, lit: 0 };
const glassy = (f: number, out: Mesh) => (mats[out.mats.a[f]].m.flags as string[] | undefined)?.includes("glass") ?? false;
/**
 * The shop's name on its window, as painters letter glass: in gold leaf (the old trades: bakers, barbers, tailors, booksellers, galleries) or cut vinyl, white or in a
 * colour, a smaller line under it (hours, what it does, since when). On the inside of the widest pane beside the door, 3 mm behind the glass that the house's triangles show.
 */
function glassLetters(out: Mesh, f0: number, sp: ShopSpot, ox: number, oz: number) {
  if (sp.name === 95 || sp.kind === 10) return;
  const { P, T, N } = frOf(sp.F, ox, oz), up = [0, 1, 0], c0 = P(sp.u0, sp.floor, 0), hs = Math.abs(Math.round(c0[0] * 3.7 + c0[2] * 9.1)), r = (q: number) => fh(hs * 0.271 + q * 4.13);
  const grp = TRADES[sp.name]?.[2] ?? 0, oldTrade = [0, 1, 2, 5, 6, 9].includes(grp);
  if (r(1) > (districtNow === "chinatown" ? 0.15 : 0.5)) return;
  const dl = sp.door > 0 ? sp.door - (sp.dw ?? 1.05) / 2 - 0.15 : sp.u1, dr = sp.door > 0 ? sp.door + (sp.dw ?? 1.05) / 2 + 0.15 : sp.u1;
  const [a, b] = sp.door > 0 ? (dl - sp.u0 >= sp.u1 - dr ? [sp.u0, dl] : [dr, sp.u1]) : [sp.u0, sp.u1];
  const top = Math.min(sp.head - 0.4, sp.glass + 1.9), y1 = sp.glass + (top - sp.glass) * 0.7;
  if (b - a < 1.1 || top - sp.glass < 0.9) return;
  const pr = probeFront(out, f0, sp.F, ox, oz, a, b, 0, y1 - 0.4, y1 + 0.3), um = (a + b) / 2 - a;
  const ws = [[um, y1], [um - 0.3, y1], [um + 0.3, y1], [um, y1 - 0.25]].map(([u, y]) => pr.face(u, y, -0.6, 0.05, (f) => glassy(f, out))).filter((w): w is number => w !== null);
  if (ws.length < 3 || Math.max(...ws) - Math.min(...ws) > 0.02) return;
  const w = Math.min(...ws) - 0.003, gold = r(2) < (oldTrade ? 0.6 : 0.25), name = shopTitle(sp.name, districtNow, sp.name * 13.1 + houseKeyNow, c0[0] + ORIGIN[0], c0[2] + ORIGIN[2]) ?? SIGN_NAMES[sp.name] ?? "";
  const F = typeFor(gold ? "gold" : "vinyl", r(3)) ?? glyphs()["Poppins-SemiBold.ttf"], wl = b - a - 0.35;
  const vin = districtNow === "mission" && r(4) < 0.4 ? col8([[0.7, 0.06, 0.05], [0.8, 0.62, 0.08], [0.05, 0.25, 0.6]][Math.floor(r(5) * 3)]) : col8([0.82, 0.82, 0.8]);
  const col = gold ? col8([0.85, 0.85, 0.85]) : vin, m = gold ? SM.gold() : SM.paint(), nrm = N;
  lettering(out, F, cased(F, name), wl, 0.17, P((a + b) / 2, y1, w), T, up, nrm, 0, col, m);
  const lines = districtNow === "mission" && r(6) < 0.5 ? GLASS_LINES_ES : GLASS_LINES[grp] ?? [];
  if (lines.length) lettering(out, typeFor("vinyl", r(7)) ?? F, lines[Math.floor(r(8) * lines.length)], wl * 0.8, 0.075, P((a + b) / 2, y1 - 0.2, w), T, up, nrm, 0, col, m);
  if (gold) glassStats.gold++; else glassStats.vinyl++;
}
/** How many shops of each part of town hang a small blade sign out over the pavement ("": elsewhere; Chinatown and the big blades of Columbus have their own). */
const BLADES_SMALL: Record<string, number> = { mission: 0.3, castro: 0.35, hayes: 0.4, soma: 0.15, marina: 0.3, richmond: 0.25, northbeach: 0.25, jackson: 0.3, hill: 0.2, "": 0.2 };
/**
 * A small blade sign at one end of a shop front: a painted panel 0.6 x 0.8 m on a bar from the wall, the trade or the name on both faces (a light box in some: its faces shine
 * at night, the letters dark on them). Only where the wall is plain from 0.1 m below it to above it, and no fire escape or other blade is near.
 */
function shopBlade(out: Mesh, f0: number, sp: ShopSpot, ox: number, oz: number, fine: boolean) {
  if (sp.name === 95 || sp.awning || districtNow === "chinatown") return;
  const { P, T, N } = frOf(sp.F, ox, oz), up = [0, 1, 0], c0 = P(sp.u0, sp.floor, 0), hs = Math.abs(Math.round(c0[0] * 5.3 + c0[2] * 2.9)), r = (q: number) => fh(hs * 0.613 + q * 2.21);
  if (r(1) >= (BLADES_SMALL[districtNow ?? ""] ?? 0.2) || sp.u1 - sp.u0 < 2.4) return;
  const left = sp.door > 0 ? sp.door > (sp.u0 + sp.u1) / 2 : r(2) < 0.5, u = left ? sp.u0 + 0.3 : sp.u1 - 0.3, yb = sp.head + 0.4, yt = yb + 0.8;
  if (yt > sp.top + 0.6) return;
  const E = P(u, yb, 0);
  if (byEscape([E[0], E[2]]) || blades.some((q) => Math.hypot(q.x - E[0], q.z - E[2]) < 4)) return;
  const pr = probeFront(out, f0, sp.F, ox, oz, u - 0.2, u + 0.2, 0, yb - 0.2, yt + 0.4);
  for (const y of [yb - 0.1, (yb + yt) / 2, yt + 0.05, yt + 0.3]) { const h = pr.hit(0.2, y); if (h && h.w > 0.1) return; }
  const grp = TRADES[sp.name]?.[2] ?? 0, title = shopTitle(sp.name, districtNow, sp.name * 13.1 + houseKeyNow, c0[0] + ORIGIN[0], c0[2] + ORIGIN[2]);
  const word = title && title.length <= 9 ? title : districtNow === "mission" ? TRADES[sp.name]?.[1] ?? "" : TRADES[sp.name]?.[0] ?? "";
  if (!word || word.length > 14) return;
  const lit = grp === 8 || grp === 3 ? r(3) < 0.5 : r(3) < 0.2, pc = col8([[0.75, 0.72, 0.62], [0.06, 0.18, 0.12], [0.45, 0.07, 0.05], [0.07, 0.1, 0.22], [0.05, 0.05, 0.05], [0.8, 0.6, 0.12]][Math.floor(r(4) * 6)]);
  const panel = lit ? mat("blade light box", { family: "pbr", base: [0.9, 0.9, 0.88], rough: 0.4, metal: 0, emit: [140, 132, 118], when: SIGN_HOURS }) : SM.paint();
  const wc = 0.47, ymid = (yb + yt) / 2, C = P(u, ymid, wc), m = M.metal();
  fbox(out, C, N, up, T, 0.3, 0.4, 0.022, lit ? [255, 255, 255, 255] : pc, panel);
  fbox(out, C, N, up, T, 0.315, 0.415, 0.016, [40, 38, 36, 255], m);
  // the bar it hangs from, the plate on the wall, two chains of rods
  fbox(out, P(u, yt + 0.06, 0.4), N, up, T, 0.4, 0.016, 0.016, [36, 34, 32, 255], m);
  fbox(out, P(u, yt + 0.06, 0.01), T, up, N, 0.06, 0.1, 0.01, [36, 34, 32, 255], m);
  for (const d of [0.22, 0.72]) fbox(out, P(u, yt + 0.025, d), N, up, T, 0.005, 0.025, 0.005, [36, 34, 32, 255], m);
  const ink = lit ? col8([0.03, 0.03, 0.03]) : 0.2126 * lin(pc[0]) + 0.7152 * lin(pc[1]) + 0.0722 * lin(pc[2]) > 0.3 ? col8([0.04, 0.04, 0.05]) : col8([0.85, 0.82, 0.74]);
  const F = (districtNow === "mission" ? typeFor("mission", r(5)) : typeFor("painted", r(5))) ?? glyphs()["Rye-Regular.ttf"];
  for (const sg of [-1, 1]) {
    const fn = T.map((v) => v * sg), ex = [-fn[2], 0, fn[0]];
    lettering(out, F, cased(F, word), 0.5, 0.5, at3(C, fn, 0.0235), ex, up, fn, 0, ink, SM.paint());
  }
  if (lit) part?.light({ kind: "point", pos: C.map(r3), radius: 0.2, lumens: 300, kelvin: 4000, when: SIGN_HOURS, why: "lamp over a sign or a door" });
  blades.push({ x: E[0], z: E[2], word });
  glassStats.blades++; if (lit) glassStats.lit++;
}
/** A shop's door in its recess: the floor in tile (its name in it now and then), the threshold worn, a mat, its number, and a folding gate. */
function shopDoor(out: Mesh, f0: number, sp: ShopSpot, ox: number, oz: number, fine: boolean, numberOf: () => string | null, shutter = false) {
  const F = sp.F, fr = frOf(F, ox, oz), { P, T, N } = fr, up = [0, 1, 0];
  const dc = sp.door, dw = sp.dw ?? 1.05, rev = 0.16, D = 1.0, back = -rev - D, a = dc - dw / 2 - 0.12, b = dc + dw / 2 + 0.12;
  const la = fine ? Math.max(sp.u0 + 0.5, a - 0.32) : a, lb = fine ? Math.min(sp.u1 - 0.5, b + 0.32) : b, floor = sp.floor, sill = floor + 0.055;
  const yOf = fine ? (_u: number, w: number) => floor + 0.01 + (sill - floor - 0.01) * Math.min(1, Math.max(0, (-rev - w) / D)) : (_u: number, w: number) => floor + 0.01 + (sill - floor - 0.01) * Math.min(1, Math.max(0, -w / (rev + D)));
  const c0 = P(dc, floor, back), hs = Math.abs(Math.round(c0[0] * 11.3 + c0[2] * 5.9)), r = (q: number) => fh(hs * 0.413 + q * 2.97), dirt = Math.min(1, condNow.cond + (sp.kind === 10 ? 0.3 : 0)), feat: string[] = [];
  entStats.shops++;
  // ---- the floor of the recess
  let named = false;
  if (r(1) < 0.72) {
    const field = pickField("", false, true, r(2)), bands = FIELDS[field].bands, band = bands[Math.floor(r(3) * bands.length)];
    const q = fine ? [[la, -rev], [lb, -rev], [b, back], [a, back]] : [[a, 0], [b, 0], [b, back], [a, back]];
    tileFloor(out, fr, q, yOf, field, band, dirt, r);
    feat.push(`tile:${field}/${band}`);
    entStats.floors++;
    if (band >= 0) entStats.bands++;
    const cw = P(dc, floor, 0), name = (CELL && sp.name !== 95 ? shopTitle(sp.name, districtNow, sp.name * 13.1 + houseKeyNow, cw[0] + ORIGIN[0], cw[2] + ORIGIN[2]) : null) ?? SIGN_NAMES[sp.name] ?? "";
    if (sp.kind !== 10 && name.length <= 18 && field !== "checker" && field !== "marble" && r(4) < 0.28) {
      const wc = (back + (fine ? -rev : 0)) / 2 + 0.04, wmax = Math.min(1.05, b - a - 2 * (band >= 0 ? 0.12 : 0) - 0.12), font = glyphs()[["Limelight-Regular.ttf", "AlfaSlabOne-Regular.ttf", "Anton-Regular.ttf", "AbrilFatface-Regular.ttf"][Math.floor(r(5) * 4)]];
      const brass = field === "terrazzo", tone = r(6), col = brass ? col8([0.7, 0.62, 0.48]) : col8(tone < 0.6 ? [0.03, 0.03, 0.035] : tone < 0.8 ? [0.05, 0.16, 0.09] : [0.36, 0.06, 0.04]);
      const dy = (yOf(dc, wc + 0.05) - yOf(dc, wc)) / 0.05, nrm = unit3([-dy * N[0], 1, -dy * N[2]]);
      lettering(out, font, name.toUpperCase(), wmax, 0.15, P(dc, yOf(dc, wc) + 0.0028, wc), T, N.map((v) => -v), nrm, 0, col, brass ? IM.brass() : ENT.sq(), brass ? 0 : 1 / 0.4853, 0.0012);
      entStats.names++;
      feat.push("name");
      named = true;
    }
  }
  // ---- the threshold, worn
  const t0 = fine ? back + 0.065 : back + 0.01;
  brassWear(out, fr, dc - dw / 2 + 0.01, dc + dw / 2 - 0.01, t0, t0 + 0.09, (u, w) => yOf(u, w) + 0.0032, dirt, hs);
  entStats.thresholds++;
  // ---- a mat inside the recess
  // (never over a name set into the tiles: that is what the name is for)
  if (r(7) < 0.2 && !named) doorMat(out, fr, dc + (r(8) - 0.5) * 0.06, t0 + 0.42, 0.9, 0.6, (r(9) - 0.5) * 0.06, yOf(dc, t0 + 0.42) + 0.0005, [3, 4, 4, 7, 5][Math.floor(r(10) * 5)], false, dirt, r);
  // ---- its number: on the transom, else on the glass of the door
  const num = numberOf();
  if (num) {
    const dh = fine ? 2.15 : 2.25, top = fine ? sp.head - 0.05 : sp.head, bot = sill + dh + (fine ? 0.06 : 0), pr = probeFront(out, f0, F, ox, oz, a, b, back, sill + 0.8, sp.head + 0.1);
    const font = glyphs()[["AbrilFatface-Regular.ttf", "Limelight-Regular.ttf", "Poppins-SemiBold.ttf", "BebasNeue-Regular.ttf"][Math.floor(r(11) * 4)]];
    let y = (bot + top) / 2, h = Math.min(0.14, (top - bot) * 0.6), gold = true;
    if (h < 0.07) { y = sill + 1.62; h = 0.065; gold = false; }
    let wg = Infinity;
    for (const [du, dy] of [[0, 0], [-0.15, 0], [0.15, 0], [0.08, 0.02], [-0.08, -0.02]]) { const w = pr.face(dc - a + du, y + dy, -0.06, 0.12, () => true); if (w !== null) wg = Math.min(wg, w); }
    if (Number.isFinite(wg)) {
      lettering(out, font, num, Math.min(0.5, dw * 0.6), h, P(dc, y, back + wg + 0.0015), T, up, N, 0, col8(gold ? [0.85, 0.85, 0.85] : [0.82, 0.82, 0.8]), gold ? SM.gold() : SM.paint());
      entStats.shopNumbers++;
      feat.push(gold ? `gold ${num}` : `glass ${num}`);
    }
  } else entStats.unnumbered++;
  // ---- a folding gate, pushed together at both ends of its track
  if (process.env.WALL_LOG) console.log("shopdoor", (c0[0] + ORIGIN[0]).toFixed(1), c0[1].toFixed(1), (c0[2] + ORIGIN[2]).toFixed(1), "n", F.nx.toFixed(2), F.nz.toFixed(2), fine ? "A" : "B", sp.kind, feat.join(" "), r(12) < 0.36 + 0.25 * condNow.cond ? "gate" : "");
  if (!shutter && r(12) < 0.36 + 0.25 * condNow.cond) {
    const mouth = fine && r(13) < 0.4, g0 = mouth ? la : sp.u0, g1 = mouth ? lb : sp.u1, pitch = fine ? 0.021 : 0.042;
    const n = Math.max(mouth ? 5 : 6, Math.min(mouth ? 12 : 16, Math.round((g1 - g0) / 2 / 0.11))), y0 = floor + 0.015, y1 = sp.head - 0.05, wq = -0.025;
    if (y1 - y0 < 1.8 || g1 - g0 < 1.2) return;
    const tone = r(14), galv = tone < 0.2, m = galv ? ENT.galv() : ENT.paint(), base = galv ? [0.85, 0.85, 0.85] : tone < 0.75 ? [0.025, 0.025, 0.027] : tone < 0.87 ? [0.03, 0.07, 0.045] : tone < 0.95 ? [0.07, 0.04, 0.025] : [0.7, 0.7, 0.68];
    const ends = mouth ? [la - n * pitch - 0.006, lb + 0.006] : [sp.u0 + 0.006, sp.u1 - 0.006 - n * pitch];
    fbox(out, P((ends[0] + ends[1] + n * pitch) / 2, sp.head - 0.025, -0.028), T, up, N, (ends[1] + n * pitch - ends[0]) / 2, 0.025, 0.022, col8(base.map((v) => v * 0.9)), m);
    for (const u0 of ends) {
      for (let i = 0; i < n; i++) {
        const u = u0 + 0.008 + i * pitch, k = 0.9 + 0.2 * fh(hs + i * 1.3 + u0);
        fbox(out, P(u, (y0 + y1) / 2, wq), T, up, N, 0.008, (y1 - y0) / 2, 0.009, col8(base.map((v) => v * k)), m, (1 << 2) | (1 << 3) | (1 << 4));
        if (!fine || i === n - 1) continue;
        // the lattice, folded nearly upright between the pickets
        for (let hh = 1; hh <= 3; hh++) for (const s of [-1, 1]) {
          const yc = y0 + ((y1 - y0) * hh) / 4, d = wq + 0.0105 + (s > 0 ? 0.002 : 0), pa = P(u, yc - 0.13 * s, d), pb = P(u + pitch, yc + 0.13 * s, d), e = unit3([pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]]), x = unit3(cross3(N, e)).map((v) => v * 0.005);
          out.quad([at3(pa, x, -1), at3(pb, x, -1), at3(pb, x, 1), at3(pa, x, 1)], N, [0, 0, 1, 0, 1, 1, 0, 1], col8(base.map((v) => v * 0.95)), 0, m);
        }
      }
    }
    entStats.gates++;
    feat.push(mouth ? "gate:mouth" : "gate:front");
    if (fine && r(15) < 0.5) {
      // a padlock on the inner end of one stack
      const u = ends[0] + 0.008 + (n - 1) * pitch + 0.012, y = floor + 0.92, brass = r(16) < 0.6, lm = brass ? IM.brass() : ENT.chrome(), lc = brass ? col8([0.7, 0.62, 0.5]) : [255, 255, 255, 255];
      fbox(out, P(u, y, wq + 0.02), T, up, N, 0.02, 0.024, 0.009, lc, lm);
      for (const du of [-0.012, 0.012]) fbox(out, P(u + du, y + 0.038, wq + 0.02), T, up, N, 0.0028, 0.016, 0.0028, [255, 255, 255, 255], ENT.chrome());
      fbox(out, P(u, y + 0.054, wq + 0.02), T, up, N, 0.0148, 0.0028, 0.0028, [255, 255, 255, 255], ENT.chrome());
      entStats.locks++;
    }
  }
}

/** The front doors of the house being made: its entries first, then its shops, numbered in that order from the first number of its lot. */
function entrances(out: Mesh, f0: number, fine: boolean) {
  const t0 = out.idx.n / 3, ad = ADDR[houseNow];
  let k = 0;
  const numberOf = () => {
    if (!ad) return null;
    const n = (ad[1] - ad[0]) / 2 + 1, i = k++;
    return i < n ? String(ad[0] + 2 * i) : `${ad[1]}${"ABCDEFGH"[Math.min(7, i - n)]}`;
  };
  for (const d of doorsNow) doorway(out, f0, d.o, d.ox, d.oz, fine, numberOf);
  if (CELL) for (const s of spotsNow) { const sp = s.spot, c = frOf(sp.F, s.ox, s.oz).P((sp.u0 + sp.u1) / 2, sp.floor, 0); if (sp.name !== 95) shopTitle(sp.name, districtNow, sp.name * 13.1 + houseKeyNow, c[0] + ORIGIN[0], c[2] + ORIGIN[2]); }
  for (const s of spotsNow) { if (CELL) { glassLetters(out, f0, s.spot, s.ox, s.oz); shopBlade(out, f0, s.spot, s.ox, s.oz, fine); } const sh = shopShutter(out, s.spot, s.ox, s.oz, fine); if (s.spot.door > 0) shopDoor(out, f0, s.spot, s.ox, s.oz, fine, numberOf, sh); }
  // the roof over a hotel's or an old office house's door (hall.ts marquees): its first number in gold leaf on the front of the fascia
  if (ad) for (const { o, ox, oz } of marqueesNow) {
    const { P, T, N } = frOf(o.F, ox, oz), str = String(ad[0]), h = Math.min(0.2, o.h * 0.56), tw = Math.min(o.u1 - o.u0 - 0.4, h * 0.62 * str.length);
    if (tw < h * 0.4) continue;
    const font = glyphs()[NEW_FONTS[Math.floor(fh(ad[0] * 0.37 + 0.2) * NEW_FONTS.length)]];
    lettering(out, font, str, tw, h, P((o.u0 + o.u1) / 2, o.v + o.h / 2, o.D + 0.002), T, [0, 1, 0], N, fine ? 0.006 : 0, col8([0.85, 0.85, 0.85]), SM.gold(), 0, fine ? 0.0008 : 0.002);
    entStats.marquees++;
  }
  entStats.tris += out.idx.n / 3 - t0;
}

/** The tile's doors for items and the crowd (doors@i_j.json): street doors, shop doors and garages, in the scene's coordinates. */
type DoorOut = { from: number[]; to: number[]; n: number[]; y: number; out: number; kind: "house" | "shop" | "garage" };
const DOORS: DoorOut[] = [], doorSeen = new Set<string>();
let openingsNow: Opening[] = [];
/** The doors of the house just made: the generator's openings at the foot of its street walls (doors, stoops, lobbies, garages) and its shops' doors. */
function doorsOf(ox: number, oz: number) {
  const r3 = (v: number) => Math.round(v * 1000) / 1000;
  const add = (F: Frame, u0: number, u1: number, y: number, out: number, kind: DoorOut["kind"]) => {
    const at = (u: number) => [r3(F.x(u, 0) + ox - ORIGIN[0]), r3(F.z(u, 0) + oz - ORIGIN[2])], um = (u0 + u1) / 2;
    const nx = F.x(um, 1) - F.x(um, 0), nz = F.z(um, 1) - F.z(um, 0), l = Math.hypot(nx, nz) || 1, d: DoorOut = { from: at(u0), to: at(u1), n: [r3(nx / l), r3(nz / l)], y: r3(y), out: r3(Math.max(0, out)), kind };
    const key = [...d.from, ...d.to].map((v) => Math.round(v * 10)).join(",");
    if (!doorSeen.has(key)) { doorSeen.add(key); DOORS.push(d); }
  };
  for (const o of openingsNow) add(o.F, o.u0, o.u1, o.y, o.out, o.kind === "garage" ? "garage" : "house");
  for (const { spot: sp } of spotsNow) if (sp.door > 0) { const dw = sp.dw ?? 1.05; add(sp.F, sp.door - dw / 2, sp.door + dw / 2, sp.floor, 0, "shop"); }
  openingsNow = [];
}

/** What is behind a shop's glass (SHOP_ROOMS in layers.ts). */
const SHOP_KIND_NAMES = ["shelves", "clothes", "cafe", "restaurant", "laundromat", "barber", "gallery", "corner store", "bar", "records and books", "empty"];
/** The shop rooms of this house as entries for items: the room as a box, its glass, its door from the generator's shop front nearest to it. */
function shopsForItems() {
  for (const r of shopRoomsNow) {
    const [y0, y1, a0, a1, w1] = r.got, w0 = r.w0 ?? -0.12, mid = (a0 + a1) / 2, fr = [r.o[0] + r.t[0] * mid, r.o[2] + r.t[2] * mid];
    let best: (typeof spotsNow)[number] | null = null, bd = 3;
    const at = (q: (typeof spotsNow)[number], u: number) => [q.spot.F.x(u, 0) + q.ox - ORIGIN[0], q.spot.F.z(u, 0) + q.oz - ORIGIN[2]];
    for (const q of spotsNow) { const p = at(q, (q.spot.u0 + q.spot.u1) / 2), d = Math.hypot(p[0] - fr[0], p[1] - fr[1]); if (d < bd) { bd = d; best = q; } }
    const sp = best?.spot, dw = sp?.dw ?? 1.05;
    FOR_ITEMS.shops.push({
      house: houseNow, ring: ringTrueNow, kind: sp ? sp.kind : null, kindName: sp ? SHOP_KIND_NAMES[sp.kind] : null, name: sp ? (SIGN_NAMES[sp.name] ?? null) : null,
      floor: r3(y0), ceiling: r3(y1), centre: [r3(fr[0] + r.n[0] * ((w0 + w1) / 2)), r3(fr[1] + r.n[2] * ((w0 + w1) / 2))], width: r3(a1 - a0), depth: r3(w0 - w1),
      normal: [r3(r.n[0]), r3(r.n[2])], along: [r3(r.t[0]), r3(r.t[2])], front: r3(w0),
      glass: r.panes.map((p) => ({ from: [r3(p[0]), r3(p[2])], to: [r3(p[3]), r3(p[5])], sill: r3(p[1]), head: r3(p[6]) })),
      door: best && sp && sp.door > 0 ? { from: at(best, sp.door - dw / 2).map(r3), to: at(best, sp.door + dw / 2).map(r3), width: r3(dw), recess: r3(sp.recess ?? 0) } : null,
      fixed: r.inside?.fixed ?? [], backDoor: r.inside?.backDoor ?? null, finish: r.inside ? { floor: r.inside.floor, walls: r.inside.walls, ceiling: r.inside.ceiling } : null, second: r.inside?.second ?? false,
      free: { back: r3(a1 - a0), left: r3(w0 - w1), right: r3(w0 - w1) },
    });
  }
}

// ------------------------------------------------------------------------------------------------ blade signs on Columbus and Broadway

/** Where Columbus Avenue crosses Broadway, in the scene's coordinates: the corner known for its big neon. */
const CROSS = [810 - ORIGIN[0], 2178 - ORIGIN[2]];
type Street = { name: string; w: number; p: number[] };
const STREETS: Street[] = (JSON.parse(readFileSync(join(R7, "data/roadgraph.json"), "utf8")).edges as { name?: string; width: number; points: number[][] }[])
  .filter((e) => e.name === "Columbus Avenue" || e.name === "Broadway")
  .map((e) => ({ name: e.name!, w: e.width, p: e.points.flatMap(([x, z]) => [x - ORIGIN[0], z - ORIGIN[2]]) }))
  .filter((q) => q.p.some((v, i) => i % 2 === 0 && Math.hypot(v - CROSS[0], q.p[i + 1] - CROSS[1]) < 500));
/** In a tile every street, lane and alley of it and 100 m round it: wires run along all of them. */
const ALL_STREETS: Street[] = !CELL ? [] : (JSON.parse(readFileSync(join(R7, "data/roadgraph.json"), "utf8")).edges as { name?: string; width: number; points: number[][] }[])
  .filter((e) => e.points.some(([x, z]) => nearTile(x, z, 100)))
  .map((e) => ({ name: e.name ?? "", w: e.width, p: e.points.flatMap(([x, z]) => [x - ORIGIN[0], z - ORIGIN[2]]) }));
const WIRE_STREETS = CELL ? ALL_STREETS : STREETS;
/** The nearest piece of either street (or of the list given): how far, along which way, which street. */
function street(x: number, z: number, list = STREETS) {
  let best = { d: Infinity, t: [1, 0], q: [x, z], s: list[0] };
  for (const q of list) for (let i = 0; i + 3 < q.p.length; i += 2) {
    const ax = q.p[i], az = q.p[i + 1], dx = q.p[i + 2] - ax, dz = q.p[i + 3] - az, l2 = dx * dx + dz * dz;
    if (l2 < 1e-6) continue;
    const u = Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / l2)), qx = ax + dx * u, qz = az + dz * u, d = Math.hypot(x - qx, z - qz);
    if (d < best.d) { const l = Math.sqrt(l2); best = { d, t: [dx / l, dz / l], q: [qx, qz], s: q }; }
  }
  return best;
}
/** Boxes round what the parts items and props stand near the corner (scene coordinates, x0 y0 z0 x1 y1 z1): awnings, their own small signs, lamps, trees. Read from the real parts, never written. */
const OBST: number[][] = (() => {
  const out: number[][] = [], dir = join(HOME, "scratch-ref/sf-drive/engine/parts");
  // (only round the corner: elsewhere there is nothing to read)
  if (!nearTile(CROSS[0] + ORIGIN[0], CROSS[1] + ORIGIN[2], 300)) return out;
  for (const name of ["items", "props"]) {
    const f = join(dir, name, "part.json");
    if (!existsSync(f)) continue;
    const j = JSON.parse(readFileSync(f, "utf8")) as { meshes: { pos: number; verts: number }[]; instances: { mesh: number; m?: number[] }[] }, fd = openSync(join(dir, name, "part.bin"), "r"), boxes = new Map<number, number[]>();
    for (const ins of j.instances) {
      const m = ins.m;
      if (!m || Math.hypot(m[3] - CROSS[0], m[11] - CROSS[1]) > 260) continue;
      let b = boxes.get(ins.mesh);
      if (!b) {
        const me = j.meshes[ins.mesh], buf = Buffer.alloc(me.verts * 12);
        readSync(fd, buf, 0, buf.length, me.pos);
        const p = new Float32Array(buf.buffer, buf.byteOffset, me.verts * 3);
        b = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
        for (let v = 0; v < me.verts; v++) for (let k = 0; k < 3; k++) { b[k] = Math.min(b[k], p[v * 3 + k]); b[k + 3] = Math.max(b[k + 3], p[v * 3 + k]); }
        boxes.set(ins.mesh, b);
      }
      const w = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
      for (let c = 0; c < 8; c++) {
        const p = [b[c & 1 ? 3 : 0], b[c & 2 ? 4 : 1], b[c & 4 ? 5 : 2]];
        for (let r = 0; r < 3; r++) { const v = m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3]; w[r] = Math.min(w[r], v); w[r + 3] = Math.max(w[r + 3], v); }
      }
      // what is flat or as big as a block (ground, a whole street of something) does not stand in the way of one sign
      if (w[4] - w[1] > 0.05 && w[3] - w[0] < 30 && w[5] - w[2] < 30) out.push(w);
    }
    closeSync(fd);
  }
  return out;
})();

/** Does a triangle (in the box's frame, centred) touch a box of half sizes h? Separating axes (Akenine-Möller). */
function triBox(v0: number[], v1: number[], v2: number[], h: number[]): boolean {
  const V = [v0, v1, v2];
  for (let k = 0; k < 3; k++) if (Math.min(v0[k], v1[k], v2[k]) > h[k] || Math.max(v0[k], v1[k], v2[k]) < -h[k]) return false;
  const e = [[v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]], [v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]], [v0[0] - v2[0], v0[1] - v2[1], v0[2] - v2[2]]];
  const sep = (ax: number[]) => {
    const r = h[0] * Math.abs(ax[0]) + h[1] * Math.abs(ax[1]) + h[2] * Math.abs(ax[2]);
    let lo = Infinity, hi = -Infinity;
    for (const p of V) { const d = p[0] * ax[0] + p[1] * ax[1] + p[2] * ax[2]; lo = Math.min(lo, d); hi = Math.max(hi, d); }
    return lo > r || hi < -r;
  };
  const nrm = [e[0][1] * e[1][2] - e[0][2] * e[1][1], e[0][2] * e[1][0] - e[0][0] * e[1][2], e[0][0] * e[1][1] - e[0][1] * e[1][0]];
  if (sep(nrm)) return false;
  for (const ed of e) for (let k = 0; k < 3; k++) {
    const u = [0, 0, 0]; u[k] = 1;
    const ax = [u[1] * ed[2] - u[2] * ed[1], u[2] * ed[0] - u[0] * ed[2], u[0] * ed[1] - u[1] * ed[0]];
    if (Math.abs(ax[0]) + Math.abs(ax[1]) + Math.abs(ax[2]) > 1e-9 && sep(ax)) return false;
  }
  return true;
}

/**
 * For tests: corners of room surfaces (walls, floors, ceilings of rooms and shops) that stand out of the house as drawn: a level ray from the corner (1 cm into its triangle)
 * outwards, square to the outline's nearest edge, meets nothing of the house within 2.5 m (no wall, glass or trim in front of it).
 */
const roomOut = { houses: 0, tris: 0, worst: [] as string[] };
function roomCheck(out: Mesh, f0: number, b: Building, ox: number, oz: number) {
  const foot = new Foot(b, ox, oz), P = out.pos.a, I = out.idx.a, M = out.mats.a, f1 = out.idx.n / 3;
  const inner = (m: number) => { const nm = mats[m].name; return nm.startsWith("room") || nm.startsWith("in_") || nm === "ceiling panel" || nm === "sheer" || nm.startsWith("curtain") || nm === "roller shade" || nm === "blind slat" || nm === "lamp shade" || nm.startsWith("shop") || nm === "behind"; };
  // the house's outer surfaces in cells of 0.5 m by their boxes
  const cells = new Map<string, number[]>(), key = (i: number, j: number) => i + "," + j;
  for (let f = f0; f < f1; f++) {
    if (inner(M[f])) continue;
    const xs = [0, 1, 2].map((c) => P[I[f * 3 + c] * 3]), zs = [0, 1, 2].map((c) => P[I[f * 3 + c] * 3 + 2]);
    for (let i = Math.floor(Math.min(...xs) * 2); i <= Math.floor(Math.max(...xs) * 2); i++) for (let j = Math.floor(Math.min(...zs) * 2); j <= Math.floor(Math.max(...zs) * 2); j++) { const k = key(i, j); const l = cells.get(k); if (l) l.push(f); else cells.set(k, [f]); }
  }
  const hit = (o: number[], d: number[]) => {
    const seen = new Set<number>();
    for (let s = 0; s <= 16; s += 0.25) {
      const i = Math.floor((o[0] + d[0] * s) * 2), j = Math.floor((o[2] + d[2] * s) * 2);
      for (const [di, dj] of [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]) for (const f of cells.get(key(i + di, j + dj)) ?? []) {
        if (seen.has(f)) continue;
        seen.add(f);
        const v = [0, 1, 2].map((c) => [P[I[f * 3 + c] * 3], P[I[f * 3 + c] * 3 + 1], P[I[f * 3 + c] * 3 + 2]]);
        const e1 = [v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]], e2 = [v[2][0] - v[0][0], v[2][1] - v[0][1], v[2][2] - v[0][2]];
        const pv = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]], det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
        if (Math.abs(det) < 1e-12) continue;
        const tv = [o[0] - v[0][0], o[1] - v[0][1], o[2] - v[0][2]], u = (tv[0] * pv[0] + tv[1] * pv[1] + tv[2] * pv[2]) / det;
        if (u < 0 || u > 1) continue;
        const qv = [tv[1] * e1[2] - tv[2] * e1[1], tv[2] * e1[0] - tv[0] * e1[2], tv[0] * e1[1] - tv[1] * e1[0]], w = (d[0] * qv[0] + d[1] * qv[1] + d[2] * qv[2]) / det;
        if (w < 0 || u + w > 1) continue;
        const t = (e2[0] * qv[0] + e2[1] * qv[1] + e2[2] * qv[2]) / det;
        if (t > 0 && t < 16.5) return true;
      }
    }
    return false;
  };
  let n = 0, first = "";
  for (let f = f0; f < f1; f++) {
    const nm = mats[M[f]].name;
    if (!(nm.startsWith("room") || nm.startsWith("in_") || nm === "ceiling panel")) continue;
    const v = [0, 1, 2].map((c) => [P[I[f * 3 + c] * 3], P[I[f * 3 + c] * 3 + 1], P[I[f * 3 + c] * 3 + 2]]), c = [0, 1, 2].map((k) => (v[0][k] + v[1][k] + v[2][k]) / 3);
    let bad = false;
    for (const q of v) {
      const l = Math.hypot(c[0] - q[0], c[1] - q[1], c[2] - q[2]) || 1, o = [q[0] + ((c[0] - q[0]) / l) * 0.01, q[1] + ((c[1] - q[1]) / l) * 0.01 + 0.002, q[2] + ((c[2] - q[2]) / l) * 0.01];
      const e = foot.nearest(o[0], o[2]);
      // a party wall the neighbour covers is not drawn: rooms are only judged against fronts
      if (foot.kindAt(o[0], o[2]) !== "street") continue;
      if (!hit(o, [e.n[0], 0, e.n[2]])) { bad = true; if (!first) first = `${mats[M[f]].name} at ${(o[0] + ORIGIN[0]).toFixed(2)},${o[1].toFixed(2)},${(o[2] + ORIGIN[2]).toFixed(2)}`; break; }
    }
    if (bad) n++;
  }
  if (n) { roomOut.houses++; roomOut.tris += n; roomOut.worst.push(`${b.id} ${b.style} ${n} tris (${first})`); }
}
process.on("exit", () => { if (process.env.ROOMCHECK) console.log("room surfaces out of the house as drawn:", roomOut.houses, "houses", roomOut.tris, "triangles;", roomOut.worst.join("; ")); });

// ------------------------------------------------------------------------------------------------ cables and conduits on the fronts (ring A)
/**
 * What photographs of the old streets show on nearly every front: a telephone or television cable stapled down one end of it, from under the cornice to a grey box by
 * the pavement, often also along under the cornice; on shops and flats a steel conduit from the meter box up over the roof's edge. Each is laid over the house as made:
 * the depth of the front is read along its line by rays, and it is pulled straight between clips that hold it to the wall about every half metre, so where a moulding,
 * a sill or a bay stands in its way it goes over or round it. Not where items or props (lamps, signs) stand on its line.
 */
const WM = {
  cable: () => mat("cable", { family: "pbr", base: [0.035, 0.035, 0.035], rough: 0.5, metal: 0 }),
  conduit: () => mat("conduit", { family: "pbr", base: [0.6, 0.6, 0.58], rough: 0.42, metal: 1 }),
  box: () => mat("utility box", { family: "pbr", base: [0.42, 0.42, 0.4], rough: 0.55, metal: 0 }),
};
const WIRED = new Set(["victorian", "edwardian", "apartment_old", "commercial_old", "marina", "midcentury", "storefront", "warehouse"]);
const wireStats = { cables: 0, along: 0, conduits: 0, boxes: 0, blocked: 0, tris: 0, why: { short: 0, props: 0, gap: 0, recess: 0, ridge: 0 } };
function wiring(out: Mesh, f0: number, foot: Foot, hid: number) {
  const b = foot.b;
  if (!b || !WIRED.has(b.style)) return;
  const r = (q: number) => fh(hid * 0.917 + q * 5.3);
  const P = out.pos.a, I = out.idx.a, f1 = out.idx.n / 3, t0 = out.idx.n / 3;
  // street fronts: outward normal, facing a street within 11 m, at least 3 m long
  const fronts: { a: number[]; t: number[]; n: number[]; L: number; part: number }[] = [];
  foot.rings.forEach((rg, pi) => {
    for (let i = 0, j = rg.length - 2; i < rg.length; j = i, i += 2) {
      const ax = rg[j], az = rg[j + 1], dx = rg[i] - ax, dz = rg[i + 1] - az, L = Math.hypot(dx, dz);
      if (L < 3) continue;
      const tx = dx / L, tz = dz / L, mx = ax + dx / 2, mz = az + dz / 2, o = foot.inside(mx + tz * 0.05, mz - tx * 0.05) ? -1 : 1, n = [tz * o, -tx * o];
      if (foot.inside(mx + n[0] * 0.3, mz + n[1] * 0.3)) continue;
      const st = street(mx, mz, WIRE_STREETS), off = st.d - st.s.w / 2, to = [(st.q[0] - mx) / (st.d || 1), (st.q[1] - mz) / (st.d || 1)];
      if (!(off > 0.8 && off < 11 && n[0] * to[0] + n[1] * to[1] > 0.8)) continue;
      // t runs so that (t, up, n) is right-handed as seen from the street: u = 0 at the left end
      const t = [-n[1], n[0]], a = t[0] * tx + t[1] * tz > 0 ? [ax, az] : [rg[i], rg[i + 1]];
      fronts.push({ a, t, n, L, part: pi });
    }
  });
  if (!fronts.length) return;
  fronts.sort((p, q) => q.L - p.L);
  const F = fronts[0], top = foot.ys[F.part][1];
  // the house's triangles near the front, in the front's frame: u along it, y up, w out from its line
  const near: number[][][] = [];
  for (let q = f0; q < f1; q++) {
    const v = [0, 1, 2].map((k) => { const a = I[q * 3 + k] * 3, x = P[a] - F.a[0], z = P[a + 2] - F.a[1]; return [x * F.t[0] + z * F.t[1], P[a + 1], x * F.n[0] + z * F.n[1]]; });
    if (Math.max(v[0][2], v[1][2], v[2][2]) < -0.6 || Math.min(v[0][2], v[1][2], v[2][2]) > 2.5) continue;
    if (Math.max(v[0][0], v[1][0], v[2][0]) < -0.5 || Math.min(v[0][0], v[1][0], v[2][0]) > F.L + 0.5) continue;
    near.push(v);
  }
  /** How far out the house stands at (u, y): a ray from 3 m out, straight in; -1 where it meets nothing within 3.6 m. */
  const depth = (list: number[][][], u: number, y: number) => {
    let best = -1;
    for (const v of list) {
      // the ray (u, y, 3) -> (u, y, -0.6): solve in the (u, y) plane
      const d1u = v[1][0] - v[0][0], d1y = v[1][1] - v[0][1], d2u = v[2][0] - v[0][0], d2y = v[2][1] - v[0][1], det = d1u * d2y - d2u * d1y;
      if (Math.abs(det) < 1e-12) continue;
      const pu = u - v[0][0], py = y - v[0][1], a = (pu * d2y - d2u * py) / det, c = (d1u * py - pu * d1y) / det;
      if (a < 0 || c < 0 || a + c > 1) continue;
      const w = v[0][2] + a * (v[1][2] - v[0][2]) + c * (v[2][2] - v[0][2]);
      if (w > best && w < 3) best = w;
    }
    return best;
  };
  const strip = (u0: number, u1: number, y0: number, y1: number) => near.filter((v) => Math.max(v[0][0], v[1][0], v[2][0]) >= u0 && Math.min(v[0][0], v[1][0], v[2][0]) <= u1 && Math.max(v[0][1], v[1][1], v[2][1]) >= y0 && Math.min(v[0][1], v[1][1], v[2][1]) <= y1);
  /** A line over the front, from s0 to s1 (along y at u, or along u at y), pulled straight between clips: [s, w] where it bends. Null where the front is missing on it. */
  /**
   * A line over the front, from s0 to s1 (along y at u, or along u at y), pulled straight between clips: [s, w] where it bends. Null where the front is missing on it or
   * it would cross a window. With lift, a line up the front starts above what is missing or deep at its foot (a shop's window, a door's recess).
   */
  const lay = (vertical: boolean, at: number, s0: number, s1: number, rad: number, lift = false) => {
    const ds = 0.025, list = vertical ? strip(at - 0.03, at + 0.03, s0 - 0.1, s1 + 0.1) : strip(s0 - 0.1, s1 + 0.1, at - 0.03, at + 0.03);
    let pr: number[] = [], ridge = 0;
    const wide = vertical ? strip(at - 0.1, at + 0.1, s0 - 0.1, s1 + 0.1) : list;
    for (let s = s0; s <= s1 + 1e-6; s += ds) {
      let w = -1;
      for (const o of [-rad, 0, rad]) w = Math.max(w, vertical ? depth(list, at + o, s) : depth(list, s, at + o));
      pr.push(w < -0.5 ? -9 : w);
      // standing out of the front on both sides of it: the line runs on a pipe or a pilaster
      if (vertical && w > depth(wide, at - 0.08, s) + 0.03 && w > depth(wide, at + 0.08, s) + 0.03) ridge++;
    }
    if (ridge > pr.length * 0.25) { wireStats.why.ridge++; return null; }
    // the wall itself: the most common depth of the upper part; clips only on it
    const hist = new Map<number, number>();
    for (const w of pr.slice(lift ? Math.floor(pr.length * 0.4) : 0)) if (w > -9) { const k = Math.round(w * 100); hist.set(k, (hist.get(k) ?? 0) + 1); }
    if (!hist.size) { wireStats.why.gap++; return null; }
    const wall = [...hist].sort((p, q) => q[1] - p[1])[0][0] / 100;
    if (lift) {
      let cut = -1;
      for (let i = 0; i < pr.length * 0.6; i++) if (pr[i] < wall - 0.03) cut = i;
      if (cut >= 0) { pr = pr.slice(cut + 4); s0 += (cut + 4) * ds; }
      if (pr.length * ds < 2.5) { wireStats.why.short++; return null; }
    }
    if (pr.some((w) => w === -9)) { wireStats.why.gap++; return null; }
    if (pr.filter((w) => w < wall - 0.03).length > pr.length * 0.15) { wireStats.why.recess++; return null; }
    const pins = [0];
    while (pins[pins.length - 1] < pr.length - 1) {
      const last = pins[pins.length - 1];
      let k = -1;
      for (let i = last + 16; i < Math.min(pr.length, last + 29); i++) if (Math.abs(pr[i] - wall) < 0.012) k = i;
      if (k < 0) for (let i = last + 29; i < pr.length; i++) if (Math.abs(pr[i] - wall) < 0.012) { k = i; break; }
      if (k < 0 || pr.length - 1 - k < 8) k = pr.length - 1;
      pins.push(k);
    }
    const pts: number[][] = [];
    for (let p = 0; p + 1 < pins.length; p++) {
      // the upper hull of the depths between two clips: a string pulled over them
      const h: number[] = [];
      for (let i = pins[p]; i <= pins[p + 1]; i++) {
        while (h.length >= 2) { const A = h[h.length - 2], B = h[h.length - 1]; if ((B - A) * (pr[i] - pr[A]) - (pr[B] - pr[A]) * (i - A) >= 0) h.pop(); else break; }
        h.push(i);
      }
      for (const i of p ? h.slice(1) : h) pts.push([s0 + i * ds, pr[i] + rad + 0.002]);
    }
    // what bends less than 1.5 mm is straight
    const keep = [pts[0]];
    for (let i = 1; i + 1 < pts.length; i++) {
      const A = keep[keep.length - 1], B = pts[i + 1], C = pts[i], l = Math.hypot(B[0] - A[0], B[1] - A[1]) || 1;
      if (Math.abs((C[0] - A[0]) * (B[1] - A[1]) - (C[1] - A[1]) * (B[0] - A[0])) / l > 0.0015) keep.push(C);
    }
    keep.push(pts[pts.length - 1]);
    return keep;
  };
  const tube = (pts: number[][], rad: number, m: number, sides: number) => {
    const v = out.verts, k = pts.length;
    for (let i = 0; i < k; i++) {
      const p = pts[Math.max(0, i - 1)], q = pts[Math.min(k - 1, i + 1)], d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]], l = Math.hypot(d[0], d[1], d[2]) || 1;
      d[0] /= l; d[1] /= l; d[2] /= l;
      // a: square to the line and level where it can be, b: square to both
      let a = [d[2], 0, -d[0]];
      const al = Math.hypot(a[0], a[2]);
      if (al < 0.2) a = [F.t[0], 0, F.t[1]]; else a = [a[0] / al, 0, a[2] / al];
      const c = [d[1] * a[2] - d[2] * a[1], d[2] * a[0] - d[0] * a[2], d[0] * a[1] - d[1] * a[0]];
      for (let j = 0; j <= sides; j++) {
        const th = (j / sides) * Math.PI * 2, ca = Math.cos(th), sa = Math.sin(th), nn = [a[0] * ca + c[0] * sa, a[1] * ca + c[1] * sa, a[2] * ca + c[2] * sa];
        out.vert([pts[i][0] + nn[0] * rad, pts[i][1] + nn[1] * rad, pts[i][2] + nn[2] * rad], nn, j / sides, i, [255, 255, 255, 255], 0);
      }
    }
    for (let i = 0; i + 1 < k; i++) for (let j = 0; j < sides; j++) {
      const A = v + i * (sides + 1) + j, B = A + 1, C = A + sides + 1, D = C + 1;
      out.tri(A, C, D, m); out.tri(A, D, B, m);
    }
  };
  /** How far out the front stands anywhere behind a box of half sizes hw, hh at (u, y): the box stands on the highest of it. */
  const standoff = (u: number, y: number, hw: number, hh: number) => {
    const list = strip(u - hw - 0.01, u + hw + 0.01, y - hh - 0.01, y + hh + 0.01);
    let w = -1;
    for (let i = 0; i <= 4; i++) for (let j = 0; j <= 4; j++) w = Math.max(w, depth(list, u - hw + (i / 4) * 2 * hw, y - hh + (j / 4) * 2 * hh));
    return w;
  };
  const world = (u: number, y: number, w: number) => [F.a[0] + F.t[0] * u + F.n[0] * w, y, F.a[1] + F.t[1] * u + F.n[1] * w];
  const box = (u: number, y: number, w0: number, hw: number, hh: number, d: number, m: number) => {
    const cs = [[u - hw, y - hh], [u + hw, y - hh], [u + hw, y + hh], [u - hw, y + hh]], o = (c: number[], w: number) => world(c[0], c[1], w);
    const nf = [F.n[0], 0, F.n[1]], tf = [F.t[0], 0, F.t[1]];
    out.quad(cs.map((c) => o(c, w0 + d)), nf, [0, 0, 1, 0, 1, 1, 0, 1], [255, 255, 255, 255], 0, m);
    out.quad([o(cs[0], w0), o(cs[1], w0), o(cs[1], w0 + d), o(cs[0], w0 + d)], [0, -1, 0], [0, 0, 1, 0, 1, 1, 0, 1], [255, 255, 255, 255], 0, m);
    out.quad([o(cs[3], w0), o(cs[2], w0), o(cs[2], w0 + d), o(cs[3], w0 + d)], [0, 1, 0], [0, 0, 1, 0, 1, 1, 0, 1], [255, 255, 255, 255], 0, m);
    out.quad([o(cs[0], w0), o(cs[3], w0), o(cs[3], w0 + d), o(cs[0], w0 + d)], tf.map((x) => -x), [0, 0, 1, 0, 1, 1, 0, 1], [255, 255, 255, 255], 0, m);
    out.quad([o(cs[1], w0), o(cs[2], w0), o(cs[2], w0 + d), o(cs[1], w0 + d)], tf, [0, 0, 1, 0, 1, 1, 0, 1], [255, 255, 255, 255], 0, m);
    wireStats.boxes++;
  };
  /** The tops of items and props on the line from (u0, y0) to (u1, y1). */
  const hits = (u0: number, u1: number, y0: number, y1: number) => OBST.filter((w) => {
    const cs = [0, 1, 2, 3].map((c) => { const x = w[c & 1 ? 3 : 0] - F.a[0], z = w[c & 2 ? 5 : 2] - F.a[1]; return [x * F.t[0] + z * F.t[1], x * F.n[0] + z * F.n[1]]; });
    if (Math.max(...cs.map((c) => c[0])) - Math.min(...cs.map((c) => c[0])) > 4 || Math.max(...cs.map((c) => c[1])) < 0.03) return false;
    return Math.min(...cs.map((c) => c[0])) < u1 + 0.08 && Math.max(...cs.map((c) => c[0])) > u0 - 0.08 && Math.min(...cs.map((c) => c[1])) < 0.6 && Math.max(...cs.map((c) => c[1])) > -0.2 && w[1] < y1 + 0.08 && w[4] > y0 - 0.08;
  }).map((w) => w[4]);
  /** Items and props on the line from (u, y0) to (u, y1) or along it. */
  const inWay = (u0: number, u1: number, y0: number, y1: number) => OBST.some((w) => {
    const cs = [0, 1, 2, 3].map((c) => { const x = w[c & 1 ? 3 : 0] - F.a[0], z = w[c & 2 ? 5 : 2] - F.a[1]; return [x * F.t[0] + z * F.t[1], x * F.n[0] + z * F.n[1]]; });
    // a tree's crown or a whole awning is a box far bigger than what stands at the wall; what is wholly behind the front (in a shop's window) is no matter
    if (Math.max(...cs.map((c) => c[0])) - Math.min(...cs.map((c) => c[0])) > 4 || Math.max(...cs.map((c) => c[1])) < 0.03) return false;
    const hit = Math.min(...cs.map((c) => c[0])) < u1 + 0.08 && Math.max(...cs.map((c) => c[0])) > u0 - 0.08 && Math.min(...cs.map((c) => c[1])) < 0.6 && Math.max(...cs.map((c) => c[1])) > -0.2 && w[1] < y1 + 0.08 && w[4] > y0 - 0.08;
    return hit;
  });
  const g = (u: number) => { const p = world(u, 0, 0.3); return pavement(p[0], p[2]); };
  const cable = b.style !== "warehouse" && r(1) < (b.style === "storefront" ? 0.45 : 0.8), conduit = (b.style === "commercial_old" || b.style === "storefront" || b.style === "apartment_old" || b.style === "warehouse" || b.parts.some((p) => p.edges?.some((e) => e.shop))) && r(2) < 0.45;
  const ends = r(3) < 0.5 ? [0.17, F.L - 0.17] : [F.L - 0.17, 0.17], tries = [0, 0.25, 0.5].flatMap((d) => ends.map((u) => (u < F.L / 2 ? u + d : u - d)));
  let used = -1;
  if (cable) for (const u of tries) {
    const gy = g(u), y1 = top - 0.35 - 0.3 * r(5);
    // above what stands on its line low down: an awning, a lamp, a small sign
    let y0 = gy + 0.75 + 0.25 * r(4);
    for (const h of hits(u, u, y0, Math.min(y1, gy + 5))) y0 = Math.max(y0, h + 0.25);
    if (y1 - y0 < 2.5 || hits(u, u, y0, y1).length) { wireStats.blocked++; wireStats.why[y1 - y0 < 2.5 ? "short" : "props"]++; continue; }
    const pts = lay(true, u, y0, y1, 0.0045, true);
    if (!pts) { wireStats.blocked++; continue; }
    y0 = pts[0][0];
    tube(pts.map((p) => world(u, p[0], p[1])), 0.0045, WM.cable(), 6);
    box(u, y0 - 0.1, Math.max(pts[0][1] - 0.0065, standoff(u, y0 - 0.1, 0.08, 0.11)), 0.08, 0.11, 0.065, WM.box());
    wireStats.cables++; used = u;
    // and along under the cornice, from its top to the other end, where the front lets it
    if (r(6) < 0.45) {
      const y = pts[pts.length - 1][0], a = u < F.L / 2 ? u : 0.17, e = u < F.L / 2 ? F.L - 0.17 : u;
      if (!inWay(a, e, y - 0.05, y + 0.05)) {
        const run = lay(false, y, a, e, 0.0045);
        if (run) { tube(run.map((p) => world(p[0], y, p[1])), 0.0045, WM.cable(), 6); wireStats.along++; }
      }
    }
    break;
  }
  if (conduit) for (const d of [0.3, 0.6, 0.9]) {
    const u = used < 0 ? (ends[1] < F.L / 2 ? d : F.L - d) : used < F.L / 2 ? F.L - d : d, gy = g(u), y0 = gy + 1.25, y1 = top + 0.25;
    if (!inWay(u - 0.2, u + 0.2, y0 - 0.3, y1)) {
      const pts = lay(true, u, y0 + 0.25, top - 0.1, 0.0115);
      if (pts) {
        const last = pts[pts.length - 1];
        // over the edge of the roof, and bent back down: a rain cap
        pts.push([y1, last[1]]);
        const P3 = pts.map((p) => world(u, p[0], p[1]));
        P3.push(world(u, y1 + 0.08, last[1] + 0.07), world(u, y1 - 0.02, last[1] + 0.14));
        tube(P3, 0.0115, WM.conduit(), 8);
        box(u, y0, Math.max(pts[0][1] - 0.0125, standoff(u, y0, 0.16, 0.24)), 0.16, 0.24, 0.14, WM.box());
        wireStats.conduits++;
        break;
      } else wireStats.blocked++;
    } else wireStats.blocked++;
  }
  wireStats.tris += out.idx.n / 3 - t0;
}

/** Invented names, short enough to stand letter over letter: clubs and bars on Broadway, cafés and trattorias on Columbus. */
const BLADE_NAMES: Record<string, string[]> = {
  Broadway: ["MOONGLOW", "CABARET", "PELICAN", "FLAMINGO", "STARGLOW", "NITE OWL", "CASBAH", "JAZZ", "LUCKY STAR", "TROPIC", "VELVET", "LANTERN", "PARADISO", "TOPAZ", "ZANZIBAR", "SHOWBOAT", "COMEDY", "BURLESQUE", "DANCING", "COCKTAILS", "LIQUORS", "HOTEL", "LOUNGE", "GARNET", "GIRLS GIRLS"],
  "Columbus Avenue": ["CAFFE", "TRATTORIA", "PIZZA", "GELATO", "VOLPE", "AURORA", "OSTERIA", "BAR", "LIQUORS", "HOTEL", "DELI", "SALUMERIA", "BUONASERA", "ESPRESSO", "VINO", "AMALFI", "CINZIA", "BELLAVISTA", "COCKTAILS", "RAVIOLI"],
};
// ------------------------------------------------------------------------------------------------ bare walls

/**
 * Walls towards a neighbour, seen over his roof or across a lot (building.ts `bare`), dressed as San Francisco's are with what happened to them: where the neighbour's roof
 * meets the wall its flashing, tarred, silvered or a grey sheet; the outline of a house torn down, the paint of its rooms, its floors, the tar of its roof and its chimney's
 * soot; signs painted on the brick long ago and faded to ghosts (invented firms); patches of cement, tar or other paint; vent pipes and flues with soot over them; downpipes
 * from the roof with the stain of their leaks; cables. Paint is laid over the wall's own picture (wall.wgsl, p[5]: the wall's tint stays the vertex colour, the paint's
 * is the material's), dirt is the wall itself in a darker tint that fades into it at its edges.
 */
const PAINT_RGB = [[0.8, 0.75, 0.62], [0.84, 0.83, 0.78], [0.09, 0.085, 0.08], [0.68, 0.52, 0.26], [0.42, 0.15, 0.11], [0.22, 0.34, 0.25], [0.27, 0.35, 0.48], [0.76, 0.6, 0.54], [0.62, 0.72, 0.62], [0.66, 0.74, 0.8], [0.05, 0.048, 0.045], [0.8, 0.68, 0.36]];
const PT = { cream: 0, white: 1, black: 2, ochre: 3, oxblood: 4, green: 5, blue: 6, pink: 7, mint: 8, pale: 9, soot: 10, yellow: 11 };
/** One over the mean brightness of the colour pictures that keep their own colour (the others are grey with a mean of 0.5). */
const PIC_SHADE: Record<string, number> = { brickred: 8, brickdark: 12, brickbuff: 3.6 };
const paintMats = new Set<number>();
function paintMat(l: number, i: number): number {
  const Ly = LAYERS[l], S = SCANS[Ly.name], c = PAINT_RGB[i];
  const files = S ? { color: pic(`${Ly.name}_sc.webp`), detail: pic(`${Ly.name}_sd.png`), height: pic(`${Ly.name}_sh.png`) } : layerPics(Ly.name);
  const m = asWall(mat(`${Ly.name} paint ${i}`, { family: "wall", ...files, base: [1, 1, 1], rough: 1, metal: 0, bump: 1, p: [S ? S.size : Ly.size, Ly.gain, l, S ? S.depth : 0, S ? S.cavity : 0, 1, c[0], c[1], c[2], PIC_SHADE[Ly.name] ?? 2, 0, 0] }));
  paintMats.add(m);
  return m;
}
const BW = {
  pipe: () => mat("galvanized pipe", { family: "pbr", base: [0.5, 0.51, 0.5], rough: 0.5, metal: 1 }),
  painted: () => mat("painted pipe", { family: "pbr", base: [0.8, 0.8, 0.8], rough: 0.55, metal: 0 }),
  silver: () => mat("silver roof coat", { family: "pbr", base: [0.6, 0.61, 0.6], rough: 0.5, metal: 0.5 }),
  cable: () => WM.cable(),
};
const LI = (name: string) => LAYERS.findIndex((l) => l.name === name);
const TAR = LI("tar"), MEMBRANE = LI("membrane"), CONCRETE = LI("concrete"), STUCCO = LI("stucco"), BRICKS_L = ["brickred", "brickdark", "brickbuff", "brickpaint"].map(LI), WOOD_L = ["lap", "drop", "shake"].map(LI);
const FLATS = new Set(["apartment_old", "edwardian", "victorian", "marina", "midcentury", "commercial_old"]);
const GHOST_SIGNS: [string, string][] = [
  ["FERRANTE BROS.", "MACARONI"], ["BAYSIDE", "STEAM LAUNDRY"], ["BAYWARD", "FIREPROOF STORAGE"], ["HOTEL CALABRIA", "ROOMS BY THE WEEK"], ["DRINK", "SEAWIND SODA"],
  ["CASTELLANO", "OLIVE OIL"], ["HOLLIS", "COAL & WOOD"], ["MONTEFIORE", "FURNITURE CO."], ["ROSSETTI & CO.", "WINES & LIQUORS"], ["FAIRWIND", "CIGARS 5 CENTS"],
  ["NORTH STAR", "PAINTS"], ["HARBORVIEW", "TRANSFER & STORAGE"], ["SEAFOAM", "FLOUR"], ["DR. ALBANO'S", "STOMACH BITTERS"], ["VALENTI", "SHOES"], ["GOLDEN FOG", "COFFEE"],
];
const GHOST_FONTS = ["AlfaSlabOne-Regular.ttf", "Anton-Regular.ttf", "BebasNeue-Regular.ttf", "AbrilFatface-Regular.ttf", "Rye-Regular.ttf", "Staatliches-Regular.ttf"];
const bareStats = { walls: 0, seen: 0, flashing: 0, murals: 0, ghosts: 0, signs: 0, patches: 0, vents: 0, flues: 0, downpipes: 0, leaks: 0, cables: 0, tris: 0, byRing: { A: 0, B: 0, C: 0, D: 0 } as Record<string, number> };
let baresNow: BareWall[] = [];
/** Murals (houses_murals.py): name and width over height. */
const MURALS: [string, number][] = [["bay", 2], ["parrots", 2], ["geo", 2], ["waves", 2], ["poppies", 1], ["hillsfog", 1]];
/** The Mission's own (houses_murals_mission.py). */
const MURALS_MISSION: [string, number][] = [["m_heart", 1], ["m_maize", 2], ["m_calavera", 1], ["m_quetzal", 2], ["m_papel", 2], ["m_nopal", 2], ["m_greca", 2]];
/**
 * The Mission's painted alleys, and how many of the walls and garage doors along them carry a mural: Balmy and Clarion all but every one, Lilac, Lucky, Sycamore, Cypress,
 * Osage and Horace many.
 */
const PAINTED_ALLEYS: Record<string, number> = { "Balmy Street": 0.95, "Clarion Alley": 0.95, "Lilac Street": 0.6, "Lucky Street": 0.55, "Sycamore Street": 0.5, "Cypress Street": 0.45, "Osage Alley": 0.45, "Horace Street": 0.4 };
let alleySegs: { p: number[]; w: number; v: number }[] | null = null;
/** How likely a wall or a door at (x, z) (scene) is painted for the alley it is on (within half its width and 4 m), or 0. */
function alleyPaint(x: number, z: number): number {
  alleySegs ??= ALL_STREETS.filter((q) => PAINTED_ALLEYS[q.name]).map((q) => ({ p: q.p, w: q.w, v: PAINTED_ALLEYS[q.name] }));
  let best = 0;
  for (const a of alleySegs) for (let k = 0; k + 3 < a.p.length; k += 2) {
    const ax = a.p[k], az = a.p[k + 1], dx = a.p[k + 2] - ax, dz = a.p[k + 3] - az, l2 = dx * dx + dz * dz, t = l2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / l2)) : 0;
    if (Math.hypot(ax + dx * t - x, az + dz * t - z) <= a.w / 2 + 4) best = Math.max(best, a.v);
  }
  return best;
}
/** A mural for a wall or door: the Mission's own there (four in five), else the city's. */
function muralFor(q: number, mission: boolean): [string, number] {
  const list = mission && fh(q * 3.1 + 0.4) < 0.8 ? MURALS_MISSION : MURALS;
  return list[Math.floor(q * list.length) % list.length];
}
/** The part of a mural of width over height a that a door or shutter of width over height da shows: u, v of its corner, width and height, all in 0..1. */
function muralCrop(q: number, da: number, a: number): [number, number, number, number] {
  let fw = da / a, fhh = 1;
  if (fw > 1) { fhh = 1 / fw; fw = 1; }
  return [fh(q * 7.7 + 0.2) * (1 - fw), fh(q * 5.3 + 0.6) * (1 - fhh), fw, fhh];
}
/** Garage and roll-up doors painted over (garageArt): their frame and face, painted after the house. */
let garageArtNow: { F: Frame; u0: number; u1: number; v0: number; v1: number; w: number; ox: number; oz: number; q: number }[] = [];
const artStats = { doors: 0, alleyWalls: 0, missionWalls: 0 };
/** The murals on garage doors: a sheet of paint 4 mm over the flat door, a part of a mural cut to the door's shape. */
function garageMurals(out: Mesh) {
  for (const g of garageArtNow) {
    const fr = frOf(g.F, g.ox, g.oz), [name, a] = muralFor(g.q, districtNow === "mission"), file = `mural_${name}.webp`;
    const [su, sv, fw, fhh] = muralCrop(g.q, (g.u1 - g.u0) / Math.max(0.1, g.v1 - g.v0), a), w = g.w + 0.004;
    const m = mat(`garage mural ${name}`, { family: "pbr", color: pic(file), base: [1, 1, 1], rough: 0.62, metal: 0 });
    out.quad([fr.P(g.u0, g.v0, w), fr.P(g.u0, g.v1, w), fr.P(g.u1, g.v1, w), fr.P(g.u1, g.v0, w)], fr.N, [su, sv + fhh, su, sv, su + fw, sv, su + fw, sv + fhh], [255, 255, 255, 255], 0, m);
    artStats.doors++;
  }
  garageArtNow = [];
}
const muralTex = new Map<string, number>();
const BOARDFORM = LAYERS.findIndex((q) => q.name === "boardform");
/** What one house has had already: one old house torn down beside it, one sign and one mural at most. */
const dressNow = { ghost: 0, sign: 0, mural: 0 };

function dressBare(out: Mesh, o: BareWall, ox: number, oz: number, ring: string, key: number, hk: number) {
  const F = o.F, len = F.len, m = o.m, l = m.layer, size = sizeOf(l) || 1, wear = Math.round(m.wear * 255) >> 1, b = o.b, t0 = out.idx.n / 3;
  const r = (q: number) => fh(key * 0.917 + q * 5.3);
  const B = o.bottom, top = o.top, mid = top(len / 2), E = mid - B, old = !b.year || b.year < 1942, near = ring === "A" || ring === "B";
  bareStats.walls++;
  if (E < 0.8 || len < 2) return;
  bareStats.seen++;
  const brick = BRICKS_L.includes(l), wood = WOOD_L.includes(l), tint = [Math.round(m.r), Math.round(m.g), Math.round(m.b), 255], area = len * E, big = Math.min(1, Math.max(0, (area - 25) / 60));
  const log = (what: string, u: number, v: number) => { if (process.env.WALL_LOG) { const q = P(u, v, 0); console.log("bare", what, b.id, (q[0] + ORIGIN[0]).toFixed(1), v.toFixed(1), (q[2] + ORIGIN[2]).toFixed(1), "n", F.nx.toFixed(2), F.nz.toFixed(2), "len", len.toFixed(1), "E", E.toFixed(1), LAYERS[l].name); } };
  const N = [F.nx, 0, F.nz];
  let lift = 0.003;
  const W = () => (lift += 0.0012);
  const P = (u: number, v: number, w: number) => [F.x(u, w) + ox - ORIGIN[0], v - ORIGIN[1], F.z(u, w) + oz - ORIGIN[2]];
  const X = (layer: number, byte2: number) => (layer | (o.seed << 8) | (Math.max(0, Math.min(255, Math.round(byte2))) << 16) | (wear << 24)) >>> 0;
  /** A flat shape on the wall (outer ring and holes in u, v), at w, in material mt whose pictures are `lay`'s, tinted c. */
  const shape = (rings: number[][], w: number, mt: number, lay: number, c: ArrayLike<number>, x: number) => {
    const flat = rings.flat(), holes: number[] = [];
    let n = 0;
    for (let i = 0; i < rings.length; i++) { if (i) holes.push(n); n += rings[i].length / 2; }
    const tri = earcut(flat, holes.length ? holes : undefined, 2);
    if (!tri.length) return;
    const sz = sizeOf(lay) || 1, v0 = out.verts;
    for (let i = 0; i < flat.length; i += 2) out.vert(P(flat[i], flat[i + 1], w), N, (flat[i] + o.shift) / sz, flat[i + 1] / sz, c, x);
    // earcut winds as it likes: each triangle faces out
    for (let i = 0; i < tri.length; i += 3) {
      const a = tri[i], c2 = tri[i + 1], d = tri[i + 2], cr = (flat[c2 * 2] - flat[a * 2]) * (flat[d * 2 + 1] - flat[a * 2 + 1]) - (flat[d * 2] - flat[a * 2]) * (flat[c2 * 2 + 1] - flat[a * 2 + 1]);
      // u to the right and v up as seen from outside: counter-clockwise in (u, v) faces out (sink.ts)
      if (cr > 0) out.tri(v0 + a, v0 + c2, v0 + d, mt); else out.tri(v0 + a, v0 + d, v0 + c2, mt);
    }
  };
  const rect = (u0: number, u1: number, v0: number, v1: number) => [u0, v0, u1, v0, u1, v1, u0, v1];
  /** Paint of colour i, `left` of it (0..1) still there. */
  const paint = (rings: number[][], i: number, left: number) => shape(rings, W(), paintMat(l, i), l, tint, X(l, left * 255));
  /** The wall itself in another tint (a repair), or another material laid on it. */
  const patch = (rings: number[][], mt: number, lay: number, c: ArrayLike<number>) => shape(rings, W(), mt, lay, c, X(lay, 0));
  /**
   * Dirt: the wall darker, by k at the source and fading out to nothing at the edges. From (u, v) over h (up if h > 0) widening from w0 to w1, darkened by `dk` (a colour
   * multiplied in at full strength), in a grid of nu x nv.
   */
  const dirt = (u: number, v: number, h: number, w0: number, w1: number, k: number, dk: number[], fade = 1.4) => {
    const nu = 5, nv = 6, v0 = out.verts, w = W(), mt = layerMat(l), x = X(l, 0);
    for (let j = 0; j <= nv; j++) {
      const sv = j / nv, half = (w0 + (w1 - w0) * sv) / 2, vv = v + h * sv;
      for (let i = 0; i <= nu; i++) {
        const su = (i / nu) * 2 - 1, uu = u + su * half, f = k * (1 - Math.abs(su) ** 1.6) * (1 - sv) ** fade * (j === nv ? 0 : 1) * (i === 0 || i === nu ? 0 : 1);
        const c = [0, 1, 2].map((q) => Math.round(tint[q] * (1 - f * (1 - dk[q])))).concat(255);
        const cu = Math.min(len, Math.max(0, uu)), cv = Math.min(top(cu) - 0.01, Math.max(B, vv));
        out.vert(P(cu, cv, w), N, (cu + o.shift) / size, cv / size, c, x);
      }
    }
    for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
      const a = v0 + j * (nu + 1) + i, b2 = a + 1, c = a + nu + 1, d = c + 1;
      // (u, v) counter-clockwise when h > 0
      if (h > 0) { out.tri(a, b2, d, mt); out.tri(a, d, c, mt); } else { out.tri(a, d, b2, mt); out.tri(a, c, d, mt); }
    }
  };
  /** A round pipe along pts (u, v, w), closed at both ends. */
  const tube = (pts: number[][], rad: number, mt: number, c: ArrayLike<number>, sides = 8) => {
    const v0 = out.verts, k = pts.length;
    for (let i = 0; i < k; i++) {
      const p = pts[Math.max(0, i - 1)], q = pts[Math.min(k - 1, i + 1)], du = q[0] - p[0], dv = q[1] - p[1], dw = q[2] - p[2], dl = Math.hypot(du, dv, dw) || 1;
      // two directions square to the line: one level along the wall or out of it, and the other
      const d = [du / dl, dv / dl, dw / dl], a = Math.abs(d[1]) > 0.7 ? [1, 0, 0] : [0, 1, 0], ax = [d[1] * a[2] - d[2] * a[1], d[2] * a[0] - d[0] * a[2], d[0] * a[1] - d[1] * a[0]], al = Math.hypot(ax[0], ax[1], ax[2]) || 1;
      const e1 = ax.map((z) => z / al), e2 = [d[1] * e1[2] - d[2] * e1[1], d[2] * e1[0] - d[0] * e1[2], d[0] * e1[1] - d[1] * e1[0]];
      for (let j = 0; j <= sides; j++) {
        const th = (j / sides) * Math.PI * 2, nu = e1[0] * Math.cos(th) + e2[0] * Math.sin(th), nv = e1[1] * Math.cos(th) + e2[1] * Math.sin(th), nw = e1[2] * Math.cos(th) + e2[2] * Math.sin(th);
        const pp = P(pts[i][0] + nu * rad, pts[i][1] + nv * rad, pts[i][2] + nw * rad), nn = [F.tx * nu + F.nx * nw, nv, F.tz * nu + F.nz * nw];
        out.vert(pp, nn, j / sides, i, c, 0);
      }
    }
    for (let i = 0; i + 1 < k; i++) for (let j = 0; j < sides; j++) {
      const a = v0 + i * (sides + 1) + j, b2 = a + 1, c2 = a + sides + 1, d = c2 + 1;
      out.tri(a, c2, d, mt); out.tri(a, d, b2, mt);
    }
    for (const [i, s] of [[0, -1], [k - 1, 1]]) {
      const p = pts[i], q = pts[i - s] ?? p, d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]], dl = Math.hypot(d[0], d[1], d[2]) || 1, nn = [(F.tx * d[0] + F.nx * d[2]) / dl, d[1] / dl, (F.tz * d[0] + F.nz * d[2]) / dl];
      const c0 = out.verts;
      out.vert(P(p[0], p[1], p[2]), nn, 0.5, 0.5, c, 0);
      for (let j = 0; j < sides; j++) { const a = v0 + i * (sides + 1) + j; if (s > 0) out.tri(c0, a, a + 1, mt); else out.tri(c0, a + 1, a, mt); }
    }
  };
  /** A box standing out of the wall: u0..u1, v0..v1, from w0 out to w1. */
  const box = (u0: number, u1: number, v0: number, v1: number, w0: number, w1: number, mt: number, c: ArrayLike<number>) => {
    const q = (pts: number[][], n: number[]) => out.quad(pts.map(([u, v, w]) => P(u, v, w)), n, [0, 0, 0, 1, 1, 1, 1, 0], c, 0, mt);
    q([[u0, v0, w1], [u0, v1, w1], [u1, v1, w1], [u1, v0, w1]], N);
    q([[u0, v1, w0], [u0, v1, w1], [u1, v1, w1], [u1, v1, w0]], [0, 1, 0]);
    q([[u0, v0, w0], [u0, v0, w1], [u1, v0, w1], [u1, v0, w0]], [0, -1, 0]);
    q([[u0, v0, w0], [u0, v0, w1], [u0, v1, w1], [u0, v1, w0]], [-F.tx, 0, -F.tz]);
    q([[u1, v0, w0], [u1, v0, w1], [u1, v1, w1], [u1, v1, w0]], [F.tx, 0, F.tz]);
  };
  // what is already on the wall: its openings, and what is laid here
  const busy: number[][] = o.holes.map((h) => [h[0] - 0.15, h[1] + 0.15, h[2] - 0.25, h[3] + 0.15]);
  const free = (u0: number, u1: number, v0: number, v1: number) => u0 >= 0.15 && u1 <= len - 0.15 && v0 >= B && v1 <= Math.min(top(u0), top(u1)) && !busy.some((q) => u0 < q[1] && u1 > q[0] && v0 < q[3] && v1 > q[2]);
  /** A free place for a thing of width w and height h, tried n times: its u. */
  const place = (w: number, v0: number, v1: number, n: number, q: number) => { for (let i = 0; i < n; i++) { const u = 0.4 + w / 2 + r(q + i) * (len - 0.8 - w); if (free(u - w / 2, u + w / 2, v0, v1)) return u; } return -1; };

  // ---- flashing where the neighbour's roof meets the wall
  let flashTop = B;
  if (Number.isFinite(o.lo) && o.lo > o.ground + 1.5 && Math.abs(B - o.lo) < 0.3) {
    const h = Math.min(0.2 + 0.25 * r(1), E - 0.35);
    if (h > 0.12) {
      const q = r(2), y0 = o.lo - 0.03;
      if (q < 0.55) {
        // tar mopped up the wall: its top edge ragged
        const pts: number[] = [0, y0, len, y0], n = Math.max(2, Math.round(len / 0.45));
        for (let i = n; i >= 0; i--) pts.push((len * i) / n, y0 + h + (r(10 + i) - 0.5) * 0.08 + (i % 3 === 0 ? 0.03 : 0));
        patch([pts], layerMat(TAR), TAR, [22, 21, 20, 255]);
      } else if (q < 0.8) {
        // silver coat over it
        patch([rect(0, len, y0, y0 + h)], BW.silver(), MEMBRANE, [255, 255, 255, 255]);
      } else {
        // a grey sheet turned up the wall under a bar
        patch([rect(0, len, y0, y0 + h)], layerMat(MEMBRANE), MEMBRANE, [120, 120, 116, 255]);
        box(0, len, y0 + h - 0.02, y0 + h + 0.015, 0, 0.012, BW.pipe(), [255, 255, 255, 255]);
      }
      busy.push([0, len, B - 1, y0 + h + 0.1]);
      flashTop = y0 + h + 0.02;
      bareStats.flashing++;
    }
  }

  // ---- a mural, on a few large walls of brick, stucco or concrete
  const lot = !Number.isFinite(o.lo) || o.lo < o.ground + 1;
  let muralHere = false;
  // murals, old signs and the marks of a house torn down only on low houses' walls without windows (no tower carries one over its window wall)
  const low = (b.stories ?? 1) <= 5 && !o.holes.length;
  // the Mission paints many more walls, its alleys nearly all (alleyPaint); South of Market some more
  const mission = districtNow === "mission", mp = P(len / 2, B, 2), alley = mission || districtNow === "soma" ? alleyPaint(mp[0], mp[2]) : 0;
  const chance = Math.max(lot ? 0.3 : 0.12, alley, mission ? (lot ? 0.55 : 0.3) : districtNow === "soma" ? (lot ? 0.4 : 0.18) : 0);
  if (low && near && !dressNow.mural && (brick || l === STUCCO || l === CONCRETE || l === BOARDFORM || (alley > 0 && wood)) && area > (alley > 0 ? 12 : 35) && r(400) < chance) {
    const [name, aspect] = alley > 0 || mission ? muralFor(fh(hk * 3.7 + bareStats.murals * 0.37 + 0.1), true) : MURALS[(bareStats.murals + Math.floor(fh(hk * 3.7 + 0.1) * MURALS.length)) % MURALS.length];
    const v0 = Math.max(flashTop + 0.2, lot ? o.ground + 0.5 : B + 0.3), avail = Math.min(top(0.5), top(len - 0.5)) - 0.4 - v0;
    let Wm = (len - 1) * (0.7 + 0.3 * r(401)), Hm = Wm / aspect;
    if (Hm > avail) { Hm = avail; Wm = Hm * aspect; }
    if (alley > 0 ? Wm > 2.4 && Hm > 1.6 : Wm > 4 && Hm > 2.5) {
      const u0 = 0.5 + r(402) * (len - 1 - Wm), vb = v0 + r(403) * (avail - Hm) * 0.3;
      if (free(u0, u0 + Wm, vb, vb + Hm)) {
        const file = `mural_${name}.webp`;
        if (!muralTex.has(file)) muralTex.set(file, part ? part.texture(pic(file)) : 0);
        const Ly = LAYERS[l], S = SCANS[Ly.name], files = S ? { color: pic(`${Ly.name}_sc.webp`), detail: pic(`${Ly.name}_sd.png`), height: pic(`${Ly.name}_sh.png`) } : layerPics(Ly.name);
        const mt = asWall(mat(`mural ${name} ${b.id} ${key}`, { family: "wall", ...files, base: [1, 1, 1], rough: 1, metal: 0, bump: 1, p: [S ? S.size : Ly.size, Ly.gain, l, S ? S.depth : 0, S ? S.cavity : 0, 2, u0 + o.shift, vb, Wm, Hm, muralTex.get(file)!, PIC_SHADE[Ly.name] ?? 2] }));
        paintMats.add(mt);
        shape([rect(u0, u0 + Wm, vb, vb + Hm)], W(), mt, l, tint, X(l, (0.82 + 0.15 * r(404)) * 255));
        busy.push([u0 - 0.3, u0 + Wm + 0.3, vb - 0.3, vb + Hm + 0.3]);
        log(`mural ${name}`, u0 + Wm / 2, vb);
        bareStats.murals++; dressNow.mural++; muralHere = true;
        if (alley > 0) artStats.alleyWalls++; else if (mission) artStats.missionWalls++;
      }
    }
  }

  // ---- a house torn down: its outline, the paint of its rooms, its floors and its chimney's soot
  let ghostTop = -Infinity;
  if (old && !o.holes.length && E > 3.6 && len > 5 && !dressNow.ghost && !muralHere && r(20) < (lot ? 0.5 : 0.3) + 0.25 * big && !o.pitched) {
    const base = lot ? Math.max(B, o.ground) : flashTop, D = len * (0.55 + 0.45 * r(21)), fromStart = o.ends[0] ? true : o.ends[1] ? false : r(22) < 0.5;
    // the house torn down had two to four floors from the ground: its marks stop there, however tall the wall that is left
    const Ho = Math.min(base + Math.max(2.8, Math.min(E - 0.8, (mid - base) * (0.45 + 0.4 * r(23)))), o.ground + 3.3 * (2 + Math.floor(r(19) * 3)));
    const U = (s: number) => (fromStart ? s : len - s), kind = r(24), fh_ = 3.0 + 0.5 * r(25), step = D * (0.55 + 0.15 * r(26));
    /** The old roof's height at s from the street end. */
    const roofAt = (s: number) => kind < 0.4 ? Ho : kind < 0.7 ? Ho - (s / D) * (0.6 + 0.9 * r(27)) : s < step ? Ho : Math.max(base + 2.4, Ho - fh_);
    if (Ho > base + 2.4) {
      const prof: number[][] = [];
      for (let i = 0; i <= 24; i++) { const s = (D * i) / 24; prof.push([s, roofAt(s)]); }
      if (kind >= 0.7) prof.splice(0, prof.length, [0, Ho], [step, Ho], [step, roofAt(D)], [D, roofAt(D)]);
      // rooms: storeys of the old house, one to three rooms each, parted by bare strips where its walls stood. A wooden wall was its own house's, not shared: where
      // the other stood against it the boards kept their first paint
      const ROOM = [PT.pink, PT.mint, PT.pale, PT.cream, PT.yellow, PT.white, PT.green, PT.pale, PT.pink];
      if (wood) {
        const ring: number[] = [U(0), base, U(D), base];
        for (let i = prof.length - 1; i >= 0; i--) ring.push(U(prof[i][0]), prof[i][1]);
        paint([ring], [PT.cream, PT.white, PT.pale, PT.yellow][Math.floor(r(29) * 4)], 0.8);
      }
      if (!wood) {
        // the plaster of its rooms, left in patches over the whole of it
        const ring: number[] = [U(0), base, U(D), base];
        for (let i = prof.length - 1; i >= 0; i--) ring.push(U(prof[i][0]), prof[i][1]);
        paint([ring], r(28) < 0.6 ? PT.white : PT.cream, 0.35 + 0.2 * r(29));
      }
      let f = base, row = 0;
      while (!wood && f < Ho - 0.6) {
        const f1 = f + fh_, rooms = 1 + Math.floor(r(30 + row) * 2.6), cuts = [0, ...Array.from({ length: rooms - 1 }, (_, i) => D * ((i + 1) / rooms + (r(40 + row * 3 + i) - 0.5) * 0.2)), D];
        for (let i = 0; i + 1 < cuts.length; i++) {
          const s0 = cuts[i] + (i ? 0.07 : 0), s1 = cuts[i + 1] - (i + 1 < rooms ? 0.07 : 0);
          if (s1 - s0 < 0.4) continue;
          // the room's top: the ceiling, or the old roof where it comes lower
          const ring: number[] = [U(s0), f + 0.06, U(s1), f + 0.06];
          const ns = 6;
          for (let j = ns; j >= 0; j--) { const s = s0 + ((s1 - s0) * j) / ns; ring.push(U(s), Math.min(f1 - 0.06, roofAt(s) - 0.08)); }
          if (Math.min(...ring.filter((_, k) => k % 2 === 1).slice(2)) < f + 0.3) continue;
          paint([ring], ROOM[Math.floor(r(50 + row * 5 + i) * ROOM.length)], 0.45 + 0.35 * r(60 + row * 5 + i));
        }
        // the floor: a dark line where its joists sat in the wall, as far as the roof is over it
        let sEnd = 0;
        for (let i = 0; i <= 48; i++) { const s2 = (D * i) / 48; if (roofAt(s2) > f + 0.15) sEnd = s2; }
        if (f > base + 0.5 && sEnd > 0.5) paint([rect(Math.min(U(0), U(sEnd)), Math.max(U(0), U(sEnd)), f - 0.06, f + 0.06)], PT.black, 0.4);
        f = f1; row++;
      }
      // the tar of its roof along the outline, and its back wall
      const band: number[] = [];
      for (const [s, v] of prof) band.push(U(s), v + 0.08);
      for (let i = prof.length - 1; i >= 0; i--) band.push(U(prof[i][0]), prof[i][1] - 0.1);
      paint([band], PT.soot, 0.75);
      const sb = D, ub = U(sb);
      paint([rect(Math.min(ub, U(sb - 0.14)), Math.max(ub, U(sb - 0.14)), base, roofAt(D))], PT.soot, 0.45);
      // its chimney: the flue's soot up the wall and the stack over the old roof
      const sc = D * (0.3 + 0.4 * r(70)), wc = 0.45 + 0.25 * r(71), uc = U(sc), ctop = roofAt(sc) + 0.8 + 0.4 * r(72);
      if (!wood && ctop < top(uc) - 0.2) paint([rect(uc - wc / 2, uc + wc / 2, base + 0.3, ctop)], PT.soot, 0.5);
      // and a stair's stringer, slanting up a storey
      if (!wood && r(73) < 0.4 && base + fh_ < Ho - 0.3) {
        const s0 = D * (0.15 + 0.3 * r(74)), s1 = s0 + 2.6;
        if (s1 < D - 0.2) paint([[U(s0), base + 0.1, U(s0 + 0.18), base + 0.1, U(s1 + 0.18), base + fh_ - 0.1, U(s1), base + fh_ - 0.1]], PT.black, 0.35);
      }
      ghostTop = Math.max(Ho, ctop) + 0.3;
      log("ghost", U(D / 2), Ho);
      busy.push([Math.min(U(0), U(D)), Math.max(U(0), U(D)), base, ghostTop]);
      bareStats.ghosts++; dressNow.ghost++;
    }
  }

  // ---- a sign painted on the wall long ago
  const signable = brick || (l === STUCCO && r(80) < 0.3) || (wood && r(80) < 0.2);
  if (low && old && signable && (b.style === "commercial_old" || b.style === "apartment_old" || b.style === "warehouse" || b.style === "storefront" || b.style === "edwardian") && near && !dressNow.sign && r(81) < 0.35 + 0.3 * big) {
    const v1 = Math.min(top(0.5), top(len - 0.5)) - 0.35 - 0.3 * r(82), v0 = Math.max(B + 0.6, ghostTop, o.ground + 3);
    const Ws = Math.min(len - 1.2, 4 + 8 * r(83)), Hs = Math.min(v1 - v0, Ws * (0.3 + 0.2 * r(84)));
    if (Ws > 3.5 && Hs > 1.6) {
      const uc = 0.6 + Ws / 2 + r(85) * (len - 1.2 - Ws), vb = v1 - Hs;
      if (free(uc - Ws / 2, uc + Ws / 2, vb, v1)) {
        const dark = r(86) < 0.6, panel = r(87) < 0.65, bg = dark ? [PT.black, PT.oxblood, PT.green, PT.blue][Math.floor(r(88) * 4)] : [PT.cream, PT.white][Math.floor(r(88) * 2)];
        const ink = dark ? [PT.white, PT.cream, PT.yellow][Math.floor(r(89) * 3)] : [PT.black, PT.oxblood, PT.green][Math.floor(r(89) * 3)], left = 0.45 + 0.25 * r(90);
        if (panel) {
          paint([rect(uc - Ws / 2, uc + Ws / 2, vb, v1)], bg, left);
          const e = 0.12, t = 0.07;
          paint([rect(uc - Ws / 2 + e, uc + Ws / 2 - e, vb + e, v1 - e), rect(uc - Ws / 2 + e + t, uc + Ws / 2 - e - t, vb + e + t, v1 - e - t)], ink, left * 0.9);
        }
        const [l1, l2] = GHOST_SIGNS[(bareStats.signs * 5 + Math.floor(fh(hk * 1.37 + 0.5) * GHOST_SIGNS.length)) % GHOST_SIGNS.length], font = glyphs()[GHOST_FONTS[Math.floor(fh(hk * 2.11 + 0.25) * GHOST_FONTS.length)]], pad = panel ? 0.35 : 0.1;
        const big = r(93) < 0.5, h1 = (Hs - 2 * pad) * (big ? 0.34 : 0.5), h2 = (Hs - 2 * pad) * (big ? 0.5 : 0.34);
        const lines: [string, number, number][] = [[l1, h1, v1 - pad - h1 / 2], [l2, h2, vb + pad + h2 / 2]];
        for (const [str, h, vc] of lines) {
          const { shapes } = setText(font, str, Ws - 2 * pad, h, 0.004);
          for (const sh of shapes) paint(sh.map((c) => c.map((z, k) => (k % 2 ? z + vc : z + uc))), ink, Math.min(1, left + 0.1));
        }
        busy.push([uc - Ws / 2, uc + Ws / 2, vb, v1]);
        log(`sign ${l1} ${l2}`, uc, vb);
        bareStats.signs++; dressNow.sign++;
      }
    }
  }

  // ---- patches: cement, a repair in another tone (in brick, course by course), new boards; tar run down over the parapet
  const np = near ? Math.min(7, Math.floor(r(100) * (2.5 + area / 14))) : r(100) < 0.5 ? 1 : 0;
  for (let i = 0; i < np; i++) {
    const rw = 0.35 + 1.1 * r(101 + i), rh = 0.3 + 0.9 * r(110 + i), u = 0.5 + rw + r(120 + i) * (len - 1 - 2 * rw), v = B + 0.3 + rh + r(130 + i) * Math.max(0, E - 0.6 - 2 * rh);
    if (!free(u - rw, u + rw, v - rh, v + rh)) continue;
    const q = r(140 + i);
    /** A ragged rectangle: each side wanders a little, in steps of bricks (su x sv) where it follows courses. */
    const ragged = (su: number, sv: number, j: number) => {
      const rows = Math.max(2, Math.round((2 * rh) / sv)), xl: number[] = [], xr: number[] = [], out2: number[] = [];
      let a = 0, e = 0;
      for (let k = 0; k < rows; k++) {
        a = Math.max(-2, Math.min(2, a + (r(j + k * 2) < 0.5 ? -1 : 1) * (r(j + k * 2 + 1) < 0.55 ? 1 : 0)));
        e = Math.max(-2, Math.min(2, e + (r(j + 40 + k * 2) < 0.5 ? -1 : 1) * (r(j + 41 + k * 2) < 0.55 ? 1 : 0)));
        xl.push(u - rw + a * su); xr.push(u + rw + e * su);
      }
      const vy = (k: number) => v - rh + (k * 2 * rh) / rows;
      for (let k = 0; k < rows; k++) out2.push(xr[k], vy(k), xr[k], vy(k + 1));
      for (let k = rows - 1; k >= 0; k--) out2.push(xl[k], vy(k + 1), xl[k], vy(k));
      return out2;
    };
    if (wood) patch([rect(u - rw, u + rw, v - rh, v + rh)], layerMat(l), l, tint.map((z, k) => (k < 3 ? Math.min(255, Math.round(z * (q < 0.5 ? 1.12 : 0.86))) : z)));
    else if (brick) {
      if (q < 0.4) patch([ragged(0.06, 0.12, 300 + i * 97)], layerMat(STUCCO), STUCCO, [176, 170, 160, 255]);
      else patch([ragged(0.115, 0.077, 300 + i * 97)], layerMat(l), l, tint.map((z, k) => (k < 3 ? Math.round(z * (q < 0.7 ? 0.82 + 0.06 * r(170 + i) : 1.06 + 0.06 * r(170 + i))) : z)));
    } else if (q < 0.7) patch([ragged(0.04, 0.2, 300 + i * 97)], layerMat(l), l, tint.map((z, k) => (k < 3 ? Math.min(255, Math.round(z * (r(171 + i) < 0.5 ? 0.9 + 0.05 * r(170 + i) : 1.04 + 0.06 * r(170 + i)))) : z)));
    else patch([ragged(0.04, 0.2, 300 + i * 97)], layerMat(l === CONCRETE ? CONCRETE : STUCCO), l === CONCRETE ? CONCRETE : STUCCO, [168, 164, 156, 255]);
    busy.push([u - rw - 0.25, u + rw + 0.25, v - rh, v + rh]);
    bareStats.patches++;
  }
  if (!o.pitched && r(180) < (near ? 0.35 : 0.15) && E > 1.2) {
    // tar mopped over the parapet's top, run down the wall in a ragged edge and a few drips
    const w = Math.min(len - 0.4, 1.2 + 3 * r(181)), u0 = 0.2 + r(182) * (len - 0.4 - w), pts: number[] = [], n = Math.max(3, Math.round(w / 0.12));
    for (let k = 0; k <= n; k++) { const uu = u0 + (w * k) / n; pts.push(uu, top(uu) + 0.01); }
    for (let k = n; k >= 0; k--) { const uu = u0 + (w * k) / n, drip = r(190 + k) < 0.12 ? 0.15 + 0.35 * r(200 + k) : 0; pts.push(uu, top(uu) - 0.12 - 0.18 * r(210 + k) * (k > 0 && k < n ? 1 : 0.2) - drip); }
    patch([pts], layerMat(TAR), TAR, [24, 23, 22, 255]);
    bareStats.patches++;
  }
  if (!near) { bareStats.tris += out.idx.n / 3 - t0; bareStats.byRing[ring] += out.idx.n / 3 - t0; return; }

  // ---- a vent pipe up over the roof, and a flue's soot
  const flats = FLATS.has(b.style);
  if (flats && E > 2 && !o.pitched && r(200) < 0.5) {
    const rad = 0.035 + 0.02 * r(201), off = rad + 0.03, v0 = Math.max(flashTop + 0.3, B + 0.4, mid - 2.5 - 4 * r(202)), u = place(0.3, v0, mid, 6, 203);
    if (u >= 0) {
      const tp = top(u) + 0.5 + 0.4 * r(210), mt = BW.pipe(), white = [255, 255, 255, 255];
      tube([[u, v0, 0], [u, v0, off], [u, v0 + 0.02, off], [u, tp, off]], rad, mt, white);
      // straps, and a hat on top
      for (let v = v0 + 0.8; v < tp - 0.6; v += 1.5) box(u - rad - 0.012, u + rad + 0.012, v, v + 0.03, 0, off + rad + 0.006, mt, white);
      tube([[u, tp - 0.02, off], [u, tp + 0.07, off]], rad * 1.9, mt, white);
      const flue = r(211) < 0.5;
      if (flue) dirt(u, top(u) - 0.02, -(0.9 + 0.8 * r(212)), 1.1, 0.35, 0.55, [0.25, 0.24, 0.23], 1.2);
      busy.push([u - 0.25, u + 0.25, v0 - 0.2, tp]);
      bareStats.vents++;
    }
  }
  if (flats && E > 2.2 && r(220) < 0.35) {
    const v = Math.max(flashTop + 0.5, B + 0.8 + r(221) * Math.max(0, E - 2.6)), u = place(1.2, v - 0.2, v + 1.8, 6, 222);
    if (u >= 0) {
      const mt = BW.pipe(), white = [255, 255, 255, 255];
      if (r(230) < 0.5) box(u - 0.12, u + 0.12, v - 0.12, v + 0.12, 0, 0.1, mt, white);
      else tube([[u, v, 0], [u, v, 0.12]], 0.07, mt, white);
      dirt(u, v + 0.05, 1.3 + 1.2 * r(231), 0.22, 1.0 + 0.5 * r(232), 0.6 + 0.2 * r(233), [0.2, 0.19, 0.18], 1.0);
      busy.push([u - 0.6, u + 0.6, v - 0.2, v + 2.5]);
      bareStats.flues++;
    }
  }

  // ---- a downpipe from the roof, and where it leaks
  if (!o.pitched && r(240) < 0.45 && E > 2) {
    const endU = o.ends[0] ? len - 0.5 - 0.8 * r(241) : o.ends[1] ? 0.5 + 0.8 * r(241) : 0.5 + r(241) * (len - 1), tp = top(endU) - 0.55, foot = Math.max(B + 0.05, o.ground + 0.15);
    if (tp - foot > 1.5 && free(endU - 0.2, endU + 0.2, Math.max(foot, flashTop + 0.12), tp)) {
      const q = r(242), mt = q < 0.55 ? BW.pipe() : BW.painted(), c = q < 0.55 ? [255, 255, 255, 255] : q < 0.8 ? tint : [150, 96, 70, 255], rad = 0.042, off = rad + 0.025;
      box(endU - 0.16, endU + 0.16, tp - 0.35, tp, 0, 0.22, mt, c);
      tube([[endU, tp - 0.33, off + 0.05], [endU, foot + 0.12, off], [endU, foot + 0.02, off + 0.12]], rad, mt, c);
      for (let v = foot + 1.2; v < tp - 0.6; v += 1.8) box(endU - rad - 0.01, endU + rad + 0.01, v, v + 0.035, 0, off + rad + 0.006, mt, c);
      // what runs over from the head, and a joint that leaks
      if (r(243) < 0.6) dirt(endU, tp - 0.3, -(1.2 + 1.5 * r(244)), 0.5, 0.25, 0.5, [0.55, 0.6, 0.5], 0.8);
      if (r(245) < 0.55) {
        const vj = foot + 0.8 + r(246) * (tp - foot - 1.6), green = r(247) < 0.6;
        for (let s = 0; s < 4; s++) dirt(endU + (r(250 + s) - 0.5) * 0.25, vj, -(0.6 + 1.8 * r(255 + s)), 0.06 + 0.06 * r(260 + s), 0.04, 0.45 + 0.25 * r(265 + s), green ? [0.5, 0.6, 0.45] : [0.7, 0.45, 0.3], 0.6);
        bareStats.leaks++;
      }
      busy.push([endU - 0.3, endU + 0.3, foot, tp + 0.4]);
      bareStats.downpipes++;
    }
  }

  // ---- cables: along the wall from one end, then down
  if (ring === "A" && r(270) < 0.4 && E > 1.5) {
    const vc = Math.max(flashTop + 0.3, B + 0.6 + r(271) * Math.max(0, E - 1.2)), fromStart = r(272) < 0.5, u1 = len * (0.35 + 0.5 * r(273)), ua = fromStart ? 0.05 : len - 0.05, ub = fromStart ? u1 : len - u1;
    const pts: number[][] = [], n = Math.max(2, Math.round(Math.abs(ub - ua) / 0.5)), w = 0.012;
    for (let i = 0; i <= n * 2; i++) { const s = i / (n * 2), sag = i % 2 ? 0.006 + 0.008 * r(280 + i) : 0; pts.push([ua + (ub - ua) * s, vc - sag, w]); }
    const down = Math.max(B + 0.1, o.ground + 2.2);
    if (vc - down > 0.8) for (let v = vc - 0.5; v > down; v -= 0.5) pts.push([ub, v, w]);
    if (free(Math.max(0.15, Math.min(ua, ub)), Math.min(len - 0.15, Math.max(ua, ub)), vc - 0.05, vc + 0.05) && (vc - down <= 0.8 || free(ub - 0.05, ub + 0.05, down, vc))) {
      tube(pts, 0.005, BW.cable(), [255, 255, 255, 255], 5);
      bareStats.cables++;
    }
  }
  bareStats.tris += out.idx.n / 3 - t0;
  bareStats.byRing[ring] += out.idx.n / 3 - t0;
}

const BLADE_FONTS = ["Anton-Regular.ttf", "BebasNeue-Regular.ttf", "AlfaSlabOne-Regular.ttf", "Staatliches-Regular.ttf", "Righteous-Regular.ttf", "Limelight-Regular.ttf", "AbrilFatface-Regular.ttf", "Rye-Regular.ttf"];
/** Painted sheet metal of the boxes (sRGB) and the paint of their letters on it. */
const BLADE_BODY = [[112, 20, 18], [24, 24, 26], [20, 30, 72], [16, 72, 70], [226, 212, 178], [232, 180, 40], [220, 220, 214], [70, 18, 60]];
const BLADE_INK = [[240, 228, 200], [236, 196, 92], [240, 236, 228], [236, 196, 92], [150, 24, 20], [28, 26, 24], [160, 22, 22], [236, 196, 92]];
const BM = {
  bulb: () => mat("sign bulbs", { family: "pbr", base: [0.8, 0.78, 0.7], rough: 0.1, metal: 0, emit: [4000, 2900, 1700], when: "night" }),
};
const blades: { x: number; z: number; word: string }[] = [];
/** Every fire escape made so far (the foot of its decks on the wall, in the scene, and the underside of the lowest): no blade sign hangs in front of one. */
const ESCAPES: { a: number[]; b: number[]; y: number }[] = [], escapeCount: Record<string, number> = { A: 0, B: 0, C: 0, D: 0 };
let bladeEscapes = 0;
/** Whether a sign at wall point E would hang in front of, under or beside a fire escape: within 1.5 m of its wall and 0.8 m of its ends along it. */
const byEscape = (E: number[]) => ESCAPES.some((e) => {
  const dx = e.b[0] - e.a[0], dz = e.b[1] - e.a[1], L = Math.hypot(dx, dz) || 1, tx = dx / L, tz = dz / L, px = E[0] - e.a[0], pz = E[1] - e.a[1], s = px * tx + pz * tz;
  return s > -0.8 && s < L + 0.8 && Math.abs(px * tz - pz * tx) < 1.5;
});
const bladeOut = new Mesh();
let bladeTris = 0;

/**
 * Big blade signs where a house fronts Columbus or Broadway near the corner: a box of painted sheet metal standing out from the wall on brackets, its name letter over
 * letter on both faces, neon round the letters and the edge, bulbs down its outer edge. Placed where nothing of the house (bays, cornices) or of items and props is in the way.
 */
function bladeSigns(out: Mesh, foot: Foot, seen: Shops, hid: number, fine: boolean) {
  type Spot = { E: number[]; n: number[]; t: number[]; part: number; name: string; score: number };
  const spots: Spot[] = [];
  const edges: { a: number[]; b: number[]; n: number[]; t: number[]; part: number; name: string; ok: boolean }[][] = [];
  foot.rings.forEach((r, pi) => {
    const list: (typeof edges)[number] = [];
    for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) {
      const ax = r[j], az = r[j + 1], dx = r[i] - ax, dz = r[i + 1] - az, l = Math.hypot(dx, dz);
      const tx = dx / (l || 1), tz = dz / (l || 1), mx = ax + dx / 2, mz = az + dz / 2, o = foot.inside(mx + tz * 0.05, mz - tx * 0.05) ? -1 : 1, n = [tz * o, -tx * o];
      let ok = l >= 1 && !foot.inside(mx + n[0] * 0.3, mz + n[1] * 0.3), name = "";
      if (ok) {
        const st = street(mx, mz), off = st.d - st.s.w / 2, to = [(st.q[0] - mx) / (st.d || 1), (st.q[1] - mz) / (st.d || 1)];
        ok = off > 0.8 && off < 11 && n[0] * to[0] + n[1] * to[1] > 0.8 && Math.abs(tx * st.t[0] + tz * st.t[1]) > 0.85;
        name = st.s.name;
      }
      list.push({ a: [ax, az], b: [r[i], r[i + 1]], n, t: [tx, tz], part: pi, name, ok });
    }
    edges.push(list);
  });
  for (const list of edges) list.forEach((e, k) => {
    if (!e.ok) return;
    const L = Math.hypot(e.b[0] - e.a[0], e.b[1] - e.a[1]);
    // the corner of two street fronts: a sign square to neither, on the bisector
    const nx = list[(k + 1) % list.length];
    if (nx.ok && e.n[0] * nx.n[0] + e.n[1] * nx.n[1] < 0.85) {
      const bx = e.n[0] + nx.n[0], bz = e.n[1] + nx.n[1], bl = Math.hypot(bx, bz);
      if (bl > 0.2 && !foot.inside(e.b[0] + (bx / bl) * 0.4, e.b[1] + (bz / bl) * 0.4)) spots.push({ E: e.b, n: [bx / bl, bz / bl], t: [bz / bl, -bx / bl], part: e.part, name: e.name, score: 3 });
    }
    if (L < 3) return;
    // over a shop where there is one, else along the front
    const us = seen.filter((q) => Math.abs((q.x - e.a[0]) * e.n[0] + (q.z - e.a[1]) * e.n[1]) < 0.8);
    const at = us.length ? us.map((q) => { const s0 = (q.x - e.a[0]) * e.t[0] + (q.z - e.a[1]) * e.t[1]; return [s0 + q.wide / 2, s0 - q.wide / 2]; }).flat() : [L / 2, L * 0.25, L * 0.75];
    for (const u of at) if (u > 0.7 && u < L - 0.7) spots.push({ E: [e.a[0] + e.t[0] * u, e.a[1] + e.t[1] * u], n: e.n, t: e.t, part: e.part, name: e.name, score: us.length ? 2 : 1 });
  });
  if (!spots.length) return;
  const near = Math.min(...spots.map((p) => Math.hypot(p.E[0] - CROSS[0], p.E[1] - CROSS[1])));
  // every house near the corner has one, half of them further on; some near the corner two
  const want = near < 75 ? (fh(hid * 0.37) < 0.35 ? 2 : 1) : near < 160 && fh(hid * 0.61) < 0.5 ? 1 : 0;
  if (!want) return;
  spots.sort((p, q) => q.score - p.score + (fh(p.E[0] * 3.1 + p.E[1]) - fh(q.E[0] * 3.1 + q.E[1])) * 0.9);
  const nT = out.idx.n / 3;
  let placed = 0;
  for (const sp of spots) {
    if (placed >= want) break;
    for (const du of [0, 0.8, -0.8, 1.6, -1.6, 2.4, -2.4]) {
      const E = [sp.E[0] + sp.t[0] * du, sp.E[1] + sp.t[1] * du];
      if (du && !foot.inside(E[0] - sp.n[0] * 0.15, E[1] - sp.n[1] * 0.15)) continue;
      if (blades.some((b) => Math.hypot(b.x - E[0], b.z - E[1]) < 5)) continue;
      if (byEscape(E)) { bladeEscapes++; continue; }
      const r = (q: number) => fh(hid * 1.3 + q * 7.7 + E[0] * 0.11);
      const close = Math.hypot(E[0] - CROSS[0], E[1] - CROSS[1]) < 90;
      const S = 0.38, Pw = close ? 1.15 + 0.4 * r(1) : 0.9 + 0.35 * r(1), T = 0.3, gy = foot.ys[sp.part][0], top = foot.ys[sp.part][1];
      const Hwant = close ? 4.5 + 4 * r(2) : 3.2 + 2.5 * r(2);
      const Y0 = gy + 3.6, Y1 = Math.min(top - 0.4, gy + 3.9 + Hwant + 2.5);
      if (Y1 - Y0 < 2.6) continue;
      const room = bladeRoom(out, nT, E, sp.n, sp.t, S, Pw, T, Y0, Y1, gy + 6.5, Hwant, 2.4);
      if (!room) continue;
      const [yb, yt] = room;
      blades.push({ x: E[0], z: E[1], word: bladeBuild(sp, E, S, Pw, T, yb, yt, hid * 3 + placed, fine) });
      placed++;
      break;
    }
  }
}

/**
 * Room for a blade sign at wall point E (n out, t along): S out from the wall, Pw wide, T thick. Its foot as low as it can be from Y0 (in steps of 0.3 m, not above ybMax)
 * where nothing of the house's first nT triangles nor of items and props is in the way, and up from there as far as is free, Hwant at most, not above Y1; null if less
 * than Hmin. In the sign's frame: a along the street, b up, c out from the wall.
 */
function bladeRoom(out: Mesh, nT: number, E: number[], n: number[], t: number[], S: number, Pw: number, T: number, Y0: number, Y1: number, ybMax: number, Hwant: number, Hmin: number): [number, number] | null {
  const P = out.pos.a, I = out.idx.a;
  const loc = (x: number, y: number, z: number) => [(x - E[0]) * t[0] + (z - E[1]) * t[1], y, (x - E[0]) * n[0] + (z - E[1]) * n[1]];
  const A = T / 2 + 0.12, C0 = 0.3, C1 = S + Pw + 0.12;
  const tris: number[][][] = [];
  for (let q = 0; q < nT; q++) {
    const v = [0, 1, 2].map((k) => { const a = I[q * 3 + k] * 3; return loc(P[a], P[a + 1], P[a + 2]); });
    if (Math.min(v[0][0], v[1][0], v[2][0]) > A || Math.max(v[0][0], v[1][0], v[2][0]) < -A) continue;
    if (Math.min(v[0][2], v[1][2], v[2][2]) > C1 || Math.max(v[0][2], v[1][2], v[2][2]) < C0) continue;
    if (Math.min(v[0][1], v[1][1], v[2][1]) > Y1 || Math.max(v[0][1], v[1][1], v[2][1]) < Y0) continue;
    tris.push(v);
  }
  const boxes = OBST.flatMap((w) => {
    const cs = [0, 1, 2, 3].map((c) => loc(w[c & 1 ? 3 : 0], 0, w[c & 2 ? 5 : 2]));
    const a0 = Math.min(...cs.map((c) => c[0])) - 0.6, a1 = Math.max(...cs.map((c) => c[0])) + 0.6, c0 = Math.min(...cs.map((c) => c[2])), c1 = Math.max(...cs.map((c) => c[2]));
    return a0 < A && a1 > -A && c0 < C1 + 0.4 && c1 > C0 ? [[w[1] - 0.3, w[4] + 0.3]] : [];
  });
  const free = (y0: number, y1: number) => {
    const h = [A, (y1 - y0) / 2, (C1 - C0) / 2], c = [0, (y0 + y1) / 2, (C0 + C1) / 2];
    if (boxes.some(([b0, b1]) => b0 < y1 && b1 > y0)) return false;
    return !tris.some((v) => triBox(v[0].map((x, k) => x - c[k]), v[1].map((x, k) => x - c[k]), v[2].map((x, k) => x - c[k]), h));
  };
  let yb = Y0;
  while (yb < ybMax && !free(yb, yb + 0.3)) yb += 0.3;
  if (yb >= ybMax) return null;
  let yt = yb;
  while (yt + 0.3 <= Math.min(Y1, yb + Hwant) && free(yt, yt + 0.3)) yt += 0.3;
  yt -= 0.05;
  return yt - yb < Hmin ? null : [yb, yt];
}

/** One blade sign at wall point E: outline in the plane out from the wall (c) and up (b), made a box T thick; letters, neon, bulbs and brackets. */
function bladeBuild(sp: { n: number[]; t: number[]; name: string }, E: number[], S: number, Pw: number, T: number, yb: number, yt: number, seed: number, fine: boolean) {
  const o = bladeOut, t0 = o.idx.n / 3, r = (q: number) => fh(seed * 0.731 + q * 3.17);
  const W = (a: number, b: number, c: number) => [E[0] + sp.t[0] * a + sp.n[0] * c, b, E[1] + sp.t[1] * a + sp.n[1] * c];
  const Wn = (a: number, b: number, c: number) => [sp.t[0] * a + sp.n[0] * c, b, sp.t[1] * a + sp.n[1] * c];
  const topKind = Math.floor(r(1) * 3), pointed = r(2) < 0.35;
  /** The outline (c, b pairs), d in from the edge. */
  const outline = (d: number) => {
    const c0 = S + d, c1 = S + Pw - d, b0 = yb + d, b1 = yt - d, p: number[] = [];
    if (pointed) p.push(c0, b0 + Pw * 0.45, (c0 + c1) / 2, b0, c1, b0 + Pw * 0.45); else p.push(c0, b0, c1, b0);
    if (topKind === 1) {
      const rr = (c1 - c0) / 2, cy = b1 - rr;
      for (let q = 0; q <= 10; q++) { const a = (q / 10) * Math.PI; p.push((c0 + c1) / 2 + Math.cos(a) * rr, cy + Math.sin(a) * rr); }
    } else if (topKind === 2) {
      const s = Math.min(0.18, (c1 - c0) * 0.18);
      p.push(c1, b1 - 0.45, c1 - s, b1 - 0.45, c1 - s, b1, c0 + s, b1, c0 + s, b1 - 0.45, c0, b1 - 0.45);
    } else p.push(c1, b1, c0, b1);
    return p;
  };
  const bi = Math.floor(r(3) * BLADE_BODY.length), ink = BLADE_INK[bi].concat(255), col = BLADE_BODY[bi].concat(255);
  const toneL = [0, 3, 4, 6, 1, 2, 7, 5][Math.floor(r(4) * 8)], tb = [2, 0, 7, 4, 3, 6][Math.floor(r(5) * 6)], toneB = tb === toneL ? 2 : tb;
  // the box: two faces and the edge round them
  const poly = outline(0), tri = earcut(poly, [], 2);
  for (const s of [-1, 1]) {
    const v = o.verts, nn = Wn(s, 0, 0);
    for (let i = 0; i < poly.length; i += 2) o.vert(W((s * T) / 2, poly[i + 1], poly[i]), nn, poly[i], poly[i + 1], col, 0);
    for (let i = 0; i < tri.length; i += 3) o.tri(v + tri[i], v + tri[i + 1], v + tri[i + 2], SM.paint());
  }
  const ccw = area(poly) > 0 ? 1 : -1;
  for (let i = 0, j = poly.length - 2; i < poly.length; j = i, i += 2) {
    const dc = poly[i] - poly[j], db = poly[i + 1] - poly[j + 1], l = Math.hypot(dc, db) || 1, nc = (ccw * db) / l, nb = (-ccw * dc) / l;
    o.quad([W(-T / 2, poly[j + 1], poly[j]), W(T / 2, poly[j + 1], poly[j]), W(T / 2, poly[i + 1], poly[i]), W(-T / 2, poly[i + 1], poly[i])], Wn(0, nb, nc), [0, 0, 1, 0, 1, 1, 0, 1], col, 0, SM.paint());
  }
  // brackets: steel arms from the wall to the box, and a tie rod from higher on the wall to the outer top
  const bar = (p0: number[], p1: number[], w: number) => {
    const d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], dl = Math.hypot(...d), u = d.map((x) => x / dl);
    const s1 = Math.abs(u[1]) < 0.9 ? [u[2], 0, -u[0]] : [1, 0, 0], sl = Math.hypot(...s1), a1 = s1.map((x) => x / sl);
    const a2 = [u[1] * a1[2] - u[2] * a1[1], u[2] * a1[0] - u[0] * a1[2], u[0] * a1[1] - u[1] * a1[0]];
    const cn = (p: number[], i: number) => { const ca = [1, -1, -1, 1][i], cb = [1, 1, -1, -1][i]; return [0, 1, 2].map((k) => p[k] + ((a1[k] * ca + a2[k] * cb) * w) / 2); };
    for (let i = 0; i < 4; i++) {
      const j = (i + 1) % 4, A0 = cn(p0, i), A1 = cn(p0, j), B1 = cn(p1, j), B0 = cn(p1, i), m = [0, 1, 2].map((k) => (A0[k] + A1[k]) / 2 - p0[k]), ml = Math.hypot(...m) || 1;
      o.quad([W(A0[0], A0[1], A0[2]), W(B0[0], B0[1], B0[2]), W(B1[0], B1[1], B1[2]), W(A1[0], A1[1], A1[2])], Wn(m[0] / ml, m[1] / ml, m[2] / ml), [0, 0, 0, 1, 1, 1, 1, 0], [58, 56, 54, 255], 0, M.metal());
    }
  };
  const arms = yt - yb > 4.5 ? [yb + 0.35, (yb + yt) / 2, yt - 0.55] : [yb + 0.35, yt - 0.55];
  for (const y of arms) for (const a of [-T / 2 + 0.06, T / 2 - 0.06]) bar([a, y, 0.02], [a, y, S + 0.12], 0.05);
  bar([0, yt + 0.9, 0.02], [0, yt - 0.02, S + Pw * 0.82], 0.028);
  // letters on both faces, one over another, painted, with neon round them
  const F = glyphs()[BLADE_FONTS[Math.floor(r(6) * BLADE_FONTS.length)]];
  const names = BLADE_NAMES[sp.name] ?? BLADE_NAMES.Broadway, taken = new Set(blades.filter((q) => Math.hypot(q.x - E[0], q.z - E[1]) < 90).map((q) => q.word));
  let word = names[Math.floor(r(7) * names.length)];
  for (let q = 1; taken.has(word) && q < names.length; q++) word = names[(Math.floor(r(7) * names.length) + q * 7) % names.length];
  const chars = [...word], m0 = 0.16, top = topKind === 1 ? yt - Pw * 0.42 : topKind === 2 ? yt - 0.55 : yt - m0, bot = pointed ? yb + Pw * 0.5 : yb + m0;
  const pitch = (top - bot) / chars.length, maxW = Pw - 0.3, hL = Math.min(pitch * 0.78, maxW * 1.35), k0 = hL / capOf(F), tol = fine ? 0.003 : 0.006;
  const cMid = S + Pw / 2, bladeFaces = [neonFace(), neonFace()];
  for (let i = 0; i < chars.length; i++) {
    if (chars[i] === " ") continue;
    let g = capital(F, chars[i], k0, tol);
    if (g.w > maxW) g = capital(F, chars[i], (k0 * maxW) / g.w, tol);
    const bc = top - (i + 0.5) * pitch;
    for (const s of [-1, 1]) {
      // the reader's right on this face, as a sign along c: up x (towards the face), with x east, y up and z north
      const rc = s * (sp.t[0] * sp.n[1] - sp.t[1] * sp.n[0]) >= 0 ? 1 : -1, nn = Wn(s, 0, 0);
      for (const sh of g.shapes) {
        const fl = sh.flat(), holes: number[] = [];
        let kk = 0;
        for (let q = 0; q < sh.length - 1; q++) { kk += sh[q].length / 2; holes.push(kk); }
        const tt = earcut(fl, holes, 2), v = o.verts;
        for (let q = 0; q < fl.length; q += 2) o.vert(W(s * (T / 2 + 0.002), bc + fl[q + 1], cMid + rc * fl[q]), nn, fl[q], fl[q + 1], ink, 0);
        for (let q = 0; q < tt.length; q += 3) o.tri(v + tt[q], v + tt[q + 1], v + tt[q + 2], SM.paint());
      }
      const cs = g.contours.map(({ c }) => c.map((x, q) => (q % 2 ? bc + x : cMid + rc * x)));
      for (const c of cs) bladeTube(c, s * (T / 2 + 0.045), 0.0075, SM.neon(toneL), W, sp);
      const len = cs.reduce((sum, c) => { for (let q = 0, j = c.length - 2; q < c.length; j = q, q += 2) sum += Math.hypot(c[q] - c[j], c[q + 1] - c[j + 1]); return sum; }, 0);
      if (len > 0) neonLights(cs, len, (a, b) => W(s * (T / 2 + 0.045), b, a), toneL, 0.015, false, bladeFaces[s < 0 ? 0 : 1]);
    }
  }
  // neon round the edge of both faces
  const rim = outline(0.075);
  let rimLen = 0;
  for (let q = 0, j = rim.length - 2; q < rim.length; j = q, q += 2) rimLen += Math.hypot(rim[q] - rim[j], rim[q + 1] - rim[j + 1]);
  for (const s of [-1, 1]) { bladeTube(rim, s * (T / 2 + 0.04), 0.0075, SM.neon(toneB), W, sp); neonLights([rim], rimLen, (a, b) => W(s * (T / 2 + 0.04), b, a), toneB, 0.015, true); }
  // bulbs down the outer edge
  const bt = topKind === 1 ? yt - Pw / 2 : topKind === 2 ? yt - 0.5 : yt - 0.1, bb = pointed ? yb + Pw * 0.5 : yb + 0.1, nb = Math.max(2, Math.floor((bt - bb) / 0.16));
  for (let q = 0; q <= nb; q++) {
    const y = bb + ((bt - bb) * q) / nb, c = S + Pw, rr = 0.028, v = o.verts;
    const pts = [[0, y, c + rr * 1.6], [rr, y, c + rr * 0.6], [0, y + rr, c + rr * 0.6], [-rr, y, c + rr * 0.6], [0, y - rr, c + rr * 0.6]];
    for (const p of pts) { const d = [p[0], p[1] - y, p[2] - c - rr * 0.6], dl = Math.hypot(...d) || 1; o.vert(W(p[0], p[1], p[2]), Wn(d[0] / dl, d[1] / dl, d[2] / dl), 0, 0, [255, 255, 255, 255], 0); }
    for (let k = 1; k <= 4; k++) o.tri(v, v + k, v + (k % 4) + 1, BM.bulb());
    // the socket behind it
    o.quad([W(-rr, y - rr, c + 0.001), W(-rr, y + rr, c + 0.001), W(rr, y + rr, c + 0.001), W(rr, y - rr, c + 0.001)], Wn(0, 0, 1), [0, 0, 0, 1, 1, 1, 1, 0], [40, 38, 36, 255], 0, M.metal());
  }
  bladeTris += o.idx.n / 3 - t0;
  return word;
}
/** A tube of neon along a closed outline (c, b pairs) at a, r thick: the half towards the reader, three rows of vertices with round normals. */
function bladeTube(c: number[], a: number, r: number, m: number, W: (a: number, b: number, c: number) => number[], sp: { n: number[]; t: number[] }) {
  const o = bladeOut, k = c.length / 2, v = o.verts, s = Math.sign(a) || 1;
  for (let i = 0; i < k; i++) {
    const p = (i + k - 1) % k, q = (i + 1) % k, tc = c[q * 2] - c[p * 2], tb = c[q * 2 + 1] - c[p * 2 + 1], l = Math.hypot(tc, tb) || 1, pc = -tb / l, pb = tc / l;
    for (let j = 0; j < 3; j++) {
      const ca = Math.cos((j * Math.PI) / 2), sa = Math.sin((j * Math.PI) / 2);
      const nn = [sp.t[0] * s * sa + sp.n[0] * pc * ca, pb * ca, sp.t[1] * s * sa + sp.n[1] * pc * ca];
      o.vert(W(a + s * sa * r, c[i * 2 + 1] + pb * ca * r, c[i * 2] + pc * ca * r), nn, i / k, j / 2, [255, 255, 255, 255], 0);
    }
  }
  for (let i = 0; i < k; i++) for (let j = 0; j < 2; j++) {
    const A0 = v + i * 3 + j, A1 = v + i * 3 + j + 1, B1 = v + ((i + 1) % k) * 3 + j + 1, B0 = v + ((i + 1) % k) * 3 + j;
    o.tri(A0, A1, B1, m); o.tri(A0, B1, B0, m);
  }
}

// ------------------------------------------------------------------------------------------------ Chinatown

/**
 * Chinatown (district "chinatown": Grant, Stockton and the lanes between them), made after the rest of a house in rings A and B: eaves of glazed tile along the top of
 * the front and over the shops, concave, their ends turned up and out, on painted rafters (and at the top on brackets), a roll along the ridge, round tile ends and drip
 * tiles along the edge; balconies with fretwork railings (four patterns), lacquered red, green, gold, black or white, on brackets; on Grant the hooks that the lanterns
 * strung across the street hang from (written for PROPS); vertical signs with an invented name in Chinese, character under character, and in English up their outer
 * edge. Fire escapes take the trim's colour (facade.ts). Pictures: houses_china_tex.py, houses_glyphs_cjk.py.
 */
const CH = {
  tile: () => mat("glazed roof tile", { family: "pbr", color: pic("china_tile_c.webp"), detail: pic("china_tile_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 1, p: [0, 0.6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  glaze: () => mat("glazed ornament", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.3, metal: 0, p: [0, 0.6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  fret: () => mat("fretwork railing", { family: "pbr", flags: ["cutout"], color: pic("china_fret_c.webp"), base: [0.85, 0.85, 0.85], rough: 0.4, metal: 0, p: [0, 0.3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  wood: () => mat("lacquered wood", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.4, metal: 0, p: [0, 0.35, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  slab: () => mat("painted concrete", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.8, metal: 0 }),
  iron: () => mat("painted iron", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.4, metal: 0, p: [0, 0.2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
};
/** Glazes (the tile's picture is pale; these tint it): jade greens most, imperial yellow, blue. Reflectance. */
const GLAZES = [[0.1, 0.36, 0.16], [0.08, 0.3, 0.2], [0.12, 0.4, 0.24], [0.62, 0.42, 0.06], [0.08, 0.2, 0.42]];
/** Lacquer and paint: two reds, jade, gold, black, white, blue. */
const LACQUER = [[0.42, 0.025, 0.02], [0.34, 0.02, 0.015], [0.03, 0.2, 0.09], [0.55, 0.36, 0.06], [0.025, 0.025, 0.025], [0.7, 0.68, 0.62], [0.03, 0.12, 0.25]];
const chinaStats = { houses: 0, pagodas: 0, eaves: 0, shopEaves: 0, eaveM: 0, balconies: 0, hooks: 0, signs: 0, tris: 0 };
/** Houses with pagoda tiers on their roofs (pagoda): tiers, inset from the outline. The old telephone exchange on Washington (now a bank). */
const PAGODAS: Record<string, [number, number]> = { "135205": [3, 0.6] };
/** Hooks for lanterns on Grant's fronts (scene coordinates): PROPS strings the lanterns between them across the street. */
const HOOKS: { x: number; y: number; z: number; n: number[]; street: string; house: string }[] = [];
type SFront = { a: number[]; t: number[]; n: number[]; L: number; part: number; street: string; alley: boolean };
/** Fronts on a street or lane: edges of the outline at least minL long that face a street of the tiles within 11 m or that the tiles (or reground) call street. u = 0 at the left end as seen from outside. */
function frontsOf(foot: Foot, minL: number): SFront[] {
  const out: SFront[] = [];
  foot.rings.forEach((rg, pi) => {
    const nC = rg.length / 2, edges = foot.b?.parts[pi]?.edges;
    for (let i = 0, j = rg.length - 2; i < rg.length; j = i, i += 2) {
      const ax = rg[j], az = rg[j + 1], dx = rg[i] - ax, dz = rg[i + 1] - az, L = Math.hypot(dx, dz);
      if (L < minL) continue;
      const tx = dx / L, tz = dz / L, mx = ax + dx / 2, mz = az + dz / 2, o = foot.inside(mx + tz * 0.05, mz - tx * 0.05) ? -1 : 1, n = [tz * o, -tx * o];
      if (foot.inside(mx + n[0] * 0.3, mz + n[1] * 0.3)) continue;
      const kind = edges?.[(i / 2 - 1 + nC) % nC]?.k;
      const st = street(mx, mz, WIRE_STREETS), off = st.d - st.s.w / 2, to = [(st.q[0] - mx) / (st.d || 1), (st.q[1] - mz) / (st.d || 1)];
      const faces = off > 0.5 && off < 11 && n[0] * to[0] + n[1] * to[1] > 0.8;
      if (!faces && kind !== "street") continue;
      const t = [-n[1], n[0]], a = t[0] * tx + t[1] * tz > 0 ? [ax, az] : [rg[i], rg[i + 1]];
      out.push({ a, t, n, L, part: pi, street: faces ? st.s.name : "", alley: !faces });
    }
  });
  return out;
}
const cAt = (F: SFront, u: number, y: number, w: number) => [F.a[0] + F.t[0] * u + F.n[0] * w, y, F.a[1] + F.t[1] * u + F.n[1] * w];
const cDir = (F: SFront, du: number, dy: number, dw: number) => unit3([F.t[0] * du + F.n[0] * dw, dy, F.t[1] * du + F.n[1] * dw]);
/** The pavement's height under a scene point (GROUND's ground in the city's tiles), else dflt. */
const paveAt = (p: number[], dflt: number) => { const g = GTILES.length ? groundBin(p[0] + ORIGIN[0], p[2] + ORIGIN[2]) : null; return g && Number.isFinite(g.y) ? g.y : dflt; };
/** A sheet of (nu + 1) x (nv + 1) points p(i, j), its normals from the neighbours, turned towards side; uv per point. */
function sheet(out: Mesh, nu: number, nv: number, p: (i: number, j: number) => number[], uv: (i: number, j: number) => number[], side: number[], col: number[], m: number) {
  const pts: number[][] = [];
  for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) pts.push(p(i, j));
  const at = (i: number, j: number) => pts[Math.max(0, Math.min(nv, j)) * (nu + 1) + Math.max(0, Math.min(nu, i))], v0 = out.verts;
  for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) {
    const a = at(i + 1, j), b = at(i - 1, j), c = at(i, j + 1), d = at(i, j - 1), cr = cross3([a[0] - b[0], a[1] - b[1], a[2] - b[2]], [c[0] - d[0], c[1] - d[1], c[2] - d[2]]);
    let nn = Math.hypot(cr[0], cr[1], cr[2]) < 1e-12 ? side : unit3(cr);
    if (nn[0] * side[0] + nn[1] * side[1] + nn[2] * side[2] < 0) nn = nn.map((x) => -x);
    const t = uv(i, j);
    out.vert(at(i, j), nn, t[0], t[1], col, 0);
  }
  for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) { const a = v0 + j * (nu + 1) + i; faceTri(out, a, a + 1, a + nu + 2, m); faceTri(out, a, a + nu + 2, a + nu + 1, m); }
}
/** A straight bar from p0 to p1 (scene), w wide across `side` and h high across the other way. */
function chinaBar(out: Mesh, p0: number[], p1: number[], side: number[], w: number, h: number, col: number[], m: number, hide: { start?: boolean; top?: boolean } = {}) {
  const d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], L = Math.hypot(d[0], d[1], d[2]);
  if (L < 1e-4) return;
  const ax = d.map((x) => x / L), s0 = side[0] * ax[0] + side[1] * ax[1] + side[2] * ax[2], az = unit3([side[0] - ax[0] * s0, side[1] - ax[1] * s0, side[2] - ax[2] * s0]), ay = cross3(az, ax);
  // faces nobody sees: the end in the wall, the top a few millimetres under boards
  const skip = (hide.start ? 1 : 0) | (hide.top ? (ay[1] > 0 ? 8 : 4) : 0);
  fbox(out, [0, 1, 2].map((k) => (p0[k] + p1[k]) / 2), ax, ay, az, L / 2, h / 2, w / 2, col, m, skip);
}

/**
 * An eave of glazed tile along front F from u0 to u1: its back at depth wb with the ridge at yr, d out and drop down, concave (steep at the ridge, flatter at the edge),
 * its last metre at both ends turned up by up and out. Covers (round tiles) every 20 cm, 5 cm in, over pans; the underside boarded and painted, rafters under it, and
 * with brackets, blocks on the wall with an arm out under the eave.
 */
function eave(out: Mesh, F: SFront, u0: number, u1: number, yr: number, wb: number, d: number, drop: number, up: number, glaze: number[], under: number[], rafter: number[], fine: boolean, brackets: boolean) {
  const t0 = out.idx.n / 3, half = (u1 - u0) / 2, um = (u0 + u1) / 2, E = Math.min(1.1, half * 0.45), flare = Math.min(0.22, half * 0.08);
  const end = (u: number) => Math.max(0, (Math.abs(u - um) - (half - E)) / E);
  const prof = (s: number) => yr - drop * (0.35 * s + 0.65 * (2 * s - s * s));
  const Y = (u: number, s: number) => prof(s) + up * end(u) ** 2 * s ** 1.5;
  const U = (u: number, s: number) => u + Math.sign(u - um) * flare * s * end(u);
  const W = (s: number) => wb + d * s;
  // across: on each 20 cm a cover at 5 cm and its edges 4.5 cm to both sides of it; the pan between is flat (its dip of 8 mm showed to nobody in the street)
  const us: number[] = [u0, u1];
  for (let c = u0 + 0.05; c < u1 + 0.1; c += 0.2) for (const o of [-0.045, 0, 0.045]) if (c + o > u0 + 0.008 && c + o < u1 - 0.008) us.push(c + o);
  us.sort((a, b) => a - b);
  const rel = (u: number) => { const x = (((u - u0 - 0.05) % 0.2) + 0.2) % 0.2, dd = Math.min(x, 0.2 - x); return dd < 0.044 ? 0.034 * Math.sqrt(Math.max(0, Math.cos(((dd / 0.045) * Math.PI) / 2))) : 0; };
  const ss = fine ? [0, 0.25, 0.5, 0.75, 1] : [0, 0.5, 1];
  const slope = Math.hypot(d, drop), upv = cDir(F, 0, 1, 0.5), gl = col8(glaze), ul = col8(under), rl = col8(rafter);
  const topAt = (u: number, s: number, k = 1) => cAt(F, U(u, s), Y(u, s) + rel(u) * k, W(s));
  const lowAt = (u: number, s: number) => cAt(F, U(u, s), Y(u, s) - 0.075, W(s));
  sheet(out, us.length - 1, ss.length - 1, (i, j) => topAt(us[i], ss[j], j === 0 ? 0.6 : 1), (i, j) => [(us[i] - u0) / 0.4, (ss[j] * slope) / 1.2], upv, gl, CH.tile());
  // the boarded underside, from the wall out; the edge between it and the tiles, where the covers' round ends show
  const uc: number[] = [];
  const nc = Math.max(2, Math.ceil((u1 - u0) / 0.3));
  for (let i = 0; i <= nc; i++) uc.push(u0 + ((u1 - u0) * i) / nc);
  sheet(out, nc, ss.length - 1, (i, j) => (j === 0 ? cAt(F, uc[i], Y(uc[i], 0) - 0.09, 0) : lowAt(uc[i], ss[j])), (i, j) => [uc[i], ss[j]], cDir(F, 0, -1, -0.2), ul, CH.wood());
  sheet(out, us.length - 1, 1, (i, j) => (j === 0 ? topAt(us[i], 1) : lowAt(us[i], 1)), (i, j) => [us[i], j], cDir(F, 0, -0.3, 1), gl, CH.glaze());
  for (const [i, sg] of [[0, -1], [us.length - 1, 1]]) sheet(out, ss.length - 1, 1, (j, k) => (k === 0 ? topAt(us[i], ss[j]) : lowAt(us[i], ss[j])), (j, k) => [j, k], cDir(F, sg, 0, 0), gl, CH.glaze());
  // the back against the wall, and the ridge: a roll on it, its ends curling up
  const tv = [F.t[0], 0, F.t[1]], nv3 = [F.n[0], 0, F.n[1]];
  fbox(out, cAt(F, um, yr - 0.02, (wb + 0.05) / 2), tv, [0, 1, 0], nv3, half + 0.02, 0.09, (wb + 0.05) / 2, gl, CH.glaze(), 16);
  const ur: number[] = [u0 - 0.04];
  const nr = Math.max(2, Math.ceil((u1 - u0 - 1) / 0.4));
  for (let i = 1; i <= 4; i++) ur.push(u0 - 0.04 + 0.125 * i);
  for (let i = 1; i < nr; i++) ur.push(u0 + 0.46 + ((u1 - u0 - 0.92) * i) / nr);
  for (let i = 3; i >= 0; i--) ur.push(u1 + 0.04 - 0.125 * i);
  const curl = (u: number) => 0.14 * Math.max(0, 1 - Math.min(u - u0 + 0.04, u1 + 0.04 - u) / 0.5) ** 2;
  const ridge = (u: number, a: number) => cAt(F, u, yr + 0.07 + curl(u) + Math.sin(a) * 0.065, wb + 0.03 + Math.cos(a) * 0.065);
  sheet(out, ur.length - 1, 3, (i, j) => ridge(ur[i], (j / 3) * Math.PI), (i, j) => [ur[i], j / 3], [0, 1, 0], gl, CH.glaze());
  for (const [u, sg] of [[ur[0], -1], [ur[ur.length - 1], 1]]) {
    const v0 = out.verts, nn = [F.t[0] * sg, 0, F.t[1] * sg];
    out.vert(cAt(F, u, yr + 0.07 + curl(u), wb + 0.03), nn, 0, 0, gl, 0);
    for (let j = 0; j <= 3; j++) out.vert(ridge(u, (j / 3) * Math.PI), nn, 0, 0, gl, 0);
    for (let j = 0; j < 3; j++) faceTri(out, v0, v0 + 1 + j, v0 + 2 + j, CH.glaze());
  }
  if (fine) {
    // round tile ends on the covers along the edge, drip tiles between them
    for (let c = u0 + 0.05; c < u1 - 0.04; c += 0.2) {
      const e = topAt(c, 1, 0), v0 = out.verts, nn = cDir(F, 0, -0.25, 1);
      out.vert(at3(e, nn, 0.012), nn, 0, 0, gl, 0);
      for (let k = 0; k <= 6; k++) { const a = (k / 6) * Math.PI * 2; out.vert([e[0] + nn[0] * 0.012 + F.t[0] * Math.cos(a) * 0.042, e[1] + 0.018 + Math.sin(a) * 0.042, e[2] + nn[2] * 0.012 + F.t[1] * Math.cos(a) * 0.042], nn, 0, 0, gl, 0); }
      for (let k = 0; k < 6; k++) faceTri(out, v0, v0 + 1 + k, v0 + 2 + k, CH.glaze());
      const pm = c + 0.1;
      if (pm < u1 - 0.05) {
        const q = topAt(pm, 1, 0), v1 = out.verts;
        out.vert(cAt(F, U(pm, 1) - 0.045, q[1] - 0.004, W(1) + 0.006), nn, 0, 0, gl, 0);
        out.vert(cAt(F, U(pm, 1) + 0.045, q[1] - 0.004, W(1) + 0.006), nn, 0, 0, gl, 0);
        out.vert(cAt(F, U(pm, 1), q[1] - 0.075, W(1) + 0.014), nn, 0, 0, gl, 0);
        faceTri(out, v1, v1 + 1, v1 + 2, CH.glaze());
      }
    }
    // rafters under the boards, every 30 cm
    const nRa = Math.max(2, Math.round((u1 - u0 - 0.3) / 0.3));
    for (let i = 0; i <= nRa; i++) {
      const u = u0 + 0.15 + ((u1 - u0 - 0.3) * i) / nRa, p0 = cAt(F, u, Y(u, 0) - 0.09 - 0.04, 0.01), p1 = cAt(F, U(u, 0.94), Y(u, 0.94) - 0.075 - 0.04, W(0.94));
      chinaBar(out, p0, p1, tv, 0.06, 0.07, rl, CH.wood(), { start: true, top: true });
    }
  }
  if (brackets) {
    // a block on the wall and an arm from it out under the eave, every 1.6 m or so
    const nb = Math.max(1, Math.round((u1 - u0 - 1) / 1.6));
    for (let i = 0; i <= nb; i++) {
      const u = u0 + 0.5 + ((u1 - u0 - 1) * i) / nb, yb = Y(u, 0) - 0.09;
      fbox(out, cAt(F, u, yb - 0.42, 0.06), tv, [0, 1, 0], nv3, 0.08, 0.2, 0.06, rl, CH.wood(), 16);
      chinaBar(out, cAt(F, u, yb - 0.3, 0.02), cAt(F, u, Y(u, 0.5) - 0.13, W(0.5)), tv, 0.09, 0.11, ul, CH.wood(), { start: true });
      fbox(out, cAt(F, u, Y(u, 0.5) - 0.11, W(0.5)), tv, [0, 1, 0], nv3, 0.07, 0.04, 0.07, rl, CH.wood());
    }
  }
  chinaStats.eaveM += u1 - u0;
  chinaStats.tris += out.idx.n / 3 - t0;
}

/** A balcony on front F from u0 to u1, its floor's top at ys, D deep: a slab on brackets, its edge painted, a railing of fretwork (pattern k of four) with posts and rails. */
function balcony(out: Mesh, F: SFront, u0: number, u1: number, ys: number, D: number, k: number, rail: number[], slab: number[], fine: boolean) {
  const t0 = out.idx.n / 3, tv = [F.t[0], 0, F.t[1]], nv3 = [F.n[0], 0, F.n[1]], rc = col8(rail), sc = col8(slab), T = 0.14, um = (u0 + u1) / 2;
  fbox(out, cAt(F, um, ys - T / 2, D / 2), tv, [0, 1, 0], nv3, (u1 - u0) / 2, T / 2, D / 2, sc, CH.slab(), 16);
  fbox(out, cAt(F, um, ys - T / 2 + 0.01, D + 0.012), tv, [0, 1, 0], nv3, (u1 - u0) / 2 + 0.012, T / 2 + 0.02, 0.012, rc, CH.iron());
  // the railing: panels of fretwork from 7 to 91 cm, square (the picture's panel is 1 m), along the front and back along both ends
  const runs: [number[], number[], number[]][] = [[[u0 + 0.03, D - 0.04], [u1 - 0.03, D - 0.04], nv3], [[u0 + 0.03, 0.02], [u0 + 0.03, D - 0.04], [-F.t[0], 0, -F.t[1]]], [[u1 - 0.03, D - 0.04], [u1 - 0.03, 0.02], tv]];
  for (const [a, b, nn] of runs) {
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.max(1, Math.round(L / 0.84));
    for (let i = 0; i < n; i++) {
      const s0 = i / n, s1 = (i + 1) / n, p = (s: number, y: number) => cAt(F, a[0] + (b[0] - a[0]) * s, y, a[1] + (b[1] - a[1]) * s);
      out.quad([p(s0, ys + 0.07), p(s1, ys + 0.07), p(s1, ys + 0.91), p(s0, ys + 0.91)], nn, [k / 4 + 0.002, 1, (k + 1) / 4 - 0.002, 1, (k + 1) / 4 - 0.002, 0, k / 4 + 0.002, 0], rc, 0, CH.fret());
    }
    const p0 = cAt(F, a[0], 0, a[1]), p1 = cAt(F, b[0], 0, b[1]);
    chinaBar(out, [p0[0], ys + 0.95, p0[2]], [p1[0], ys + 0.95, p1[2]], [0, 1, 0], 0.06, 0.05, rc, CH.iron());
    if (fine) chinaBar(out, [p0[0], ys + 0.055, p0[2]], [p1[0], ys + 0.055, p1[2]], [0, 1, 0], 0.035, 0.03, rc, CH.iron());
    const np = Math.max(1, Math.ceil(L / 1.7));
    for (let i = 0; i <= np; i++) { const q = [p0[0] + ((p1[0] - p0[0]) * i) / np, 0, p0[2] + ((p1[2] - p0[2]) * i) / np]; fbox(out, [q[0], ys + 0.48, q[2]], tv, [0, 1, 0], nv3, 0.025, 0.46, 0.025, rc, CH.iron()); }
  }
  // brackets under the slab
  const nb = Math.max(1, Math.round((u1 - u0 - 0.6) / 1.8));
  for (let i = 0; i <= nb; i++) {
    const u = u0 + 0.3 + ((u1 - u0 - 0.6) * i) / nb;
    chinaBar(out, cAt(F, u, ys - T - 0.5, 0.02), cAt(F, u, ys - T, D * 0.72), tv, 0.05, 0.07, rc, CH.iron());
    fbox(out, cAt(F, u, ys - T - 0.26, 0.015), tv, [0, 1, 0], nv3, 0.035, 0.28, 0.015, rc, CH.iron(), 16);
  }
  chinaStats.balconies++;
  chinaStats.tris += out.idx.n / 3 - t0;
}

/** An eye bolt on the wall for a lantern line: a plate, a stem and a ring. */
function lanternHook(out: Mesh, F: SFront, u: number, y: number, w: number) {
  const t0 = out.idx.n / 3, tv = [F.t[0], 0, F.t[1]], nv3 = [F.n[0], 0, F.n[1]], c = col8([0.03, 0.03, 0.03]), m = CH.iron();
  fbox(out, cAt(F, u, y, w + 0.006), tv, [0, 1, 0], nv3, 0.04, 0.04, 0.006, c, m, 16);
  fcyl(out, cAt(F, u, y, w + 0.012), nv3, tv, 0.007, 0.07, 6, c, m);
  const R = 0.024, ctr = cAt(F, u, y, w + 0.082 + R);
  for (let k = 0; k < 8; k++) {
    const a0 = (k / 8) * Math.PI * 2, a1 = ((k + 1) / 8) * Math.PI * 2, P = (a: number) => [ctr[0] - nv3[0] * Math.cos(a) * R, ctr[1] + Math.sin(a) * R, ctr[2] - nv3[2] * Math.cos(a) * R];
    chinaBar(out, P(a0), P(a1), tv, 0.008, 0.008, c, m);
  }
  chinaStats.hooks++;
  chinaStats.tris += out.idx.n / 3 - t0;
}

/**
 * Pagoda tiers on a roof: on the box round part `pi` of a house (its longest edge's way), shrunk by `inset`, `tiers` storeys of red walls under eaves of glazed tile
 * on all four sides, each tier smaller than the one under it, and over the last a pyramid of tile with a gilt finial. For the old telephone exchange on Washington
 * and, now and then, a pavilion on a corner house of Grant.
 */
function pagoda(out: Mesh, foot: Foot, pi: number, tiers: number, inset: number, glaze: number[], wall: number[], fine: boolean, most = 99) {
  const rg = foot.rings[pi], t0 = out.idx.n / 3;
  let best = 0, ex = [1, 0];
  for (let i = 0, j = rg.length - 2; i < rg.length; j = i, i += 2) { const dx = rg[i] - rg[j], dz = rg[i + 1] - rg[j + 1], l = Math.hypot(dx, dz); if (l > best) { best = l; ex = [dx / l, dz / l]; } }
  const ez = [-ex[1], ex[0]];
  let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity;
  for (let i = 0; i < rg.length; i += 2) { const a = rg[i] * ex[0] + rg[i + 1] * ex[1], b = rg[i] * ez[0] + rg[i + 1] * ez[1]; a0 = Math.min(a0, a); a1 = Math.max(a1, a); b0 = Math.min(b0, b); b1 = Math.max(b1, b); }
  let y = foot.ys[pi][1], ha = Math.min(most, (a1 - a0) / 2 - inset), hb = Math.min(most, (b1 - b0) / 2 - inset);
  const ca = (a0 + a1) / 2, cb = (b0 + b1) / 2, P = (a: number, b: number) => [ex[0] * a + ez[0] * b, ex[1] * a + ez[1] * b];
  if (ha < 1.2 || hb < 1.2) return;
  const wc = col8(wall), gl = col8(glaze), under = LACQUER[2], rafter = LACQUER[0];
  for (let k = 0; k < tiers; k++) {
    const h = k === 0 ? 2.2 : 1.6, c = P(ca, cb), up = [0, 1, 0];
    fbox(out, [c[0], y + h / 2, c[1]], [ex[0], 0, ex[1]], up, [ez[0], 0, ez[1]], ha, h / 2, hb, wc, CH.wood());
    // columns at the corners, gold bands under the eaves
    for (const [sa, sb] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) { const q = P(ca + sa * (ha + 0.06), cb + sb * (hb + 0.06)); fbox(out, [q[0], y + h / 2, q[1]], [ex[0], 0, ex[1]], up, [ez[0], 0, ez[1]], 0.12, h / 2, 0.12, col8(LACQUER[0]), CH.wood()); }
    fbox(out, [c[0], y + h - 0.12, c[1]], [ex[0], 0, ex[1]], up, [ez[0], 0, ez[1]], ha + 0.03, 0.1, hb + 0.03, col8(LACQUER[3]), CH.wood());
    y += h;
    // the four sides' eaves: a side's frame from its left corner seen from outside
    const sides: [number, number, number, number][] = [[-1, -1, 1, 0], [1, -1, 0, 1], [1, 1, -1, 0], [-1, 1, 0, -1]];
    for (const [sa, sb, da, db] of sides) {
      const A = P(ca + sa * ha, cb + sb * hb), tdir = P(da, db), L = da ? 2 * ha : 2 * hb, nrm = [tdir[1], -tdir[0]];
      // outward: away from the middle
      const mid = [A[0] + tdir[0] * L / 2, A[1] + tdir[1] * L / 2], cc = P(ca, cb), o = (mid[0] - cc[0]) * nrm[0] + (mid[1] - cc[1]) * nrm[1] > 0 ? 1 : -1;
      const n2 = [nrm[0] * o, nrm[1] * o], t2 = [-n2[1], n2[0]], a2 = t2[0] * tdir[0] + t2[1] * tdir[1] > 0 ? A : [A[0] + tdir[0] * L, A[1] + tdir[1] * L];
      const F: SFront = { a: a2, t: t2, n: n2, L, part: pi, street: "", alley: false };
      const d = 1.1 - 0.15 * k;
      eave(out, F, -0.45, L + 0.45, y + 0.25, 0.02, d, 0.5 * d, 0.45, glaze, under, rafter, fine, false);
    }
    y += 0.25;
    ha = Math.max(1, ha * 0.72); hb = Math.max(1, hb * 0.72);
  }
  // the top: a pyramid of tile from the last tier's walls to a point, and a gilt finial on it
  const c = P(ca, cb), apex = [c[0], y + 0.9 * Math.min(ha, hb), c[1]], cs = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([sa, sb]) => { const q = P(ca + sa * (ha + 0.3), cb + sb * (hb + 0.3)); return [q[0], y - 0.1, q[1]]; });
  for (let i = 0; i < 4; i++) {
    const p0 = cs[i], p1 = cs[(i + 1) % 4], nn = unit3(cross3([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], [apex[0] - p0[0], apex[1] - p0[1], apex[2] - p0[2]])), side = nn[1] < 0 ? nn.map((v) => -v) : nn;
    const v0 = out.verts, L = Math.hypot(p1[0] - p0[0], p1[2] - p0[2]), sl = Math.hypot(apex[0] - (p0[0] + p1[0]) / 2, apex[1] - p0[1], apex[2] - (p0[2] + p1[2]) / 2);
    out.vert(p0, side, 0, sl / 1.2, gl, 0); out.vert(p1, side, L / 0.4, sl / 1.2, gl, 0); out.vert(apex, side, L / 0.8, 0, gl, 0);
    faceTri(out, v0, v0 + 1, v0 + 2, CH.tile());
  }
  fcyl(out, apex, [0, 1, 0], [1, 0, 0], 0.09, 0.5, 8, col8([0.62, 0.42, 0.08]), SM.gold());
  fcyl(out, [apex[0], apex[1] + 0.5, apex[2]], [0, 1, 0], [1, 0, 0], 0.15, 0.12, 8, col8([0.62, 0.42, 0.08]), SM.gold());
  fcyl(out, [apex[0], apex[1] + 0.62, apex[2]], [0, 1, 0], [1, 0, 0], 0.04, 0.6, 6, col8([0.62, 0.42, 0.08]), SM.gold());
  chinaStats.pagodas++;
  chinaStats.tris += out.idx.n / 3 - t0;
}

/** Runs of u (step apart) where ok holds, at least min long: [u0, u1, first index, last index]. */
function runsOf(ok: boolean[], u0: number, step: number, min: number) {
  const out: number[][] = [];
  for (let i = 0; i < ok.length; ) {
    if (!ok[i]) { i++; continue; }
    let j = i;
    while (j + 1 < ok.length && ok[j + 1]) j++;
    if ((j - i) * step >= min) out.push([u0 + i * step, u0 + j * step, i, j]);
    i = j + 1;
  }
  return out;
}

/** Chinatown's eaves, balconies and lantern hooks on house hk's fronts; w0: the first of its windows in FOR_ITEMS. */
function chinatown(out: Mesh, f0: number, foot: Foot, hk: number, w0: number, fine: boolean) {
  if (!foot.b) return;
  const fronts = frontsOf(foot, 2.5);
  if (!fronts.length) return;
  chinaStats.houses++;
  const r = (q: number) => fh(hk * 0.613 + q * 4.71), f1 = out.idx.n / 3;
  const glaze = GLAZES[r(1) < 0.75 ? Math.floor(r(2) * 3) : 3 + Math.floor(r(2) * 2)];
  const rail = LACQUER[Math.floor(r(3) * LACQUER.length)], under = LACQUER[r(4) < 0.5 ? 0 : r(4) < 0.8 ? 2 : 4], rafter = LACQUER[under === LACQUER[2] ? 0 : r(5) < 0.6 ? 2 : 3];
  const slab = r(6) < 0.6 ? [0.42, 0.41, 0.38] : rail.map((v) => v * 0.9);
  const wantTop = r(7) < 0.62, wantShop = r(8) < 0.5, pattern = r(9) < 0.3 ? "all" : r(9) < 0.42 ? "one" : r(9) < 0.55 ? "mid" : "";
  const kind = Math.floor(r(10) * 4), wins = FOR_ITEMS.windows.slice(w0) as { c: number[]; w: number; sill: number; top: number; n: number[] }[];
  const tallest = foot.ys.reduce((b, y, i) => (y[1] > foot.ys[b][1] ? i : b), 0);
  if (PAGODAS[String(foot.b.id)]) { const [tiers, inset] = PAGODAS[String(foot.b.id)]; pagoda(out, foot, tallest, tiers, inset, GLAZES[0], LACQUER[0], fine); }
  else if (fronts.some((F) => F.street === "Grant Avenue") && new Set(fronts.map((F) => F.street)).size > 1 && foot.ys[tallest][1] - foot.ys[tallest][0] > 12 && r(18) < 0.3) pagoda(out, foot, tallest, 1, 2.5, GLAZES[Math.floor(r(19) * 3)], LACQUER[0], fine, 2.6);
  for (const F of fronts) {
    const top = foot.ys[F.part][1], gy = foot.ys[F.part][0];
    let gF = -Infinity;
    for (let u = 0.5; u < F.L; u += 2) gF = Math.max(gF, paveAt(cAt(F, u, 0, 1), -Infinity));
    if (!Number.isFinite(gF)) gF = gy;
    const pr = new Probe(out, f0, f1, F.a, F.t, F.n, F.L, gF + 1.5, top + 2);
    const mine = wins.map((q) => { const dx = q.c[0] - F.a[0], dz = q.c[2] - F.a[1]; return { u: dx * F.t[0] + dz * F.t[1], w: dx * F.n[0] + dz * F.n[1], half: q.w / 2, sill: q.sill, dn: q.n[0] * F.n[0] + q.n[1] * F.n[1] }; })
      .filter((q) => Math.abs(q.w) < 0.6 && q.dn > 0.9 && q.u > -0.3 && q.u < F.L + 0.3).sort((a, b) => a.sill - b.sill);
    const recs = new Map(mine.map((q) => [q, wins.find((w) => { const dx = w.c[0] - F.a[0], dz = w.c[2] - F.a[1]; return Math.abs(dx * F.t[0] + dz * F.t[1] - q.u) < 1e-6 && w.sill === q.sill; }) as unknown as Record<string, unknown>]));
    const floors: (typeof mine)[] = [];
    // a storey's windows: sills within 2 m of its lowest (a high small window or a transom is on the same floor)
    for (const q of mine) { const f = floors[floors.length - 1]; if (f && q.sill - f[0].sill < 2) f.push(q); else floors.push([q]); }
    const step = 0.25, n = Math.floor((F.L - 0.4) / step) + 1, uAt = (i: number) => 0.2 + i * step;
    // along the top: where the front reaches the top of the house, at most 35 cm higher or lower than its middle, and stands out less than 70 cm just under it
    if (wantTop && top - gF < 32) {
      const hi: number[] = [], wm: number[] = [];
      for (let i = 0; i < n; i++) {
        let yh = NaN, w = -1;
        for (let y = top + 1.5; y >= top - 1.0; y -= 0.1) { const h = pr.hit(uAt(i), y); if (h && h.w > -0.4) { yh = y; break; } }
        if (Number.isFinite(yh)) for (let y = yh - 0.9; y <= yh + 1e-6; y += 0.1) { const h = pr.hit(uAt(i), y); if (h) w = Math.max(w, h.w); }
        hi.push(yh); wm.push(w);
      }
      const fin = hi.filter(Number.isFinite).sort((a, b) => a - b), mid = fin[Math.floor(fin.length / 2)];
      const ok = hi.map((y, i) => Number.isFinite(y) && Math.abs(y - mid) < 0.35 && wm[i] < 0.95 && wm[i] > -0.35);
      for (const [a, b, i, j] of runsOf(ok, 0.2, step, 2.5)) {
        const yr = Math.min(...hi.slice(i, j + 1)) - 0.12, wb = Math.max(0, ...wm.slice(i, j + 1)) + 0.03, d = Math.max(0.55, Math.min(1.55 - wb, 0.8 + 0.3 * r(11)));
        if (process.env.CHINA_LOG) { const p = cAt(F, (a + b) / 2, yr, 0); console.log("eave", (p[0] + ORIGIN[0]).toFixed(1), p[1].toFixed(1), (p[2] + ORIGIN[2]).toFixed(1), "n", F.n.map((v) => v.toFixed(2)).join(" "), "L", (b - a).toFixed(1)); }
        eave(out, F, a - 0.1, b + 0.1, yr, wb, d, (0.42 + 0.1 * r(12)) * d, 0.22 + 0.15 * r(13), glaze, under, rafter, fine, true);
        chinaStats.eaves++;
      }
    }
    // over the shops: under the lowest windows above them, where nothing stands out more than 20 cm round the eave and the wall is there
    let shopEave = false;
    const s1 = floors.find((f) => f[0].sill > gF + 3.4)?.[0].sill;
    if (wantShop && s1 !== undefined) {
      const yr = s1 - 0.42, d = 0.65 + 0.25 * r(14), drop = 0.42 * d;
      if (yr - drop - 0.08 >= gF + 2.7) {
        const ok: boolean[] = [], wbs: number[] = [];
        for (let i = 0; i < n; i++) {
          const u = uAt(i), h = pr.hit(u, yr + 0.05);
          let good = !!h && h.w > -0.35 && h.w < 0.2, wb = 0;
          for (let y = yr - drop - 0.12; good && y <= yr + 0.13; y += 0.08) { if (pr.face(u, y, 0.2, 1.4, () => true) !== null) good = false; else wb = Math.max(wb, pr.face(u, y, -0.1, 0.2, () => true) ?? 0); }
          ok.push(good); wbs.push(wb);
        }
        for (const [a, b, i, j] of runsOf(ok, 0.2, step, 2)) {
          eave(out, F, a - 0.05, b + 0.05, yr, Math.max(...wbs.slice(i, j + 1)) + 0.02, d, drop, 0.15 + 0.1 * r(15), glaze, under, rafter, fine, false);
          chinaStats.shopEaves++; shopEave = true;
        }
      }
    }
    // balconies: on every floor over the shops, on the first, or before the middle windows of each
    if (pattern) {
      const ups = floors.filter((f) => f[0].sill > gF + 3.4).slice(shopEave ? 1 : 0, 7);
      for (const f of pattern === "one" ? ups.slice(0, 1) : ups) {
        const ws = pattern === "mid" ? [...f].sort((p, q) => Math.abs(p.u - F.L / 2) - Math.abs(q.u - F.L / 2)).slice(0, 2) : f;
        const u0 = Math.max(0.15, Math.min(...ws.map((q) => q.u - q.half)) - 0.35), u1 = Math.min(F.L - 0.15, Math.max(...ws.map((q) => q.u + q.half)) + 0.35);
        if (u1 - u0 < 1.6) continue;
        const ys = Math.min(...f.map((q) => q.sill)) - 0.84, D = 0.72 + 0.22 * r(16);
        let good = true;
        for (let u = u0; good && u <= u1 + 1e-6; u += 0.2) {
          const h = pr.hit(u, ys + 0.5);
          if (!h || h.w < -0.6 || h.w > 0.15) good = false;
          for (let y = ys - 0.1; good && y <= ys + 1.1; y += 0.15) if (pr.face(u, y, 0.15, 1.2, () => true) !== null) good = false;
        }
        if (good && ESCAPES.some((e) => [e.a, e.b].some((p) => { const dx = p[0] - F.a[0], dz = p[1] - F.a[1], u = dx * F.t[0] + dz * F.t[1]; return Math.abs(dx * F.n[0] + dz * F.n[1]) < 1 && u > u0 - 2 && u < u1 + 2; }))) good = false;
        if (good) { balcony(out, F, u0, u1, ys, D, kind, rail, slab, fine); for (const q of f) if (q.u > u0 && q.u < u1) { const rc = recs.get(q); if (rc) rc.balcony = { floorTop: r3(ys), depth: r3(D), railTop: r3(ys + 0.98) }; } }
        if (good && process.env.CHINA_LOG) { const p = cAt(F, (u0 + u1) / 2, ys, 0); console.log("balcony", (p[0] + ORIGIN[0]).toFixed(1), p[1].toFixed(1), (p[2] + ORIGIN[2]).toFixed(1), "n", F.n.map((v) => v.toFixed(2)).join(" ")); }
      }
    }
    // hooks for lanterns on Grant, about every 7 m, on bare wall between 5.6 and 7.4 m over the pavement
    if (F.street === "Grant Avenue") {
      const ph = new Probe(out, f0, out.idx.n / 3, F.a, F.t, F.n, F.L, gF + 4, gF + 9);
      for (let u = 1.2 + 2 * r(17); u < F.L - 1.2; u += 7) {
        for (let y = gF + 5.6; y <= gF + 7.4; y += 0.3) {
          const h = ph.hit(u, y);
          if (!h || h.w < -0.03 || h.w > 0.25) continue;
          if (![-0.25, 0.25, 0].every((du) => [-0.2, 0.2].every((dy) => { const g = ph.hit(u + du, y + dy); return g && Math.abs(g.w - h.w) < 0.04; }))) continue;
          if (ph.face(u, y + 0.5, h.w + 0.2, 1.2, () => true) !== null) continue;
          lanternHook(out, F, u, y, h.w);
          const p = cAt(F, u, y, h.w + 0.13);
          HOOKS.push({ x: r3(p[0]), y: r3(p[1]), z: r3(p[2]), n: [r3(F.n[0]), r3(F.n[1])], street: F.street, house: houseNow });
          break;
        }
      }
    }
  }
}

/** The Chinese characters (houses_glyphs_cjk.py): three fonts of the traditional characters. */
let CJK_FONTS: Record<string, Font> | null = null;
const cjk = () => (CJK_FONTS ??= JSON.parse(readFileSync(join(TEX, "glyphs_cjk.json"), "utf8")) as Record<string, Font>);
/** Invented names of Chinatown's shops: a lucky beginning and a trade, in Chinese and as the English on the sign has it. */
const CHINA_HEAD: [string, string][] = [["金鳳", "KAM FUNG"], ["鳳凰", "PHOENIX"], ["福星", "FOOK SING"], ["永發", "WING FAT"], ["大華", "TAI WAH"], ["新興", "SUN HING"], ["東方", "ORIENTAL"],
  ["天和", "TIN WO"], ["萬興", "MAN HING"], ["和記", "WO KEE"], ["同昌", "TUNG CHONG"], ["廣合", "KWONG HOP"], ["南美", "NAM MEI"], ["隆遠", "LUNG YUEN"], ["長城", "GREAT WALL"],
  ["太平", "TAI PING"], ["泰安", "TAI ON"], ["德好", "TAK HO"], ["寶珍", "PO CHUN"], ["彩雲", "CHOI WAN"], ["海港", "HOI KONG"], ["百年", "CENTURY"], ["光明", "KWONG MING"],
  ["順豐", "SHUN FUNG"], ["榮昇", "WING SING"], ["祥瑞", "CHEUNG SUI"], ["喜樂", "HEI LOK"], ["壽康", "SAU HONG"], ["吉慶", "KAT HING"], ["華僑", "OVERSEAS"], ["茂源", "MAU YUEN"], ["好彩", "HO CHOI"]];
const CHINA_TRADE: [string, string][] = [["茶樓", "TEA HOUSE"], ["酒家", "RESTAURANT"], ["餐廳", "CAFE"], ["麵家", "NOODLES"], ["燒臘", "BBQ"], ["藥材", "HERBS"], ["參茸", "GINSENG"],
  ["珠寶", "JEWELRY"], ["禮品", "GIFTS"], ["餅家", "BAKERY"], ["洗衣", "LAUNDRY"], ["書局", "BOOKS"], ["雜貨", "GROCERY"], ["果菜", "PRODUCE"], ["魚肉", "MEAT & FISH"], ["古玩", "ANTIQUES"],
  ["傢俬", "FURNITURE"], ["旅店", "HOTEL"], ["會館", "ASSOCIATION"], ["理髮", "BARBER"], ["電器", "ELECTRIC"], ["花莊", "FLOWERS"], ["點心", "DIM SUM"], ["冰室", "CAFE"], ["鐘錶", "WATCHES"],
  ["眼鏡", "OPTICAL"], ["時裝", "FASHION"], ["報館", "NEWS"], ["粥麵", "CONGEE"], ["商行", "TRADING"], ["醫館", "CLINIC"]];
function chinaName(q1: number, q2: number, q3: number): [string, string] {
  const g = cjk()["NotoSansHK-Bold"].g, has = (s: string) => [...s].every((c) => g[c]?.c.length);
  const heads = CHINA_HEAD.filter((h) => has(h[0])), trades = CHINA_TRADE.filter((t) => has(t[0]));
  const h = heads[Math.floor(q1 * heads.length)], t = trades[Math.floor(q2 * trades.length)], co = q3 < 0.3 && has("公司");
  return [h[0] + t[0] + (co ? "公司" : ""), `${h[1]} ${t[1]}${co ? " CO." : ""}`];
}
/** The letters of a board in Chinatown, w x h centred on 0, 0: a Chinese name, and where the board is 30 cm high or more its English under it in font Fe. */
function chinaBoard(seed: number, Fe: Font, w: number, h: number, H: number, tol: number) {
  const fonts = Object.keys(cjk()).sort(), Fz = cjk()[fonts[Math.floor(fh(seed * 1.3) * fonts.length)]], [zh, en] = chinaName(fh(seed * 2.1), fh(seed * 3.7), fh(seed * 5.3));
  if (H < 0.3) return setText(Fz, zh, w, h, tol * 0.7);
  const za = setText(Fz, zh, w, h * 0.6, tol * 0.7), ea = setText(Fe, en, w * 0.9, h * 0.24, tol);
  for (const c of za.contours) for (let i = 1; i < c.c.length; i += 2) c.c[i] += h * 0.2;
  for (const c of ea.contours) { for (let i = 1; i < c.c.length; i += 2) c.c[i] -= h * 0.36; c.g = (c.g ?? 0) + 1000; }
  return { shapes: [...za.shapes, ...ea.shapes], contours: [...za.contours, ...ea.contours] };
}
/** A character at size metres (its box's larger side), centred on its box. */
function cjkChar(F: Font, ch: string, size: number, tol: number) {
  const g = F.g[ch], shapes: number[][][] = [], contours: Contour[] = [];
  if (!g?.c.length) return { shapes, contours };
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const c of g.c) for (let i = 0; i < c.length; i += 2) { x0 = Math.min(x0, c[i]); x1 = Math.max(x1, c[i]); y0 = Math.min(y0, c[i + 1]); y1 = Math.max(y1, c[i + 1]); }
  const k = size / Math.max(x1 - x0, y1 - y0, 1e-6), mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  classify(g.c.map((c) => simplify(c.map((v, i) => (i % 2 ? (v - my) * k : (v - mx) * k)), tol)), shapes, contours);
  return { shapes, contours };
}
/** Shapes (an outline and its holes) laid flat by map, facing nn. */
function paintShapes(o: Mesh, shapes: number[][][], map: (x: number, y: number) => number[], nn: number[], col: number[], m: number) {
  for (const sh of shapes) {
    const fl = sh.flat(), holes: number[] = [];
    let kk = 0;
    for (let q = 0; q < sh.length - 1; q++) { kk += sh[q].length / 2; holes.push(kk); }
    const tt = earcut(fl, holes, 2), v = o.verts;
    for (let q = 0; q < fl.length; q += 2) o.vert(map(fl[q], fl[q + 1]), nn, fl[q], fl[q + 1], col, 0);
    for (let q = 0; q < tt.length; q += 3) o.tri(v + tt[q], v + tt[q + 1], v + tt[q + 2], m);
  }
}

/** Chinatown's vertical signs on house hid's fronts: one over each of up to two shops (or along the front), where bladeRoom finds room, 3.5 m from any other blade sign. */
function chinaSigns(out: Mesh, foot: Foot, seen: Shops, hid: number, fine: boolean) {
  const fronts = frontsOf(foot, 2.5);
  if (!fronts.length) return;
  const r0 = (q: number) => fh(hid * 0.917 + q * 3.31), want = Math.min(3, seen.length + (r0(1) < 0.5 ? 1 : 0));
  if (!want) return;
  const spots: { E: number[]; n: number[]; t: number[]; part: number; score: number }[] = [];
  for (const F of fronts) {
    const us = seen.filter((q) => Math.abs((q.x - F.a[0]) * F.n[0] + (q.z - F.a[1]) * F.n[1]) < 0.8);
    const at = us.flatMap((q) => { const s0 = (q.x - F.a[0]) * F.t[0] + (q.z - F.a[1]) * F.t[1]; return [s0 + q.wide / 2 - 0.3, s0 - q.wide / 2 + 0.3]; });
    for (const u of at) if (u > 0.6 && u < F.L - 0.6) spots.push({ E: [F.a[0] + F.t[0] * u, F.a[1] + F.t[1] * u], n: F.n, t: F.t, part: F.part, score: 2 + (F.alley ? 0 : 0.5) });
    for (let u = 0.8; u < F.L - 0.6; u += 2.5) spots.push({ E: [F.a[0] + F.t[0] * u, F.a[1] + F.t[1] * u], n: F.n, t: F.t, part: F.part, score: 1 + (F.alley ? 0 : 0.5) });
  }
  spots.sort((p, q) => q.score - p.score + (fh(p.E[0] * 3.1 + p.E[1]) - fh(q.E[0] * 3.1 + q.E[1])) * 0.9);
  const nT = out.idx.n / 3;
  let placed = 0;
  for (const sp of spots) {
    if (placed >= want) break;
    for (const du of [0, 0.6, -0.6, 1.2, -1.2]) {
      const E = [sp.E[0] + sp.t[0] * du, sp.E[1] + sp.t[1] * du];
      if (du && !foot.inside(E[0] - sp.n[0] * 0.15, E[1] - sp.n[1] * 0.15)) continue;
      if (blades.some((b) => Math.hypot(b.x - E[0], b.z - E[1]) < 3)) continue;
      if (byEscape(E)) { bladeEscapes++; continue; }
      const r = (q: number) => fh(hid * 1.7 + q * 5.9 + E[0] * 0.13);
      const S = 0.28, Pw = 0.7 + 0.35 * r(1), T = 0.14 + 0.06 * r(2), Hwant = 2.4 + 2 * r(3);
      const g = paveAt([E[0] + sp.n[0], 0, E[1] + sp.n[1]], foot.ys[sp.part][0]), top = foot.ys[sp.part][1];
      const Y0 = g + 3.2, Y1 = Math.min(top - 0.3, g + 3.4 + Hwant + 3);
      if (Y1 - Y0 < 2.2) continue;
      const room = bladeRoom(out, nT, E, sp.n, sp.t, S, Pw, T, Y0, Y1, g + 7.5, Hwant, 1.9);
      if (!room) continue;
      blades.push({ x: E[0], z: E[1], word: chinaBlade(sp, E, S, Pw, T, room[0], room[1], hid * 5 + placed, fine) });
      placed++; chinaStats.signs++;
      break;
    }
  }
}

/** Body and characters of Chinatown's signs: red and gold, black and gold, white and red, jade and white, gold and red, white and black, blue and white. */
const CHINA_SIGN = [[[0.4, 0.02, 0.015], [0.62, 0.42, 0.08]], [[0.02, 0.02, 0.02], [0.62, 0.42, 0.08]], [[0.72, 0.7, 0.65], [0.42, 0.02, 0.015]], [[0.03, 0.22, 0.12], [0.75, 0.73, 0.68]],
  [[0.62, 0.42, 0.08], [0.42, 0.02, 0.015]], [[0.72, 0.7, 0.65], [0.02, 0.02, 0.02]], [[0.04, 0.1, 0.3], [0.75, 0.73, 0.68]]];
/** One vertical sign at wall point E: a painted box, a frame round each face, the name in Chinese down it and in English up its outer edge, now and then neon round it. */
function chinaBlade(sp: { n: number[]; t: number[] }, E: number[], S: number, Pw: number, T: number, yb: number, yt: number, seed: number, fine: boolean) {
  const o = bladeOut, t0 = o.idx.n / 3, r = (q: number) => fh(seed * 0.537 + q * 2.93);
  const W = (a: number, b: number, c: number) => [E[0] + sp.t[0] * a + sp.n[0] * c, b, E[1] + sp.t[1] * a + sp.n[1] * c];
  const Wn = (a: number, b: number, c: number) => [sp.t[0] * a + sp.n[0] * c, b, sp.t[1] * a + sp.n[1] * c];
  const pair = CHINA_SIGN[Math.floor(r(1) * CHINA_SIGN.length)], body = col8(pair[0]), ink = col8(pair[1]), m = SM.paint();
  const inkM = pair[1][0] > 0.5 && pair[1][2] < 0.2 && r(2) < 0.5 ? SM.gold() : m;
  const c0 = S, c1 = S + Pw, h = T / 2;
  for (const s of [-1, 1]) o.quad([W(s * h, yb, c0), W(s * h, yb, c1), W(s * h, yt, c1), W(s * h, yt, c0)], Wn(s, 0, 0), [0, 0, 1, 0, 1, 1, 0, 1], body, 0, m);
  o.quad([W(-h, yb, c0), W(h, yb, c0), W(h, yb, c1), W(-h, yb, c1)], Wn(0, -1, 0), [0, 0, 1, 0, 1, 1, 0, 1], body, 0, m);
  o.quad([W(-h, yt, c0), W(h, yt, c0), W(h, yt, c1), W(-h, yt, c1)], Wn(0, 1, 0), [0, 0, 1, 0, 1, 1, 0, 1], body, 0, m);
  o.quad([W(-h, yb, c0), W(h, yb, c0), W(h, yt, c0), W(-h, yt, c0)], Wn(0, 0, -1), [0, 0, 1, 0, 1, 1, 0, 1], body, 0, m);
  o.quad([W(-h, yb, c1), W(h, yb, c1), W(h, yt, c1), W(-h, yt, c1)], Wn(0, 0, 1), [0, 0, 1, 0, 1, 1, 0, 1], body, 0, m);
  // a frame 4 cm in, 2.5 cm wide, on both faces
  const fr = (s: number, a0: number, b0: number, a1: number, b1: number) => o.quad([W(s * (h + 0.002), b0, a0), W(s * (h + 0.002), b0, a1), W(s * (h + 0.002), b1, a1), W(s * (h + 0.002), b1, a0)], Wn(s, 0, 0), [0, 0, 1, 0, 1, 1, 0, 1], ink, 0, inkM);
  for (const s of [-1, 1]) { fr(s, c0 + 0.04, yb + 0.04, c1 - 0.04, yb + 0.065); fr(s, c0 + 0.04, yt - 0.065, c1 - 0.04, yt - 0.04); fr(s, c0 + 0.04, yb + 0.065, c0 + 0.065, yt - 0.065); fr(s, c1 - 0.065, yb + 0.065, c1 - 0.04, yt - 0.065); }
  // the name
  const fonts = Object.keys(cjk()).sort(), F = cjk()[fonts[Math.floor(r(3) * fonts.length)]], taken = new Set(blades.filter((q) => Math.hypot(q.x - E[0], q.z - E[1]) < 60).map((q) => q.word));
  let [zh, en] = chinaName(r(4), r(5), r(6));
  for (let q = 1; taken.has(zh) && q < 6; q++) [zh, en] = chinaName(fh(r(4) + q * 0.37), r(5), r(6));
  const ew = Pw >= 0.8 && r(7) < 0.8 ? 0.2 : 0, cw = Pw - ew, chars = [...zh], mg = 0.12, tol = fine ? 0.003 : 0.006;
  const pitch = (yt - yb - 2 * mg) / chars.length, size = Math.min(pitch * 0.84, cw - 0.16), cMid = c0 + cw / 2 + (ew ? 0.02 : 0);
  for (const s of [-1, 1]) {
    const rc = s * (sp.t[0] * sp.n[1] - sp.t[1] * sp.n[0]) >= 0 ? 1 : -1, nn = Wn(s, 0, 0), a = s * (h + 0.003);
    chars.forEach((ch, i) => { const bc = yt - mg - (i + 0.5) * pitch; paintShapes(o, cjkChar(F, ch, size, tol).shapes, (x, y) => W(a, bc + y, cMid + rc * x), nn, ink, inkM); });
    if (ew) {
      // English up the outer edge, reading upwards: the letters' up is the reader's left
      const Fe = glyphs()[["BebasNeue-Regular.ttf", "Anton-Regular.ttf", "Staatliches-Regular.ttf", "Poppins-SemiBold.ttf"][Math.floor(r(8) * 4)]], cE = c1 - 0.04 - ew / 2;
      paintShapes(o, setText(Fe, en, yt - yb - 2 * mg, ew * 0.55, tol).shapes, (x, y) => W(a, (yb + yt) / 2 + x, cE - rc * y), nn, ink, inkM);
      fr(s, c1 - 0.04 - ew - 0.012, yb + 0.065, c1 - 0.04 - ew, yt - 0.065);
    }
  }
  // neon round the edge of both faces on some
  if (r(9) < 0.4) {
    const tone = [0, 6, 3, 1, 2][Math.floor(r(10) * 5)], rim = [c0 + 0.07, yb + 0.07, c1 - 0.07, yb + 0.07, c1 - 0.07, yt - 0.07, c0 + 0.07, yt - 0.07], len = 2 * (Pw - 0.14 + yt - yb - 0.14);
    for (const s of [-1, 1]) { bladeTube(rim, s * (h + 0.03), 0.0075, SM.neon(tone), W, sp); neonLights([rim], len, (a, b) => W(s * (h + 0.03), b, a), tone, 0.015, true); }
  }
  // arms from the wall at the top and the foot
  for (const y of [yb + 0.22, yt - 0.22]) for (const a of [-h + 0.02, h - 0.02]) fbox(o, W(a, y, S / 2 + 0.01), [sp.t[0], 0, sp.t[1]], [0, 1, 0], [sp.n[0], 0, sp.n[1]], 0.008, 0.025, S / 2 + 0.01, [40, 38, 36, 255], M.metal());
  bladeTris += o.idx.n / 3 - t0;
  return zh;
}

// ------------------------------------------------------------------------------------------------ trades: their light, and what laundromats, bars, bookshops and gyms have built in

/** A gym on a floor over the shops: the trade after the eleven kinds of shop (SHOP_KIND_NAMES). */
const GYM = 11;
type Fixture = "panel" | "tube" | "pendant" | "globe" | "track";
/**
 * Light by trade (SHOP_KIND_NAMES, then GYM): colour temperature from..to, hours (h: four numbers 0..1 of the room), light against a plain shop's panels, and what hangs in the
 * ceiling. Laundromats and corner stores burn cold and bright under tubes, some all night; bars warm and dim under pendants till past midnight; cafes and restaurants under
 * pendants; bookshops warm under globes; galleries and clothes under spots on a track; gyms cold under tubes from half past five in the morning.
 */
const TRADE_LIGHT: { k: [number, number]; when: (h: number[]) => [number, number]; gain: number; fix: Fixture }[] = [
  { k: [3500, 4000], when: (h) => [9 + h[2], 18.5 + 2 * h[3]], gain: 1, fix: "panel" },
  { k: [3000, 3500], when: (h) => [10 + h[2], 19 + 2 * h[3]], gain: 1.1, fix: "track" },
  { k: [2700, 3000], when: (h) => [6.5 + h[2], 16 + 4 * h[3]], gain: 0.85, fix: "pendant" },
  { k: [2400, 2800], when: (h) => [11 + 0.5 * h[2], 22 + 1.5 * h[3]], gain: 0.6, fix: "pendant" },
  { k: [4500, 5500], when: (h) => (h[2] < 0.2 ? [0, 0] : [6 + h[3], 22.5 + h[2]]), gain: 1.5, fix: "tube" },
  { k: [4000, 4500], when: (h) => [9 + h[2], 19 + 1.5 * h[3]], gain: 1.2, fix: "tube" },
  { k: [3000, 3500], when: (h) => [11, 18 + 1.5 * h[3]], gain: 1, fix: "track" },
  { k: [4500, 6000], when: (h) => (h[2] < 0.3 ? [0, 0] : [7 + h[3], 23 + 0.9 * h[2]]), gain: 1.5, fix: "tube" },
  { k: [2200, 2500], when: (h) => [15 + 2 * h[2], 1.5 + 0.5 * h[3]], gain: 0.35, fix: "pendant" },
  { k: [2700, 3000], when: (h) => [10 + h[2], 20.5 + 1.5 * h[3]], gain: 0.9, fix: "globe" },
  { k: [3500, 3500], when: () => [0, 0], gain: 0, fix: "panel" },
  { k: [5000, 5700], when: (h) => [5.5, 22 + h[3]], gain: 1.4, fix: "tube" },
];
/** A room's light by its trade: colour temperature, hours (from, to; and packed as the x of timed vertices), gain, fixture, and the room's four numbers. */
function tradeLit(trade: number, key: number) {
  const T = TRADE_LIGHT[trade] ?? TRADE_LIGHT[0], h = [fh(key), fh(key * 1.37 + 5.1), fh(key * 0.71 + 9.3), fh(key * 2.3 + 1.7)], r2 = (v: number) => Math.round(v * 100) / 100;
  const kel = Math.round((T.k[0] + (T.k[1] - T.k[0]) * h[1]) / 100) * 100, when = T.when(h).map(r2) as [number, number];
  return { kelvin: kel, when, hours: (Math.round(when[0] * 100) | (Math.round(when[1] * 100) << 16)) >>> 0, gain: T.gain, fix: T.fix, h };
}
/** What shines in a trade's room, by colour temperature (in steps of 250 K) and luminance (cd/m2); lit: its light stands in `lights` (a lamp's diffuser), else it only glows. */
function glowMat(what: string, K: number, cd: number, lit = true) {
  const q = Math.round(K / 250) * 250, c = kelvinRgb(q), l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  return mat(`${what} ${q}`, { family: "pbr", flags: lit ? ["lit", "nocast", "timed"] : ["nocast", "timed"], base: [0.8, 0.8, 0.8], rough: 0.4, metal: 0, emit: c.map((v) => Math.round((v / l) * cd)) });
}
/** A screen or a little display glowing in a colour (linear, brightest 1) at so many cd/m2, in the room's hours. */
const screenMat = (what: string, c: number[], cd: number) => mat(what, { family: "pbr", flags: ["nocast", "timed"], base: [0.02, 0.02, 0.02], rough: 0.15, metal: 0, emit: c.map((v) => Math.round(v * cd * 10) / 10) });
const coat = (c: number) => [0, c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const TM = {
  bottle: () => mat("bottle glass", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.06, metal: 0, p: coat(0.9) }),
  mirror: () => mat("mirror", { family: "pbr", base: [0.8, 0.8, 0.78], rough: 0.02, metal: 1 }),
  shelfGlass: () => mat("shelf glass", { family: "pbr", base: [0.5, 0.58, 0.54], rough: 0.05, metal: 0, p: coat(0.8) }),
  vinyl: () => mat("booth vinyl", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.42, metal: 0, p: coat(0.25) }),
  drum: () => mat("drum glass", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.04, metal: 0, p: coat(1) }),
  books: () => mat("book spines", { family: "pbr", color: bookPic(), base: [0.85, 0.85, 0.85], rough: 0.75, metal: 0 }),
  rubber: () => mat("gym rubber", { family: "pbr", color: pic("in_terrazzo_c.webp"), detail: pic("in_terrazzo_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 0.5 }),
  plastic: () => mat("machine plastic", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.5, metal: 0 }),
  black: () => mat("black steel", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.45, metal: 0.7 }),
};
/** Spines of books on a shelf, 2.4 m across and 0.3 m up (1024 by 128, sRGB): cloth, paper and leather in many colours, widths and heights, bands, labels and titles; the dark case above. */
function bookPic() {
  return madePic("book_spines.png", () => {
    const W = 1024, H = 128, px = new Uint8Array(W * H * 4), back = [30, 24, 20];
    for (let i = 0; i < W * H; i++) px.set([back[0], back[1], back[2], 255], i * 4);
    const PAL = [[120, 30, 28], [28, 38, 72], [30, 62, 40], [170, 120, 40], [220, 210, 180], [25, 25, 25], [225, 222, 210], [200, 90, 30], [30, 100, 105], [95, 60, 35], [120, 118, 112], [90, 25, 40], [110, 150, 180], [210, 180, 60], [60, 40, 80], [180, 60, 70], [235, 232, 222], [48, 52, 58]];
    let x = 0, q = 0;
    while (x < W) {
      q++;
      const r = (k: number) => fh(q * 13.37 + k * 0.731 + 0.5);
      if (r(2) < 0.025) { x += 4 + Math.floor(r(3) * 18); continue; }
      const w = 6 + Math.floor(r(1) ** 1.5 * 16), h = Math.floor(H * (0.6 + 0.38 * r(4))), c = PAL[Math.floor(r(5) * PAL.length)], band = r(6) < 0.45, label = r(7) < 0.35, gold = r(8) < 0.5;
      const lc = r(9) < 0.5 ? [228, 222, 200] : [22, 20, 18], ink = gold ? [190, 150, 70] : c[0] + c[1] + c[2] > 400 ? [30, 28, 26] : [215, 210, 196];
      for (let i = 0; i < w && x + i < W; i++) {
        const sh = 0.7 + 0.3 * Math.sin(((i + 0.5) / w) * Math.PI);
        for (let y = H - h; y < H; y++) {
          const f = (y - (H - h)) / h;
          let col = c;
          if (band && (Math.abs(f - 0.07) < 0.012 || Math.abs(f - 0.91) < 0.012)) col = gold ? [190, 150, 70] : [228, 222, 206];
          else if (label && f > 0.3 && f < 0.52 && i > 1 && i < w - 2) col = lc;
          else if (w > 8 && f > 0.16 && f < 0.72 && Math.abs(i - (w - 1) / 2) < 1 && fh(q * 3.1 + y * 0.37) < 0.62) col = ink;
          const dust = 0.93 + 0.07 * fh(x * 7.1 + i * 3.3 + y * 0.913);
          px.set([...col.map((v) => Math.round(Math.min(255, v * sh * dust))), 255], (y * W + x + i) * 4);
        }
      }
      x += w + (r(10) < 0.15 ? 1 : 0);
    }
    return png(W, H, px);
  });
}
type RoomP = (a: number, y: number, w: number) => number[];
/**
 * A frame along a wall of a room (P: a across, y up, w outwards; t along a and n outwards as 3-vectors): from (a, w) on the floor, s along e and d out of the wall along f, both
 * given as (a, w). box: from s0 to s1, y0 to y1, d0 (at the wall) to d1, uv in metres; skip any of t(op) u(nder) o(ut, the face at d1) w(all side) s (the s0 end) e (the s1 end).
 */
function wallFrame(out: Mesh, P: RoomP, t: number[], n: number[], a: number, w: number, e: number[], f: number[]) {
  const W3 = (v: number[]) => [t[0] * v[0] + n[0] * v[1], 0, t[2] * v[0] + n[2] * v[1]], E = W3(e), F = W3(f);
  const Q = (s: number, y: number, d: number) => P(a + e[0] * s + f[0] * d, y, w + e[1] * s + f[1] * d);
  const box = (s0: number, s1: number, y0: number, y1: number, d0: number, d1: number, col: number[], m: number, skip = "", x = 0) => {
    const S = s1 - s0, Y = y1 - y0, D = d1 - d0, q = (cs: number[][], nrm: number[], u: number, v: number) => out.quad(cs.map((c) => Q(c[0], c[1], c[2])), nrm, [0, 0, u, 0, u, v, 0, v], col, x, m);
    if (!skip.includes("t")) q([[s0, y1, d0], [s1, y1, d0], [s1, y1, d1], [s0, y1, d1]], [0, 1, 0], S, D);
    if (!skip.includes("u")) q([[s0, y0, d0], [s1, y0, d0], [s1, y0, d1], [s0, y0, d1]], [0, -1, 0], S, D);
    if (!skip.includes("o")) q([[s0, y0, d1], [s1, y0, d1], [s1, y1, d1], [s0, y1, d1]], F, S, Y);
    if (!skip.includes("w")) q([[s0, y0, d0], [s1, y0, d0], [s1, y1, d0], [s0, y1, d0]], F.map((v) => -v), S, Y);
    if (!skip.includes("s")) q([[s0, y0, d0], [s0, y0, d1], [s0, y1, d1], [s0, y1, d0]], E.map((v) => -v), D, Y);
    if (!skip.includes("e")) q([[s1, y0, d0], [s1, y0, d1], [s1, y1, d1], [s1, y1, d0]], E, D, Y);
  };
  return { Q, E, F, box };
}
/** A round thing on a face: a disc of radius r at c in the plane of e1, e2 facing nrm, or with r0 > 0 a ring from r0 to r. */
function roundel(out: Mesh, c: number[], e1: number[], e2: number[], nrm: number[], r: number, r0: number, seg: number, col: number[], m: number, x = 0) {
  const p = (i: number, rr: number) => { const a = (i / seg) * Math.PI * 2; return at3(c, e1, Math.cos(a) * rr, e2, Math.sin(a) * rr); };
  if (r0 > 0) { for (let i = 0; i < seg; i++) out.quad([p(i, r0), p(i, r), p(i + 1, r), p(i + 1, r0)], nrm, [0, 0, 1, 0, 1, 1, 0, 1], col, x, m); return; }
  const v0 = out.verts;
  out.vert(c, nrm, 0.5, 0.5, col, x);
  for (let i = 0; i <= seg; i++) { const a = (i / seg) * Math.PI * 2; out.vert(p(i, r), nrm, 0.5 + Math.cos(a) / 2, 0.5 + Math.sin(a) / 2, col, x); }
  for (let i = 0; i < seg; i++) faceTri(out, v0, v0 + 1 + i, v0 + 2 + i, m);
}
/** An upright prism of seg sides (a bottle, its neck, a bag): the middle of its foot c, radius r, height h, with its top. */
function prism(out: Mesh, c: number[], r: number, h: number, seg: number, col: number[], m: number, x = 0, top = true) {
  const p = (a: number, y: number) => [c[0] + Math.cos(a) * r, c[1] + y, c[2] + Math.sin(a) * r];
  for (let i = 0; i < seg; i++) {
    const a0 = (i / seg) * Math.PI * 2, a1 = ((i + 1) / seg) * Math.PI * 2, am = (a0 + a1) / 2;
    out.quad([p(a0, 0), p(a1, 0), p(a1, h), p(a0, h)], [Math.cos(am), 0, Math.sin(am)], [0, 0, 1, 0, 1, 1, 0, 1], col, x, m);
  }
  if (top) roundel(out, [c[0], c[1] + h, c[2]], [1, 0, 0], [0, 0, 1], [0, 1, 0], r, 0, seg, col, m, x);
}
/** A bar from p0 to p1 (a rail, a stile, a cord, a post), hw across and hh up its side. */
function beam(out: Mesh, p0: number[], p1: number[], hw: number, hh: number, col: number[], m: number) {
  const d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], L = Math.hypot(d[0], d[1], d[2]);
  if (L < 1e-4) return;
  const e = d.map((v) => v / L), s0 = cross3(e, [0, 1, 0]), side = Math.hypot(s0[0], s0[1], s0[2]) < 1e-3 ? [1, 0, 0] : unit3(s0), up = cross3(side, e);
  fbox(out, p0.map((v, k) => v + d[k] / 2), e, up, side, L / 2, hh, hw, col, m);
}
const tradeStats = { gymAt: [] as number[][], washers: 0, dryers: 0, backBars: 0, bottles: 0, booths: 0, rails: 0, bookcases: 0, ladders: 0, tables: 0, tvs: 0, gyms: 0, treadmills: 0, bikes: 0, racks: 0, bags: 0, fixtures: {} as Record<string, number>, tris: 0 };
/**
 * The fixture of a trade's ceiling at (a, w) of a room under its ceiling y1 (floor y0), in its hours: a ceiling panel; a tray of two fluorescent tubes running front to back
 * behind a diffuser; a pendant (an enamel shade on a cord, the bulb glowing inside, its foot 2.3 m over the floor or higher); a milk-glass schoolhouse globe on a stem; a
 * spot on a track turned to the nearer side wall. Returns its lumens and the height its light hangs at.
 */
function fixtureAt(out: Mesh, P: RoomP, t: number[], n3: number[], fix: Fixture, a: number, w: number, a0: number, a1: number, y0: number, y1: number, K: number, hours: number, hq: number, tone: number) {
  const dn = [0, -1, 0], up = [0, 1, 0], c = P(a, 0, w), T3 = [t[0], 0, t[2]], N3 = [n3[0], 0, n3[2]];
  tradeStats.fixtures[fix] = (tradeStats.fixtures[fix] ?? 0) + 1;
  if (fix === "panel") {
    const s = 0.3;
    out.quad([P(a - s, y1 - 0.01, w - s), P(a + s, y1 - 0.01, w - s), P(a + s, y1 - 0.01, w + s), P(a - s, y1 - 0.01, w + s)], dn, [0, 0, 1, 0, 1, 1, 0, 1], [255, 255, 255, 255], hours, glowMat("ceiling panel", K, 2500));
    return { lm: 2600 + 1200 * hq, y: y1 - 0.015 };
  }
  if (fix === "tube") {
    fbox(out, [c[0], y1 - 0.035, c[2]], T3, up, N3, 0.085, 0.035, 0.62, [232, 232, 228, 255], IM.paint(), 1 << 3);
    out.quad([P(a - 0.07, y1 - 0.072, w - 0.6), P(a + 0.07, y1 - 0.072, w - 0.6), P(a + 0.07, y1 - 0.072, w + 0.6), P(a - 0.07, y1 - 0.072, w + 0.6)], dn, [0, 0, 1, 0, 1, 1, 0, 1], [255, 255, 255, 255], hours, glowMat("tube diffuser", K, 4500));
    return { lm: 3000 + 800 * hq, y: y1 - 0.08 };
  }
  if (fix === "pendant") {
    const yb = Math.max(y0 + 2.3, y1 - 0.9), yt = yb + 0.19, seg = 10, col = [[16, 40, 26, 255], [14, 14, 14, 255], [150, 80, 40, 255], [200, 196, 186, 255]][tone % 4], m = IM.gloss(), inner = [235, 230, 220, 255];
    beam(out, [c[0], y1, c[2]], [c[0], yt, c[2]], 0.004, 0.004, [20, 20, 20, 255], IM.paint());
    for (let i = 0; i < seg; i++) {
      const p = (k: number, y: number, r: number) => { const an = (k / seg) * Math.PI * 2; return [c[0] + Math.cos(an) * r, y, c[2] + Math.sin(an) * r]; }, am = ((i + 0.5) / seg) * Math.PI * 2, nr = unit3([Math.cos(am), 0.55, Math.sin(am)]);
      const cs = [p(i, yb, 0.17), p(i + 1, yb, 0.17), p(i + 1, yt, 0.06), p(i, yt, 0.06)];
      out.quad(cs, nr, [0, 0, 1, 0, 1, 1, 0, 1], col, 0, m);
      out.quad(cs, nr.map((v) => -v), [0, 0, 1, 0, 1, 1, 0, 1], inner, 0, m);
    }
    roundel(out, [c[0], yt - 0.03, c[2]], T3, N3, dn, 0.055, 0, 8, [255, 255, 255, 255], glowMat("pendant bulb", K, 6000), hours);
    return { lm: 650 + 300 * hq, y: yb };
  }
  if (fix === "globe") {
    const R = 0.14, cy = Math.max(y0 + 2.45, y1 - 0.55), seg = 10, rings = 6, m = glowMat("milk globe", K, 1500), v0 = out.verts;
    beam(out, [c[0], y1, c[2]], [c[0], cy + R + 0.05, c[2]], 0.008, 0.008, [150, 110, 50, 255], IM.brass());
    prism(out, [c[0], cy + R - 0.02, c[2]], 0.06, 0.07, 8, [150, 110, 50, 255], IM.brass());
    for (let j = 0; j <= rings; j++) for (let i = 0; i <= seg; i++) {
      const th = (j / rings) * Math.PI, ph = (i / seg) * Math.PI * 2, d = [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)];
      out.vert([c[0] + d[0] * R, cy + d[1] * R, c[2] + d[2] * R], d, i / seg, j / rings, [255, 255, 255, 255], hours);
    }
    for (let j = 0; j < rings; j++) for (let i = 0; i < seg; i++) { const q = v0 + j * (seg + 1) + i; faceTri(out, q, q + seg + 1, q + seg + 2, m); faceTri(out, q, q + seg + 2, q + 1, m); }
    return { lm: 800 + 300 * hq, y: cy };
  }
  // a spot on a track: a short arm, the can turned 30 degrees towards the nearer side wall, its lens glowing
  const side = a - a0 < a1 - a ? -1 : 1, dir = unit3([T3[0] * side * 0.5, -0.87, T3[2] * side * 0.5]), e1 = unit3(cross3(dir, N3)), hub = [c[0], y1 - 0.12, c[2]];
  beam(out, [c[0], y1 - 0.03, c[2]], hub, 0.008, 0.008, [20, 20, 20, 255], IM.paint());
  fcyl(out, hub, dir, e1, 0.04, 0.13, 8, [24, 24, 24, 255], TM.black());
  roundel(out, at3(hub, dir, 0.132), e1, cross3(dir, e1), dir, 0.032, 0, 8, [255, 255, 255, 255], glowMat("track lens", K, 9000), hours);
  return { lm: 600 + 250 * hq, y: y1 - 0.2 };
}
/** The track a row of spots hangs from, across a room at depth w under the ceiling. */
function trackRail(out: Mesh, P: RoomP, a0: number, a1: number, w: number, y1: number) {
  const p0 = P(a0 + 0.25, y1 - 0.02, w), p1 = P(a1 - 0.25, y1 - 0.02, w);
  beam(out, p0, p1, 0.015, 0.015, [22, 22, 22, 255], TM.black());
}

/** Context of a shop's room for what its trade builds in (shopInside): frame, extent, floor and ceiling, the counter, the back door's span across, the light's hours. */
type FitCtx = {
  out: Mesh; P: RoomP; t: number[]; n: number[]; a0: number; a1: number; w0: number; w1: number; y0: number; y1: number; kind: number; key: number;
  ctr: { right: boolean; a0: number; a1: number; w0: number; w1: number; bb: number } | null; door: number[] | null; fixed: Record<string, unknown>[];
};
/** What ITEMS stands behind a shop's glass reaches this far into the room (its window, its till and what stands farther in): nothing built in stands on the floor before it. */
const ITEMS_DEEP = 3;
/**
 * What a laundromat, a bar and a bookshop have built in, people-sized, so that their trade reads through the glass at night:
 * - laundromat: front loaders on a plinth along one side wall (port doors of chrome and dark glass, a lit display each), dryers two high across the back wall, a television high up;
 * - bar: the counter stands out from the wall where the room is wide enough, a back bar behind it (cabinet, mirror, glass shelves lit from below, bottles), taps on the counter,
 *   high-backed booths with tables along the other wall (or a drink rail where it is narrow), a television over the end of the bar;
 * - bookshop: bookcases on both side walls and the back (to the ceiling with a rolling ladder where it is high), a table of books in the middle where there is room.
 * Only deeper than ITEMS_DEEP behind the glass, beside the counter and clear of the back door. Listed in the room's fixed things for ITEMS.
 */
function tradeFit(c: FitCtx) {
  const { out, P, t, n, a0, a1, w0, w1, y0, y1, kind } = c, tri0 = out.idx.n, r = (q: number) => fh(c.key * 0.4471 + q * 3.17), W = a1 - a0, deep = w0 - ITEMS_DEEP, fine = !PLAIN;
  const tint = (v: number[]) => [...v.map((x) => srgb(Math.min(1, x))), 255], lit = tradeLit(kind, c.key), white = [255, 255, 255, 255];
  const record = (what: string, F: ReturnType<typeof wallFrame>, s0: number, s1: number, d: number, h: number) => {
    const m = F.Q((s0 + s1) / 2, 0, d / 2);
    c.fixed.push({ what, centre: [r3(m[0]), r3(m[2])], along: [r3(F.E[0]), r3(F.E[2])], width: r3(s1 - s0), depth: r3(d), height: r3(h), out: [r3(F.F[0]), r3(F.F[2])] });
  };
  // the side walls as frames, s from the back wall towards the street; the back wall, s across from a0
  const leftF = wallFrame(out, P, t, n, a0, w1, [0, 1], [1, 0]), rightF = wallFrame(out, P, t, n, a1, w1, [0, 1], [-1, 0]), backF = wallFrame(out, P, t, n, a0, w1, [1, 0], [0, 1]);
  const tv = (F: ReturnType<typeof wallFrame>, s: number, y: number) => {
    F.box(s - 0.5, s + 0.5, y - 0.3, y + 0.3, 0.02, 0.07, tint([0.02, 0.02, 0.02]), TM.plastic());
    F.box(s - 0.47, s + 0.47, y - 0.27, y + 0.27, 0.07, 0.072, white, screenMat("television", [0.55, 0.7, 1], 140), "w", lit.hours);
    tradeStats.tvs++;
  };
  /** Free stretches of the back wall from u0 to u1 across (s of backF), clear of the back door. */
  const backFree = (u0: number, u1: number) => {
    if (!c.door) return [[u0, u1]];
    const d0 = c.door[0] - a0 - 0.1, d1 = c.door[1] - a0 + 0.1;
    return [[u0, Math.min(u1, d0)], [Math.max(u0, d1), u1]].filter(([p, q]) => q - p > 0.3);
  };
  if (kind === 4) {
    // ---- laundromat: washers along the wall away from the folding counter, dryers across the back
    const onRight = c.ctr ? !c.ctr.right : r(1) < 0.5, F = onRight ? rightF : leftF, steel = r(2) < 0.6, body = steel ? [0.62, 0.62, 0.6] : [0.82, 0.82, 0.8], bm = steel ? IM.steel() : IM.gloss();
    const base = tint([[0.18, 0.2, 0.24], [0.5, 0.5, 0.48], [0.12, 0.22, 0.4]][Math.floor(r(3) * 3)]), dark = tint([0.03, 0.03, 0.03]);
    const s0 = 0.9, s1 = deep - w1, ww = 0.7, nW = Math.floor((s1 - s0) / ww);
    if (nW >= 2) {
      const sa = s0 + (s1 - s0 - nW * ww) / 2;
      F.box(sa, sa + nW * ww, y0, y0 + 0.3, 0, 0.78, base, IM.paint(), "uw");
      for (let i = 0; i < nW; i++) {
        const s = sa + i * ww + ww / 2, yb = y0 + 0.3;
        F.box(s - 0.33, s + 0.33, yb, yb + 0.92, 0.02, 0.74, tint(body), bm, "uw");
        F.box(s - 0.33, s + 0.33, yb + 0.78, yb + 0.92, 0.74, 0.755, tint([0.1, 0.1, 0.11]), TM.plastic(), "w");
        const disp = F.Q(s + 0.15, yb + 0.85, 0.756), dc = r(10 + i) < 0.5 ? [1, 0.1, 0.05] : [0.1, 1, 0.3];
        out.quad([at3(disp, F.E, -0.05, [0, 1, 0], -0.018), at3(disp, F.E, 0.05, [0, 1, 0], -0.018), at3(disp, F.E, 0.05, [0, 1, 0], 0.018), at3(disp, F.E, -0.05, [0, 1, 0], 0.018)], F.F, [0, 0, 1, 0, 1, 1, 0, 1], white, lit.hours, screenMat(dc[0] > 0.5 ? "display red" : "display green", dc, 60));
        const pc = F.Q(s, yb + 0.42, 0.745), seg = fine ? 16 : 10;
        roundel(out, at3(pc, F.F, 0.02), F.E, [0, 1, 0], F.F, 0.2, 0.155, seg, tint([0.7, 0.7, 0.7]), IM.steel());
        roundel(out, at3(pc, F.F, 0.012), F.E, [0, 1, 0], F.F, 0.155, 0, seg, r(20 + i) < 0.4 ? tint([[0.1, 0.12, 0.2], [0.25, 0.08, 0.06], [0.2, 0.2, 0.18]][i % 3]) : dark, TM.drum());
        tradeStats.washers++;
      }
      record("washers", F, sa, sa + nW * ww, 0.78, 1.22);
    }
    // dryers, two high, across the back wall (their fronts 0.78 m out), clear of the door
    // (the washers begin 0.9 m from the back wall: the dryers' fronts stand 0.78 m out of it, so they take the whole width)
    for (const [u0, u1] of backFree(0.05, W - 0.05)) {
      const dw = 0.8, nD = Math.floor((u1 - u0) / dw);
      if (nD < 1) continue;
      const ua = u0 + (u1 - u0 - nD * dw) / 2;
      for (let i = 0; i < nD; i++) for (const lv of [0, 1]) {
        const s = ua + i * dw + dw / 2, yb = y0 + 0.05 + lv * 0.86;
        backF.box(s - 0.39, s + 0.39, yb, yb + 0.85, 0, 0.78, tint([0.6, 0.6, 0.58]), IM.steel(), lv ? "w" : "uw");
        backF.box(s - 0.39, s + 0.39, yb + 0.7, yb + 0.85, 0.78, 0.79, tint([0.12, 0.12, 0.13]), TM.plastic(), "w");
        const pc = backF.Q(s, yb + 0.36, 0.78), run = r(40 + i * 2 + lv) < 0.45;
        roundel(out, at3(pc, backF.F, 0.02), backF.E, [0, 1, 0], backF.F, 0.27, 0.22, fine ? 16 : 10, tint([0.72, 0.72, 0.7]), IM.steel());
        roundel(out, at3(pc, backF.F, 0.01), backF.E, [0, 1, 0], backF.F, 0.22, 0, fine ? 16 : 10, run ? tint([[0.3, 0.1, 0.08], [0.1, 0.14, 0.3], [0.32, 0.3, 0.26], [0.1, 0.2, 0.12]][(i + lv) % 4]) : dark, TM.drum());
        tradeStats.dryers++;
      }
      record("dryers", backF, ua, ua + nD * dw, 0.79, 1.77);
    }
    if (y1 - y0 > 2.6) tv(onRight ? leftF : rightF, Math.max(0.8, Math.min(deep - w1 - 0.6, 1.5)), Math.min(y1 - 0.4, y0 + 2.3));
  } else if (kind === 8 && c.ctr) {
    // ---- bar: the back bar behind the counter (when the counter stands out from the wall), taps, booths or a rail on the other side
    const { right, w0: cw0, w1: cw1 } = c.ctr, F = right ? rightF : leftF, sa = cw1 - w1 + 0.05, sb = cw0 - w1 - 0.05, wood = tint([[0.22, 0.13, 0.08], [0.12, 0.08, 0.06], [0.3, 0.2, 0.12]][Math.floor(r(1) * 3)]);
    if (c.ctr.bb > 0 && sb - sa > 1) {
      F.box(sa, sb, y0, y0 + 0.9, 0, 0.45, wood, RM("in_oak"), "uw");
      F.box(sa - 0.02, sb + 0.02, y0 + 0.9, y0 + 0.93, 0, 0.47, tint([0.03, 0.03, 0.03]), IM.granite(), "w");
      const ym = Math.min(y1 - 0.25, y0 + 2.45), mm = TM.mirror();
      out.quad([F.Q(sa + 0.1, y0 + 1.0, 0.006), F.Q(sb - 0.1, y0 + 1.0, 0.006), F.Q(sb - 0.1, ym, 0.006), F.Q(sa + 0.1, ym, 0.006)], F.F, [0, 0, 1, 0, 1, 1, 0, 1], white, 0, mm);
      F.box(sa + 0.05, sb - 0.05, ym, ym + 0.08, 0, 0.05, wood, RM("in_oak"), "w");
      for (const s of [sa + 0.05, sb - 0.1]) F.box(s, s + 0.05, y0 + 0.93, ym, 0, 0.05, wood, RM("in_oak"), "w");
      const levels: number[] = [];
      for (let y = y0 + 1.18; y + 0.36 < ym; y += 0.32) levels.push(y);
      const glow = glowMat("back bar strip", 2300, 700, false), colours = [[0.45, 0.2, 0.04], [0.08, 0.25, 0.1], [0.7, 0.72, 0.7], [0.15, 0.07, 0.03], [0.05, 0.12, 0.4], [0.4, 0.03, 0.05], [0.8, 0.8, 0.75], [0.55, 0.4, 0.1]];
      levels.forEach((y, li) => {
        F.box(sa + 0.12, sb - 0.12, y - 0.012, y, 0.01, 0.26, tint([0.55, 0.62, 0.58]), TM.shelfGlass(), "w");
        const g0 = F.Q(sa + 0.12, y - 0.013, 0.24), g1 = F.Q(sb - 0.12, y - 0.013, 0.24);
        out.quad([g0, g1, at3(g1, F.F, 0.018), at3(g0, F.F, 0.018)], [0, -1, 0], [0, 0, 1, 0, 1, 1, 0, 1], white, lit.hours, glow);
        // bottles: bodies, and in fine their necks and caps
        for (let s = sa + 0.17, q = 0; s < sb - 0.17; q++) {
          const rq = (k: number) => fh(c.key * 0.31 + li * 17.7 + q * 1.93 + k * 0.57), rr = 0.028 + 0.018 * rq(1), hh = 0.17 + 0.13 * rq(2);
          s += rr;
          if (rq(3) > 0.08) {
            const col = tint(colours[Math.floor(rq(4) * colours.length)]), p = F.Q(s, y, 0.11 + 0.05 * rq(5));
            // (a bottle is some 26 triangles in fine: a bar has a hundred of them)
            prism(out, p, rr, hh, fine ? 6 : 4, col, TM.bottle());
            if (fine) prism(out, [p[0], p[1] + hh, p[2]], 0.012, 0.08 + 0.03 * rq(6), 4, rq(7) < 0.3 ? tint([0.6, 0.5, 0.2]) : col, TM.bottle(), 0, false);
            tradeStats.bottles++;
          }
          s += rr + 0.012 + 0.03 * rq(8);
        }
      });
      record("back bar", F, sa, sb, 0.47, ym - y0);
      tradeStats.backBars++;
      // taps on the counter, a little over a third of the way in, their handles towards the bar
      const cm = (c.ctr.a0 + c.ctr.a1) / 2, tw = cw0 - Math.min(1.6, (cw0 - cw1) * 0.35), yt = y0 + 1.07;
      const tower = P(cm, yt, tw), T3 = [t[0], 0, t[2]], N3 = [n[0], 0, n[2]], toBar = right ? 1 : -1;
      fbox(out, [tower[0], yt + 0.2, tower[2]], N3, [0, 1, 0], T3, 0.25, 0.2, 0.04, tint([0.65, 0.65, 0.63]), IM.steel());
      for (let q = 0; q < 5; q++) {
        const hp = at3(tower, N3, -0.2 + q * 0.1, [0, 1, 0], 0.36, T3, toBar * 0.05);
        fbox(out, at3(hp, [0, 1, 0], 0.07), T3, [0, 1, 0], N3, 0.013, 0.07, 0.013, tint([[0.05, 0.05, 0.05], [0.6, 0.1, 0.05], [0.8, 0.7, 0.4], [0.1, 0.25, 0.5], [0.75, 0.75, 0.72]][Math.floor(r(30 + q) * 5)]), IM.gloss());
      }
      fbox(out, at3([tower[0], yt + 0.012, tower[2]], T3, toBar * 0.12), N3, [0, 1, 0], T3, 0.28, 0.012, 0.08, tint([0.6, 0.6, 0.58]), IM.steel());
    }
    // the other wall: booths where there is room beside the bar, else a rail to stand drinks on
    const G = right ? leftF : rightF, free = W - (c.ctr.bb + (c.ctr.a1 - c.ctr.a0)) - 1.0, g0 = 0.35, g1 = deep - w1;
    if (free >= 1.25 && g1 - g0 >= 1.7) {
      const nB = Math.floor((g1 - g0) / 1.75), vin = tint([[0.32, 0.03, 0.03], [0.04, 0.12, 0.07], [0.03, 0.03, 0.03], [0.3, 0.16, 0.06]][Math.floor(r(5) * 4)]), dl = Math.min(1.2, free - 0.05);
      for (let i = 0; i < nB; i++) {
        const s = g0 + i * 1.75;
        for (const [b0, b1, back] of [[s, s + 0.55, s], [s + 1.2, s + 1.75, s + 1.67]]) {
          G.box(b0, b1, y0, y0 + 0.2, 0.02, dl, wood, RM("in_oak"), "uw");
          G.box(b0, b1, y0 + 0.2, y0 + 0.46, 0.02, dl, vin, TM.vinyl(), "uw");
          G.box(back, back + 0.08, y0 + 0.46, y0 + 1.2, 0.02, dl, vin, TM.vinyl(), "w");
          G.box(back - 0.01, back + 0.09, y0 + 1.2, y0 + 1.24, 0.02, dl + 0.01, wood, RM("in_oak"), "w");
        }
        G.box(s + 0.58, s + 1.17, y0 + 0.73, y0 + 0.77, 0.02, dl - 0.1, wood, RM("in_oak"), "w");
        const pc = G.Q(s + 0.875, y0, dl * 0.6);
        prism(out, pc, 0.035, 0.73, 8, tint([0.1, 0.1, 0.1]), TM.black(), 0, false);
        tradeStats.booths++;
      }
      record("booths", G, g0, g0 + nB * 1.75, dl, 1.24);
    } else if (free >= 0.4 && g1 - g0 >= 1) {
      G.box(g0, g1, y0 + 1.03, y0 + 1.07, 0, 0.26, wood, RM("in_oak"), "w");
      for (let s = g0 + 0.3; s < g1 - 0.1; s += 1.2) G.box(s, s + 0.03, y0 + 0.85, y0 + 1.03, 0, 0.2, tint([0.05, 0.05, 0.05]), TM.black(), "w");
      record("drink rail", G, g0, g1, 0.26, 1.07);
      tradeStats.rails++;
    }
    if (y1 - y0 > 2.7) tv(backF, right ? W - 0.9 : 0.9, Math.min(y1 - 0.4, y0 + 2.35));
  } else if (kind === 9) {
    // ---- bookshop: cases along the walls, a table of books in the middle
    const tall = y1 - y0 >= 3.3, hc = tall ? y1 - 0.12 : Math.min(y1 - 0.08, y0 + 2.3), cd = 0.32, wood = r(1) < 0.6, cm = wood ? RM("in_oak") : IM.paint();
    const caseC = wood ? tint([[0.62, 0.48, 0.34], [0.4, 0.28, 0.18], [0.75, 0.62, 0.46]][Math.floor(r(2) * 3)]) : tint([[0.82, 0.82, 0.8], [0.05, 0.05, 0.05], [0.12, 0.2, 0.15]][Math.floor(r(2) * 3)]);
    const bm = TM.books(), backC = tint([0.08, 0.06, 0.05]);
    const bookcase = (F: ReturnType<typeof wallFrame>, s0: number, s1: number, ladder: boolean) => {
      if (s1 - s0 < 0.6) return;
      F.box(s0, s1, y0, y0 + 0.09, 0, cd - 0.03, caseC, cm, "uw");
      F.box(s0, s1, hc - 0.03, hc, 0, cd + 0.01, caseC, cm, "w");
      out.quad([F.Q(s0, y0, 0.005), F.Q(s1, y0, 0.005), F.Q(s1, hc, 0.005), F.Q(s0, hc, 0.005)], F.F, [0, 0, 1, 0, 1, 1, 0, 1], backC, 0, cm);
      const bays = Math.max(1, Math.round((s1 - s0) / 0.9));
      for (let b = 0; b <= bays; b++) { const s = s0 + ((s1 - s0) * b) / bays; F.box(Math.max(s0, s - 0.01), Math.min(s1, s + 0.01), y0 + 0.09, hc - 0.03, 0.005, cd, caseC, cm, "w" + (b === 0 ? "" : "s") + (b === bays ? "" : "e")); }
      for (let y = y0 + 0.09, li = 0; y + 0.3 < hc - 0.02; y += 0.3, li++) {
        if (li > 0) F.box(s0, s1, y, y + 0.02, 0.005, cd, caseC, cm, "w");
        const yb = y + (li > 0 ? 0.02 : 0), yt = Math.min(y + 0.3, hc - 0.03), u0 = fh(c.key * 0.77 + li * 0.41 + s0 * 0.13) * 2, u1 = u0 + (s1 - s0) / 2.4;
        out.quad([F.Q(s0, yb, cd - 0.04), F.Q(s1, yb, cd - 0.04), F.Q(s1, yt, cd - 0.04), F.Q(s0, yt, cd - 0.04)], F.F, [u0, 1, u1, 1, u1, 1 - (yt - yb) / 0.3, u0, 1 - (yt - yb) / 0.3], white, 0, bm);
      }
      record("bookcase", F, s0, s1, cd, hc - y0);
      tradeStats.bookcases++;
      if (ladder && hc - y0 > 2.6 && s1 - s0 > 2) {
        const yr = hc - 0.3, brass = tint([0.8, 0.6, 0.3]), ls = s0 + (s1 - s0) * (0.3 + 0.4 * r(7));
        beam(out, F.Q(s0 + 0.1, yr, cd + 0.08), F.Q(s1 - 0.1, yr, cd + 0.08), 0.014, 0.014, brass, IM.brass());
        const foot = 0.75, wood2 = tint([0.4, 0.26, 0.14]);
        for (const ds of [-0.22, 0.22]) beam(out, F.Q(ls + ds, yr + 0.05, cd + 0.1), F.Q(ls + ds, y0, cd + foot), 0.025, 0.04, wood2, RM("in_oak"));
        for (let k = 1; k * 0.3 < yr - y0; k++) { const f = (k * 0.3) / (yr - y0), d = cd + foot + (0.1 - foot) * f, y = y0 + (yr - y0) * f; beam(out, F.Q(ls - 0.22, y, d), F.Q(ls + 0.22, y, d), 0.02, 0.015, wood2, RM("in_oak")); }
        tradeStats.ladders++;
      }
    };
    const ctrS = c.ctr ? c.ctr.w1 - w1 - 0.15 : deep - w1, lEnd = c.ctr && !c.ctr.right ? ctrS : deep - w1, rEnd = c.ctr && c.ctr.right ? ctrS : deep - w1;
    bookcase(leftF, 0, lEnd, tall);
    bookcase(rightF, 0, rEnd, false);
    for (const [u0, u1] of backFree(cd + 0.01, W - cd - 0.01)) bookcase(backF, u0, u1, false);
    // a table of books in the middle
    const tw1 = w1 + cd + 1.0, tw0 = Math.min(deep, tw1 + 1.6);
    if (W - 2 * cd >= 2.8 && tw0 - tw1 >= 1.2) {
      const am = (a0 + a1) / 2, ty = y0 + 0.74, tc = wood ? caseC : tint([0.4, 0.28, 0.18]);
      rbox(out, P, t, n, am - 0.42, am + 0.42, ty, ty + 0.04, tw0, tw1, tc, RM("in_oak"));
      for (const [da, dw] of [[-0.38, 0.06], [0.38, 0.06], [-0.38, -0.06], [0.38, -0.06]]) rbox(out, P, t, n, am + da - 0.025, am + da + 0.025, y0, ty, (dw > 0 ? tw0 - 0.04 : tw1 + 0.09), (dw > 0 ? tw0 - 0.09 : tw1 + 0.04), tc, RM("in_oak"), "tu");
      const covers = [[0.7, 0.12, 0.1], [0.1, 0.2, 0.45], [0.85, 0.82, 0.74], [0.12, 0.35, 0.2], [0.85, 0.6, 0.15], [0.05, 0.05, 0.05], [0.6, 0.62, 0.66]];
      for (let q = 0; q < 8; q++) {
        const qa = am - 0.3 + 0.6 * ((q % 2) + 0.5) / 2 + (r(50 + q) - 0.5) * 0.08, qw = tw1 + 0.15 + ((tw0 - tw1 - 0.3) * (Math.floor(q / 2) + 0.5)) / 4;
        let y = ty + 0.04;
        for (let b = 0, nb = 1 + Math.floor(r(60 + q) * 4); b < nb; b++) {
          const bw = 0.13 + 0.06 * r(70 + q * 5 + b), bd = 0.09 + 0.05 * r(80 + q * 5 + b), bh = 0.025 + 0.025 * r(90 + q * 5 + b), o = (r(100 + q * 5 + b) - 0.5) * 0.02;
          rbox(out, P, t, n, qa - bd + o, qa + bd + o, y, y + bh, qw + bw, qw - bw, tint(covers[Math.floor(r(110 + q * 5 + b) * covers.length)]), IM.laminate(), "u");
          y += bh;
        }
      }
      tradeStats.tables++;
    }
  }
  tradeStats.tris += (out.idx.n - tri0) / 3;
}
/** A box in a room's frame: a0..a1 across, y0..y1, from wf (front) back to wb; uv in metres; skip any of t(op) u(nder) f(ront) b(ack) l(eft) r(ight). */
function rbox(out: Mesh, P: RoomP, t: number[], n: number[], a0: number, a1: number, y0: number, y1: number, wf: number, wb: number, col: number[], m: number, skip = "", x = 0) {
  const A = a1 - a0, Y = y1 - y0, D = wf - wb, q = (cs: number[][], nrm: number[], u: number, v: number) => out.quad(cs.map((c) => P(c[0], c[1], c[2])), nrm, [0, 0, u, 0, u, v, 0, v], col, x, m);
  if (!skip.includes("t")) q([[a0, y1, wb], [a1, y1, wb], [a1, y1, wf], [a0, y1, wf]], [0, 1, 0], A, D);
  if (!skip.includes("u")) q([[a0, y0, wf], [a1, y0, wf], [a1, y0, wb], [a0, y0, wb]], [0, -1, 0], A, D);
  if (!skip.includes("f")) q([[a0, y0, wf], [a1, y0, wf], [a1, y1, wf], [a0, y1, wf]], [n[0], 0, n[2]], A, Y);
  if (!skip.includes("b")) q([[a1, y0, wb], [a0, y0, wb], [a0, y1, wb], [a1, y1, wb]], [-n[0], 0, -n[2]], A, Y);
  if (!skip.includes("l")) q([[a0, y0, wb], [a0, y0, wf], [a0, y1, wf], [a0, y1, wb]], [-t[0], 0, -t[2]], D, Y);
  if (!skip.includes("r")) q([[a1, y0, wf], [a1, y0, wb], [a1, y1, wb], [a1, y1, wf]], [t[0], 0, t[2]], D, Y);
}

/** Whether a window looks into a gym: in a tile's cell, near the block, one house in three of those with offices on their first floor up has a gym there (behind its big windows). */
function gymHere(use: number, fl: number | undefined) {
  return !!CELL && use === USE.office && fl === 1 && (ringNow === "A" || ringNow === "B") && fh(houseKeyNow * 5.31 + 0.77) < 0.35;
}
/**
 * A gym's room on a floor over the shops, seen from the street at night: a floor of speckled rubber, walls white or grey (black in a boxing gym), a mirror along one side wall,
 * treadmills facing the window (their consoles lit), spinning bikes behind them, a rack of dumbbells by the back wall or heavy bags hanging in a boxing gym, a television high
 * on the back wall. Its light is the trade's (tradeLit: tubes, cold, from half past five).
 */
function gymInside(out: Mesh, P: RoomP, t: number[], n: number[], a0: number, a1: number, w0: number, w1: number, y0: number, y1: number, k: Look) {
  const tri0 = out.idx.n, r = (q: number) => fh(houseKeyNow * 0.917 + q * 5.13), W = a1 - a0, D = w0 - w1, lit = tradeLit(GYM, k.key), fine = !PLAIN;
  const tint = (v: number[]) => [...v.map((x) => srgb(Math.min(1, x))), 255], white = [255, 255, 255, 255], up = [0, 1, 0], T3 = [t[0], 0, t[2]], N3 = [n[0], 0, n[2]];
  const boxing = r(1) < 0.3, wallC = tint(boxing ? [0.06, 0.06, 0.065] : r(2) < 0.7 ? [0.8, 0.8, 0.78] : [0.55, 0.57, 0.58]), ceilC = tint(boxing || r(3) < 0.5 ? [0.08, 0.08, 0.09] : [0.82, 0.82, 0.8]), rub = tint([0.17, 0.17, 0.18]);
  const q = (cs: number[][], nrm: number[], col: number[], m: number, u = 1, v = 1) => out.quad(cs.map((c) => P(c[0], c[1], c[2])), nrm, [0, 0, u, 0, u, v, 0, v], col, 0, m);
  q([[a0, y0, w0], [a1, y0, w0], [a1, y0, w1], [a0, y0, w1]], up, rub, TM.rubber(), W / 1.2, D / 1.2);
  q([[a0, y1, w1], [a1, y1, w1], [a1, y1, w0], [a0, y1, w0]], [0, -1, 0], ceilC, M.roomCeiling());
  q([[a0, y0, w1], [a1, y0, w1], [a1, y1, w1], [a0, y1, w1]], N3, wallC, M.roomWall());
  q([[a0, y0, w0], [a0, y0, w1], [a0, y1, w1], [a0, y1, w0]], T3, wallC, M.roomWall());
  q([[a1, y0, w1], [a1, y0, w0], [a1, y1, w0], [a1, y1, w1]], T3.map((v) => -v), wallC, M.roomWall());
  lastFinish = { floor: [TM.rubber(), null, rub], wall: [M.roomWall(), null, wallC] };
  // the mirror along one side wall (the same side through the floor), and a black skirting
  const mside = r(4) < 0.5 ? 0 : 1, am = mside ? a1 - 0.004 : a0 + 0.004, ym = Math.min(y1 - 0.3, y0 + 2.2);
  if (D > 1.2) q([[am, y0 + 0.25, w0 - 0.15], [am, y0 + 0.25, w1 + 0.1], [am, ym, w1 + 0.1], [am, ym, w0 - 0.15]], mside ? T3.map((v) => -v) : T3, white, TM.mirror());
  rbox(out, P, t, n, a0, a1, y0, y0 + 0.1, w1 + 0.012, w1, tint([0.03, 0.03, 0.03]), IM.gloss(), "tub");
  // treadmills facing the window, their consoles lit
  const blk = tint([0.04, 0.04, 0.045]), grey = tint([0.2, 0.2, 0.21]), silver = tint([0.6, 0.6, 0.6]), scr = screenMat("treadmill console", [0.45, 0.7, 1], 90);
  const wF = w0 - 0.45, nT = D >= 2.6 ? Math.max(0, Math.floor((W - 0.2) / 0.95)) : 0;
  for (let i = 0; i < nT; i++) {
    const ac = a0 + (W - nT * 0.95) / 2 + 0.475 + i * 0.95;
    rbox(out, P, t, n, ac - 0.4, ac + 0.4, y0, y0 + 0.3, wF, wF - 0.32, grey, TM.plastic(), "u");
    rbox(out, P, t, n, ac - 0.4, ac + 0.4, y0, y0 + 0.17, wF - 0.32, wF - 1.85, blk, TM.plastic(), "u");
    q([[ac - 0.25, y0 + 0.172, wF - 0.35], [ac + 0.25, y0 + 0.172, wF - 0.35], [ac + 0.25, y0 + 0.172, wF - 1.8], [ac - 0.25, y0 + 0.172, wF - 1.8]], up, tint([0.02, 0.02, 0.02]), IM.paint());
    for (const s of [-1, 1]) {
      beam(out, P(ac + s * 0.36, y0 + 0.25, wF - 0.15), P(ac + s * 0.33, y0 + 1.25, wF - 0.06), 0.025, 0.035, silver, IM.steel());
      beam(out, P(ac + s * 0.33, y0 + 1.05, wF - 0.1), P(ac + s * 0.33, y0 + 1.0, wF - 0.6), 0.015, 0.015, blk, TM.black());
    }
    // (the console leans back towards the window, its screen turned up to whoever runs)
    const cc = P(ac, y0 + 1.32, wF - 0.08), tilt = unit3([N3[0] * 0.5, 0.87, N3[2] * 0.5]), face = unit3(cross3(T3, tilt));
    fbox(out, cc, T3, tilt, face, 0.36, 0.16, 0.04, grey, TM.plastic());
    const sc = at3(cc, face, 0.042);
    out.quad([at3(sc, T3, -0.13, tilt, -0.08), at3(sc, T3, 0.13, tilt, -0.08), at3(sc, T3, 0.13, tilt, 0.08), at3(sc, T3, -0.13, tilt, 0.08)], face, [0, 0, 1, 0, 1, 1, 0, 1], white, lit.hours, scr);
    tradeStats.treadmills++;
  }
  // spinning bikes behind them
  const wB = wF - 2.45, nB = D >= 4 ? Math.max(0, Math.floor((W - 0.2) / 0.8)) : 0;
  for (let i = 0; i < nB; i++) {
    const ac = a0 + (W - nB * 0.8) / 2 + 0.4 + i * 0.8;
    beam(out, P(ac, y0 + 0.04, wB + 0.45), P(ac, y0 + 0.04, wB - 0.45), 0.03, 0.03, blk, TM.black());
    for (const dw of [0.42, -0.42]) beam(out, P(ac - 0.26, y0 + 0.03, wB + dw), P(ac + 0.26, y0 + 0.03, wB + dw), 0.03, 0.03, blk, TM.black());
    beam(out, P(ac, y0 + 0.05, wB - 0.3), P(ac, y0 + 0.82, wB - 0.12), 0.025, 0.035, silver, IM.steel());
    beam(out, P(ac, y0 + 0.05, wB + 0.32), P(ac, y0 + 1.0, wB + 0.22), 0.025, 0.035, silver, IM.steel());
    fbox(out, P(ac, y0 + 0.86, wB - 0.14), T3, up, N3, 0.08, 0.03, 0.13, blk, TM.vinyl());
    beam(out, P(ac - 0.24, y0 + 1.02, wB + 0.26), P(ac + 0.24, y0 + 1.02, wB + 0.26), 0.015, 0.015, blk, TM.black());
    for (const s of [-1, 1]) roundel(out, P(ac + s * 0.03, y0 + 0.36, wB + 0.27), N3, up, T3.map((v) => v * s), 0.21, 0, fine ? 14 : 8, silver, IM.steel());
    tradeStats.bikes++;
  }
  // by the back wall: dumbbells on a rack of two tiers, or in a boxing gym heavy bags on chains
  if (boxing && D >= 3) {
    const nb = Math.max(1, Math.min(3, Math.floor(W / 1.4)));
    for (let i = 0; i < nb; i++) {
      const ac = a0 + (W * (i + 0.5)) / nb, c = P(ac, y0 + 0.7, w1 + 0.8);
      prism(out, c, 0.17, 1.05, fine ? 12 : 8, tint(r(20 + i) < 0.5 ? [0.3, 0.02, 0.02] : [0.03, 0.03, 0.03]), TM.vinyl());
      beam(out, [c[0], c[1] + 1.05, c[2]], [c[0], y1, c[2]], 0.006, 0.006, silver, IM.steel());
      tradeStats.bags++;
    }
  } else if (W >= 1.8 && D >= 3.2) {
    const rw = Math.min(2.4, W - 0.4), ra = (a0 + a1) / 2 - rw / 2, wr = w1 + 0.15;
    for (const a of [ra, ra + rw - 0.05]) rbox(out, P, t, n, a, a + 0.05, y0, y0 + 0.85, wr + 0.55, wr, blk, TM.black());
    for (const [y, wf, wb] of [[y0 + 0.42, wr + 0.55, wr + 0.3], [y0 + 0.8, wr + 0.32, wr + 0.07]]) {
      rbox(out, P, t, n, ra, ra + rw, y - 0.03, y, wf, wb, blk, TM.black());
      const nd = Math.floor(rw / (fine ? 0.2 : 0.3));
      for (let d = 0; d < nd; d++) {
        const ac = ra + (rw * (d + 0.5)) / nd, s = 0.045 + 0.04 * (d / nd), wm = (wf + wb) / 2;
        rbox(out, P, t, n, ac - s, ac + s, y, y + 2 * s, wm + 0.17, wm + 0.09, grey, TM.black());
        rbox(out, P, t, n, ac - s, ac + s, y, y + 2 * s, wm - 0.09, wm - 0.17, grey, TM.black());
        if (fine) rbox(out, P, t, n, ac - 0.015, ac + 0.015, y + s - 0.015, y + s + 0.015, wm + 0.09, wm - 0.09, silver, IM.steel(), "tu");
      }
    }
    tradeStats.racks++;
  }
  if (y1 - y0 > 2.6 && D >= 2.5) {
    const ty = Math.min(y1 - 0.45, y0 + 2.35), ac = (a0 + a1) / 2;
    rbox(out, P, t, n, ac - 0.55, ac + 0.55, ty - 0.32, ty + 0.32, w1 + 0.07, w1 + 0.01, tint([0.02, 0.02, 0.02]), TM.plastic(), "b");
    out.quad([P(ac - 0.52, ty - 0.29, w1 + 0.072), P(ac + 0.52, ty - 0.29, w1 + 0.072), P(ac + 0.52, ty + 0.29, w1 + 0.072), P(ac - 0.52, ty + 0.29, w1 + 0.072)], N3, [0, 0, 1, 0, 1, 1, 0, 1], white, lit.hours, screenMat("television", [0.55, 0.7, 1], 140));
    tradeStats.tvs++;
  }
  tradeStats.gyms++;
  if (tradeStats.gymAt.length < 6) { const f = P((a0 + a1) / 2, y0, w0); tradeStats.gymAt.push([r3(f[0] + ORIGIN[0]), r3(y0), r3(f[2] + ORIGIN[2]), r3(n[0]), r3(n[2])]); }
  tradeStats.tris += (out.idx.n - tri0) / 3;
}

// ------------------------------------------------------------------------------------------------ yards

/** Every house's outline in the tiles read (world x, z rings), in cells of 16 m: to know where a yard ends. */
const FOOTS: number[][] = [], footCells = new Map<number, number[]>();
const footKey = (cx: number, cz: number) => (cx + 4096) * 8192 + (cz + 4096);
function footAdd(ring: number[]) {
  const k = FOOTS.push(ring) - 1;
  let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < ring.length; i += 2) { x0 = Math.min(x0, ring[i]); x1 = Math.max(x1, ring[i]); z0 = Math.min(z0, ring[i + 1]); z1 = Math.max(z1, ring[i + 1]); }
  for (let cx = Math.floor(x0 / 16); cx <= Math.floor(x1 / 16); cx++) for (let cz = Math.floor(z0 / 16); cz <= Math.floor(z1 / 16); cz++) { const key = footKey(cx, cz); (footCells.get(key) ?? footCells.set(key, []).get(key)!).push(k); }
}
/** Whether world (x, z) lies in a house (within m of its outline, outside it). */
function inHouse(x: number, z: number, m = 0.3): boolean {
  for (const k of footCells.get(footKey(Math.floor(x / 16), Math.floor(z / 16))) ?? []) {
    const r = FOOTS[k];
    let inside = false;
    for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) {
      const xi = r[i], zi = r[i + 1], xj = r[j], zj = r[j + 1];
      if (zi > z !== zj > z && x < ((xj - xi) * (z - zi)) / (zj - zi) + xi) inside = !inside;
      if (m > 0) { const dx = xj - xi, dz = zj - zi, l2 = dx * dx + dz * dz, t = l2 > 0 ? Math.max(0, Math.min(1, ((x - xi) * dx + (z - zi) * dz) / l2)) : 0; if (Math.hypot(xi + dx * t - x, zi + dz * t - z) < m) return true; }
    }
    if (inside) return true;
  }
  return false;
}
/** Whether scene (x, z) lies on a street, lane or alley (half its width and 0.5 m). */
function onStreet(x: number, z: number): boolean {
  for (const q of ALL_STREETS) for (let k = 0; k + 3 < q.p.length; k += 2) {
    const ax = q.p[k], az = q.p[k + 1], dx = q.p[k + 2] - ax, dz = q.p[k + 3] - az, l2 = dx * dx + dz * dz, t = l2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / l2)) : 0;
    if (Math.hypot(ax + dx * t - x, az + dz * t - z) < q.w / 2 + 0.5) return true;
  }
  return false;
}
let rearsNow: RearWall[] = [];
const yardsOut: { a: number[]; b: number[]; n: number[]; depth: number; ground: number; has: string[] }[] = [];
const yardStats = { walls: 0, yards: 0, stairs: 0, landings: 0, fences: 0, sheds: 0, lines: 0, clothes: 0, decks: 0, tris: 0 };
const YM = {
  stairs: () => mat("back stairs", { family: "pbr", base: [1, 1, 1], rough: 0.7, metal: 0 }),
  boards: () => mat("yard boards", { family: "pbr", color: pic("slat_c.webp"), base: [1, 1, 1], rough: 0.8, metal: 0 }),
  shed: () => mat("shed paint", { family: "pbr", color: pic("lap_c.webp"), base: [1, 1, 1], rough: 0.75, metal: 0 }),
  roof: () => mat("shed roof", { family: "pbr", base: [1, 1, 1], rough: 0.85, metal: 0 }),
  line: () => mat("clothes line", { family: "pbr", base: [0.8, 0.8, 0.78], rough: 0.6, metal: 0 }),
  cloth: () => mat("laundry", { family: "pbr", flags: ["thin"], base: [1, 1, 1], rough: 0.9, metal: 0, p: [0.25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  pole: () => mat("yard pole", { family: "pbr", base: [0.55, 0.55, 0.54], rough: 0.5, metal: 0.6 }),
};
/** Paint of back stairs: white, grey, the house's brown, a weathered natural. */
const STAIR_PAINT = [[0.8, 0.8, 0.77], [0.5, 0.5, 0.48], [0.32, 0.22, 0.15], [0.45, 0.36, 0.26], [0.62, 0.6, 0.55]];
/**
 * What stands behind houses of flats, seen from the hills: back stairs of wood zig-zagging up the rear wall from landing to landing (a landing at each floor up to the
 * third, posts down to the ground, rails), a board fence along one side of the yard and across its end, a shed at the end of a deep yard, a clothes line from the top
 * landing to a pole with washing on it, a low deck where there are no stairs. Only into ground that no house and no street covers (inHouse, onStreet). Each yard is
 * told to ITEMS (yards.json beside the part).
 */
function backyards(out: Mesh, ox: number, oz: number, hk: number, fine: boolean) {
  const t0 = out.idx.n / 3, up = [0, 1, 0];
  for (const o of rearsNow) {
    yardStats.walls++;
    const { P, T, N } = frOf(o.F, ox, oz), len = o.len, W = (u: number, w: number) => { const q = P(u, 0, w); return [q[0] + ORIGIN[0], q[2] + ORIGIN[2]]; };
    const free = (u: number, w: number) => { const q = P(u, 0, w), g = W(u, w); return !inHouse(g[0], g[1]) && !onStreet(q[0], q[2]); };
    if (len < 3) continue;
    let D = 0;
    for (let d = 1.2; d <= 15.01; d += 1.2) { if (![0.25, 0.5, 0.75].every((f) => free(len * f, d))) break; D = d; }
    if (D < 2.4) continue;
    const c0 = W(0, 0), hs = Math.abs(Math.round(c0[0] * 3.1 + c0[1] * 7.7)) + hk, r = (q: number) => fh(hs * 0.0137 + q * 3.91), g = Math.min(o.ga, o.gb), has: string[] = [];
    yardStats.yards++;
    const paint = col8(STAIR_PAINT[Math.floor(r(1) * STAIR_PAINT.length)]), sm = YM.stairs(), dark = col8([0.12, 0.11, 0.1]);
    // ---- back stairs: a flight for each floor along the wall, landings at alternate ends
    const floors = Math.min(3, o.n - 1), riser = 0.2, tread = 0.21, wid = 0.95, land = 1.1;
    let stairsTop: number[] | null = null;
    if (floors >= 1 && o.fh > 2.4 && D >= 2.4 && r(2) < 0.7) {
      const run0 = ((o.f0 + o.fh - g) / riser) * tread, run = (o.fh / riser) * tread, need = land * 2 + (floors > 1 ? run : 0) + 0.2;
      // the first flight comes down from the first landing along the wall where there is room, else straight out into the yard
      const left = r(3) < 0.5, a = left ? 0.15 : len - 0.15 - need, b = a + need;
      const along1 = b - land - run0 >= 0.1, out1 = !along1 && D >= land + run0 + 0.4 && free(b - land / 2, land + run0 + 0.2);
      if (need <= len - 0.2 && (along1 || out1)) {
        const okAll = [a + 0.3, (a + b) / 2, b - 0.3].every((u) => free(u, 1.6));
        if (okAll) {
          for (let j = 1; j <= floors; j++) {
            const y = o.f0 + j * o.fh, end = j % 2 ? 1 : 0, ua = end ? b - land : a, ub = end ? b : a + land, um = (ua + ub) / 2;
            // the landing: a deck of boards on joists, posts at its outer corners down to the ground, a rail round its open sides
            fbox(out, P(um, y - 0.06, land / 2 + 0.02), T, up, N, land / 2, 0.06, land / 2, [200, 196, 190, 255], YM.boards());
            for (const u of [ua + 0.05, ub - 0.05]) fbox(out, P(u, (g + y - 0.12) / 2, land - 0.03), T, up, N, 0.045, (y - 0.12 - g) / 2, 0.045, paint, sm);
            const rail = (p0: number[], p1: number[]) => { const d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], L = Math.hypot(d[0], d[1], d[2]), e = d.map((v) => v / L), side = unit3(cross3(e, up)); fbox(out, p0.map((v, k) => v + d[k] / 2), e, up, side, L / 2, 0.025, 0.03, paint, sm); };
            const openOut = j === 1 && !along1;
            if (!openOut) rail(P(ua, y + 1.0, land - 0.02), P(ub, y + 1.0, land - 0.02));
            rail(P(end ? ub - 0.02 : ua + 0.02, y + 1.0, 0.05), P(end ? ub - 0.02 : ua + 0.02, y + 1.0, land - 0.02));
            const nb = fine ? Math.round(land / 0.13) : 3;
            if (!openOut) for (let k = 1; k < nb; k++) { const u = ua + ((ub - ua) * k) / nb; fbox(out, P(u, y + 0.5, land - 0.02), T, up, N, fine ? 0.012 : 0.02, 0.5, fine ? 0.012 : 0.02, paint, sm); }
            for (let k = 1; k < nb; k++) { const w = (land * k) / nb, u = end ? ub - 0.02 : ua + 0.02; fbox(out, P(u, y + 0.5, w), T, up, N, fine ? 0.012 : 0.02, 0.5, fine ? 0.012 : 0.02, paint, sm); }
            // the flight up to it, from the landing below at the other end (or the ground)
            // (a flight between two landings runs from one to the other, its treads as long as that asks)
            const y0 = j === 1 ? g : o.f0 + (j - 1) * o.fh, rise = y - y0, steps = Math.max(2, Math.round(rise / riser)), rr = rise / steps, tt = j === 1 ? tread : (need - 2 * land) / steps, sgn = end ? 1 : -1;
            const top = end ? b - land : a + land, bot = top - sgn * steps * tt, wm = 0.12 + wid / 2;
            if (j === 1 && !along1) {
              // straight out from the landing's outer edge down to the yard: treads across N, stringers and a rail on both sides
              const uc = ua + land / 2, w1 = land, w0 = land + steps * tt;
              for (let k = 0; k < steps; k++) { const w = w0 - (k + 0.5) * tt, yk = y0 + (k + 1) * rr; fbox(out, P(uc, yk - 0.02, w), T, up, N, wid / 2, 0.02, tt / 2 + 0.01, [200, 196, 190, 255], YM.boards()); }
              for (const du of [-wid / 2, wid / 2]) {
                const p0 = P(uc + du, y0 - 0.1, w0), p1 = P(uc + du, y - 0.1, w1), d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], L = Math.hypot(d[0], d[1], d[2]), e = d.map((v) => v / L), s2 = unit3(cross3(e, T));
                fbox(out, p0.map((v, k) => v + d[k] / 2), e, s2, T, L / 2, 0.11, 0.02, paint, sm);
                rail(P(uc + du, y0 + 0.9, w0), P(uc + du, y + 0.9, w1));
                fbox(out, P(uc + du, y0 + 0.45, w0), T, up, N, 0.04, 0.45, 0.04, paint, sm);
              }
              yardStats.landings++;
              stairsTop = P(end ? ub - 0.05 : ua + 0.05, y + 1.0, land - 0.03);
              continue;
            }
            for (let k = 0; k < steps; k++) { const u = bot + sgn * (k + 0.5) * tt, yk = y0 + (k + 1) * rr; fbox(out, P(u, yk - 0.02, wm), T, up, N, tt / 2 + 0.01, 0.02, wid / 2, [200, 196, 190, 255], YM.boards()); }
            for (const w of [0.12, 0.12 + wid]) { const p0 = P(bot, y0 - 0.1, w), p1 = P(top, y - 0.1, w), d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], L = Math.hypot(d[0], d[1], d[2]), e = d.map((v) => v / L), s2 = unit3(cross3(e, N)); fbox(out, p0.map((v, k) => v + d[k] / 2), e, s2, N, L / 2, 0.11, 0.02, paint, sm); }
            rail(P(bot, y0 + 0.9, 0.12 + wid), P(top, y + 0.9, 0.12 + wid));
            fbox(out, P(bot, (y0 + y0 + 0.9) / 2, 0.12 + wid), T, up, N, 0.04, 0.45, 0.04, paint, sm);
            yardStats.landings++;
            stairsTop = P(end ? ub - 0.05 : ua + 0.05, y + 1.0, land - 0.03);
          }
          has.push("stairs");
          yardStats.stairs++;
        }
      }
    }
    // ---- a board fence along the left side of the yard and across its end (the house to the right puts up its own left one), 1.8 m high
    const fenceH = 1.8, fm = YM.boards(), fc = col8(r(4) < 0.5 ? [0.62, 0.6, 0.56] : [0.78, 0.72, 0.64]);
    const fence = (pa: number[], pb: number[]) => {
      const d = [pb[0] - pa[0], 0, pb[2] - pa[2]], L = Math.hypot(d[0], d[2]);
      if (L < 1) return;
      const e = [d[0] / L, 0, d[2] / L], nn = [-e[2], 0, e[0]], yb = g, yt = g + fenceH;
      for (const s of [1, -1]) {
        const o2 = 0.012 * s, q = (t: number, y: number) => [pa[0] + e[0] * t + nn[0] * o2, y, pa[2] + e[2] * t + nn[2] * o2];
        const n2 = nn.map((v) => v * s), qd = s > 0 ? [q(0, yb), q(0, yt), q(L, yt), q(L, yb)] : [q(L, yb), q(L, yt), q(0, yt), q(0, yb)];
        out.quad(qd, n2, s > 0 ? [0, 0, fenceH / 1.4, 0, fenceH / 1.4, L / 1.4, 0, L / 1.4] : [0, L / 1.4, fenceH / 1.4, L / 1.4, fenceH / 1.4, 0, 0, 0], fc, 0, fm);
      }
      fbox(out, [pa[0] + d[0] / 2, yt + 0.02, pa[2] + d[2] / 2], e, up, nn, L / 2, 0.02, 0.04, fc, fm);
      if (fine) for (let t = 0; t <= L + 0.01; t += Math.max(1, L / Math.ceil(L / 2.4))) fbox(out, [pa[0] + e[0] * t, g + fenceH / 2, pa[2] + e[2] * t], e, up, nn, 0.045, fenceH / 2 + 0.03, 0.045, fc, fm);
      yardStats.fences++;
    };
    let side = 0;
    for (let d = 0.6; d <= D + 0.01; d += 0.6) { if (!free(0.15, d)) break; side = d; }
    if (side >= 1.5) { fence(P(0.05, g, 0.1), P(0.05, g, side)); has.push("fence"); }
    if (D <= 13 && [0.2, 0.5, 0.8].every((f) => free(len * f, D + 0.3))) fence(P(0.05, g, D), P(len - 0.05, g, D));
    // ---- a shed in the far corner of a deep yard
    if (D >= 6 && r(5) < 0.3) {
      const sw = 2.2, sd = 1.8, sh = 2.1, su = r(6) < 0.5 ? len - 0.3 - sw / 2 : 0.3 + sw / 2, sw0 = D - 0.25 - sd / 2;
      if (su - sw / 2 > 0 && su + sw / 2 < len && [su - sw / 2, su + sw / 2].every((u) => free(u, sw0 - sd / 2) && free(u, sw0 + sd / 2))) {
        const shc = col8([[0.55, 0.6, 0.55], [0.7, 0.66, 0.58], [0.45, 0.32, 0.24], [0.6, 0.62, 0.66]][Math.floor(r(7) * 4)]);
        fbox(out, P(su, g + sh / 2, sw0), T, up, N, sw / 2, sh / 2, sd / 2, shc, YM.shed());
        // its roof, sloping to the back, a little over the walls; a door in the side towards the house
        const rp = P(su, g + sh + 0.12, sw0), tilt = unit3([N[0] * 0.25, 1, N[2] * 0.25]), along = unit3(cross3(tilt, T));
        fbox(out, rp, T, tilt, along, sw / 2 + 0.12, 0.03, sd / 2 + 0.18, col8([0.18, 0.18, 0.19]), YM.roof());
        const dq = [P(su - 0.4, g, sw0 - sd / 2 - 0.005), P(su - 0.4, g + 1.9, sw0 - sd / 2 - 0.005), P(su + 0.4, g + 1.9, sw0 - sd / 2 - 0.005), P(su + 0.4, g, sw0 - sd / 2 - 0.005)];
        out.quad(dq.reverse(), N.map((v) => -v), [0, 0, 0, 1, 1, 1, 1, 0], col8([0.3, 0.26, 0.2]), 0, YM.shed());
        has.push("shed");
        yardStats.sheds++;
      }
    }
    // ---- a clothes line from the top landing to a pole across the yard, washing pegged on it
    if (stairsTop && D >= 4 && r(8) < (districtNow === "mission" || districtNow === "richmond" || districtNow === "chinatown" ? 0.5 : 0.3)) {
      const pu = Math.min(len - 0.4, Math.max(0.4, (len / 2) + (r(9) - 0.5) * 2)), pw = D - 0.4;
      if (free(pu, pw)) {
        const ptop = g + Math.min(stairsTop[1] - g, 3.2), pb = P(pu, g, pw), pt = [pb[0], ptop, pb[2]];
        fbox(out, [pb[0], (g + ptop) / 2, pb[2]], T, up, N, 0.035, (ptop - g) / 2, 0.035, [255, 255, 255, 255], YM.pole());
        const line = (p0: number[], p1: number[]) => { const d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], L = Math.hypot(d[0], d[1], d[2]), e = d.map((v) => v / L), s2 = unit3(cross3(e, up)); fbox(out, p0.map((v, k) => v + d[k] / 2), e, up, s2, L / 2, 0.004, 0.004, [230, 228, 220, 255], YM.line()); return { e, L }; };
        const { e, L } = line(stairsTop, pt);
        const items = 3 + Math.floor(r(10) * 5), cm = YM.cloth(), side2 = unit3(cross3(e, up));
        for (let k = 0; k < items; k++) {
          const t = (0.15 + 0.7 * ((k + r(11 + k) * 0.6) / items)) * L, at = stairsTop.map((v, q) => v + e[q] * t), sag = 0.12 * Math.sin((t / L) * Math.PI);
          const cw = 0.35 + 0.35 * r(20 + k), ch = 0.45 + 0.45 * r(30 + k), cc = col8([[0.85, 0.85, 0.82], [0.15, 0.2, 0.4], [0.6, 0.1, 0.1], [0.85, 0.7, 0.2], [0.2, 0.45, 0.3], [0.7, 0.5, 0.6], [0.4, 0.4, 0.42]][Math.floor(r(40 + k) * 7)]);
          const q0 = [at[0] - e[0] * cw / 2, at[1] - sag, at[2] - e[2] * cw / 2], q1 = [at[0] + e[0] * cw / 2, at[1] - sag, at[2] + e[2] * cw / 2];
          for (const s of [1, -1]) {
            const ofs = side2.map((v) => v * 0.003 * s), A = q0.map((v, i) => v + ofs[i]), B = q1.map((v, i) => v + ofs[i]), lo = (p: number[]) => [p[0], p[1] - ch, p[2]];
            out.quad(s > 0 ? [lo(A), A, B, lo(B)] : [lo(B), B, A, lo(A)], side2.map((v) => v * s), [0, 0, 0, 1, 1, 1, 1, 0], cc, 0, cm);
          }
          yardStats.clothes++;
        }
        has.push("clothes line");
        yardStats.lines++;
      }
    }
    // ---- a low deck by the wall where there are no stairs
    if (!stairsTop && D >= 3.6 && len >= 4 && r(12) < 0.3) {
      const ua = len * 0.15, ub = len * 0.85, dd = Math.min(3, D - 0.6), y = g + 0.35;
      if ([ua, ub].every((u) => free(u, dd))) {
        fbox(out, P((ua + ub) / 2, y - 0.04, dd / 2 + 0.05), T, up, N, (ub - ua) / 2, 0.04, dd / 2, [205, 200, 192, 255], YM.boards());
        for (const u of [ua + 0.1, ub - 0.1]) for (const w of [0.4, dd - 0.05]) fbox(out, P(u, (g + y - 0.08) / 2, w), T, up, N, 0.05, (y - 0.08 - g) / 2, 0.05, paint, sm);
        has.push("deck");
        yardStats.decks++;
      }
    }
    const b0 = W(0, 0), b1 = W(len, 0);
    yardsOut.push({ a: b0.map(r3), b: b1.map(r3), n: [r3(N[0]), r3(N[2])], depth: r3(D), ground: r3(g), has });
  }
  yardStats.tris += out.idx.n / 3 - t0;
  rearsNow = [];
}

// ------------------------------------------------------------------------------------------------ the other parts of town

/** Invented names on the boards of North Beach (Italian), Jackson Square (antiques, art, design, the law) and the Financial District's edge. */
const NB_KIND = ["CAFFE", "TRATTORIA", "OSTERIA", "PASTICCERIA", "SALUMERIA", "PANIFICIO", "PIZZERIA", "RISTORANTE", "ENOTECA", "GELATERIA", "BAR", "DROGHERIA", "FOCACCERIA", "LIBRERIA"];
const NB_NAME = ["DEL PORTO", "SAN ROCCO", "BELLAVISTA", "ALBA", "FIUMARA", "DEI NAVIGANTI", "VESPERTINO", "LUCANA", "DA NINO", "DA PAOLA", "GENOVESE", "SORRENTO", "LA SCALA",
  "SANT ELMO", "LUNA", "DELLA NONNA", "DA BRUNO", "ROSSINI", "CAMOGLI", "SAN GIORGIO", "DUE FRATELLI", "LA BARCA", "MONTEROSSO", "VALLEJO"];
const JS_NAME = ["HARGROVE & WEST", "ASHWICK", "THE PERIOD ROOM", "CORLISS", "BRANNAN & FAIRE", "QUINCE HALL", "MERRIDALE", "OLD CUSTOMS", "HALVERSEN", "LOCKE & DANE", "GRAYLOCK & TEMS",
  "WINTERBOURNE", "THE IRON SHUTTER", "PELL & CROWE", "BRICK & BALUSTER", "SUTTER & LANE"];
const JS_KIND = ["ANTIQUES", "FINE ART", "GALLERY", "INTERIORS", "RARE BOOKS", "MAPS & PRINTS", "LIGHTING", "TEXTILES", "ATTORNEYS AT LAW", "ARCHITECTS", "DESIGN", "CLOCKS"];
const FD_NAME = ["CORVELLE", "MARRABY", "HALLORAN & VOSS", "IVERSHAM", "PRENDLE & COATE", "QUENNELL", "STAITHE", "KELLIGREW & PAIGE", "ALDERWICK", "DUNMORE LISLE"];
const FD_KIND = ["TRUST", "SAVINGS", "CAPITAL", "SECURITIES", "INSURANCE", "EXCHANGE", "PARTNERS", "BANK"];
/** A board's name in this part of town, or null for the sheets' own; set in title case for script fonts. */
function districtName(d: District | undefined, seed: number, F: Font): string | null {
  const q = (k: number) => fh(seed * 1.37 + k * 7.1), pick = <T,>(a: T[], k: number) => a[Math.floor(q(k) * a.length)];
  let s: string | null = null;
  if (d === "northbeach" && q(1) < 0.7) s = q(2) < 0.8 ? `${pick(NB_KIND, 3)} ${pick(NB_NAME, 4)}` : `${pick(NB_NAME, 4)} ${pick(NB_KIND, 3)}`;
  else if (d === "jackson" && q(1) < 0.75) s = `${pick(JS_NAME, 3)} ${pick(JS_KIND, 4)}`;
  else if (d === "fidi" && q(1) < 0.5) s = `${pick(FD_NAME, 3)} ${pick(FD_KIND, 4)}`;
  if (!s) return null;
  const script = F === glyphs()["Lobster-Regular.ttf"] || F === glyphs()["Pacifico-Regular.ttf"];
  return script ? title(s) : s;
}

// every name this file prints, and what its lists can make, held against the names of real firms (houses_names.ts DENY): a run stops on one
{
  const all = [...NB_KIND.flatMap((k) => NB_NAME.flatMap((n) => [`${k} ${n}`, `${n} ${k}`])), ...JS_NAME.flatMap((n) => JS_KIND.map((k) => `${n} ${k}`)), ...FD_NAME.flatMap((n) => FD_KIND.map((k) => `${n} ${k}`)),
    ...Object.values(BLADE_NAMES).flat(), ...GHOST_SIGNS.map((g) => g.join(" ")), ...BROKERS, ...SIGN_NAMES, ...CHINA_HEAD.flatMap((h) => CHINA_TRADE.map((t) => `${h[1]} ${t[1]}`))];
  const bad = all.filter(denied);
  if (bad.length) throw new Error(`names of real firms: ${bad.slice(0, 20).join(", ")}`);
}

const DM = {
  shutter: () => mat("iron shutter", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.55, metal: 0, p: [0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  stone: () => mat("dressed stone", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.8, metal: 0 }),
  granite: (k: string) => mat(`polished granite ${k}`, { family: "pbr", color: pic(`granite_${k}_c.webp`), detail: pic("granite_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 1, p: [0, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
};
const districtStats = { shutters: 0, shut: 0, folded: 0, swung: 0, arches: 0, plinthM: 0, tris: 0 };
type Win = { u: number; w: number; half: number; sill: number; top: number; dn: number; rec: Record<string, unknown> };
/** The windows of a house (FOR_ITEMS from w0 on) in front F, by u. */
const winsOn = (F: SFront, w0: number): Win[] => (FOR_ITEMS.windows.slice(w0) as { c: number[]; w: number; sill: number; top: number; n: number[] }[])
  .map((q) => { const dx = q.c[0] - F.a[0], dz = q.c[2] - F.a[1]; return { u: dx * F.t[0] + dz * F.t[1], w: dx * F.n[0] + dz * F.n[1], half: q.w / 2, sill: q.sill, top: q.top, dn: q.n[0] * F.n[0] + q.n[1] * F.n[1], rec: q as unknown as Record<string, unknown> }; })
  .filter((q) => Math.abs(q.w) < 0.6 && q.dn > 0.9 && q.u > -0.3 && q.u < F.L + 0.3).sort((a, b) => a.u - b.u);

/**
 * Jackson Square: the brick stores of the 1850s and 60s. Iron shutters at the windows, two leaves each, folded back flat on the wall where there is room beside the
 * window, else swung open square to it, now and then shut; plates with a frame, two straps and their hinges. Over windows with bare wall above them a segmental arch
 * of dressed stone or rubbed brick with a keystone.
 */
function jackson(out: Mesh, f0: number, foot: Foot, hk: number, w0: number, fine: boolean) {
  const st = foot.b?.style ?? "";
  if (!foot.b || !["commercial_old", "warehouse", "storefront", "apartment_old"].includes(st)) return;
  const r = (q: number) => fh(hk * 0.771 + q * 3.97), t0 = out.idx.n / 3, f1 = out.idx.n / 3;
  const iron = col8([[0.03, 0.06, 0.04], [0.025, 0.025, 0.025], [0.12, 0.05, 0.03], [0.05, 0.06, 0.07]][Math.floor(r(1) * 4)]);
  const arch = col8(r(2) < 0.55 ? [0.42, 0.36, 0.28] : [0.3, 0.1, 0.06]), shutters = r(3) < 0.75, arches = r(4) < 0.6;
  for (const F of frontsOf(foot, 2.5)) {
    const top = foot.ys[F.part][1], gy = foot.ys[F.part][0], pr = new Probe(out, f0, f1, F.a, F.t, F.n, F.L, gy, top + 1);
    const tv = [F.t[0], 0, F.t[1]], nv3 = [F.n[0], 0, F.n[1]];
    const flat = (u0: number, u1: number, y0: number, y1: number) => {
      for (let u = Math.min(u0, u1); u <= Math.max(u0, u1) + 1e-6; u += 0.12) for (let y = y0; y <= y1 + 1e-6; y += 0.25) { const h = pr.hit(u, y); if (!h || Math.abs(h.w) > 0.045) return false; }
      return true;
    };
    winsOn(F, w0).forEach((q, k) => {
      const H = q.top - q.sill + 0.06, lw = q.half + 0.015, yc = (q.sill + q.top) / 2;
      if (H < 0.6 || q.half < 0.2) return;
      if (arches && flat(q.u - q.half - 0.12, q.u + q.half + 0.12, q.top + 0.05, q.top + 0.4)) {
        // the arch: a band 18 cm deep along a circle's segment over the opening, 2.5 cm proud, its keystone 4 cm
        const c0 = q.half + 0.1, rise = Math.min(0.22, 0.12 * (2 * c0)), R = (c0 * c0 + rise * rise) / (2 * rise), yc0 = q.top + 0.03 + rise - R, a0 = Math.asin(c0 / R);
        const p = (i: number, j: number) => { const a = -a0 + (2 * a0 * i) / 12, rr = R + (j === 0 ? 0 : 0.18); return cAt(F, q.u + Math.sin(a) * rr, yc0 + Math.cos(a) * rr, j === 2 ? 0.002 : 0.025); };
        sheet(out, 12, 1, (i, j) => p(i, j), (i, j) => [i / 12, j], nv3, arch, DM.stone());
        sheet(out, 12, 1, (i, j) => p(i, j === 0 ? 1 : 2), (i, j) => [i / 12, j], [0, 1, 0], arch, DM.stone());
        fbox(out, cAt(F, q.u, q.top + 0.03 + rise + 0.08, 0.02), tv, [0, 1, 0], nv3, 0.07, 0.12, 0.022, arch, DM.stone(), 16);
        districtStats.arches++;
      }
      if (!shutters) return;
      const shut = r(10 + k) < 0.08, sides: string[] = [];
      q.rec.shutters = { state: shut ? "shut" : "open", sides };
      for (const sg of [-1, 1]) {
        const uj = q.u + sg * (q.half + 0.02);
        let c: number[], ax: number[], az: number[], hx: number, hz: number;
        if (shut) { c = cAt(F, q.u + sg * (lw / 2), yc, 0.035); ax = tv; az = nv3; hx = lw / 2; hz = 0.012; districtStats.shut++; sides.push("shut"); }
        else if (flat(uj + sg * 0.03, uj + sg * (lw + 0.04), q.sill + 0.05, q.top - 0.05)) { c = cAt(F, uj + sg * (0.03 + lw / 2), yc, 0.016); ax = tv; az = nv3; hx = lw / 2; hz = 0.012; districtStats.folded++; sides.push(`folded flat on the wall, ${r3(lw)} m wide beside the window`); }
        else { c = cAt(F, uj, yc, 0.03 + lw / 2); ax = nv3; az = tv; hx = lw / 2; hz = 0.012; districtStats.swung++; sides.push(`swung open square to the wall at the jamb, ${r3(lw + 0.03)} m out`); }
        fbox(out, c, ax, [0, 1, 0], az, hx, H / 2, hz, iron, DM.shutter());
        if (fine) {
          // the face away from the wall: a frame and two straps standing 6 mm off the plate
          const face = shut || hz === 0.012 && az === nv3 ? nv3 : [tv[0] * -sg, 0, tv[2] * -sg], off = (o: number) => at3(c, face, hz + o);
          for (const y of [-H * 0.3, H * 0.3]) fbox(out, at3(off(0.003), [0, 1, 0], y), ax, [0, 1, 0], face === nv3 ? nv3 : az, hx - 0.01, 0.025, 0.003, iron, DM.shutter());
          fbox(out, at3(off(0.003), [0, 1, 0], H / 2 - 0.02), ax, [0, 1, 0], face === nv3 ? nv3 : az, hx, 0.02, 0.003, iron, DM.shutter());
          fbox(out, at3(off(0.003), [0, 1, 0], -H / 2 + 0.02), ax, [0, 1, 0], face === nv3 ? nv3 : az, hx, 0.02, 0.003, iron, DM.shutter());
          for (const y of [-H * 0.3, H * 0.3]) fcyl(out, cAt(F, uj, yc + y - 0.04, 0.03), [0, 1, 0], tv, 0.011, 0.08, 6, iron, DM.shutter());
        }
        districtStats.shutters++;
      }
    });
  }
  districtStats.tris += out.idx.n / 3 - t0;
}

/** The Financial District's edge: a plinth of polished granite along the foot of its street fronts where the wall is solid (not glass, not a door's recess), 0.9 to 1.4 m high, following the pavement. */
function fidi(out: Mesh, f0: number, foot: Foot, hk: number) {
  if (!foot.b) return;
  const r = (q: number) => fh(hk * 0.533 + q * 2.71), t0 = out.idx.n / 3, f1 = out.idx.n / 3;
  if (r(1) > 0.8) return;
  const kind = ["black", "red", "grey"][Math.floor(r(2) * 3)], m = DM.granite(kind), hP = 0.9 + 0.5 * r(3), c = [255, 255, 255, 255];
  for (const F of frontsOf(foot, 3)) {
    const gy = foot.ys[F.part][0], pr = new Probe(out, f0, f1, F.a, F.t, F.n, F.L, gy - 1, gy + 4);
    const step = 0.4, n = Math.floor(F.L / step) + 1, g: number[] = [], ok: boolean[] = [];
    for (let i = 0; i < n; i++) {
      const u = Math.min(F.L, i * step), gi = paveAt(cAt(F, u, 0, 0.4), gy);
      g.push(gi);
      const h = pr.hit(u, gi + hP * 0.6), h2 = pr.hit(u, gi + 0.15), glass = (x: { f: number } | null) => !!x && ((mats[out.mats.a[x.f]].m.flags as string[] | undefined)?.includes("glass") ?? false);
      ok.push(!!h && !!h2 && Math.abs(h.w) < 0.08 && Math.abs(h2.w) < 0.12 && !glass(h) && !glass(h2));
    }
    for (const [, , i, j] of runsOf(ok, 0, step, 1.2)) {
      const wmax = Math.max(...Array.from({ length: j - i + 1 }, (_, k) => pr.hit((i + k) * step, g[i + k] + hP * 0.6)?.w ?? 0)) + 0.07;
      const U = (k: number) => Math.min(F.L, (i + k) * step), nk = j - i;
      // front, top (a 5 cm wash sloping out), and the ends
      sheet(out, nk, 1, (k, l) => cAt(F, U(k), l ? g[i + k] + hP : g[i + k] - 0.12, wmax), (k, l) => [U(k) / 1.2, l ? 0 : 1], [F.n[0], 0, F.n[1]], c, m);
      sheet(out, nk, 1, (k, l) => cAt(F, U(k), g[i + k] + hP + (l ? 0.01 : 0), l ? 0 : wmax), (k, l) => [U(k) / 1.2, l * 0.06], [0, 1, 0], c, m);
      for (const [k, sg] of [[0, -1], [nk, 1]]) sheet(out, 1, 1, (a, l) => cAt(F, U(k), l ? g[i + k] + hP + (a ? 0 : 0.01) : g[i + k] - 0.12, a ? wmax : 0), (a, l) => [a * 0.06, l], [F.t[0] * sg, 0, F.t[1] * sg], c, m);
      districtStats.plinthM += U(nk) - U(0);
    }
  }
  districtStats.tris += out.idx.n / 3 - t0;
}

/**
 * houses@far leaves room for the Broadway tunnel (agreed with GROUND and LANDMARKS): in each bore's band (LANDMARKS' wall lines, 0.3 m wider) every piece of a
 * house below the top of LANDMARKS' tunnel mesh goes, and east of x 400 every piece in a band (houses_tunnel.py writes the bands and tops). Triangles near the bores
 * are cut into pieces of at most 0.5 m first; a piece goes by its middle and its lowest corner.
 */
const TUNNEL = FAR_MODE ? (JSON.parse(readFileSync(join(HOME, "scratch-ref/sf-drive/work/houses/tunnel_cut.json"), "utf8")) as { p0: number[]; d: number[]; n: number[]; s0: number; ds: number; east: number; bores: { walls: number[][]; widen: number; top: number[] }[] }) : null;
const tunnelStats = { houses: 0, cut: 0, pieces: 0, dropped: 0 };
function inBore(x: number, ymin: number, z: number) {
  const T = TUNNEL!, wx = x + ORIGIN[0], qx = wx - T.p0[0], qz = z + ORIGIN[2] - T.p0[1], s = qx * T.d[0] + qz * T.d[1], o = qx * T.n[0] + qz * T.n[1];
  for (const b of T.bores) {
    const o1 = b.walls[0][0] + b.walls[0][1] * s, o2 = b.walls[1][0] + b.walls[1][1] * s, k = Math.round((s - T.s0) / T.ds);
    if (o < Math.min(o1, o2) - b.widen || o > Math.max(o1, o2) + b.widen || k < 0 || k >= b.top.length) continue;
    if (wx > T.east || ymin < b.top[k]) return true;
  }
  return false;
}
function carveTunnel(out: Mesh, f0: number) {
  const X0 = 274 - ORIGIN[0], X1 = 413 - ORIGIN[0], Z0 = 2068 - ORIGIN[2], Z1 = 2132 - ORIGIN[2];
  const P = out.pos.a, I = out.idx.a, nT = out.idx.n / 3, keep = new Uint8Array(nT - f0).fill(1);
  const leaves: { v: number[]; m: number; b: number[][] }[] = [];
  let touched = false;
  for (let q = f0; q < nT; q++) {
    const v = [I[q * 3], I[q * 3 + 1], I[q * 3 + 2]], p = v.map((k) => [P[k * 3], P[k * 3 + 1], P[k * 3 + 2]]);
    if (Math.max(p[0][0], p[1][0], p[2][0]) < X0 || Math.min(p[0][0], p[1][0], p[2][0]) > X1 || Math.max(p[0][2], p[1][2], p[2][2]) < Z0 || Math.min(p[0][2], p[1][2], p[2][2]) > Z1) continue;
    // pieces by halving the longest edge, as barycentric corners
    const mine: number[][][] = [], at = (b: number[]) => [0, 1, 2].map((k) => b[0] * p[0][k] + b[1] * p[1][k] + b[2] * p[2][k]);
    let gone = 0;
    const split = (B: number[][], depth: number) => {
      const c = B.map(at), e = [0, 1, 2].map((i) => Math.hypot(c[(i + 1) % 3][0] - c[i][0], c[(i + 1) % 3][1] - c[i][1], c[(i + 1) % 3][2] - c[i][2])), i = e.indexOf(Math.max(...e));
      if (e[i] > 0.5 && depth < 14) { const j = (i + 1) % 3, k = (i + 2) % 3, m = [0, 1, 2].map((r) => (B[i][r] + B[j][r]) / 2); split([B[i], m, B[k]], depth + 1); split([m, B[j], B[k]], depth + 1); return; }
      const mid = [(c[0][0] + c[1][0] + c[2][0]) / 3, (c[0][2] + c[1][2] + c[2][2]) / 3];
      if (inBore(mid[0], Math.min(c[0][1], c[1][1], c[2][1]), mid[1])) gone++; else mine.push(B);
    };
    split([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 0);
    if (!gone) continue;
    touched = true; keep[q - f0] = 0; tunnelStats.cut++; tunnelStats.dropped += gone;
    for (const b of mine) leaves.push({ v, m: out.mats.a[q], b });
  }
  if (!touched) return;
  tunnelStats.houses++;
  let w = f0;
  for (let q = f0; q < nT; q++) if (keep[q - f0]) { I[w * 3] = I[q * 3]; I[w * 3 + 1] = I[q * 3 + 1]; I[w * 3 + 2] = I[q * 3 + 2]; out.mats.a[w] = out.mats.a[q]; w++; }
  out.idx.n = w * 3; out.mats.n = w;
  for (const { v, m, b } of leaves) {
    const v0 = out.verts;
    for (const bc of b) {
      const lin = (A: ArrayLike<number>, k: number, n: number) => bc[0] * A[v[0] * n + k] + bc[1] * A[v[1] * n + k] + bc[2] * A[v[2] * n + k];
      const nn = unit3([0, 1, 2].map((k) => lin(out.nrm.a, k, 3)));
      out.vert([0, 1, 2].map((k) => lin(out.pos.a, k, 3)), nn, lin(out.uv.a, 0, 2), lin(out.uv.a, 1, 2), [0, 1, 2, 3].map((k) => Math.round(lin(out.col.a, k, 4))), out.x.a[v[0]]);
    }
    out.tri(v0, v0 + 1, v0 + 2, m);
    tunnelStats.pieces++;
  }
}

// ------------------------------------------------------------------------------------------------ the city in rings

/** The tiles of houses: round7's, and ring C's northern rows where round7 has none. */
const tileDir = (d: string) => (existsSync(d) ? readdirSync(d).filter((f) => /^-?\d+_-?\d+\.json$/.test(f)).map((f) => f.slice(0, -5)) : []);
const R7_TILES = new Set(tileDir(join(R7, "data/buildings")));
/** In a tile only round7's tiles (256 m from world 0, 0) that come within 64 m of it: a house is the tile's whose middle lies in it, and few lie further outside their own. */
const tiles = [...R7_TILES, ...tileDir(join(NORTH, "buildings")).filter((t) => !R7_TILES.has(t))].filter((t) => {
  if (!TILE_BOX) return true;
  const [ti, tj] = t.split("_").map(Number);
  return ti * 256 + 256 > TILE_BOX[0] - 64 && ti * 256 < TILE_BOX[2] + 64 && tj * 256 + 256 > TILE_BOX[1] - 64 && tj * 256 < TILE_BOX[3] + 64;
});
const tileFile = (t: string) => (R7_TILES.has(t) ? join(R7, "data/buildings", `${t}.json`) : join(NORTH, "buildings", `${t}.json`));

/**
 * Houses that LANDMARKS' buildings replace, as their plan says (landmarks_plan.json, made by landmarks_plan.py with the rule this file had: a part goes when 85% of the corners
 * and edge middles of its footprint lie within 1 m of an outline and it is no more than 3 m taller, a house when all its parts do or 85% of its points lie inside). Only landmarks
 * that are built: under a planned one the houses stand until it is made. Houses the plan keeps but that reach under a built landmark's outline (houses_overlapping) are cut
 * along it (cutParts).
 */
type PlanLandmark = { name: string; status: string; top: number; outlines: number[][][] };
const PLAN = LANDMARKS_PLAN as unknown as { landmarks: PlanLandmark[]; houses_gone: Record<string, { landmark: string; whole: boolean; parts: number[] }>; houses_overlapping: Record<string, { landmark: string; m2: number }> };
const BUILT = new Map(PLAN.landmarks.filter((l) => l.status === "built").map((l) => [l.name, l]));
function underLandmarks() {
  const gone = new Map<string, { name: string; parts: Set<number>; all: boolean }>();
  for (const [id, g] of Object.entries(PLAN.houses_gone)) if (BUILT.has(g.landmark)) gone.set(id, { name: g.landmark, parts: new Set(g.parts), all: g.whole });
  console.log("landmarks built (their houses go):", BUILT.size, "planned (their houses stay):", PLAN.landmarks.length - BUILT.size);
  return gone;
}
const CUTS = new Map(Object.entries(PLAN.houses_overlapping).filter(([, o]) => BUILT.has(o.landmark)).map(([id, o]) => [id, BUILT.get(o.landmark)!]));
const cutStats = { houses: 0, parts: 0, dropped: 0, pieces: 0, m2: 0 };
/**
 * The parts of a house less what lies under a landmark's outlines (tile-local x, z as the parts have them; ti, tj the tile). A wall along the outline is a party wall that the landmark
 * hides up to its top. Pieces smaller than 4 m2 or thinner than a metre go, and so does a part half of which lies under the outline; a courtyard the cut runs through is filled.
 */
function cutParts(parts: Building["parts"], L: PlanLandmark, ti: number, tj: number, id = ""): Building["parts"] {
  type P2 = [number, number];
  type Edges = Building["parts"][0]["edges"];
  const area = (r: P2[]) => r.reduce((a, p, k) => a + p[0] * r[(k + 1) % r.length][1] - r[(k + 1) % r.length][0] * p[1], 0) / 2;
  const inPoly = (r: P2[], x: number, z: number) => { let o = false; for (let i = 0, k = r.length - 1; i < r.length; k = i++) if (r[i][1] > z !== r[k][1] > z && x < ((r[k][0] - r[i][0]) * (z - r[i][1])) / (r[k][1] - r[i][1]) + r[i][0]) o = !o; return o; };
  // the outlines in the tile's own coordinates, nudged by a tenth of a millimetre so that no corner lies exactly on the other's edge
  const outs: P2[][] = L.outlines.map((o) => o.map(([x, z]) => [x + ORIGIN[0] - ti * 256 + 1.3e-4, z + ORIGIN[2] - tj * 256 + 0.7e-4] as P2));
  const under = (r: P2[]) => {
    // share of the part under the outlines, on a grid of 25 cm
    const xs = r.map((p) => p[0]), zs = r.map((p) => p[1]);
    let n = 0, k = 0;
    for (let x = Math.min(...xs) + 0.125; x < Math.max(...xs); x += 0.25) for (let z = Math.min(...zs) + 0.125; z < Math.max(...zs); z += 0.25) if (inPoly(r, x, z)) { n++; if (outs.some((o) => inPoly(o, x, z))) k++; }
    return n ? k / n : 0;
  };
  const out: Building["parts"] = [];
  cutStats.houses++;
  for (const p of parts) {
    const ring: P2[] = [], edges = p.edges;
    for (let k = 0; k < p.ring.length; k += 2) ring.push([p.ring[k], p.ring[k + 1]]);
    const share = under(ring);
    if (share < 1e-3) { out.push(p); continue; }
    cutStats.parts++;
    if (share > 0.5) { cutStats.dropped++; cutStats.m2 += Math.abs(area(ring)); continue; }
    let pieces: { ring: P2[]; edges: Edges }[] = [{ ring, edges }];
    for (const B of outs) pieces = pieces.flatMap((q) => minus(q.ring, q.edges, B, L.top));
    const before = Math.abs(area(ring));
    if (process.env.CUT_LOG) console.log("cut part", id, parts.indexOf(p), L.name, "share", share.toFixed(3), "m2", before.toFixed(1), "y", p.y0.toFixed(1), p.y1.toFixed(1), "pieces", pieces.map((q) => `${Math.abs(area(q.ring)).toFixed(1)}/${q.ring.length}`).join(" "), "ring", ring.map((c) => `${(c[0] + ti * 256).toFixed(2)},${(c[1] + tj * 256).toFixed(2)}`).join(" "));
    for (const q of pieces) {
      const a = Math.abs(area(q.ring)), per = q.ring.reduce((s, c, k) => s + Math.hypot(q.ring[(k + 1) % q.ring.length][0] - c[0], q.ring[(k + 1) % q.ring.length][1] - c[1]), 0);
      if (a < 4 || a / per < 0.5) continue;
      // courtyards that lie wholly in the piece and under no outline stay; one the cut runs through is filled
      const holes: number[][] = [], holeEdges: Edges[] = [];
      p.holes?.forEach((h, hi) => {
        const pts: P2[] = [];
        for (let k = 0; k < h.length; k += 2) pts.push([h[k], h[k + 1]]);
        if (pts.every((c) => inPoly(q.ring, c[0], c[1]) && !outs.some((o) => inPoly(o, c[0], c[1])))) { holes.push(h); if (p.holeEdges?.[hi]) holeEdges.push(p.holeEdges[hi]); }
      });
      out.push({ ...p, ring: q.ring.flat(), edges: q.edges, holes: holes.length ? holes : undefined, holeEdges: holes.length && holeEdges.length === holes.length ? holeEdges : undefined });
      cutStats.pieces++;
      if (process.env.CUT_LOG) console.log("cut piece", id, L.name, q.ring.map((c) => `${(c[0] + ti * 256).toFixed(2)},${(c[1] + tj * 256).toFixed(2)}`).join(" "), q.edges.map((e) => e.k[0]).join(""));
    }
    cutStats.m2 += before - pieces.reduce((s, q) => s + Math.abs(area(q.ring)), 0);
  }
  return out;

  /** A less B (simple polygons, A's edges with what they say): A's pieces of edge outside B, B's inside A the other way round, joined into rings. */
  function minus(A: P2[], ea: Edges, B: P2[], top: number): { ring: P2[]; edges: Edges }[] {
    if (Math.sign(area(A)) !== Math.sign(area(B))) B = [...B].reverse();
    const cuts = A.map(() => [] as { t: number; p: P2 }[]), cutsB = B.map(() => [] as { t: number; p: P2 }[]);
    for (let i = 0; i < A.length; i++) {
      const a0 = A[i], a1 = A[(i + 1) % A.length], dx = a1[0] - a0[0], dz = a1[1] - a0[1];
      for (let j = 0; j < B.length; j++) {
        const b0 = B[j], b1 = B[(j + 1) % B.length], ex = b1[0] - b0[0], ez = b1[1] - b0[1], den = dx * ez - dz * ex;
        if (Math.abs(den) < 1e-12) continue;
        const t = ((b0[0] - a0[0]) * ez - (b0[1] - a0[1]) * ex) / den, u = ((b0[0] - a0[0]) * dz - (b0[1] - a0[1]) * dx) / den;
        if (t <= 0 || t >= 1 || u <= 0 || u >= 1) continue;
        const q: P2 = [a0[0] + dx * t, a0[1] + dz * t];
        cuts[i].push({ t, p: q }); cutsB[j].push({ t: u, p: q });
      }
    }
    const crossed = cuts.some((c) => c.length);
    if (!crossed) return inPoly(B, A[0][0], A[0][1]) ? [] : [{ ring: A, edges: ea }];
    type Piece = { a: P2; b: P2; e: (Edges)[0] };
    const pieces: Piece[] = [];
    const lerp = (a: P2, b: P2, t: number): P2 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    A.forEach((a0, i) => {
      const a1 = A[(i + 1) % A.length], ts = [{ t: 0, p: a0 }, ...cuts[i].sort((x, y) => x.t - y.t), { t: 1, p: a1 }], e = ea[i] ?? { k: "side" };
      for (let k = 0; k + 1 < ts.length; k++) {
        const m = lerp(ts[k].p, ts[k + 1].p, 0.5);
        if (inPoly(B, m[0], m[1])) continue;
        // the ground along the piece: its own stretch of the edge's
        const len = Math.hypot(a1[0] - a0[0], a1[1] - a0[1]), u0 = ts[k].t * len, u1 = ts[k + 1].t * len, at = (u: number) => groundOn(e, len, u);
        pieces.push({ a: ts[k].p, b: ts[k + 1].p, e: { ...e, wa: at(u0), wb: at(u1), w: at((u0 + u1) / 2), gp: e.gp ? e.gp.flatMap((v, q) => (q % 2 ? [] : v > u0 && v < u1 ? [v - u0, e.gp![q + 1]] : [])) : undefined } });
      }
    });
    B.forEach((b0, j) => {
      const b1 = B[(j + 1) % B.length], ts = [{ t: 0, p: b0 }, ...cutsB[j].sort((x, y) => x.t - y.t), { t: 1, p: b1 }];
      for (let k = 0; k + 1 < ts.length; k++) {
        const m = lerp(ts[k].p, ts[k + 1].p, 0.5);
        if (inPoly(A, m[0], m[1])) pieces.push({ a: ts[k + 1].p, b: ts[k].p, e: { k: "party", lo: top } });
      }
    });
    // join: each piece starts where another ends
    const key = (p: P2) => `${p[0].toFixed(5)},${p[1].toFixed(5)}`, from = new Map<string, Piece[]>();
    for (const q of pieces) (from.get(key(q.a)) ?? from.set(key(q.a), []).get(key(q.a))!).push(q);
    const used = new Set<Piece>(), rings: { ring: P2[]; edges: Edges }[] = [];
    for (const q0 of pieces) {
      if (used.has(q0)) continue;
      const ring: P2[] = [], es: Edges = [];
      let q: Piece | undefined = q0;
      while (q && !used.has(q)) { used.add(q); ring.push(q.a); es.push(q.e); q = from.get(key(q.b))?.find((r) => !used.has(r)); }
      if (ring.length >= 3) rings.push({ ring, edges: es });
    }
    return rings;
  }
}
/** The height of the ground along an edge u metres from its start, as the edge gives it (gp between its ends, else wa to wb). */
function groundOn(e: { w?: number; wa?: number; wb?: number; gp?: number[] }, len: number, u: number): number | undefined {
  if (e.wa === undefined || e.wb === undefined) return e.w;
  const pts = [[0, e.wa], ...Array.from({ length: (e.gp?.length ?? 0) / 2 }, (_, q) => [e.gp![q * 2], e.gp![q * 2 + 1]]), [len, e.wb]];
  for (let q = 0; q + 1 < pts.length; q++) if (u <= pts[q + 1][0]) return pts[q][1] + ((pts[q + 1][1] - pts[q][1]) * (u - pts[q][0])) / Math.max(1e-6, pts[q + 1][0] - pts[q][0]);
  return e.wb;
}
const UNDER = underLandmarks();
console.log("tiles of ring C's northern rows:", tiles.filter((t) => tileFile(t).startsWith(NORTH)).join(" "));
console.log("houses left out because a landmark stands there:", [...UNDER].filter(([, e]) => e.all).map(([id, e]) => `${id} (${e.name})`).join(", "));
console.log("parts of houses left out for a landmark:", [...UNDER].filter(([, e]) => !e.all).map(([id, e]) => `${id} ${[...e.parts].join("+")} (${e.name})`).join(", "));

/**
 * A shed roof that rises to a street front is a false front: the flats and shops of San Francisco stand behind a front as high as the top of their roof's slope, which falls to
 * the back behind it. The data has the eaves at the low side, so the front stood bare above them, a storey high and more: a windowless floor over the cornice. Such a part gets
 * a flat roof under a parapet, its top as high as the slope over its street fronts, and the floors go up to it.
 */
const FALSE_FRONT = new Set(["victorian", "edwardian", "apartment_old", "commercial_old", "storefront"]);
const falseFronts = { parts: 0, raised: 0 };
function falseFront(b: Building) {
  if (!FALSE_FRONT.has(b.style)) return;
  for (const p of b.parts) {
    const r = p.roof, n = p.ring.length / 2;
    if (r?.type !== "shed" || !(r.ridge! > p.y1 + 1.2)) continue;
    const at = shapeOf(p, p.ring).at;
    let hi = -Infinity;
    for (let e = 0; e < n; e++) {
      const e2 = (e + 1) % n, x0 = p.ring[e * 2], z0 = p.ring[e * 2 + 1], x1 = p.ring[e2 * 2], z1 = p.ring[e2 * 2 + 1];
      if (p.edges?.[e]?.k !== "street" || Math.hypot(x1 - x0, z1 - z0) < 2) continue;
      hi = Math.max(hi, at(x0, z0), at(x1, z1));
    }
    if (!(hi >= p.y1 + 1.2)) continue;
    falseFronts.parts++; falseFronts.raised += hi - 0.6 - p.y1;
    p.y1 = hi - 0.6; p.roof = { type: "flat", parapet: 0.6 };
  }
}

/**
 * In a tile the walls stand on GROUND's ground: a street front gets its heights along it from ground.bin (0.6 m out, about every metre), and a side or back wall that one can
 * walk along (road, kerb or walk before it for most of its length, as GROUND has it: an alley, a lane, a place) becomes a street front, made as one.
 */
const regroundStats = { fronts: 0, alleys: 0, party: 0, partyM: 0, partyAt: [] as [number, string][], samples: 0, moved: 0, most: 0 };
/** PARTY_FRONTS=0: a party wall with the walk before it (a neighbour the map has that is not there, or a wall that the data calls shared on a street) stays blank. */
const PARTY_FRONTS = process.env.PARTY_FRONTS !== "0";
function reground(b: Building, ox: number, oz: number) {
  for (const p of b.parts) {
    const r = p.ring, n = r.length / 2;
    p.edges ??= [];
    let area = 0;
    for (let k = 0; k < n; k++) { const k2 = (k + 1) % n; area += r[k * 2] * r[k2 * 2 + 1] - r[k2 * 2] * r[k * 2 + 1]; }
    for (let k = 0; k < n; k++) {
      const e = (p.edges[k] ??= { k: "rear" });
      if (e.k === "party" && !PARTY_FRONTS) continue;
      const k2 = (k + 1) % n, ax = r[k * 2] + ox, az = r[k * 2 + 1] + oz, bx = r[k2 * 2] + ox, bz = r[k2 * 2 + 1] + oz, L = Math.hypot(bx - ax, bz - az);
      if (L < (e.k === "street" ? 0.5 : 3)) continue;
      const tx = (bx - ax) / L, tz = (bz - az) / L, nx = area > 0 ? tz : -tz, nz = area > 0 ? -tx : tx;
      const m = Math.max(1, Math.round(L)), us: number[] = [], ys: number[] = [];
      let walk = 0;
      for (let q = 0; q <= m; q++) {
        const u = Math.min(L - 0.15, Math.max(0.15, (L * q) / m)), at = (w: number) => groundBin(ax + tx * u + nx * w, az + tz * u + nz * w);
        const g = at(0.6), g2 = e.k === "street" ? null : at(1.5);
        // a party wall has to have the walk right before it (0.6 m): one 1.5 m out may be the next house's stoop
        if ((g && g.kind >= 1 && g.kind <= 3) || (e.k !== "party" && g2 && g2.kind >= 1 && g2.kind <= 3)) walk++;
        if (g) { us.push(u); ys.push(g.y); }
      }
      if (e.k !== "street") {
        if (walk < (e.k === "party" ? 0.75 : 0.6) * (m + 1) || ys.length < 0.6 * (m + 1)) continue;
        if (e.k === "party") { regroundStats.party++; regroundStats.partyM += L; regroundStats.partyAt.push([L, `${b.id} ${((ax + bx) / 2).toFixed(1)},${((az + bz) / 2).toFixed(1)} facing ${(Math.atan2(nx, nz) * 180 / Math.PI).toFixed(0)} ${L.toFixed(1)} m`]); }
        // how far to the road, for the generator's choice of the main front
        let d = 1.5;
        for (let w = 0.5; w < 8; w += 0.25) { const g = groundBin(ax + tx * L * 0.5 + nx * w, az + tz * L * 0.5 + nz * w); if (g?.kind === 1) { d = w; break; } }
        Object.assign(e, { k: "street", d, w: ys.reduce((a, v) => a + v, 0) / ys.length });
        delete e.shop;
        regroundStats.alleys++;
      }
      if (ys.length < 2) continue;
      // the profile: the ends, and what lies more than 3 cm off the straight line between kept points
      const keep = [0, ys.length - 1], off = (i: number, a: number, c: number) => Math.abs(ys[i] - (ys[a] + ((ys[c] - ys[a]) * (us[i] - us[a])) / (us[c] - us[a] || 1)));
      const split = (a: number, c: number) => { let bi = -1, bd = 0.03; for (let i = a + 1; i < c; i++) { const d = off(i, a, c); if (d > bd) { bd = d; bi = i; } } if (bi >= 0) { keep.push(bi); split(a, bi); split(bi, c); } };
      split(0, ys.length - 1);
      keep.sort((a, c) => a - c);
      const was = e.wa ?? e.w;
      e.wa = ys[0]; e.wb = ys[ys.length - 1]; e.w = ys[Math.floor(ys.length / 2)];
      e.gp = keep.slice(1, -1).flatMap((i) => [Math.round(us[i] * 100) / 100, Math.round(ys[i] * 1000) / 1000]);
      if (was !== undefined) { const dv = Math.abs(was - e.wa); regroundStats.moved += dv; regroundStats.most = Math.max(regroundStats.most, dv); }
      regroundStats.fronts++; regroundStats.samples += ys.length;
    }
  }
}

/**
 * The parts of town round Columbus, by the streets that part them: south of Broadway Chinatown west of Kearny (Nob Hill as it was west of Powell), Jackson Square's brick
 * east of it north of Washington, the edge of the Financial District south of that; north of Broadway the foot of Telegraph Hill east of Montgomery and east of Grant north
 * of Vallejo, Chinatown going on up Stockton west of Grant to Vallejo, the clubs on Broadway between Grant and Montgomery, North Beach the rest (and the corner of Columbus and
 * Broadway south of it, between Grant, Kearny and Pacific).
 */
const ROADS = (() => {
  const m = new Map<string, number[][]>();
  for (const e of JSON.parse(readFileSync(join(R7, "data/roadgraph.json"), "utf8")).edges as { name?: string; points: number[][] }[])
    if (e.name) for (let i = 0; i + 1 < e.points.length; i++) (m.get(e.name) ?? m.set(e.name, []).get(e.name)!).push([...e.points[i], ...e.points[i + 1]]);
  return m;
})();
/** Which side of a street world (x, z) lies on, by its nearest piece: 1 west of one that runs north and south, north of one that runs east and west, else -1; and how far. */
function streetSide(name: string, x: number, z: number) {
  let best = Infinity, s = 0;
  for (const [ax, az, bx, bz] of ROADS.get(name) ?? []) {
    let dx = bx - ax, dz = bz - az;
    const l2 = dx * dx + dz * dz;
    if (l2 < 1e-6) continue;
    const t = Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / l2)), d = Math.hypot(x - ax - t * dx, z - az - t * dz);
    if (d >= best) continue;
    best = d;
    if (Math.abs(dz) > Math.abs(dx) ? dz < 0 : dx < 0) { dx = -dx; dz = -dz; }
    s = dx * (z - az) - dz * (x - ax) > 0 ? 1 : -1;
  }
  return { s, d: best };
}
function districtOf(x: number, z: number): District | undefined {
  if (x < 380 || x > 1290 || z < 1680 || z > 2600) return districtBeyond(x, z);
  const w = (st: string) => streetSide(st, x, z).s > 0;
  if (!w("Grant Avenue") && w("Montgomery Street") && streetSide("Broadway", x, z).d < 28) return "strip";
  if (!w("Broadway")) {
    if (w("Powell Street")) return undefined;
    // the corner of Columbus and Broadway, its bookshop and bars, is North Beach's
    if (!w("Grant Avenue") && w("Kearny Street") && w("Pacific Avenue")) return "northbeach";
    if (w("Kearny Street")) return "chinatown";
    // Jackson Square ends at Battery: east of it the Golden Gateway and the offices
    return w("Washington Street") && w("Battery Street") ? "jackson" : "fidi";
  }
  if (!w("Montgomery Street") || (!w("Grant Avenue") && w("Vallejo Street"))) return "hill";
  if (w("Grant Avenue") && !w("Vallejo Street") && !w("Powell Street")) return "chinatown";
  return "northbeach";
}
/**
 * The parts of town the palette knows (palette.ts) outside the box round Columbus that districtOf was made for: Chinatown on to Bush Street; downtown (granite at the foot of the
 * offices and old commercial blocks) east of Kearny between Market and Broadway, round Union Square east of Taylor and south of Bush, and south of Market east of Third up to Folsom;
 * the hill's boards on the small houses of Russian and Nob Hill (east of Van Ness, west of Powell, north of California). Elsewhere a house is what its style makes it.
 */
function districtBeyond(x: number, z: number): District | undefined {
  if (x < -1000 || x > 2000 || z < 300 || z > 2900) return districtOuter(x, z);
  const w = (st: string) => streetSide(st, x, z).s > 0;
  const market = w("Market Street");
  if (z < 1680 && x > 380 && x < 1290 && w("Kearny Street") && !w("Powell Street") && w("Bush Street") && !w("Broadway")) return "chinatown";
  if (market && !w("Broadway") && (!w("Kearny Street") || (!w("Taylor Street") && !w("Bush Street")))) return "fidi";
  if (!market && !w("3rd Street") && w("Folsom Street")) return "fidi";
  if (!w("Van Ness Avenue") && w("Powell Street") && w("California Street")) return "hill";
  return districtOuter(x, z);
}
/**
 * The parts of town further out whose street floors differ (world x, z; the streets run nearly along the axes there): the Mission between Dolores and Potrero from 13th Street
 * to Cesar Chavez, the Castro and Noe Valley west of it up to Diamond, Hayes Valley north of Market between Franklin and Webster, South of Market east of 11th Street up to
 * Division and Townsend, the Marina and Cow Hollow north of Union Street, and the edge of the Richmond west of Masonic.
 */
const MARKET_SIDE = { soma: 0, hayes: 0 };
function districtOuter(x: number, z: number): District | undefined {
  if (!MARKET_SIDE.soma) { MARKET_SIDE.soma = streetSide("Market Street", 772, -575).s; MARKET_SIDE.hayes = streetSide("Market Street", -900, -330).s; }
  const m = () => streetSide("Market Street", x, z).s;
  if (x > -150 && x < 2300 && z > -1080 && z < 1300 && m() === MARKET_SIDE.soma) return "soma";
  if (x > -1350 && x < -420 && z > -850 && z < 60 && m() === MARKET_SIDE.hayes) return "hayes";
  if (x > -830 && x < 780 && z > -3360 && z < -1060 && m() === MARKET_SIDE.soma) return "mission";
  if (x > -1990 && x <= -830 && z > -3360 && z < -880) return "castro";
  if (x > -2850 && x < -700 && z > 2200) return "marina";
  if (x < -2720 && z > -350 && z < 1450) return "richmond";
  return undefined;
}
const districtCount: Record<string, number> = {};

const dist = (b: number[]) => Math.hypot(Math.max(BLOCK[0] - b[2], 0, b[0] - BLOCK[2]), Math.max(BLOCK[1] - b[3], 0, b[1] - BLOCK[3]));
const want: { tile: string; json: TileJson; i: number; ring: "A" | "B" | "C" | "D"; d: number; north: boolean; it: string; out: number }[] = [];
/** The map's tiles, world x0, z0, x1, z1; and how far outside them (m) a house of houses@far is still made in full (ring C's level), beyond that in middle forms. */
const NINE = [ORIGIN[0] + 256 * MAP_I[0] - 128, ORIGIN[2] + 256 * MAP_J[0] - 128, ORIGIN[0] + 256 * MAP_I[1] + 128, ORIGIN[2] + 256 * MAP_J[1] + 128], FAR_FULL = Number(process.env.FAR_FULL ?? 40);
const farLevels = { full: [0, 0], middle: [0, 0] };

let northCount = 0;
const northTally = [0, 0];
const count = { A: 0, B: 0, C: 0, D: 0 }, t0 = Date.now();
for (const tile of tiles) {
  const json = JSON.parse(readFileSync(tileFile(tile), "utf8")) as TileJson, [ti, tj] = tile.split("_").map(Number), north = tileFile(tile).startsWith(NORTH);
  (json.buildings ?? []).forEach((b: Building, i: number) => {
    for (const p of b.parts) footAdd(p.ring.map((v, k) => v + (k % 2 ? tj : ti) * 256));
    const under = UNDER.get(String(b.id)), cut = CUTS.get(String(b.id));
    if (b.landmark || under?.all) return;
    if (under) b.parts = b.parts.filter((_, pi) => !under.parts.has(pi));
    if (cut) b.parts = cutParts(b.parts, cut, ti, tj, String(b.id));
    if (!b.parts.length) return;
    const bb = [Infinity, Infinity, -Infinity, -Infinity];
    for (const p of b.parts) for (let k = 0; k < p.ring.length; k += 2) { const x = p.ring[k] + ti * 256, z = p.ring[k + 1] + tj * 256; bb[0] = Math.min(bb[0], x); bb[1] = Math.min(bb[1], z); bb[2] = Math.max(bb[2], x); bb[3] = Math.max(bb[3], z); }
    const d = dist(bb), it = itemTile((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2);
    let ring: "A" | "B" | "C" | "D" = d <= RING.A ? "A" : d <= RING.B ? "B" : d <= RING.C ? "C" : "D";
    if (CELL) {
      // a tile: all of its houses as ring A's, but what LANDMARKS makes
      if (it !== `${CELL[0]}_${CELL[1]}` || LANDMARK_HOUSES.has(String(b.id)) || LANDMARK_LOTS.some((r) => inLot(r, (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2))) return;
      ring = PLAIN ? "B" : "A";
    } else if (FAR_MODE) {
      if (inMap(it) || LANDMARK_HOUSES.has(String(b.id))) return;
      if (ring === "A" || ring === "B") ring = "C";
    }
    if (ring === "D" && !north) {
      const cx = (bb[0] + bb[2]) / 2 - EYE[0], cz = (bb[1] + bb[3]) / 2 - EYE[1];
      let da = Math.atan2(cx, cz) - LOOK; da = Math.atan2(Math.sin(da), Math.cos(da));
      if (Math.abs(da) > WIDE) return;
    }
    if (ROOMS_TILES ? ring === "D" || !ITEM_TILES.includes(it) : !TILE_MODE && !ONLY.includes(ring)) return;
    falseFront(b);
    b.district = districtOf((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2);
    districtCount[b.district ?? "none"] = (districtCount[b.district ?? "none"] ?? 0) + 1;
    if (process.env.DISTRICT_LOG) console.log("district", b.id, ((bb[0] + bb[2]) / 2).toFixed(1), ((bb[1] + bb[3]) / 2).toFixed(1), b.district ?? "none", b.style, b.parts.map((p) => p.ring.map((v, k) => (v + (k % 2 ? tj : ti) * 256).toFixed(1)).join(",")).join(";"));
    const out = Math.hypot(Math.max(NINE[0] - bb[2], 0, bb[0] - NINE[2]), Math.max(NINE[1] - bb[3], 0, bb[1] - NINE[3]));
    want.push({ tile, json, i, ring, d, north, it, out }); count[ring]++;
    if (north) northCount++;
  });
}
console.log("houses by part of town:", JSON.stringify(districtCount));
if (process.env.DISTRICT_LOG) process.exit(0);
console.log("houses cut along a built landmark's outline (houses_overlapping of the plan):", JSON.stringify({ ...cutStats, m2: Math.round(cutStats.m2) }));
console.log("houses by ring", count, "of them in ring C's northern rows", northCount, `${((Date.now() - t0) / 1000).toFixed(1)} s`);
console.log("shed roofs rising to a street front, made false fronts:", falseFronts.parts, "parts, raised by", (falseFronts.raised / Math.max(1, falseFronts.parts)).toFixed(2), "m on average");

const tally = { A: [0, 0], B: [0, 0], C: [0, 0], D: [0, 0] } as Record<string, number[]>;
const byTile = new Map<string, Mesh>(), glassTris: Record<string, number> = { A: 0, B: 0, C: 0, D: 0 };
let made = 0;
const byFar: Record<string, number> = {};
// ------------------------------------------------------------------------------------------------ repeated ornament as things

/**
 * What a house has many of (brackets, balusters, dentils, consoles, bosses, colonettes, newels, finials, the stiles of a rail) leaves its mesh and stands as things: one
 * mesh for each shape and a place for each (CONTRACT.md: repeated things are one mesh with many instances), so that a tile of Victorians carries each shape once. Found
 * when a house is done, as the pieces of it that hang together by their corners (welded at half a millimetre, among what one call of the generator made: opNow). Each
 * piece is put in a frame of its own: its first corner at the origin, turned about the upright so that the first corner more than 2 cm away from it (across) lies along
 * x. Two pieces are the same shape when they are made the same way (the same triangles of the same corners and materials) and in their frames no corner is more than
 * REP_TOL mm (2) from the other's, no normal more than 0.04 off, and their words and heights match as below: then the second is drawn with the first's mesh. So a
 * baluster of a stair is the same as the next one up, though the generator's numbers for it differ in the last digits. Where a piece is one colour that colour goes to
 * the place (tint) and the mesh is white. uv is taken from the first corner of each face, for the pictures tile, and is not compared (it is the grain of paint). The
 * wall family's word loses what differs from house to house and does not show on a piece: the seed, byte 2 (unless under a sill or sprayed) and the wear's last bits
 * (to a quarter). col.a, the height over the pavement, only shows below 2.6 m (wall.wgsl): pieces wholly higher than 2.8 m all get 4 m (what lies under a sill keeps
 * its distance to it); lower ones are given it anew from their first corner's, upwards by their shape, in steps of 0.3 m from 0.6 m on. A shape that stands once in the
 * tile goes back into a mesh of the tile's own (REP_MIN_USES: fewer than 2). Glass, lamps and what is lit by the hour stay where they are. REP_MIN_TRIS: the fewest
 * triangles a piece must have (8); NO_REPEAT=1: off.
 */
const REPEAT = !process.env.NO_REPEAT && !!CELL && !!part;
const REP_MIN_TRIS = Number(process.env.REP_MIN_TRIS ?? 8), REP_MIN_USES = Number(process.env.REP_MIN_USES ?? 2), REP_MAX = 3, REP_TOL = Number(process.env.REP_TOL ?? 2) / 1000, REP_TOLN = 0.04;
type Shape = { pos: Float32Array; nrm: Float32Array; uv: Float32Array; col: Uint8Array; x: Uint32Array; idx: Uint32Array; mats: Uint16Array; tris: number; one: boolean; places: number[][]; tints: (number[] | null)[] };
/** Shapes by how they are made and how large they are (to the centimetre) */
const shapeBins = new Map<string, Shape[]>(), shapesAll: Shape[] = [];
const repStats = { rows: 0, rowPlaces: 0, rowsBack: 0, pieces: 0, lifted: 0, small: 0, large: 0, kinds: 0, shared: 0, places: 0, once: 0, onceTris: 0, sharedTris: 0, drawnTris: 0, compared: 0 };
const repMatOk = new Map<number, boolean>();
const repOk = (m: number) => {
  let o = repMatOk.get(m);
  if (o === undefined) { const q = mats[m].m as { flags?: string[]; emit?: number[] }; const nm = mats[m].name;
    // rooms and the dark behind windows stay in the house (the pane checks and rooms want them there)
    o = !(q.flags ?? []).some((f) => f === "glass" || f === "lit" || f === "timed") && !(q.emit ?? []).some((e) => e > 0) && !(nm.startsWith("room") || nm.startsWith("in_") || nm === "ceiling panel" || nm === "behind");
    repMatOk.set(m, o);
  }
  return o;
};
const REP_DEBUG = !!process.env.REP_DEBUG, repLarge = new Map<string, (number | string)[]>(), repWhat = new Map<Shape, string>();
const toLinear = (c: number) => { const v = c / 255; return +(v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4).toFixed(6); };
const HIGH = hagByte(2.8), HIGH_AT = hagByte(4), LOW_FINE = hagByte(0.6);
/** Takes the repeated pieces out of a finished house's mesh (lift: they go up into the list of shapes) and returns what is left of it. */
function lift(out: Mesh): Mesh {
  const P = out.pos.a, N = out.nrm.a, U = out.uv.a, C = out.col.a, X = out.x.a, I = out.idx.a, Mt = out.mats.a, T = out.idx.n / 3, V = out.verts, G = out.tag.a;
  const par = new Int32Array(V).fill(-1);
  const find = (a: number) => { while (par[a] !== a) { par[a] = par[par[a]]; a = par[a]; } return a; };
  const unite = (a: number, b: number) => { a = find(a); b = find(b); if (a !== b) { if (a < b) par[b] = a; else par[a] = b; } };
  /** The pieces of these triangles: corners at one place are one (and, `byCall`, made by the same call of the generator). */
  const weld = (list: number[], byCall: boolean) => {
    const at = new Map<string, number>(), touched: number[] = [];
    for (const t of list) {
      for (let k = 0; k < 3; k++) {
        const v = I[t * 3 + k];
        if (par[v] >= 0) continue;
        par[v] = v; touched.push(v);
        const key = `${byCall ? G[v] : 0} ${Math.round(P[v * 3] * 2000)},${Math.round(P[v * 3 + 1] * 2000)},${Math.round(P[v * 3 + 2] * 2000)}`, w = at.get(key);
        if (w === undefined) at.set(key, v); else unite(v, w);
      }
      unite(I[t * 3], I[t * 3 + 1]); unite(I[t * 3], I[t * 3 + 2]);
    }
    const out2 = new Map<number, number[]>();
    for (const t of list) { const r = find(I[t * 3]); let l = out2.get(r); if (!l) out2.set(r, (l = [])); l.push(t); }
    for (const v of touched) par[v] = -1;
    return [...out2.values()];
  };
  const all: number[] = [];
  for (let t = 0; t < T; t++) if (repOk(Mt[t])) all.push(t);
  // what hangs together over more than REP_MAX is taken apart by the generator's calls: the brackets and dentils of a cornice from the cornice
  const pieces: number[][] = [];
  for (const tris of weld(all, false)) {
    let lo = Infinity, hi = -Infinity, lo2 = Infinity, hi2 = -Infinity, lo3 = Infinity, hi3 = -Infinity;
    for (const t of tris) for (let k = 0; k < 3; k++) { const v = I[t * 3 + k], x = P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2]; if (x < lo) lo = x; if (x > hi) hi = x; if (y < lo2) lo2 = y; if (y > hi2) hi2 = y; if (z < lo3) lo3 = z; if (z > hi3) hi3 = z; }
    if (Math.hypot(hi - lo, hi2 - lo2, hi3 - lo3) > REP_MAX) pieces.push(...weld(tris, true)); else pieces.push(tris);
  }
  const gone = new Uint8Array(T), got: Got[] = [];
  let any = false;
  for (const tris of pieces) {
    repStats.pieces++;
    if (tris.length < REP_MIN_TRIS) { repStats.small += tris.length; continue; }
    const vs: number[] = [], loc = new Map<number, number>(), vm: number[] = [];
    for (const t of tris) for (let k = 0; k < 3; k++) { const v = I[t * 3 + k]; if (!loc.has(v)) { loc.set(v, vs.length); vs.push(v); vm.push(Mt[t]); } }
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const v of vs) for (let k = 0; k < 3; k++) { const c = P[v * 3 + k]; if (c < lo[k]) lo[k] = c; if (c > hi[k]) hi[k] = c; }
    if (Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) > REP_MAX) {
      repStats.large += tris.length;
      if (REP_DEBUG) { const byM = new Map<string, number>(); for (const t of tris) byM.set(mats[Mt[t]].name, (byM.get(mats[Mt[t]].name) ?? 0) + 1); for (const [m, n] of byM) { const g = `${m} ${tris.length < 100 ? "<100" : tris.length < 1000 ? "<1000" : tris.length < 10000 ? "<10000" : "more"}`; const e = repLarge.get(g) ?? [0, 0, ""]; e[0] = (e[0] as number) + n; e[1] = (e[1] as number) + 1; if (!e[2]) e[2] = `${(hi[0] - lo[0]).toFixed(1)}x${(hi[1] - lo[1]).toFixed(1)}x${(hi[2] - lo[2]).toFixed(1)} at ${(lo[0] + ORIGIN[0]).toFixed(1)},${lo[1].toFixed(1)},${(lo[2] + ORIGIN[2]).toFixed(1)}`; repLarge.set(g, e); } }
      continue;
    }
    const v0 = vs[0], o = [P[v0 * 3], P[v0 * 3 + 1], P[v0 * 3 + 2]], nv = vs.length, nt = tris.length;
    let ang = 0;
    for (const v of vs) { const dx = P[v * 3] - o[0], dz = P[v * 3 + 2] - o[2]; if (dx * dx + dz * dz > 4e-4) { ang = Math.atan2(dz, dx); break; } }
    const cs = Math.cos(ang), sn = Math.sin(ang);
    // one colour?
    const r0 = C[v0 * 4], g0 = C[v0 * 4 + 1], b0 = C[v0 * 4 + 2];
    let one = true;
    for (const v of vs) if (C[v * 4] !== r0 || C[v * 4 + 1] !== g0 || C[v * 4 + 2] !== b0) { one = false; break; }
    // wall family: high or low over the pavement, and the corner its heights are counted from
    const wallV = vm.map((m) => wallMats.has(m) && !paintMats.has(m));
    let aLo = 255, iw = -1;
    vs.forEach((v, i) => { if (wallV[i]) { aLo = Math.min(aLo, C[v * 4 + 3]); if (iw < 0) iw = i; } });
    const high = aLo >= HIGH;
    let aw = iw >= 0 ? C[vs[iw] * 4 + 3] : 0;
    if (aw > LOW_FINE) aw = Math.round(aw / 2) * 2;
    const idx = new Uint32Array(nt * 3), mt = new Uint16Array(nt);
    tris.forEach((t, i) => { for (let k = 0; k < 3; k++) idx[i * 3 + k] = loc.get(I[t * 3 + k])!; mt[i] = Mt[t]; });
    // uv from the first corner of each face (corners shared by index): each face of a piece is mapped its own way (a box's sides by w, its front by u)
    const ch = Int32Array.from({ length: nv }, (_, i) => i), cf = (a2: number) => { while (ch[a2] !== a2) { ch[a2] = ch[ch[a2]]; a2 = ch[a2]; } return a2; };
    for (let t = 0; t < nt; t++) { const a2 = cf(idx[t * 3]), b2 = cf(idx[t * 3 + 1]), c2 = cf(idx[t * 3 + 2]), m2 = Math.min(a2, b2, c2); ch[a2] = ch[b2] = ch[c2] = m2; }
    const pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3), uv = new Float32Array(nv * 2), col = new Uint8Array(nv * 4), xw = new Uint32Array(nv);
    vs.forEach((v, i) => {
      const dx = P[v * 3] - o[0], dy = P[v * 3 + 1] - o[1], dz = P[v * 3 + 2] - o[2], f = vs[cf(i)];
      pos[i * 3] = cs * dx + sn * dz; pos[i * 3 + 1] = dy; pos[i * 3 + 2] = -sn * dx + cs * dz;
      nrm[i * 3] = cs * N[v * 3] + sn * N[v * 3 + 2]; nrm[i * 3 + 1] = N[v * 3 + 1]; nrm[i * 3 + 2] = -sn * N[v * 3] + cs * N[v * 3 + 2];
      uv[i * 2] = U[v * 2] - U[f * 2]; uv[i * 2 + 1] = U[v * 2 + 1] - U[f * 2 + 1];
      let a = C[v * 4 + 3], xv = X[v];
      if (wallV[i]) {
        const layer = xv & 255, spray = layer & 128, sill = xv >>> 31, wear = (xv >>> 24) & 127, wq = Math.min(127, Math.round(wear / 32) * 32);
        const a2 = high ? HIGH_AT : Math.max(0, Math.min(255, aw + Math.round((P[v * 3 + 1] - P[vs[iw] * 3 + 1]) / 0.15)));
        let b2 = (xv >>> 16) & 255;
        if (sill) b2 = Math.max(0, Math.min(255, b2 - a + a2));
        else if (!spray) b2 = 0;
        a = a2;
        xv = (layer | ((spray ? (xv >>> 8) & 255 : 0) << 8) | (b2 << 16) | (wq << 24) | (sill << 31)) >>> 0;
      }
      col[i * 4] = one ? 255 : C[v * 4]; col[i * 4 + 1] = one ? 255 : C[v * 4 + 1]; col[i * 4 + 2] = one ? 255 : C[v * 4 + 2]; col[i * 4 + 3] = a;
      xw[i] = xv;
    });
    // how it is made, and how large in its frame
    const bl = [Infinity, Infinity, Infinity], bh = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < nv; i++) for (let k = 0; k < 3; k++) { const c = pos[i * 3 + k]; if (c < bl[k]) bl[k] = c; if (c > bh[k]) bh[k] = c; }
    const made = createHash("sha1").update(new Uint8Array(idx.buffer)).update(new Uint8Array(mt.buffer)).update(one ? "1" : "0").digest("hex").slice(0, 16);
    const dim = [0, 1, 2].map((k) => Math.round((bh[k] - bl[k]) * 100));
    const same = (s: Shape) => {
      repStats.compared++;
      if (s.one !== one) return false;
      const sp = s.pos, sn2 = s.nrm, sc = s.col, sx = s.x;
      for (let i = 0; i < nv * 3; i++) if (Math.abs(sp[i] - pos[i]) > REP_TOL) return false;
      for (let i = 0; i < nv * 3; i++) if (Math.abs(sn2[i] - nrm[i]) > REP_TOLN) return false;
      for (let i = 0; i < nv; i++) {
        if (Math.abs(sc[i * 4 + 3] - col[i * 4 + 3]) > 1) return false;
        if (!one && (sc[i * 4] !== col[i * 4] || sc[i * 4 + 1] !== col[i * 4 + 1] || sc[i * 4 + 2] !== col[i * 4 + 2])) return false;
        if ((sx[i] & 0xff00ffff) !== (xw[i] & 0xff00ffff) || Math.abs(((sx[i] >>> 16) & 255) - ((xw[i] >>> 16) & 255)) > 2) return false;
      }
      return true;
    };
    let sh: Shape | undefined;
    for (let a2 = -1; a2 <= 1 && !sh; a2++) for (let b2 = -1; b2 <= 1 && !sh; b2++) for (let c2 = -1; c2 <= 1 && !sh; c2++) {
      const bin = shapeBins.get(`${made} ${dim[0] + a2} ${dim[1] + b2} ${dim[2] + c2}`);
      if (bin) sh = bin.find(same);
    }
    if (!sh) {
      sh = { pos, nrm, uv, col, x: xw, idx, mats: mt, tris: nt, one, places: [], tints: [] };
      const k = `${made} ${dim[0]} ${dim[1]} ${dim[2]}`, bin = shapeBins.get(k);
      if (bin) bin.push(sh); else shapeBins.set(k, [sh]);
      shapesAll.push(sh);
      if (REP_DEBUG) repWhat.set(sh, `${mats[mt[0]].name} nt ${nt} size ${(bh[0] - bl[0]).toFixed(2)}x${(bh[1] - bl[1]).toFixed(2)}x${(bh[2] - bl[2]).toFixed(2)} at ${(o[0] + ORIGIN[0]).toFixed(1)},${o[1].toFixed(1)},${(o[2] + ORIGIN[2]).toFixed(1)}`);
    }
    got.push({ sh, m: [cs, 0, -sn, o[0], 0, 1, 0, o[1], sn, 0, cs, o[2]], tint: one ? [toLinear(r0), toLinear(g0), toLinear(b0)] : null, ang });
    for (const t of tris) gone[t] = 1;
    repStats.lifted += nt;
    any = true;
  }
  if (!any) return out;
  rows(got);
  // what is left, with only the vertices it uses
  const rest = new Mesh(), map = new Int32Array(V).fill(-1);
  for (let t = 0; t < T; t++) {
    if (gone[t]) continue;
    const vv = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      const v = I[t * 3 + k];
      if (map[v] < 0) { map[v] = rest.verts; rest.vert(P.subarray(v * 3, v * 3 + 3), N.subarray(v * 3, v * 3 + 3), U[v * 2], U[v * 2 + 1], C.subarray(v * 4, v * 4 + 4), X[v]); }
      vv[k] = map[v];
    }
    rest.tri(vv[0], vv[1], vv[2], Mt[t]);
  }
  return rest;
}
/** A piece lifted out of the house being made: its shape, place, tint, turn. */
type Got = { sh: Shape; m: number[]; tint: number[] | null; ang: number };
/**
 * Pieces of one shape in a row at even steps (dentils, balusters, brackets under a cornice): with REP_ROW=n (8, say) up to n of them become one thing, a mesh of so many (a
 * row), where the tile has that row twice or more. Off by default: on a Mission tile it takes a sixth of the places and adds a twelfth to the triangles.
 */
type Row = { sh: Shape; k: number; step: number[]; m: number[]; tint: number[] | null; each: number[][] };
const rowsAll: Row[] = [], REP_ROW = Number(process.env.REP_ROW ?? 1);
/**
 * Finds the rows among a house's pieces: of one shape, turn and tint, the step between two that is most common (up to 1.5 m, to the millimetre), then chains of pieces each
 * that step from the one before it (to 0.2 mm); then the next most common step among the pieces left, three times.
 */
function rows(got: Got[]) {
  const by = new Map<string, Got[]>(), id = new Map<Shape, number>();
  for (const g of got) {
    if (!id.has(g.sh)) id.set(g.sh, id.size);
    const k = `${id.get(g.sh)} ${Math.round(g.ang * 1800 / Math.PI)} ${g.tint ? g.tint.join(",") : "-"}`, l = by.get(k);
    if (l) l.push(g); else by.set(k, [g]);
  }
  const single = (g: Got) => { g.sh.places.push(g.m); g.sh.tints.push(g.tint); };
  const cell = (x: number, y: number, z: number) => `${Math.round(x * 500)},${Math.round(y * 500)},${Math.round(z * 500)}`;
  for (const all of by.values()) {
    let left = all;
    for (let round = 0; round < 3 && left.length >= 2 && REP_ROW >= 2 && left.length <= 600; round++) {
      const count = new Map<string, { d: number[]; n: number }>();
      for (let i = 0; i < left.length; i++) for (let j = i + 1; j < left.length; j++) {
        let d = [3, 7, 11].map((c) => left[j].m[c] - left[i].m[c]);
        const l = Math.hypot(d[0], d[1], d[2]);
        if (l < 0.01 || l > 1.5) continue;
        if (d[0] < -1e-4 || (Math.abs(d[0]) <= 1e-4 && (d[1] < -1e-4 || (Math.abs(d[1]) <= 1e-4 && d[2] < 0)))) d = d.map((v) => -v);
        const k = d.map((v) => Math.round(v * 1000)).join(","), e = count.get(k);
        if (e) e.n++; else count.set(k, { d, n: 1 });
      }
      let best: { d: number[]; n: number } | null = null;
      for (const e of count.values()) if (!best || e.n > best.n) best = e;
      if (!best) break;
      const d = best.d, at = new Map<string, Got[]>();
      for (const g of left) { const k = cell(g.m[3], g.m[7], g.m[11]), l = at.get(k); if (l) l.push(g); else at.set(k, [g]); }
      const near = (x: number, y: number, z: number) => {
        const cx = Math.round(x * 500), cy = Math.round(y * 500), cz = Math.round(z * 500);
        for (let a2 = -1; a2 <= 1; a2++) for (let b2 = -1; b2 <= 1; b2++) for (let c2 = -1; c2 <= 1; c2++) for (const g of at.get(`${cx + a2},${cy + b2},${cz + c2}`) ?? []) if (Math.abs(g.m[3] - x) <= 2e-4 && Math.abs(g.m[7] - y) <= 2e-4 && Math.abs(g.m[11] - z) <= 2e-4) return g;
        return null;
      };
      const next = new Map<Got, Got>(), hasPrev = new Set<Got>();
      for (const g of left) { const q = near(g.m[3] + d[0], g.m[7] + d[1], g.m[11] + d[2]); if (q && q !== g) { next.set(g, q); hasPrev.add(q); } }
      const used = new Set<Got>();
      for (const g of left) {
        if (hasPrev.has(g) || !next.has(g)) continue;
        const run: Got[] = [g];
        for (let q = next.get(g); q && !used.has(q) && run.length < 4096; q = next.get(q)) run.push(q);
        if (run.length < 2) continue;
        run.forEach((q) => used.add(q));
        let i = 0;
        while (i < run.length) {
          const n = run.length - i, k = n >= REP_ROW ? REP_ROW : n >= 4 ? 4 : n >= 2 ? 2 : 1;
          if (k === 1) single(run[i]);
          else {
            const h = run[i], c = h.m[0], sn = h.m[8];
            rowsAll.push({ sh: h.sh, k, step: [c * d[0] + sn * d[2], d[1], -sn * d[0] + c * d[2]], m: h.m, tint: h.tint, each: run.slice(i, i + k).map((q) => q.m) });
          }
          i += k;
        }
      }
      left = left.filter((g) => !used.has(g));
    }
    left.forEach(single);
  }
}
let liftMs = 0;
const tmLift = (o: Mesh) => { const t = Date.now(), r = lift(o); liftMs += Date.now() - t; return r; };
/**
 * The meshes of the shapes the tile has more than once, with their places; those it has once in a mesh of its own. Returns the meshes that are placed. A shape's mesh is
 * named by what is in it, so that two tiles that have the same give it the same name (CONTRACT.md).
 */
function placeShapes(): Set<number> {
  const placed = new Set<number>();
  if (!part) return placed;
  const once = new Mesh();
  if (REP_DEBUG) {
    // the pieces that stand once, by material and number of triangles
    const by = new Map<string, { n: number; tris: number; ex: string[] }>();
    for (const sh of shapesAll) if (sh.places.length === 1) { const w = repWhat.get(sh) ?? "", g = w.replace(/ size .*/, ""); const e = by.get(g) ?? { n: 0, tris: 0, ex: [] }; e.n++; e.tris += sh.tris; if (e.ex.length < 4) e.ex.push(w.replace(/^.* size /, "")); by.set(g, e); }
    for (const [g, e] of [...by].sort((a, b) => b[1].tris - a[1].tris).slice(0, 30)) console.log("ornament once:", g, "pieces", e.n, "triangles", e.tris, "e.g.", e.ex.join(" | "));
    for (const [g, e] of [...repLarge].sort((a, b) => (b[1][0] as number) - (a[1][0] as number)).slice(0, 30)) console.log("ornament large:", g, "triangles", e[0], "pieces", e[1], "e.g.", e[2]);
  }
  // rows that the tile has at least twice (the same shape, as many, the same step to 0.2 mm) are made meshes of their own; the others go back to their pieces
  const rowBins = new Map<string, { sh: Shape; k: number; step: number[]; rows: Row[] }[]>(), rowShapes: Shape[] = [];
  for (const r of rowsAll) {
    const key = `${shapesAll.indexOf(r.sh)} ${r.k} ${r.step.map((v) => Math.round(v * 1000)).join(" ")}`;
    let bin = rowBins.get(key);
    if (!bin) rowBins.set(key, (bin = []));
    let e = bin.find((q) => q.step.every((v, c) => Math.abs(v - r.step[c]) <= 2e-4));
    if (!e) bin.push((e = { sh: r.sh, k: r.k, step: r.step, rows: [] }));
    e.rows.push(r);
  }
  for (const bin of rowBins.values()) for (const e of bin) {
    if (e.rows.length < 2) { for (const r of e.rows) r.each.forEach((m) => { r.sh.places.push(m); r.sh.tints.push(r.tint); }); repStats.rowsBack += e.rows.length; continue; }
    const b = e.sh, nv = b.pos.length / 3, k = e.k;
    const sh: Shape = { pos: new Float32Array(nv * 3 * k), nrm: new Float32Array(nv * 3 * k), uv: new Float32Array(nv * 2 * k), col: new Uint8Array(nv * 4 * k), x: new Uint32Array(nv * k), idx: new Uint32Array(b.idx.length * k), mats: new Uint16Array(b.tris * k), tris: b.tris * k, one: b.one, places: [], tints: [] };
    for (let q = 0; q < k; q++) {
      for (let v = 0; v < nv; v++) for (let c = 0; c < 3; c++) sh.pos[(q * nv + v) * 3 + c] = b.pos[v * 3 + c] + e.step[c] * q;
      sh.nrm.set(b.nrm, q * nv * 3); sh.uv.set(b.uv, q * nv * 2); sh.col.set(b.col, q * nv * 4); sh.x.set(b.x, q * nv); sh.mats.set(b.mats, q * b.tris);
      for (let i = 0; i < b.idx.length; i++) sh.idx[q * b.idx.length + i] = b.idx[i] + q * nv;
    }
    for (const r of e.rows) { sh.places.push(r.m); sh.tints.push(r.tint); }
    rowShapes.push(sh); repStats.rows++; repStats.rowPlaces += e.rows.length;
  }
  shapesAll.push(...rowShapes);
  const named = shapesAll.filter((sh) => sh.places.length >= REP_MIN_USES).map((sh) => {
    const h = createHash("sha1");
    for (const a of [sh.pos, sh.nrm, sh.uv, sh.col, sh.x, sh.idx]) h.update(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    h.update([...sh.mats].map((m) => mats[m].name).join("|"));
    return { sh, name: `ornament ${h.digest("hex").slice(0, 16)}` };
  }).sort((a, b) => (a.name < b.name ? -1 : 1));
  for (const { sh, name } of named) {
    const k = part.mesh({ name, pos: sh.pos, nrm: sh.nrm, uv: sh.uv, col: sh.col, x: sh.x, idx: sh.idx, mats: sh.mats });
    placed.add(k);
    sh.places.forEach((m, i) => part.instance(k, m, sh.tints[i] ? { tint: sh.tints[i] } : {}));
    repStats.shared++; repStats.places += sh.places.length; repStats.sharedTris += sh.tris; repStats.drawnTris += sh.tris * sh.places.length;
  }
  const back = (l: number) => Math.round(255 * (l <= 0.0031308 ? l * 12.92 : 1.055 * l ** (1 / 2.4) - 0.055));
  for (const sh of shapesAll) {
    repStats.kinds++;
    if (!sh.places.length || sh.places.length >= REP_MIN_USES) continue;
    sh.places.forEach((m, pi) => {
    const tint = sh.tints[pi], base = once.verts, p = [0, 0, 0], n = [0, 0, 0], c = [0, 0, 0, 0];
    for (let v = 0; v < sh.pos.length / 3; v++) {
      const x = sh.pos[v * 3], y = sh.pos[v * 3 + 1], z = sh.pos[v * 3 + 2], nx = sh.nrm[v * 3], ny = sh.nrm[v * 3 + 1], nz = sh.nrm[v * 3 + 2];
      p[0] = m[0] * x + m[2] * z + m[3]; p[1] = y + m[7]; p[2] = m[8] * x + m[10] * z + m[11];
      n[0] = m[0] * nx + m[2] * nz; n[1] = ny; n[2] = m[8] * nx + m[10] * nz;
      for (let k = 0; k < 3; k++) c[k] = tint ? back(tint[k]) : sh.col[v * 4 + k];
      c[3] = sh.col[v * 4 + 3];
      once.vert(p, n, sh.uv[v * 2], sh.uv[v * 2 + 1], c, sh.x[v]);
    }
    for (let t = 0; t < sh.tris; t++) once.tri(base + sh.idx[t * 3], base + sh.idx[t * 3 + 1], base + sh.idx[t * 3 + 2], sh.mats[t]);
    repStats.once++; repStats.onceTris += sh.tris;
    });
  }
  once.write(part, "ornament once");
  shapeBins.clear(); shapesAll.length = 0; rowsAll.length = 0;
  return placed;
}

if (ROOMS_TILES) want.sort((a, b) => ITEM_TILES.indexOf(a.it) - ITEM_TILES.indexOf(b.it));
/** Writes what items gets of one tile and starts the next empty: a house's records are in the tile of its middle. */
let tileNow: string | null = null;
const tilesDone = new Set<string>();
function flushTile() {
  if (!(ROOMS_TILES || CELL) || tileNow === null) return;
  if (CELL && (!DATA || !want.length)) { FOR_ITEMS.shops.length = 0; FOR_ITEMS.windows.length = 0; tilesDone.add(tileNow); return; }
  const [i, j] = tileNow.split("_").map(Number), f = join(WORK, `rooms_for_items@${tileNow}.json`);
  // what ring C draws (windows(), not near): the glass flat 6 cm behind the face of the wall, a dark plane 1.3 m behind it and 0.3 m wider all round; no ledge, nothing hung
  const asC = { glass: 0.06, backing: 1.3, backingWider: 0.3, room: false };
  for (const q of FOR_ITEMS.shops) if (q.ring === "C") q.ringC = asC;
  for (const q of FOR_ITEMS.windows) if (q.ring === "C") Object.assign(q, { ledge: 0, ledgeTop: null, dress: "none", drawn: 0, hangsAt: null, ringC: asC });
  mkdirSync(dirname(f), { recursive: true });
  writeFileSync(f, JSON.stringify({
    about: "shop rooms and upper windows of the houses of one tile (houses.ts --rooms-tiles, FOR_ITEMS); a house's records are all in the tile of its middle, so a few lie a little outside it",
    rings: CELL ? (PLAIN ? "the city's tile as part houses@i_j has it in plain: every house as ring B's; rooms with walls, floor and ceiling only behind windows that a street sees from near (sill at most 12 m over the pavement, the street within 22 m of the wall past its half width); the others have no room and no record here" : "the city's tile as part houses@i_j has it: every house as ring A's, its rooms with walls, floor and ceiling") : "ring A and B rooms are made with walls, floor and ceiling. Ring C (houses 120 to 400 m from the block) draws no rooms: its records are the rooms ring B would make there, and ringC says what is drawn instead: the glass flat, ringC.glass m behind the face of the wall, and a dark plane ringC.backing m behind the face, ringC.backingWider m wider than the opening all round; its windows have no ledge and nothing hung",
    coords: "scene: world minus ORIGIN [830, 0, 2135], metres, x east, y up, z north", tile: tileNow,
    scene: { x: [256 * i - 128, 256 * i + 128], z: [256 * j - 128, 256 * j + 128] }, world: { x: [ORIGIN[0] + 256 * i - 128, ORIGIN[0] + 256 * i + 128], z: [ORIGIN[2] + 256 * j - 128, ORIGIN[2] + 256 * j + 128] },
    ...FOR_ITEMS,
  }));
  const by = (a: Record<string, unknown>[]) => JSON.stringify(Object.fromEntries(["A", "B", "C"].map((r) => [r, a.filter((q) => q.ring === r).length])));
  console.log("tile for items written:", tileNow, "shop rooms", FOR_ITEMS.shops.length, by(FOR_ITEMS.shops), "windows", FOR_ITEMS.windows.length, by(FOR_ITEMS.windows), f);
  tilesDone.add(tileNow);
  FOR_ITEMS.shops.length = 0; FOR_ITEMS.windows.length = 0;
}
if (CELL) tileNow = `${CELL[0]}_${CELL[1]}`;
for (const w of want) {
  const { tile, json, i, d, north } = w;
  // houses@far: what stands right outside the nine tiles is seen from their streets as close as ring A; from FAR_FULL m on a house is at least that far from any eye
  const farMiddle = FAR_MODE && w.ring === "C" && w.out > FAR_FULL;
  if (ROOMS_TILES && w.it !== tileNow) { flushTile(); tileNow = w.it; }
  // for items ring C's houses are made as ring B's, for their rooms
  const ring = ROOMS_TILES && w.ring === "C" ? "B" : w.ring;
  ringTrueNow = w.ring;
  const [ti, tj] = tile.split("_").map(Number), ox = ti * 256, oz = tj * 256, near = ring === "A" || ring === "B";
  let gen: Gen[];
  houseNow = String(json.buildings![i].id); houseKeyNow = [...houseNow].reduce((a, c) => (a * 31 + c.charCodeAt(0)) % 9973, 7) + 0.5; houseUseNow = json.buildings![i].use ?? ""; shopRoomsNow = [];
  { const b = json.buildings![i], top = Math.max(...b.parts.map((p) => p.y1)); towerNow = { top, crown: b.use === "office" && top - b.base > 50 && fh(houseKeyNow * 5.3 + 0.1) < 0.67 }; } spotsNow = []; frontsNow = []; sidingNow = ring === "A" && !process.env.NO_BOARDS ? [] : null;
  shopProbe.on = near ? (spot) => spotsNow.push({ spot, ox, oz }) : null;
  // ring C is 120 m and more away: a fire escape's bars, uprights and treads would be a tenth of a pixel, so it is drawn as ring D's
  escapeLook.plain = ring === "C" || PLAIN;
  baresNow = [];
  bare.on = ring !== "D" ? (o) => baresNow.push(o) : null;
  platesNow = [];
  plates.on = near ? (o) => platesNow.push(o) : null;
  rearsNow = [];
  rears.on = near && CELL ? (o) => rearsNow.push(o) : null;
  doorsNow = []; marqueesNow = [];
  doorways.on = near ? (o) => doorsNow.push({ o, ox, oz }) : null;
  marquees.on = near ? (o) => marqueesNow.push({ o, ox, oz }) : null;
  openingsNow = [];
  openings.on = CELL ? (o) => openingsNow.push(o) : null;
  // garage doors painted over: often along the Mission's painted alleys, now and then elsewhere in the Mission and South of Market
  garageArtNow = [];
  { const dst = json.buildings![i].district, gq = houseKeyNow;
    garageArt.on = near && CELL && (dst === "mission" || dst === "soma") ? (F, u0, u1, v0, v1, w) => {
      const cx = F.x((u0 + u1) / 2, 2) + ox - ORIGIN[0], cz = F.z((u0 + u1) / 2, 2) + oz - ORIGIN[2], q = fh(gq * 0.71 + u0 * 1.37 + v0 * 0.29);
      const p = Math.max(alleyPaint(cx, cz), dst === "mission" ? 0.12 : 0.06);
      if (fh(q * 9.1 + 0.33) >= p || u1 - u0 < 1.6) return false;
      garageArtNow.push({ F, u0, u1, v0, v1, w, ox, oz, q });
      return true;
    } : null; }
  escapes.on = (F, u0, u1, y) => { const e = { a: [F.x(u0, 0) + ox - ORIGIN[0], F.z(u0, 0) + oz - ORIGIN[2]], b: [F.x(u1, 0) + ox - ORIGIN[0], F.z(u1, 0) + oz - ORIGIN[2]], y }; ESCAPES.push(e); escapeCount[ring]++; };
  if (CELL) reground(json.buildings![i], ox, oz);
  try { gen = buildTile(json, ring === "D" ? (d > FAR2 ? 2 : 1) : farMiddle ? 1 : 0, { ids: [i], fine: ring === "A" }) as unknown as Gen[]; } catch (e) { console.warn("house", tile, i, e); continue; }
  const key = near ? `house ${json.buildings![i].id}` : `${ring === "C" ? "near" : "far"} ${tile}`;
  const out = near ? new Mesh() : (byTile.get(key) ?? byTile.set(key, new Mesh()).get(key)!);
  const v0 = out.verts, f0 = out.idx.n / 3, seen: Shops = [], foot = new Foot(json.buildings![i], ox, oz);
  const hk = Number(String(json.buildings![i].id).replace(/\D/g, "")) || i;
  districtNow = json.buildings![i].district;
  condNow = condOf(hk);
  ringNow = ring;
  const boards: Board[] = [];
  if (args.includes("--probe")) probe = [];
  const winStart = FOR_ITEMS.windows.length;
  for (const g of gen) {
    if (g.name.startsWith("cut:")) continue;
    const w0 = out.idx.n;
    if (g.name.startsWith("facade_glass")) windows(out, g, ox, oz, near, false, seen, foot, ring === "D");
    else if (g.name.startsWith("facade_panes")) windows(out, g, ox, oz, near, true, seen, foot, ring === "D");
    else { solid(out, g, ox, oz, near ? boards : null); tb(`solid ${g.name.replace(/[ _]\d.*$/, "")}`, (out.idx.n - w0) / 3); }
    if (!g.name.startsWith("facade ") && g.name !== "facade") glassTris[ring] += (out.idx.n - w0) / 3;
  }
  const tm = (k: string, f: () => void) => { const a = out.idx.n; f(); tb(k, (out.idx.n - a) / 3); };
  tm("bay rooms", () => bayRooms(out, foot, probe));
  tm("close fronts", () => closeFront(out, frontsNow));
  frontsNow = [];
  tm("aviation lamps", () => beacons(out, json.buildings![i], ox, oz));
  if ((ring === "A" || ring === "B") && !process.env.NO_ROOFS) tm("roof tops", () => roofTops(out, json.buildings![i], ox, oz, hk));
  if (sidingNow) { boardUp(out, f0, sidingNow, foot); sidingNow = null; }
  if (!process.env.NO_BARE) tm("bare walls", () => { dressNow.ghost = dressNow.sign = dressNow.mural = 0; baresNow.forEach((o, k) => dressBare(out, o, ox, oz, ring, hk * 7 + k * 131, hk)); });
  if (near && !process.env.NO_YEARS) tm("rust tags cracks", () => { rusts(out, ox, oz, hk); streetTags(out, f0, foot, hk, ring === "A"); cracks(out, f0); });
  cracksNow = [];
  grounded(out, f0);
  if (near && !process.env.NO_YEARS) tm("years", () => years(out, f0, hk));
  if (near && !process.env.NO_DOORS) tm("entrances", () => entrances(out, f0, ring === "A"));
  if (process.env.SLABS && String(json.buildings![i].id) === process.env.SLABS) {
    // what of this house stands out of its outline, tilted: by material and how far out
    const P = out.pos.a, N = out.nrm.a, I = out.idx.a, C = out.col.a, X = out.x.a, groups = new Map<string, { n: number; box: number[]; col: number[]; nrm: number[]; out: number; x: number }>();
    for (let q = f0; q < out.idx.n / 3; q++) {
      const v = [I[q * 3], I[q * 3 + 1], I[q * 3 + 2]], c = [0, 1, 2].map((k) => (P[v[0] * 3 + k] + P[v[1] * 3 + k] + P[v[2] * 3 + k]) / 3), ny = N[v[0] * 3 + 1];
      if (foot.solid(c[0], c[2])) continue;
      const e = foot.nearest(c[0], c[2]), d = (c[0] - e.o[0]) * e.n[0] + (c[2] - e.o[1]) * e.n[2];
      if (d < 0.45) continue;
      const key = `${mats[out.mats.a[q]].name} ny ${ny.toFixed(1)} out ${d.toFixed(0)}`;
      const g = groups.get(key) ?? { n: 0, box: [1e9, 1e9, 1e9, -1e9, -1e9, -1e9], col: [...C.slice(v[0] * 4, v[0] * 4 + 4)], nrm: [N[v[0] * 3], ny, N[v[0] * 3 + 2]].map((x) => +x.toFixed(2)), out: d, x: X[v[0]] };
      g.n++; g.out = Math.max(g.out, d);
      for (const w of v) for (let k = 0; k < 3; k++) { g.box[k] = Math.min(g.box[k], P[w * 3 + k]); g.box[k + 3] = Math.max(g.box[k + 3], P[w * 3 + k]); }
      groups.set(key, g);
    }
    for (const [k, g] of [...groups].sort((a, b) => b[1].out - a[1].out).slice(0, 40)) console.log("out:", k, g.n, g.box.map((x) => x.toFixed(2)).join(" "), "col", g.col.join(","), "n", g.nrm.join(","), "x", g.x & 255, g.x >> 8);
  }
  if (process.env.ROOMCHECK && near) roomCheck(out, f0, json.buildings![i], ox, oz);
  if (CELL) doorsOf(ox, oz);
  if (boards.length) tm("signs", () => { signs(out, boards, ring === "A"); boards.length = 0; });
  if (garageArtNow.length) tm("garage murals", () => garageMurals(out));
  if (rearsNow.length && !process.env.NO_YARDS) tm("yards", () => backyards(out, ox, oz, hk, ring === "A"));
  if (shopRoomsNow.length) tm("empty shops", () => { emptyShops(out); shopsForItems(); });
  if (near && districtNow === "chinatown" && !process.env.NO_CHINA) tm("chinatown", () => { chinatown(out, f0, foot, hk, winStart, ring === "A"); chinaSigns(out, foot, seen, hk, ring === "A"); });
  if (near && districtNow === "jackson" && !process.env.NO_DISTRICTS) jackson(out, f0, foot, hk, winStart, ring === "A");
  if (near && districtNow === "fidi" && !process.env.NO_DISTRICTS) fidi(out, f0, foot, hk);
  if (ring === "A" && WIRE_STREETS.length && !process.env.NO_WIRES) wiring(out, f0, foot, Number(String(json.buildings![i].id).replace(/\D/g, "")) || i);
  if (near && STREETS.length) tm("blade signs", () => bladeSigns(out, foot, seen, Number(String(json.buildings![i].id).replace(/\D/g, "")) || i, ring === "A"));
  if (probe) {
    const b = json.buildings![i], outside = probe;
    if (outside.length) console.log("rooms outside", b.id, b.style, `${outside.length}/${probe.length}`, JSON.stringify(outside.slice(0, 2).map((q) => q.map((v) => +v.toFixed(2)))));
  }
  if (process.env.NANCHECK) { const seenM = new Set<string>(); for (let q = f0; q < out.idx.n / 3; q++) for (let c = 0; c < 3; c++) { const v = out.idx.a[q * 3 + c]; if (!Number.isFinite(out.pos.a[v * 3]) || !Number.isFinite(out.nrm.a[v * 3]) || Math.abs(Math.hypot(out.nrm.a[v * 3], out.nrm.a[v * 3 + 1], out.nrm.a[v * 3 + 2]) - 1) > 0.01) seenM.add(mats[out.mats.a[q]].name); } if (seenM.size) console.log("bad", json.buildings![i].id, [...seenM].join(", ")); }
  if (TUNNEL) carveTunnel(out, f0);
  tally[ring][0] += out.verts - v0; tally[ring][1] += out.idx.n / 3 - f0;
  if (north) { northTally[0] += out.verts - v0; northTally[1] += out.idx.n / 3 - f0; }
  if (FAR_MODE && w.ring === "C") { const l = farMiddle ? farLevels.middle : farLevels.full; l[0]++; l[1] += out.idx.n / 3 - f0; }
  if (ring === "D") { const band = d < 600 ? "<600" : d < 800 ? "<800" : d < 1200 ? "<1200" : d < 2000 ? "<2000" : "more"; byFar[band] = (byFar[band] ?? 0) + out.idx.n / 3 - f0; }
  if (near && part) (REPEAT ? tmLift(out) : out).write(part, key);
  if (++made % 500 === 0) console.log(made, "of", want.length, `${((Date.now() - t0) / 1000).toFixed(0)} s`, JSON.stringify(tally));
}
flushTile();
for (const t of ITEM_TILES) if (ROOMS_TILES && !tilesDone.has(t)) { tileNow = t; flushTile(); }
for (const [key, m] of byTile) if (part) m.write(part, key);
if (part && !TILE_MODE && ONLY.includes("A") && ONLY.includes("B")) {
  const f = process.env.SF_ITEMS_OUT ?? join(HOME, "scratch-ref/sf-drive/work/houses/rooms_for_items.json");
  mkdirSync(dirname(f), { recursive: true });
  writeFileSync(f, JSON.stringify({ about: "shop rooms and upper windows of part houses, rings A and B (houses.ts, FOR_ITEMS)", coords: "scene: world minus ORIGIN [830, 0, 2135], metres, x east, y up, z north", ...FOR_ITEMS }));
  console.log("for items:", FOR_ITEMS.shops.length, "shop rooms,", FOR_ITEMS.windows.length, "windows, in", f);
}
if (part && bladeOut.idx.n) bladeOut.write(part, "blade signs");
console.log("blade signs:", blades.length, "triangles", bladeTris, "things of items and props in the way read:", OBST.length, "places given up for a fire escape:", bladeEscapes);
console.log("cables and conduits on ring A's fronts:", JSON.stringify(wireStats));
if (TUNNEL) console.log("houses cut for the Broadway tunnel's bores:", JSON.stringify(tunnelStats));
console.log("chinatown:", JSON.stringify(chinaStats), "jackson square and the financial district:", JSON.stringify(districtStats));
console.log("yards behind houses of flats:", JSON.stringify(yardStats));
console.log("built in by trade, and gyms:", JSON.stringify(tradeStats));
console.log("shop names (asked, made, tries, none found):", JSON.stringify(nameStats), "on glass and small blades:", JSON.stringify(glassStats));
console.log("street floors by part of town: roll-down shutters", JSON.stringify(shutStats), "murals on garage doors, alley walls, other Mission walls", JSON.stringify(artStats));
if (CELL && !DRY && DATA && want.length) {
  const f = join(WORK, `doors@${CELL[0]}_${CELL[1]}.json`);
  mkdirSync(dirname(f), { recursive: true });
  writeFileSync(f, JSON.stringify({
    about: "street doors, shop doors and garages of the houses of one tile (houses.ts): from and to the ends of the opening along the wall, n its outward normal, y the floor at the door, out how far steps or a stoop reach onto the walk (0: none)",
    coords: "scene: world minus ORIGIN [830, 0, 2135], metres, x east, y up, z north", tile: `${CELL[0]}_${CELL[1]}`, finish: FINISH, doors: DOORS,
  }));
  console.log("doors:", JSON.stringify(DOORS.reduce((o, d) => ((o[d.kind] = (o[d.kind] ?? 0) + 1), o), {} as Record<string, number>)), f);
}
if (CELL && !DRY && DATA && want.length) {
  const f = join(WORK, `lantern_hooks@${CELL[0]}_${CELL[1]}.json`);
  writeFileSync(f, JSON.stringify({ about: "eye bolts on Chinatown's fronts along Grant Avenue for lanterns strung across the street (houses.ts, chinatown): the eye's middle, the wall's outward normal", coords: "scene: world minus ORIGIN [830, 0, 2135], metres, x east, y up, z north", tile: `${CELL[0]}_${CELL[1]}`, hooks: HOOKS }));
  console.log("lantern hooks:", HOOKS.length, f);
}
console.log("walls towards neighbours, seen:", JSON.stringify(bareStats));
console.log("houses new, middling, run down:", yearStats.houses.join(", "), "pieces of wall under a sill, cornice, belt or bay found here:", yearStats.drips, "of", yearStats.pieces);
console.log("empty shops:", JSON.stringify(emptyStats));
if (CELL) console.log("tile", PART_NAME, "fronts on GROUND's ground:", regroundStats.fronts, "of them side or back walls along an alley or lane, now fronts:", regroundStats.alleys, "of those party walls with the walk before them:", regroundStats.party, regroundStats.partyM.toFixed(0), "m, longest", regroundStats.partyAt.sort((a, c) => c[0] - a[0]).slice(0, 5).map((v) => v[1]).join("; "), "mean move at their start", (regroundStats.moved / Math.max(1, regroundStats.fronts)).toFixed(3), "m, most", regroundStats.most.toFixed(2), "m");
console.log("front doors:", JSON.stringify(entStats), "room depths given up for a door's recess:", roomsByDoors, "houses with the city's numbers:", Object.keys(ADDR).length);
console.log("window panes:", JSON.stringify(paneStats), "dressed in other cuts:", JSON.stringify(dressCuts), "cats:", JSON.stringify(catStats), "floor lamps:", floorLamps);
console.log("tags at the street:", JSON.stringify(tagStats), "rust under tie-rod plates:", JSON.stringify(rustStats), "cracks from window corners:", JSON.stringify(crackStats));
console.log("fire escapes by ring", escapeCount, "blade signs within 0.8 m of one along its wall (must be 0):", blades.filter((b) => byEscape([b.x, b.z])).length);
console.log("window walls whose normal points the other way than their corners (glass, shop panes):", flips);
console.log("shop rooms that ITEMS lights with lamps of their own (no panels from here):", shopsLitByItems, "of their lamps read:", [...theirLamps.values()].reduce((s, v) => s + v.length, 0));
console.log("windows dressed (none, sheer, roller, venetian, curtains, curtains and sheer, heavy):", dressed.join(", "));
console.log("sign boards (plain, lamps, box, letters, halo, neon, lenses):", signCount.join(", "), "triangles", signTris, signTrisBy.join(", "));
neonFlush();
console.log("neon: points along the tubes", neonStats.points, "lamps after joining those of one face within", neonStats.reach, "m:", neonStats.lamps, "lights in all", part?.json.lights.length);
console.log("lights for signs (neon lamps, lit letters, halos, light boxes):", signLights.join(", "));
console.log("insides of shops:", JSON.stringify(insideCount), "floors", JSON.stringify(insideFloors), "shop panes whose room is another shop's:", roomsCovered, "later panes of such a shop that room is not behind:", roomsAlone);
{ const s = [...hagLow].sort((a, b) => a - b), at = (q: number) => s[Math.floor(q * (s.length - 1))]?.toFixed(2); console.log("lowest wall point of a house over the pavement, m (5, 25, 50, 75, 95%):", [0.05, 0.25, 0.5, 0.75, 0.95].map(at).join(", ")); }
console.log("rooms", roomsMade, "of them with the ceiling lowered under a lower part:", roomsLowered, "no room fits (a dark wall instead):", roomsLeft, "dark walls", darks);
console.log("plain lights of offices: strips", stripCount.runs, "holding", stripCount.windows, "of", stripCount.all, "windows of level 2;", "crowns floodlit (walls)", stripCount.crowns, "aviation lamps", stripCount.beacons, "curtain wall uprights", stripCount.mullions);
console.log("on flat roofs:", JSON.stringify(roofStats));
console.log("plain homes' windows: plants", plainStats.plants, "lamps", plainStats.lamps, "air conditioners", plainStats.coolers, "; roofs over doors with numbers", entStats.marquees);
console.log("shop fronts closed down to their panes:", closedFronts, "panes partly beside their room, dark behind that part:", closedBeside, "room ends walled between glass and front:", closedJambs, "bay sides walled:", baySides);
console.log("ring D by distance from the block", JSON.stringify(byFar));
if (FAR_MODE) console.log(`ring C of houses@far: houses and triangles made in full (within ${FAR_FULL} m of the nine tiles), in middle forms (further):`, JSON.stringify(farLevels));
console.log("siding as boards: walls", sidingStats.walls, "triangles", sidingStats.tris, "left flat: not upright or their picture aslant", sidingStats.kept, "not on a street front", sidingStats.back, "wholly higher than", BOARDS_HIGH, "m", sidingStats.high, JSON.stringify(sidingStats.why));
console.log("plain windows (in full near a street, a street's upper floors, unseen or over 40 m):", plainCount.join(", "), "rooms whose back wall shines when lit:", roomGlow.rooms, "lumens taken from their lamps:", Math.round(roomGlow.lumens), "offices over the ground floor lit by their panels and back wall alone:", officeLampless);
if (process.env.TRI_PROFILE) console.log("triangles by what made them:", JSON.stringify(Object.entries(triBy).sort((x, y) => y[1] - x[1]).map(([k, v]) => [k, Math.round(v)])));
console.log("vertices and triangles by ring", JSON.stringify(tally), "of them from windows", JSON.stringify(glassTris), `${((Date.now() - t0) / 1000).toFixed(0)} s`);
console.log("of them in ring C's northern rows (vertices, triangles)", JSON.stringify(northTally));
if (sinkProfile.size) {
  const rows = [...sinkProfile].sort((x, y) => y[1] - x[1]), tot = rows.reduce((t, r) => t + r[1], 0);
  const by = new Map<string, number>();
  for (const [k, v] of rows) { const l = k.split("|")[0]; by.set(l, (by.get(l) ?? 0) + v); }
  console.log("generator triangles drawn, by layer:", JSON.stringify([...by].sort((x, y) => y[1] - x[1]).slice(0, 12).map(([l, v]) => [l, Math.round(v)])), "of", Math.round(tot));
  for (const [k, v] of rows.slice(0, Number(process.env.SINK_PROFILE) > 1 ? Number(process.env.SINK_PROFILE) : 80)) console.log("profile", Math.round(v), k);
}
if (part && !part.json.meshes.length) {
  // a tile without houses gets no part (CONTRACT.md, "The whole map"); one made before stays where it is
  closeSync(part.fd); rmSync(part.dir, { recursive: true, force: true });
  console.log(`${PART_NAME}: no houses, no part`);
} else if (part) {
  for (const { m } of mats) part.material(m);
  const placed = REPEAT ? placeShapes() : new Set<number>();
  if (REPEAT) console.log("ornament as things: triangles taken out of the houses", repStats.lifted, "pieces looked at", repStats.pieces, "left in: triangles of small pieces", repStats.small, "of large ones", repStats.large, "shapes", repStats.kinds, "of them placed", repStats.shared, "times", repStats.places, "with triangles", repStats.sharedTris, "drawn", repStats.drawnTris, "once (back in a mesh of the tile)", repStats.once, "triangles", repStats.onceTris, "pieces compared", repStats.compared, "rows made meshes", repStats.rows, "placed", repStats.rowPlaces, "rows back to their pieces", repStats.rowsBack, `${(liftMs / 1000).toFixed(1)} s`);
  part.json.meshes.forEach((_m: unknown, k: number) => { if (!placed.has(k)) part.instance(k); });
  if (CELL) writeFileSync(join(part.dir, "yards.json"), JSON.stringify({ about: "yards behind houses of flats (houses.ts backyards): world x, z of the rear wall's ends, outward normal, depth free of houses and streets (m), ground height, and what stands in it (fence, shed, stairs); for ITEMS' trees", yards: yardsOut }));
  part.done();
}
