/**
 * Where the crowd walks, for one tile of the city (CONTRACT.md, "The whole map"): walk@i_j/crowd.bin beside walk.bin (export/walk_tile.mjs calls crowdTile() for each tile it
 * makes; engine/src/crowd/net.ts add() reads it, the page puts the tiles round the eye together).
 * round7's data/walks.bin (pipeline/walks.py: lines along the kerbs and over the crossings, joined at nodes) for the edges whose middle point lies in the tile, as
 * walkers_net.mjs cuts them for the nine tiles of the block, but with the whole city's numbers: edges, nodes and lights keep the ids they have in walks.bin, so that tiles
 * fit together where they meet and a person keeps their edge while tiles come and go. Heights again from the ground as drawn (groundPoint of walk_tile.mjs: the tile a point
 * lies in, its ground part, else the round's heights), the round's own where that has nothing or is more than 3 m off. The bus stops in the tile; the lights' windows the edges
 * use; what stands beside the lines (data/walks/{tile}.bin, pipeline/walk_things.py) on the edges kept.
 * How busy a line is (the edge's spare byte, `busy`, 50 = as its shops and offices say): more on Market Street, in Chinatown, round Union Square and the Ferry Building,
 * on Castro, Haight, Valencia, 24th and Mission Streets; fewer on steep residential streets.
 *
 * The file, little-endian: u32 length of the head, the head (JSON, padded with spaces to 4 bytes):
 *   { tile: [i, j], edges, points, stops, things, all: { edges, nodes, lights } (the city's counts), lights: [[id, plan]], start, clear }
 * then per edge its id in the city (u32); per edge 32 bytes as walks.bin has them (nodes a, b: u32, the city's; first point: u32, in this file; points: u16; kind, shops: u8;
 * light: i16, the city's; desks, busy: u8; x, z, y of the first point: f32, scene); per stop 20 bytes (x, y, z, heading, roof: f32); per point 10 bytes (x, z, y from the
 * edge's first in cm: i16; free width left and right in dm, the ground's tilt across in 1/500: i8; one byte free); padding to 4; per thing 16 bytes (edge in this file: u32;
 * from, to along it: f32; from, to across it in cm: i16), by edge and then by where it begins.
 */
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { ORIGIN, PARTS } from './part.mjs';

const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
const TILE = 256, CENTRE = [830, 2135];
/** the engine's tile of a world point (on a border: the one east or north of it) */
const tileOf = (x, z) => [Math.floor((x - CENTRE[0] + TILE / 2) / TILE), Math.floor((z - CENTRE[1] + TILE / 2) / TILE)];

let city = null;
/** walks.bin once: its head, a view, where edges, stops and points begin; the traffic's clock; where each busy place is */
function cityOf() {
  if (city) return city;
  const file = readFileSync(join(R7, 'data/walks.bin')), v = new DataView(file.buffer, file.byteOffset, file.byteLength), L = v.getUint32(0, true);
  const head = JSON.parse(file.subarray(4, 4 + L).toString('utf8')), e0 = 4 + L, s0 = e0 + head.edges * 32, p0 = s0 + head.stops * 20;
  const tj = join(PARTS, 'traffic', 'moves.json'), traffic = existsSync(tj) ? JSON.parse(readFileSync(tj, 'utf8')) : null;
  // which engine tile each edge's middle point lies in
  const home = new Map();
  for (let e = 0; e < head.edges; e++) {
    const o = e0 + e * 32, f = v.getUint32(o + 8, true), n = v.getUint16(o + 12, true), q = p0 + (f + (n >> 1)) * 10;
    const k = tileOf(v.getFloat32(o + 20, true) + v.getInt16(q, true) / 100, v.getFloat32(o + 24, true) + v.getInt16(q + 2, true) / 100).join('_');
    (home.get(k) ?? home.set(k, []).get(k)).push(e);
  }
  city = { v, head, e0, s0, p0, home, start: traffic?.start ?? 0, clear: traffic?.clear ?? 11, busy: busyPlaces() };
  return city;
}

/**
 * Busy places, world metres: lines of named streets (all of a street, or the stretch inside a box) and boxes and circles round places, each with how many more people
 * walk there than its shops and offices alone bring. The boxes are found where the streets that bound them cross (round7's road graph), so they follow the map.
 */
function busyPlaces() {
  const g = JSON.parse(readFileSync(join(R7, 'data/roadgraph.json'), 'utf8')), byName = new Map();
  for (const e of g.edges) if (e.name) (byName.get(e.name) ?? byName.set(e.name, []).get(e.name)).push(e.points);
  /** where two named streets come nearest (their crossing) */
  const cross = (a, b) => {
    let best = Infinity, at = null;
    for (const p of byName.get(a) ?? []) for (const q of byName.get(b) ?? []) for (const u of p) for (const w of q) { const d = (u[0] - w[0]) ** 2 + (u[1] - w[1]) ** 2; if (d < best) { best = d; at = [(u[0] + w[0]) / 2, (u[1] + w[1]) / 2]; } }
    return best < 40 * 40 ? at : null;
  };
  const boxOf = (corners, grow) => { const c = corners.filter(Boolean); if (c.length < 2) return null; return [Math.min(...c.map((p) => p[0])) - grow, Math.min(...c.map((p) => p[1])) - grow, Math.max(...c.map((p) => p[0])) + grow, Math.max(...c.map((p) => p[1])) + grow]; };
  const chinatown = boxOf([cross('California Street', 'Kearny Street'), cross('California Street', 'Powell Street'), cross('Broadway', 'Kearny Street'), cross('Broadway', 'Powell Street')], 10);
  const union = boxOf([cross('Geary Street', 'Stockton Street'), cross('Geary Street', 'Powell Street'), cross('Post Street', 'Stockton Street'), cross('Post Street', 'Powell Street')], 90);
  const castro = boxOf([cross('Castro Street', 'Market Street'), cross('Castro Street', '19th Street'), cross('18th Street', 'Noe Street'), cross('18th Street', 'Diamond Street')], 15);
  const ferry = JSON.parse(readFileSync(join(R7, 'data/landmarks.json'), 'utf8')).landmarks.find((l) => l.name === 'ferry_building');
  const lines = (names, within, mult, box = null) => ({ lines: names.flatMap((n) => byName.get(n) ?? []), within, mult, box });
  return [
    ...(chinatown ? [{ box: chinatown, mult: 2.4 }] : []),
    ...(union ? [{ box: union, mult: 2.0 }] : []),
    ...(ferry ? [{ at: [ferry.x, ferry.z], r: 260, mult: 2.2 }] : []),
    lines(['Market Street'], 28, 2.0),
    ...(castro ? [{ box: castro, mult: 1.7 }] : []),
    lines(['Haight Street', 'Valencia Street', '24th Street', 'Mission Street', 'Columbus Avenue', 'Polk Street', 'Chestnut Street', 'Union Street', 'Fillmore Street'], 22, 1.35),
  ].filter((b) => b.box || b.at || b.lines?.length);
}

/** how much busier than its shops and offices say a line is whose points are pts (world [x, z, y][]), shops and desks 0..255 */
function busyOf(pts, shops, desks) {
  const c = cityOf().busy, m = pts[pts.length >> 1];
  let mult = 1;
  for (const b of c) {
    let inside = false;
    if (b.box) inside = m[0] >= b.box[0] && m[0] <= b.box[2] && m[1] >= b.box[1] && m[1] <= b.box[3];
    else if (b.at) inside = Math.hypot(m[0] - b.at[0], m[1] - b.at[1]) < b.r;
    else for (const L of b.lines) {
      for (let k = 0; k + 1 < L.length && !inside; k++) {
        const ax = L[k][0], az = L[k][1], X = L[k + 1][0] - ax, Z = L[k + 1][1] - az, l = X * X + Z * Z || 1e-6, t = Math.min(1, Math.max(0, ((m[0] - ax) * X + (m[1] - az) * Z) / l));
        inside = (m[0] - ax - X * t) ** 2 + (m[1] - az - Z * t) ** 2 < b.within * b.within;
      }
      if (inside) break;
    }
    if (inside) mult = Math.max(mult, b.mult);
  }
  // steep and quiet: the residential hills
  let rise = 0, run = 0;
  for (let k = 1; k < pts.length; k++) { const d = Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]); run += d; rise += Math.abs(pts[k][2] - pts[k - 1][2]); }
  const grade = run > 1 ? rise / run : 0, quiet = shops < 25 && desks < 25;
  if (mult === 1) mult *= (grade > 0.15 ? 0.35 : grade > 0.09 ? 0.6 : 1) * (quiet ? 0.75 : 1);
  return Math.max(1, Math.min(255, Math.round(mult * 50)));
}

/** The crowd's file of tile (i, j), or null if no line has its middle in it. `groundPoint(x, z)` (world) -> [y (NaN: none), kind]. */
export function crowdTile(i, j, groundPoint) {
  const C = cityOf(), { v, head, e0, s0, p0 } = C, mine = C.home.get(`${i}_${j}`) ?? [];
  if (!mine.length) return null;
  const local = new Map(mine.map((e, k) => [e, k]));
  let points = 0; for (const e of mine) points += v.getUint16(e0 + e * 32 + 12, true);
  const ids = new Uint32Array(mine.length), edges = new DataView(new ArrayBuffer(mine.length * 32)), pts = new DataView(new ArrayBuffer(points * 10)), lights = new Set();
  let at = 0, drawn = 0, own = 0;
  mine.forEach((e, k) => {
    const o = e0 + e * 32, d = k * 32, x = v.getFloat32(o + 20, true), z = v.getFloat32(o + 24, true), y = v.getFloat32(o + 28, true), f = v.getUint32(o + 8, true), n = v.getUint16(o + 12, true);
    ids[k] = e;
    for (let b = 0; b < 32; b++) edges.setUint8(d + b, v.getUint8(o + b));
    edges.setUint32(d + 8, at, true);
    const g = v.getInt16(o + 16, true); if (g >= 0) lights.add(g);
    const world = [];
    for (let q = 0; q < n; q++) {
      const r = p0 + (f + q) * 10, px = x + v.getInt16(r, true) / 100, pz = z + v.getInt16(r + 2, true) / 100, ry = y + v.getInt16(r + 4, true) / 100, [gy] = groundPoint(px, pz);
      const py = Number.isFinite(gy) && Math.abs(gy - ry) <= 3 ? (drawn++, gy) : (own++, ry);
      world.push([px, pz, py]);
    }
    const [fx, fz, fy] = world[0];
    edges.setFloat32(d + 20, fx - ORIGIN[0], true); edges.setFloat32(d + 24, fz - ORIGIN[2], true); edges.setFloat32(d + 28, fy, true);
    const bx = edges.getFloat32(d + 20, true) + ORIGIN[0], bz = edges.getFloat32(d + 24, true) + ORIGIN[2];
    world.forEach(([px, pz, py], q) => {
      const w = (at + q) * 10, r = p0 + (f + q) * 10;
      pts.setInt16(w, Math.round((px - bx) * 100), true); pts.setInt16(w + 2, Math.round((pz - bz) * 100), true); pts.setInt16(w + 4, Math.round((py - fy) * 100), true);
      for (let b = 6; b < 10; b++) pts.setUint8(w + b, v.getUint8(r + b));
    });
    edges.setUint8(d + 19, busyOf(world, v.getUint8(o + 15), v.getUint8(o + 18)));
    at += n;
  });

  // bus stops whose pole lies in the tile
  const stops = [];
  for (let s = 0; s < head.stops; s++) {
    const o = s0 + s * 20, x = v.getFloat32(o, true), z = v.getFloat32(o + 8, true), [ti, tj] = tileOf(x, z);
    if (ti !== i || tj !== j) continue;
    const [gy] = groundPoint(x, z), ry = v.getFloat32(o + 4, true);
    stops.push([x - ORIGIN[0], Number.isFinite(gy) && Math.abs(gy - ry) <= 3 ? gy : ry, z - ORIGIN[2], v.getFloat32(o + 12, true), v.getFloat32(o + 16, true)]);
  }

  // what stands beside the lines: the round's tiles of things (by its own grid of 256 m from 0) that the tile's edges may reach into
  const things = [], wx0 = CENTRE[0] + TILE * i - TILE / 2, wz0 = CENTRE[1] + TILE * j - TILE / 2, reach = 300;
  for (let gj = Math.floor((wz0 - reach) / 256); gj <= Math.floor((wz0 + TILE + reach) / 256); gj++) for (let gi = Math.floor((wx0 - reach) / 256); gi <= Math.floor((wx0 + TILE + reach) / 256); gi++) {
    const f = join(R7, `data/walks/${gi}_${gj}.bin`); if (!existsSync(f)) continue;
    const b = readFileSync(f), w = new DataView(b.buffer, b.byteOffset, b.byteLength);
    if (b.length < 8 || w.getUint32(0, true) !== head.points) continue;
    for (let k = 0, o = 8; k < w.getUint32(4, true); k++, o += 16) { const e = local.get(w.getUint32(o, true)); if (e !== undefined) things.push([e, w.getFloat32(o + 4, true), w.getFloat32(o + 8, true), w.getInt16(o + 12, true), w.getInt16(o + 14, true)]); }
  }
  things.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const tv = new DataView(new ArrayBuffer(things.length * 16));
  things.forEach((t, k) => { const o = k * 16; tv.setUint32(o, t[0], true); tv.setFloat32(o + 4, t[1], true); tv.setFloat32(o + 8, t[2], true); tv.setInt16(o + 12, t[3], true); tv.setInt16(o + 14, t[4], true); });

  const sv = new DataView(new ArrayBuffer(stops.length * 20));
  stops.forEach((s, k) => s.forEach((x, q) => sv.setFloat32(k * 20 + q * 4, x, true)));
  let json = Buffer.from(JSON.stringify({ tile: [i, j], edges: mine.length, points, stops: stops.length, things: things.length, all: { edges: head.edges, nodes: head.nodes, lights: head.lights.length }, lights: [...lights].sort((a, b) => a - b).map((g) => [g, head.lights[g]]), start: C.start, clear: C.clear }));
  json = Buffer.concat([json, Buffer.alloc(-json.length & 3, 32)]);
  const len = Buffer.alloc(4); len.writeUInt32LE(json.length);
  const file = Buffer.concat([len, json, Buffer.from(ids.buffer), Buffer.from(edges.buffer), Buffer.from(sv.buffer), Buffer.from(pts.buffer), Buffer.alloc(-(points * 10) & 3), Buffer.from(tv.buffer)]);
  const busy = [0, 0, 0]; for (let k = 0; k < mine.length; k++) { const b = edges.getUint8(k * 32 + 19); busy[b > 50 ? 2 : b < 50 ? 0 : 1]++; }
  return { file, text: `crowd: ${mine.length} edges, ${points} points (heights ${drawn} drawn, ${own} the round's), ${stops.length} stops, ${lights.size} lights, ${things.length} things; busier ${busy[2]}, as they are ${busy[1]}, quieter ${busy[0]}` };
}
