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
 *   { tile: [i, j], edges, points, stops, things, rests, green, all: { edges, nodes, lights } (the city's counts), lights: [[id, plan]], start, clear }
 * then per edge its id in the city (u32); per edge 32 bytes as walks.bin has them (nodes a, b: u32, the city's; first point: u32, in this file; points: u16; kind, shops: u8;
 * light: i16, the city's; desks, busy: u8; x, z, y of the first point: f32, scene); per stop 20 bytes (x, y, z, heading, roof: f32); per point 10 bytes (x, z, y from the
 * edge's first in cm: i16; free width left and right in dm, the ground's tilt across in 1/500: i8; one byte free); padding to 4; per thing 16 bytes (edge in this file: u32;
 * from, to along it: f32; from, to across it in cm: i16), by edge and then by where it begins; per place to rest 20 bytes (x, y, z: f32, scene, y the seat's top or
 * the ground; heading the way one sits there: i16, 1/10000 rad; kind: u8, SEAT, STOOL, LAWN; size: u8, a lawn's people, a seat's places on its look; the ground's rise
 * to x and to z: i8, 1/100; two bytes free); per edge a byte, how much it is the joggers' (255 all), padding to 4. Head: `rests` (their count) and `green` (true)
 * where the file has these.
 */
import { readFileSync, existsSync } from 'node:fs';
import { inflateSync } from 'node:zlib';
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

let roads = null;
/** the lines of round7's road graph by street name (world [x, z] points), read once */
function roadsByName() {
  if (roads) return roads;
  const g = JSON.parse(readFileSync(join(R7, 'data/roadgraph.json'), 'utf8'));
  roads = new Map();
  for (const e of g.edges) if (e.name) (roads.get(e.name) ?? roads.set(e.name, []).get(e.name)).push(e.points);
  return roads;
}

/**
 * Busy places, world metres: lines of named streets (all of a street, or the stretch inside a box) and boxes and circles round places, each with how many more people
 * walk there than its shops and offices alone bring. The boxes are found where the streets that bound them cross (round7's road graph), so they follow the map.
 */
function busyPlaces() {
  const byName = roadsByName();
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

// ---------------------------------------------------------------- where the crowd rests (src/crowd/sim.ts)

/** what a place to rest is: a seat with a back, one without (a stool, a backless bench, a picnic table's bench), a spot on a lawn */
export const SEAT = 0, STOOL = 1, LAWN = 2;
/**
 * The places to sit of each look of round7's outdoor seating (items: `kind.variant`) and of the props bench (`bench.variant`), in the look's own frame (it faces
 * +z at heading 0, its +x is the heading's right): [x, z of the seat's front edge in the middle of the place, y of the seat, facing (0 +z, 1 -z, 2 +x, 3 -x), back].
 * Measured on their meshes (round7 assets/items/lib/*.l0.sfm; assets/props/bench.glb as engine/export/glb.mjs reads it): the horizontal surfaces 0.36 to 0.56 m up,
 * at least 0.2 m deep, joined where a bar splits them; a back where the mesh rises 0.25 to 0.6 m over one edge (chairs without one left out); a seat without a back
 * away from the middle faces it (a table's benches and stools); one place per 0.6 m of a bench.
 */
const SEATS = {
  'cafe_chair.0': [[0.0,0.3,0.45,0,1]],
  'cafe_chair.1': [[0.0,0.3,0.447,0,1]],
  'cafe_chair.2': [[0.0,0.2,0.45,0,1]],
  'cafe_chair.4': [[0.0,0.35,0.407,0,1]],
  'cafe_chair.5': [[0.0,0.35,0.43,0,1]],
  'cafe_chair.6': [[0.0,0.25,0.451,0,1]],
  'cafe_chair.8': [[0.0,0.3,0.434,0,1]],
  'cafe_chair.9': [[0.0,0.35,0.438,0,1]],
  'cafe_chair.10': [[0.0,0.25,0.475,0,1]],
  'folding_chair.0': [[0.0,0.2,0.436,0,1]],
  'folding_chair.1': [[0.0,0.2,0.437,0,1]],
  'folding_chair.2': [[0.0,0.25,0.454,0,1]],
  'folding_chair.3': [[0.0,0.25,0.454,0,1]],
  'folding_chair.4': [[0.0,0.2,0.514,0,1]],
  'folding_chair.5': [[0.0,0.2,0.492,0,1]],
  'folding_chair.6': [[0.0,0.25,0.486,0,1]],
  'folding_chair.7': [[0.0,0.25,0.465,0,1]],
  'monobloc_chair.0': [[0.0,0.3,0.432,0,1]],
  'monobloc_chair.1': [[0.0,0.3,0.432,0,1]],
  'monobloc_chair.3': [[0.0,0.3,0.518,0,1]],
  'monobloc_chair.4': [[0.0,0.3,0.406,0,1]],
  'monobloc_chair.5': [[0.0,0.3,0.513,0,1]],
  'monobloc_chair.7': [[0.0,0.3,0.429,0,1]],
  'monobloc_chair.8': [[0.0,0.35,0.492,0,1]],
  'garden_bench.0': [[-0.25,0.3,0.409,0,1],[0.25,0.3,0.409,0,1]],
  'garden_bench.1': [[-0.275,0.25,0.423,0,1],[0.275,0.25,0.423,0,1]],
  'garden_bench.2': [[-0.35,0.15,0.385,0,0],[0.35,0.15,0.385,0,0]],
  'garden_bench.3': [[-0.225,0.3,0.409,0,1],[0.225,0.3,0.409,0,1]],
  'stoop_bench.0': [[-0.3,0.25,0.428,0,1],[0.3,0.25,0.428,0,1]],
  'stoop_bench.1': [[-0.375,0.25,0.415,0,1],[0.375,0.25,0.415,0,1]],
  'stoop_bench.2': [[-0.375,0.2,0.386,0,0],[0.375,0.2,0.386,0,0]],
  'stoop_bench.3': [[-0.275,0.25,0.423,0,0],[0.275,0.25,0.423,0,0]],
  'stoop_bench.4': [[-0.35,0.25,0.415,0,0],[0.35,0.25,0.415,0,0]],
  'stoop_bench.6': [[-0.3,0.25,0.421,0,1],[0.3,0.25,0.421,0,1]],
  'stoop_bench.7': [[-0.35,0.25,0.455,0,1],[0.35,0.25,0.455,0,1]],
  'stoop_bench.8': [[-0.35,0.2,0.424,0,0],[0.35,0.2,0.424,0,0]],
  'stoop_bench.9': [[-0.25,0.2,0.389,0,0],[0.25,0.2,0.389,0,0]],
  'stoop_bench.10': [[-0.35,0.25,0.498,0,0],[0.35,0.25,0.498,0,0]],
  'planter_bench.0': [[-0.825,-0.25,0.377,1,1],[-0.275,-0.25,0.377,1,1],[0.275,-0.25,0.377,1,1],[0.825,-0.25,0.377,1,1]],
  'planter_bench.1': [[-0.717,0.25,0.397,0,1],[-0.05,0.25,0.397,0,1],[0.617,0.25,0.397,0,1]],
  'planter_bench.2': [[-0.388,0.1,0.388,0,0],[0.337,0.1,0.388,0,0]],
  'planter_bench.3': [[-0.738,0.25,0.41,0,0],[-0.212,0.25,0.41,0,0],[0.312,0.25,0.41,0,0],[0.838,0.25,0.41,0,0]],
  'kerb_chairs.0': [[-0.667,0.3,0.437,0,1],[0.0,0.3,0.437,0,1],[0.667,0.3,0.437,0,1]],
  'kerb_chairs.4': [[0.0,0.3,0.428,0,1]],
  'kerb_chairs.5': [[-0.567,0.3,0.498,0,1],[0.0,0.3,0.498,0,1],[0.567,0.3,0.498,0,1]],
  'picnic_table.0': [[-0.6,0.55,0.443,1,0],[0.0,0.55,0.443,1,0],[0.6,0.55,0.443,1,0],[-0.6,-0.55,0.443,0,0],[0.0,-0.55,0.443,0,0],[0.6,-0.55,0.443,0,0]],
  'picnic_table.1': [[-0.6,-0.35,0.43,2,0],[0.35,-0.6,0.43,0,0],[0.6,0.35,0.43,3,0],[-0.35,0.6,0.43,1,0]],
  'picnic_table.2': [[-0.375,0.55,0.443,1,0],[0.375,0.55,0.443,1,0],[-0.375,-0.55,0.443,0,0],[0.375,-0.55,0.443,0,0]],
  'picnic_table.3': [[-0.633,0.55,0.431,1,0],[-0.0,0.55,0.431,1,0],[0.633,0.55,0.431,1,0],[-0.633,-0.55,0.431,0,0],[-0.0,-0.55,0.431,0,0],[0.633,-0.55,0.431,0,0]],
  'picnic_table.4': [[-0.55,-0.3,0.441,2,0],[0.325,-0.5,0.441,0,0],[0.55,0.3,0.441,3,0],[-0.325,0.5,0.441,1,0]],
  'picnic_table.5': [[-0.533,0.6,0.462,1,0],[0.0,0.6,0.462,1,0],[0.533,0.6,0.462,1,0],[-0.533,-0.6,0.462,0,0],[0.0,-0.6,0.462,0,0],[0.533,-0.6,0.462,0,0]],
  'chess_table.0': [[0.0,0.65,0.417,1,0],[-0.65,0.0,0.417,2,0],[0.0,-0.65,0.417,0,0],[0.65,0.0,0.417,3,0]],
  'chess_table.1': [[0.0,0.65,0.417,1,0],[0.0,-0.65,0.417,0,0]],
  'chess_table.2': [[0.0,0.65,0.417,1,0],[-0.65,0.0,0.417,2,0],[0.0,-0.65,0.417,0,0],[0.65,0.0,0.417,3,0]],
  'bench.0': [[-0.642,0.3,0.432,0,1],[-0.025,0.3,0.432,0,1],[0.592,0.3,0.432,0,1]],
  'bench.1': [[-0.592,0.3,0.439,0,1],[0.025,0.3,0.439,0,1],[0.642,0.3,0.439,0,1]],
  'bench.2': [[-0.642,0.3,0.432,0,1],[-0.025,0.3,0.432,0,1],[0.592,0.3,0.432,0,1]],
  'bench.3': [[-0.592,0.3,0.439,0,1],[0.025,0.3,0.439,0,1],[0.642,0.3,0.439,0,1]]
};
/** metres between spots on a lawn (a grid of the world's, each moved a little within its square, so that tiles agree); a lawn is grass with LAWN_NEAR of the
 * 7 m round a spot grass too and LAWN_WIDE of the 21 m round it (not a verge or a planted strip), as round7's data/surface.png has it, not steeper than LAWN_STEEP */
const LAWN_STEP = 6, LAWN_NEAR = 0.94, LAWN_WIDE = 0.6, LAWN_STEEP = 0.35;
const SEAT_APART = 0.45;                                                                    // closer than this, two places are one (doubled benches)
/** an edge is the joggers' as far as grass lies round its middle (the share within GREEN_R m from GREEN[0], all of it from GREEN[1]), and along The Embarcadero (QUAY m) */
const GREEN_R = 25, GREEN = [0.15, 0.45], QUAY = 35;

let surface = null;
/** round7's data/surface.png, read once: 1 m a pixel, column 0 at world x -3584, row 0 at z 2560 going south; 4 grass, 8 houses. { w, h, s } */
function surfaceOf() {
  if (surface) return surface;
  const b = readFileSync(join(R7, 'data/surface.png')), idat = [];
  let o = 8, w = 0, h = 0;
  while (o < b.length) {
    const len = b.readUInt32BE(o), type = b.toString('latin1', o + 4, o + 8), d = b.subarray(o + 8, o + 8 + len);
    if (type === 'IHDR') { w = d.readUInt32BE(0); h = d.readUInt32BE(4); if (d[8] !== 8 || d[9] !== 0 || d[12] !== 0) throw new Error('surface.png: only 8-bit grey without interlacing is read'); }
    else if (type === 'IDAT') idat.push(d);
    else if (type === 'IEND') break;
    o += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat)), s = new Uint8Array(w * h);
  for (let r = 0; r < h; r++) {
    const f = raw[r * (w + 1)], src = r * (w + 1) + 1, dst = r * w;
    for (let c = 0; c < w; c++) {
      const x = raw[src + c], a = c ? s[dst + c - 1] : 0, up = r ? s[dst - w + c] : 0, ul = r && c ? s[dst - w + c - 1] : 0;
      let v = x;
      if (f === 1) v = x + a; else if (f === 2) v = x + up; else if (f === 3) v = x + ((a + up) >> 1);
      else if (f === 4) { const p = a + up - ul, pa = Math.abs(p - a), pb = Math.abs(p - up), pc = Math.abs(p - ul); v = x + (pa <= pb && pa <= pc ? a : pb <= pc ? up : ul); }
      s[dst + c] = v & 255;
    }
  }
  return (surface = { w, h, s });
}
const surfaceAt = (S, x, z) => { const c = Math.floor(x + 3584), r = Math.floor(2560 - z); return c >= 0 && r >= 0 && c < S.w && r < S.h ? S.s[r * S.w + c] : 255; };
/** a number 0 .. 1 of three whole numbers, the same every time */
const hash = (a, b, k) => { let h = Math.imul(a, 73856093) ^ Math.imul(b, 19349663) ^ Math.imul(k, 83492791); h = Math.imul(h ^ (h >>> 13), 0x5bd1e995); h ^= h >>> 15; return (h >>> 0) / 4294967296; };

/**
 * The tile's places to rest and how much each of its edges is the joggers' (`mids`: the edges' middle points, world [x, z]). Seats: of the props benches and the
 * outdoor seating items (SEATS) that stand in the tile on the ground as drawn (not in a house); lawns: LAWN_STEP's spots on grass, not within a metre of a tree or
 * what stands there. Each [x, y, z (world; y the seat's top or the ground), heading (the way one sits), kind, size (a lawn's people: 1 .. 4; a seat's places on
 * its look), rise to x, rise to z (the ground's, lawns)].
 */
function restsOf(i, j, groundPoint, mids) {
  const S = surfaceOf(), out = [], wx0 = CENTRE[0] + TILE * i - TILE / 2, wz0 = CENTRE[1] + TILE * j - TILE / 2;
  const mine = (x, z) => { const [a, b] = tileOf(x, z); return a === i && b === j; };
  // what stands, in squares of 4 m: trees and items (a circle each), for the lawns
  const sq = new Map(), key = (x, z) => (Math.floor(x / 4) + 4096) * 8192 + Math.floor(z / 4) + 4096;
  const mark = (x, z, r) => { const k = key(x, z); (sq.get(k) ?? sq.set(k, []).get(k)).push(x, z, r); };
  const taken = (x, z, pad) => {
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { const L = sq.get(key(x + a * 4, z + b * 4)); if (L) for (let k = 0; k < L.length; k += 3) if ((L[k] - x) ** 2 + (L[k + 1] - z) ** 2 < (L[k + 2] + pad) ** 2) return true; }
    return false;
  };
  const placed = new Map(), cell = (x, z) => (Math.floor(x) + 4096) * 8192 + Math.floor(z) + 4096;
  const near = (x, z) => {                                                                  // a place already there (two benches drawn in one)
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (const [X, Z] of placed.get(cell(x + a, z + b)) ?? []) if ((X - x) ** 2 + (Z - z) ** 2 < SEAT_APART ** 2) return true;
    return false;
  };
  let twice = 0;
  const seat = (look, x, z, h, sc) => {
    const P = SEATS[look]; if (!P) return;
    const g = groundPoint(x, z)[0];
    if (!Number.isFinite(g) || surfaceAt(S, x, z) === 8) return;                           // in a house, or no ground drawn
    const c = Math.cos(h), s = Math.sin(h);
    for (const [px, pz, py, face, back] of P) {
      const X = x + (px * c + pz * s) * sc, Z = z + (-px * s + pz * c) * sc;
      if (near(X, Z)) { twice++; continue; }
      const k = cell(X, Z); (placed.get(k) ?? placed.set(k, []).get(k)).push([X, Z]);
      out.push([X, g + py * sc, Z, h + [0, Math.PI, Math.PI / 2, -Math.PI / 2][face], back ? SEAT : STOOL, P.length, 0, 0]);
    }
  };
  for (let gj = Math.floor((wz0 - 2) / 256); gj <= Math.floor((wz0 + TILE + 2) / 256); gj++) for (let gi = Math.floor((wx0 - 2) / 256); gi <= Math.floor((wx0 + TILE + 2) / 256); gi++) {
    const pf = join(R7, `data/props/${gi}_${gj}.json`), itf = join(R7, `data/items/${gi}_${gj}.json`), ox = gi * 256, oz = gj * 256;
    if (existsSync(pf)) {
      const pr = JSON.parse(readFileSync(pf, 'utf8'));
      for (const [k, rows] of Object.entries(pr)) if (k.startsWith('tree')) for (const r of rows) mark(r[0] + ox, r[2] + oz, 1);
      for (const r of pr.bench ?? []) { const x = r[0] + ox, z = r[2] + oz; mark(x, z, 1); if (mine(x, z)) seat(`bench.${r[5] ?? 0}`, x, z, r[3], r[4] ?? 1); }
    }
    if (existsSync(itf)) {
      const it = JSON.parse(readFileSync(itf, 'utf8')), K = it.kinds;
      for (const r of it.rows) {
        const x = r[2] + ox, z = r[4] + oz, sc = r.length > 6 ? r[6] : 1;
        mark(x, z, 0.6 * sc);
        if (mine(x, z)) seat(`${K[r[0]]}.${r[1]}`, x, z, r[5], sc);
      }
    }
  }
  const seats = out.length;
  // grass over the tile and GREEN_R round it, summed (an integral image)
  const M = GREEN_R + 2, X0 = Math.floor(wx0) - M, Z0 = Math.floor(wz0) - M, N = TILE + 2 * M + 1, I = new Float64Array((N + 1) * (N + 1));
  for (let v = 0; v < N; v++) for (let u = 0, run = 0; u < N; u++) { run += surfaceAt(S, X0 + u + 0.5, Z0 + v + 0.5) === 4 ? 1 : 0; I[(v + 1) * (N + 1) + u + 1] = I[v * (N + 1) + u + 1] + run; }
  const box = (u, v, r) => { const a = Math.max(0, u - r), b = Math.max(0, v - r), c = Math.min(N, u + r + 1), d = Math.min(N, v + r + 1); return I[d * (N + 1) + c] - I[b * (N + 1) + c] - I[d * (N + 1) + a] + I[b * (N + 1) + a]; };
  for (let gz = Math.floor(wz0 / LAWN_STEP); gz * LAWN_STEP < wz0 + TILE; gz++) for (let gx = Math.floor(wx0 / LAWN_STEP); gx * LAWN_STEP < wx0 + TILE; gx++) {
    const x = (gx + 0.15 + 0.7 * hash(gx, gz, 1)) * LAWN_STEP, z = (gz + 0.15 + 0.7 * hash(gx, gz, 2)) * LAWN_STEP;
    if (!mine(x, z)) continue;
    const u = Math.floor(x) - X0, v = Math.floor(z) - Z0;
    if (box(u, v, 3) < LAWN_NEAR * 49 || box(u, v, 10) < LAWN_WIDE * 441 || taken(x, z, 0.8)) continue;
    const y = groundPoint(x, z)[0], e = groundPoint(x + 1, z)[0], w = groundPoint(x - 1, z)[0], n = groundPoint(x, z + 1)[0], s = groundPoint(x, z - 1)[0];
    if (![y, e, w, n, s].every(Number.isFinite)) continue;
    const sx = (e - w) / 2, sz = (n - s) / 2, g = Math.hypot(sx, sz);
    if (g > LAWN_STEEP || Math.abs(e + w - 2 * y) > 0.15 || Math.abs(n + s - 2 * y) > 0.15) continue;            // too steep, or a step or a wall
    const r = hash(gx, gz, 3), size = r < 0.35 ? 1 : r < 0.75 ? 2 : r < 0.9 ? 3 : 4, t = hash(gx, gz, 4);
    // on a slope looking down it (a view), on the level anywhere
    out.push([x, y, z, g > 0.06 ? Math.atan2(-sx, -sz) + (t - 0.5) * 1.2 : t * 2 * Math.PI, LAWN, size, sx, sz]);
  }
  // the joggers' edges
  const quay = (roadsByName().get('The Embarcadero') ?? []), green = new Uint8Array(mids.length);
  mids.forEach(([x, z], k) => {
    const u = Math.floor(x) - X0, v = Math.floor(z) - Z0, share = box(u, v, GREEN_R) / (2 * GREEN_R + 1) ** 2;
    let q = 0;
    for (const L of quay) for (let a = 0; a + 1 < L.length && !q; a++) {
      const ax = L[a][0], az = L[a][1], X = L[a + 1][0] - ax, Z = L[a + 1][1] - az, l = X * X + Z * Z || 1e-6, t = Math.min(1, Math.max(0, ((x - ax) * X + (z - az) * Z) / l));
      if ((x - ax - X * t) ** 2 + (z - az - Z * t) ** 2 < QUAY * QUAY) q = 1;
    }
    green[k] = Math.round(255 * Math.max(q, Math.min(1, Math.max(0, (share - GREEN[0]) / (GREEN[1] - GREEN[0])))));
  });
  return { rests: out, seats, green, twice };
}

/** The crowd's file of tile (i, j), or null if no line has its middle in it. `groundPoint(x, z)` (world) -> [y (NaN: none), kind]. */
export function crowdTile(i, j, groundPoint) {
  const C = cityOf(), { v, head, e0, s0, p0 } = C, mine = C.home.get(`${i}_${j}`) ?? [];
  if (!mine.length) return null;
  const local = new Map(mine.map((e, k) => [e, k]));
  let points = 0; for (const e of mine) points += v.getUint16(e0 + e * 32 + 12, true);
  const ids = new Uint32Array(mine.length), edges = new DataView(new ArrayBuffer(mine.length * 32)), pts = new DataView(new ArrayBuffer(points * 10)), lights = new Set();
  let at = 0, drawn = 0, own = 0;
  const mids = [];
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
    mids.push(world[world.length >> 1]);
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

  // where people rest, and the joggers' edges
  const { rests, seats, green, twice } = restsOf(i, j, groundPoint, mids), rv = new DataView(new ArrayBuffer(rests.length * 20));
  rests.forEach(([x, y, z, h, kind, size, sx, sz], k) => {
    const o = k * 20, a = Math.atan2(Math.sin(h), Math.cos(h));
    rv.setFloat32(o, x - ORIGIN[0], true); rv.setFloat32(o + 4, y, true); rv.setFloat32(o + 8, z - ORIGIN[2], true); rv.setInt16(o + 12, Math.round(a * 10000), true);
    rv.setUint8(o + 14, kind); rv.setUint8(o + 15, size); rv.setInt8(o + 16, Math.round(Math.max(-1.27, Math.min(1.27, sx)) * 100)); rv.setInt8(o + 17, Math.round(Math.max(-1.27, Math.min(1.27, sz)) * 100));
  });

  const sv = new DataView(new ArrayBuffer(stops.length * 20));
  stops.forEach((s, k) => s.forEach((x, q) => sv.setFloat32(k * 20 + q * 4, x, true)));
  let json = Buffer.from(JSON.stringify({ tile: [i, j], edges: mine.length, points, stops: stops.length, things: things.length, rests: rests.length, green: true, all: { edges: head.edges, nodes: head.nodes, lights: head.lights.length }, lights: [...lights].sort((a, b) => a - b).map((g) => [g, head.lights[g]]), start: C.start, clear: C.clear }));
  json = Buffer.concat([json, Buffer.alloc(-json.length & 3, 32)]);
  const len = Buffer.alloc(4); len.writeUInt32LE(json.length);
  const file = Buffer.concat([len, json, Buffer.from(ids.buffer), Buffer.from(edges.buffer), Buffer.from(sv.buffer), Buffer.from(pts.buffer), Buffer.alloc(-(points * 10) & 3), Buffer.from(tv.buffer), Buffer.from(rv.buffer), Buffer.from(green.buffer), Buffer.alloc(-green.length & 3)]);
  const busy = [0, 0, 0]; for (let k = 0; k < mine.length; k++) { const b = edges.getUint8(k * 32 + 19); busy[b > 50 ? 2 : b < 50 ? 0 : 1]++; }
  return { file, text: `crowd: ${mine.length} edges, ${points} points (heights ${drawn} drawn, ${own} the round's), ${stops.length} stops, ${lights.size} lights, ${things.length} things; busier ${busy[2]}, as they are ${busy[1]}, quieter ${busy[0]}; to rest ${seats} seats (${twice} doubled, dropped), ${rests.length - seats} spots on lawns; ` +
    `${green.reduce((n, g) => n + (g > 0 ? 1 : 0), 0)} edges for joggers` };
}
