/**
 * Part `props`: what stands in the street round the Columbus block (engine/CONTRACT.md). Parked cars, trees, poles, lamps with their lights, signals
 * showing their colours at one moment, hydrants, meters, bins, signs, Muni stops: from the props tiles of round7 (pipeline/streets*.py) and signals.json.
 *
 *   node engine/export/props.mjs [--time 26.6] [--rings 2] [--no-stage]
 * At the default time the signals at Broadway & Columbus give Columbus green, and a few cars are staged for the first view (STAGED).
 *
 * The city's tiles (CONTRACT.md "Tiles of the city"): SF_TILE=i,j makes part `props@i_j`, everything whose origin lies in that tile at ring A's
 * finish (finest forms, dressed poles, turned wheels, racks and stickers), without trees and palms (part trees@i_j has them); SF_TILE=far makes
 * `props@far`, what lies within 400 m round the nine tiles as ring C had it (middle forms, only what stands higher than 2.5 m, trees too). Looks
 * and paints are chosen over all nine tiles in the same order in every run, so that a thing looks the same whichever tile is made, and a mesh
 * that several tiles use has the same name and content in each. Parked cars that stand in a drive lane's way (their middle nearer than 2.3 m
 * to the lane's line) are left out there.
 *   SF_TILE=0,-1 node engine/export/props.mjs
 *
 * Which form where: ring A (the block and 25 m round it) the finest; ring B (to 120 m) the near form, unless that one leaves out a material the finest has
 * (a tree's trunk), then the finest; ring C (to 400 m) the middle form, and only what stands higher than 2.5 m.
 * Looks are chosen as src/world/props.ts does (the same hash of the place, not the same look within 45 m), trees by height, cars get the paint of the map.
 */
import { readFileSync, existsSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join, relative } from 'node:path';
import { homedir } from 'node:os';
import { Part, ORIGIN } from './part.mjs';
import { addGlb, readManifest, openGlb, flatten, PYTHON, CACHE } from './glb.mjs';
import { fineLeaves } from './props_leaves.mjs';
import { groundAt } from './props_ground.mjs';
import { carShape, rackMesh, decalMesh, driverSeat } from './props_cars.mjs';
import { POLE, poleDresser } from './props_poles.mjs';

const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
/** The cars as built again (blender/props/cars, export.py): where a kind is there it takes the place of round7's. */
const CARS = process.env.SF_CARS ?? join(homedir(), 'scratch-ref/sf-drive/work/props/cars/out8');
const arg = (name, d) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : d; };
const DEFAULT_TIME = 26.6, TIME = +arg('time', DEFAULT_TIME), RINGS = +arg('rings', 2), BASE_NAME = arg('part', 'props');
/** Part traffic drives the cars and shows the signals' colours, so this part has no standing traffic and no lit lens near the block. --standing: as before part traffic, cars standing in their lanes and lenses lit as at TIME. */
const MOVING = !process.argv.includes('--standing');
const TILE = 256, BLOCK = [700, 2010, 960, 2260], REACH = [25, 120, 400];

/** metres from the block */
const away = (x, z) => Math.hypot(Math.max(BLOCK[0] - x, 0, x - BLOCK[2]), Math.max(BLOCK[1] - z, 0, z - BLOCK[3]));
const ringOf0 = (x, z) => { const d = away(x, z); return d <= REACH[0] ? 0 : d <= REACH[1] ? 1 : d <= REACH[2] ? 2 : 3; };

/** The city's tiles: unset, the rings round the block as before; 'i,j' one tile; 'far' round the nine. */
const MODE = process.env.SF_TILE, FAR = MODE === 'far', CELL = MODE && !FAR ? MODE.split(',').map(Number) : null;
if (MODE && !FAR && (CELL.length !== 2 || !CELL.every(Number.isInteger))) throw new Error(`SF_TILE=${MODE}: i,j or far`);
const ORG = [830, 2135], SIDE = 256, NINE = [ORG[0] - 1.5 * SIDE, ORG[1] - 1.5 * SIDE, ORG[0] + 1.5 * SIDE, ORG[1] + 1.5 * SIDE];
const inBox = (b, x, z) => x >= b[0] && x < b[2] && z >= b[1] && z < b[3];
const TILE_BOX = CELL && [ORG[0] + SIDE * CELL[0] - SIDE / 2, ORG[1] + SIDE * CELL[1] - SIDE / 2, ORG[0] + SIDE * CELL[0] + SIDE / 2, ORG[1] + SIDE * CELL[1] + SIDE / 2];
const fromNine = (x, z) => Math.hypot(Math.max(NINE[0] - x, 0, x - NINE[2]), Math.max(NINE[1] - z, 0, z - NINE[3]));
/** The ring a place is drawn in: in the tiles' modes ring A in the nine tiles, ring C within 400 m round them (far), 3 (nothing) beyond. */
const ringOf = !MODE ? ringOf0 : (x, z) => (inBox(NINE, x, z) ? 0 : fromNine(x, z) <= REACH[2] ? 2 : 3);
/** whether this run draws what stands at (x, z) (all of the nine tiles are chosen in every run, only this run's are drawn) */
const mine = !MODE ? () => true : FAR ? (x, z) => !inBox(NINE, x, z) : (x, z) => inBox(TILE_BOX, x, z);

// pipeline/streets_lamps.py LENS and COLOR: lenses in the model's frame, colour class, kilolumens per lens
const LENS = {
  lamp_cobra: [[[0, 8.6, 2.5]], 0, 7.0], lamp_cobra_tall: [[[0, 10.4, 3.1]], 1, 13.0], lamp_cobra_double: [[[0, 10.4, 2.6], [0, 10.4, -2.6]], 1, 11.0],
  lamp_wood_arm: [[[0, 7.6, 2.0]], 2, 5.5], lamp_path_of_gold: [[[0, 9.6, 0], [0.75, 8.9, 0], [-0.75, 8.9, 0]], 3, 5.0],
  lamp_golden_triangle: [[[0.55, 4.9, 0], [-0.55, 4.9, 0]], 4, 3.2], lamp_dragon: [[[0, 4.9, 0]], 5, 4.2], lamp_acorn: [[[0, 3.8, 0]], 4, 3.4],
  signal_mast_lamp: [[[2.5, 9.0, 0]], 1, 9.0],
};
const COLOR = [[1.0, 0.76, 0.49], [1.0, 0.87, 0.72], [1.0, 0.55, 0.16], [1.0, 0.66, 0.28], [1.0, 0.74, 0.46], [1.0, 0.62, 0.30]];
const WHY = ['LED street lamp, 3000 K', 'LED street lamp, 4000 K', 'high-pressure sodium', 'Path of Gold globe', 'globe, warm white', 'dragon lantern'];
/** Road optics throw the light down and wide; globes all round. */
const SPOT = /^(lamp_cobra|lamp_wood_arm|signal_mast_lamp)/;

// Signal lenses, cd/m² when lit (LED signals: a 300 mm red ball of 400 cd over 0.07 m² is about 6000), colour linear
const LIT = {
  lens_red: [7000, [1, 0.06, 0.02]], lens_yellow: [9000, [1, 0.42, 0.02]], lens_green: [8000, [0.08, 1, 0.62]],
  ped_hand: [3000, [1, 0.38, 0.06]], ped_walk: [3000, [0.86, 0.92, 1]], ped_count: [3000, [1, 0.38, 0.06]],
};

const man = readManifest(join(R7, 'assets/props'));
if (existsSync(join(CARS, 'manifest.json'))) {
  const c = readManifest(CARS, { trees: false }), rel = (f) => f && relative(man.dir, join(CARS, f));
  for (const [k, e] of Object.entries(c.kinds)) if (/^(parked_)?car\.v\d+/.test(k)) man.kinds[k] = { ...e, glb: rel(e.glb), near: rel(e.near), mid: rel(e.mid) };
  for (const [k, n] of Object.entries(c.looks ?? {})) if (/^parked_car\.v\d+$/.test(k)) man.looks[k] = n;
  Object.assign(man.materials, c.materials);
}
const NAME = !MODE ? BASE_NAME : FAR ? `${BASE_NAME}@far` : `${BASE_NAME}@${CELL[0]}_${CELL[1]}`;
const part = new Part(NAME);
const count = new Map(), fell = new Map(), leafStats = {}, drivers = [];
const bump = (m, k, n = 1) => m.set(k, (m.get(k) ?? 0) + n);
const dressPole = poleDresser(part, (k) => bump(count, k));

// ---------------------------------------------------------------- looks (as src/world/props.ts)

const seen = new Map(); // look kind -> [{ key, x, z }]
const family = (key) => key.slice(0, Math.max(0, key.lastIndexOf('.v')));
const alike = (kind, x, z) => new Set((seen.get(kind) ?? []).filter((p) => Math.abs(p.x - x) < 45 && Math.abs(p.z - z) < 45).map((p) => p.key));
const remember = (key, x, z) => { const f = family(key); (seen.get(f) ?? seen.set(f, []).get(f)).push({ key, x, z }); };
const SELDOM = { 'delineator.v0.v4': 0.5, 'delineator.v0.v5': 0.4 };
const placeHash = (x, z) => (Math.imul(Math.round(x * 10), 73856093) ^ Math.imul(Math.round(z * 10), 19349663)) >>> 0;

function look(kind, x, z) {
  const n = man.looks[kind] ?? 0;
  if (n < 2) return null;
  let h = placeHash(x, z), key = `${kind}.v0`;
  const near = alike(kind, x, z);
  for (let k = 0; k < 8; k++) {
    h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
    const next = `${kind}.v${((h ^ (h >>> 13)) >>> 0) % n}`, share = man.kinds[next]?.share ?? 1;
    if (share < 1 && (Math.imul(h, 2654435769) >>> 24) / 256 >= share) continue;
    if (next in SELDOM && (k || (Math.imul(h, 2654435769) >>> 24) / 256 >= SELDOM[next])) continue;
    key = next;
    if (!near.has(key)) break;
  }
  return key in man.kinds ? key : null;
}
function resolve(kind, variant) {
  const k = man.kinds;
  if (kind.startsWith('tree_') && !(kind in k) && !(`${kind}.v0` in k)) kind = /ficus|magnolia|pitto|metros|olive|brisbane/.test(kind) ? 'tree_ficus' : 'tree_plane';
  return `${kind}.v${variant}` in k ? `${kind}.v${variant}` : kind in k ? kind : `${kind}.v0` in k ? `${kind}.v0` : null;
}
/** A tree of about the wanted height; drawn between 0.8 and 1.25 times its own size (props.ts tree(), without the pruning towards the kerb). */
/** Looks drawn so far. A new look of a tree or a car costs 50 000 to 100 000 triangles: beyond ring A one already there is preferred, and of each kind
 *  only CAP looks are made at all (the paint of a car comes from its instance, so cars of one look still differ). */
const used = new Set(), CAP = { parked_car: 14, tree: 3, palm: 3 };
const capOf = (kind) => CAP[kind] ?? CAP[kind.replace(/_.*/, '')] ?? Infinity;
const usedOf = (kind) => [...used].filter((k) => k.startsWith(`${kind}.`)).length;
function tree(kind, x, z, scale, ring) {
  const looks = [];
  for (let k = 0, n = man.looks[kind] ?? 0; k < n; k++) { const e = man.kinds[`${kind}.v${k}`]; if (e?.height) looks.push({ key: `${kind}.v${k}`, own: e.height, size: Math.log(e.height), ref: e.ref ?? 0 }); }
  const ref = looks[0]?.ref ?? 0;
  if (looks.length < 2 || !ref) return null;
  const want = scale * ref, size = Math.log(want), near = alike(kind, x, z);
  let h = placeHash(x, z), best = null, least = Infinity;
  for (const e of looks) {
    h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
    const off = Math.abs(size - e.size);
    let cost = (off > 0.223 ? (off - 0.223) * 20 : 0) + (off > 0.08 ? (off - 0.08) * 3 : 0) + ((h ^ (h >>> 13)) >>> 0) / 4294967296;
    if (near.has(e.key)) cost += 1.2;
    if (ring > 0 && !used.has(e.key)) cost += 0.6;
    if (!used.has(e.key) && usedOf(kind) >= capOf(kind)) cost += 50;
    if (cost < least) [best, least] = [e, cost];
  }
  return { key: best.key, scale: Math.min(1.25, Math.max(0.8, want / best.own)) };
}

// src/props-dev/carPaint.ts
const PAINTS = [0xeceae5, 0x1d2f4d, 0x9ea2a5, 0x17181b, 0x6e1416, 0x4c5054, 0x2f5b8c, 0xc9c0ad, 0x35443a, 0x2a2d31, 0x71858f, 0xb3282a];
const cars = [];
/** Colours that are about, but fewer: maroon, red, blues, greens, sage, gold, bronze, cream, plum, teal, orange, yellow, brown. */
const COLOURFUL = [0x7a1f22, 0x9b2a1f, 0x23466b, 0x3c6e8f, 0x2e4a3a, 0x5f7a52, 0xb89b6a, 0x8c5a2b, 0xd8c7a0, 0x4b2e4f, 0x1f5c5a, 0xc46a2a, 0xe2c13a, 0x6c8f9e, 0x5a3a22, 0x30507a];
/** The instance word of a car for car_paint.wgsl and car_lamp.wgsl: paint 0xRRGGBB, dirt 0..15 in bits 24-27 (28-31: lamps, part traffic sets them). */
const carWord = (paint, dirt) => (((paint & 0xffffff) || 1) | (Math.round(Math.min(1, Math.max(0, dirt)) * 15) << 24)) >>> 0;
const luma = (c) => (0.3 * (c >> 16) + 0.59 * ((c >> 8) & 255) + 0.11 * (c & 255)) / 255;
const alikePaint = (a, b) => { const d = Math.abs((a >> 16) - (b >> 16)) + Math.abs(((a >> 8) & 255) - ((b >> 8) & 255)) + Math.abs((a & 255) - (b & 255)); return d < 78 || (d < 130 && Math.abs(luma(a) - luma(b)) < 0.09); };
const body = (key) => key.replace(/^(\w+\.v\d+)\..*$/, '$1');
function paintFor(key, tint, x, z) {
  const near = cars.filter((p) => Math.hypot(p.x - x, p.z - z) < 19);
  const own = body(key), clash = (c) => near.some((p) => alikePaint(p.tint, c) && (body(p.key) === own || Math.hypot(p.x - x, p.z - z) < 7.6));
  if (!near.length || !clash(tint)) return tint;
  let h = placeHash(x, z);
  h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
  for (let i = 0; i < PAINTS.length; i++) { const c = PAINTS[(h + i * 5) % PAINTS.length]; if (!clash(c)) return c; }
  return tint;
}

// ---------------------------------------------------------------- forms

const nodesOf = new Map();
async function nodeNames(file) {
  if (!nodesOf.has(file)) nodesOf.set(file, existsSync(file) ? new Set((await openGlb(file)).json.nodes.map((n) => n.name)) : new Set());
  return nodesOf.get(file);
}
/** The level to draw a key at in a ring: [file, node, level]. */
async function form(key, ring) {
  const e = man.kinds[key], top = e.lods.length - 1, slots = new Set(e.lods[0].slots);
  let l = Math.min(ring, top);
  if (ring === 1 && /^(tree|palm)_/.test(key)) while (l > 0 && !slots.isSubsetOf(new Set(e.lods[l].slots))) l--; // a tree's near form may not leave out its trunk
  const node = e.lods[l].node;
  for (const f of [l === 0 && e.near, l === 1 && e.mid, e.glb].filter(Boolean)) {
    const file = join(man.dir, f);
    if ((await nodeNames(file)).has(node)) return [file, node, l];
  }
  throw new Error(`${key}: ${node} is in none of its files`);
}

/** What every form of this part gets: car paint as a clear coat over flakes, coloured by the instance (engine/wgsl/surfaces/car_paint.wgsl). */
function always(slot, m) {
  if (slot === 'paint' || slot.startsWith('paint_'))
    return { ...m, family: 'car_paint', rough: 1, metal: 1, p: [0, 1, 0.55, 0.38, slot === 'paint' ? 0 : 1, 0, 0, 0, 0, 0, 0, 0] };
  return m;
}

const meshes = new Map(); // `${file}>${node}>${tag}` -> mesh
/** The mesh of a form; `tag` and `override` make a version with other materials (a lit lens). */
const pieces = new Map(); // same key -> Map(name -> mesh) with the pieces cut out
async function mesh(file, node, tag = '', override, cut, reshape) {
  const k = `${file}>${node}>${tag}${cut ? '>cut' : ''}${reshape ? '>fine' : ''}`;
  if (!meshes.has(k)) {
    const both = (slot, m, g) => (override ? override(slot, always(slot, m), g) : always(slot, m));
    // a lit lamp's glow is as bright as its own glowing area makes it: its materials are its own, not those of the first look of its kind (same name, same content in every tile)
    const r = await addGlb(part, file, { nodes: [node], materials: man.materials, tag: / lit$/.test(tag) ? `${tag} ${node}` : tag, override: both, prefix: tag ? `${tag} ` : '', col: !/^(tree|palm)_/.test(node), cut: cut && (() => cut), reshape });
    meshes.set(k, r.meshes.get(node));
    pieces.set(k, r.meshes);
  }
  return meshes.get(k);
}

/** A parked car's front wheels, cut out of its body to be turned (the traffic body of the same shape knows where its hubs are). Null where that isn't sure. */
function frontWheels(key) {
  const pk = man.kinds[key], body = man.kinds[key.replace(/^parked_car(\.v\d+)\..*/, 'car$1')];
  if (!body?.wheels || Math.abs(pk.size[0] - body.size[0]) > 0.02 || Math.abs(pk.size[2] - body.size[2]) > 0.02) return null;
  const dx = (pk.min[0] + pk.max[0]) / 2 - (body.min[0] + body.max[0]) / 2, dz = (pk.min[2] + pk.max[2]) / 2 - (body.min[2] + body.max[2]) / 2, r = body.radius;
  return body.wheels.filter((w) => w[2] > 0).map((w, i) => {
    const c = [w[0] + dx, w[1], w[2] + dz];
    return { name: i ? 'wheel b' : 'wheel a', hub: c, pivot: [c[0] - Math.sign(c[0]) * 0.08, c[1], c[2]], inside: (x, y, z) => Math.abs(x - c[0]) < 0.17 && Math.hypot(y - c[1], z - c[2]) < r + 0.015 };
  });
}
// roof racks and stickers for the parked cars of ring A (props_cars.mjs, props_stickers.py)
const STICKERS = JSON.parse(execFileSync(PYTHON, ['-I', join(import.meta.dirname, 'props_stickers.py')], { input: JSON.stringify({ out: join(CACHE, 'stickers') }) }).toString());
const RACK = part.material({ name: 'roof rack', base: [0.03, 0.03, 0.032], rough: 0.42, metal: 0 });
const stickerMat = new Map(), extras = new Map();
const stickerOf = (st) => stickerMat.get(st.file) ?? stickerMat.set(st.file, part.material({ name: `sticker ${st.file.replace(/^.*\/|\.png$/g, '')}`, color: part.picture(st.file), rough: 0.32, metal: 0 })).get(st.file);
/** Meshes of what is added to one look, made once: the rack, or a sticker at a place */
async function extra(what, file, node, make) {
  const k = `${what}>${file}>${node}`;
  if (!extras.has(k)) extras.set(k, make(await carShape(file, node)));
  return extras.get(k);
}
async function dressCar(file, node, key, M, word, h) {
  const k = man.kinds[key], r = (bits) => ((h >>> bits) & 255) / 255;
  if (k.size[1] > 1.38 && r(3) < 0.25) {
    const m = await extra('rack', file, node, (sh) => rackMesh(part, sh, RACK, `${node} rack`));
    if (m !== null) { part.instance(m, M, { x: word }); bump(count, 'parked cars with a roof rack'); }
  }
  for (const [kind, x, chance, bits] of [['sticker', 0.27, 0.3, 11], ['permit', -0.42, 0.35, 19]]) {
    if (r(bits) >= chance) continue;
    const pool = STICKERS.filter((q) => q.kind === kind), st = pool[Math.floor(r(bits + 3) * pool.length) % pool.length];
    let m = null;
    for (const y of [0.55, 0.5, 0.62, 0.45, 0.7, 0.8]) {
      m = await extra(`${st.file}@${x},${y}`, file, node, (sh) => decalMesh(part, sh, st.w, st.h, x, y, stickerOf(st), `${node} ${kind} ${st.file.replace(/^.*\/|\.png$/g, '')} ${y}`));   // one name for one content, over all tiles
      if (m !== null) break;
    }
    if (m !== null) { part.instance(m, M, { x: word }); bump(count, `parked cars with a ${kind}`); }
  }
}

/** M (rows of 3x4) times a turn by `a` about the upright line through p, in the model's frame (a > 0 turns the front towards +x, the right) */
function turned(M, p, a) {
  const c = Math.cos(a), s = Math.sin(a), R = [c, 0, s, 0, 1, 0, -s, 0, c], t = [p[0] - (R[0] * p[0] + R[2] * p[2]), 0, p[2] - (R[6] * p[0] + R[8] * p[2])];
  const out = new Array(12);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) out[i * 4 + j] = M[i * 4] * R[j] + M[i * 4 + 1] * R[3 + j] + M[i * 4 + 2] * R[6 + j];
    out[i * 4 + 3] = M[i * 4] * t[0] + M[i * 4 + 1] * t[1] + M[i * 4 + 2] * t[2] + M[i * 4 + 3];
  }
  return out;
}

/** Babylon's yaw-pitch-roll as props.ts make() has it, as the contract's rows of a 3x4 matrix, relative to the origin. */
function matrix(x, y, z, h, s, pitch = 0, roll = 0, sx = 1) {
  const cy = Math.cos(h), sy = Math.sin(h), cp = Math.cos(pitch), sp = Math.sin(pitch), cr = Math.cos(roll), sr = Math.sin(roll);
  const m = [s * (cr * cy + sr * sp * sy) * sx, s * sr * cp * sx, s * (-cr * sy + sr * sp * cy) * sx, s * (-sr * cy + cr * sp * sy), s * cr * cp, s * (sr * sy + cr * sp * cy), s * cp * sy, s * -sp, s * cp * cy];
  return [m[0], m[3], m[6], x - ORIGIN[0], m[1], m[4], m[7], y - ORIGIN[1], m[2], m[5], m[8], z - ORIGIN[2]];
}
const apply = (M, p) => [M[0] * p[0] + M[1] * p[1] + M[2] * p[2] + M[3], M[4] * p[0] + M[5] * p[1] + M[6] * p[2] + M[7], M[8] * p[0] + M[9] * p[1] + M[10] * p[2] + M[11]];

// ---------------------------------------------------------------- lamps

const glowArea = new Map();
/** Square metres of a form's glowing surface (lamp_glow), to give it the luminance its lumens make. */
async function areaOf(file, node) {
  const k = `${file}>${node}`;
  if (glowArea.has(k)) return glowArea.get(k);
  const g = await openGlb(file), slot = (i) => g.json.materials[i]?.name?.replace(/\.\d+$/, '');
  let a = 0;
  for (const n of flatten(g, (q) => q === node))
    for (const p of n.prims) {
      if (slot(p.material) !== 'lamp_glow') continue;
      for (let t = 0; t < p.idx.length; t += 3) {
        const [i, j, k2] = [p.idx[t] * 3, p.idx[t + 1] * 3, p.idx[t + 2] * 3], P = p.pos;
        const u = [P[j] - P[i], P[j + 1] - P[i + 1], P[j + 2] - P[i + 2]], v = [P[k2] - P[i], P[k2 + 1] - P[i + 1], P[k2 + 2] - P[i + 2]];
        a += Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]) / 2;
      }
    }
  glowArea.set(k, a);
  return a;
}

async function lamp(kind, key, file, node, M) {
  const L = LENS[kind];
  if (!L) return null;
  const [lenses, cls, klm] = L, col = COLOR[cls], area = await areaOf(file, node);
  for (const p of lenses) {
    const pos = apply(M, p), spot = SPOT.test(kind);
    part.light({ kind: spot ? 'spot' : 'point', pos: pos.map((v) => +v.toFixed(3)), dir: [0, -1, 0], radius: spot ? 0.14 : 0.12, ...(spot ? { angle: [50, 76] } : {}), lumens: klm * 1000, color: col, when: 'night', why: `${WHY[cls]} (${kind})` });
  }
  // a lens that sends its light into the half space below shows lumens / (pi * area); a globe all round, over its whole surface
  const lm = klm * 1000 * lenses.length, nits = area > 0 ? Math.min(lm / (Math.PI * area), 60000) : 20000;
  return { tag: `${kind} lit`, override: (slot, m) => (slot === 'lamp_glow' ? { ...m, flags: [...m.flags, 'lit'], when: 'night', emit: col.map((c) => +(c * nits).toFixed(1)) } : m) };
}

// ---------------------------------------------------------------- tiles

/** the round's props tiles to read: round the block out to ring C, or the nine tiles and 400 m round them */
const AREA = MODE ? [NINE[0] - REACH[2], NINE[1] - REACH[2], NINE[2] + REACH[2], NINE[3] + REACH[2]] : [BLOCK[0] - REACH[2], BLOCK[1] - REACH[2], BLOCK[2] + REACH[2], BLOCK[3] + REACH[2]];
const T = AREA.map((v) => Math.floor(v / TILE));
const rows = [];
for (let j = T[1]; j <= T[3]; j++)
  for (let i = T[0]; i <= T[2]; i++) {
    const f = join(R7, 'data/props', `${i}_${j}.json`);
    if (!existsSync(f)) continue;
    for (const [kind, list] of Object.entries(JSON.parse(readFileSync(f, 'utf8')))) for (const n of list) rows.push({ kind, n, x: n[0] + i * TILE, z: n[2] + j * TILE });
  }
/** The wooden utility poles that part wires hangs its lines on (engine/export/wires_plan.mjs: the city's poles are not in the round's rows): rows of kind
 *  utility_pole, look 0 plain or 1 with transformers, turned along their lines, and which model (part wires ends its lines on that model's insulators); in the tiles' modes, with --poles. */
const WIRES_PLAN = process.env.SF_WIRES_PLAN ?? join(homedir(), 'scratch-ref/sf-drive/work/props/wires/plan.json');
const POLES = process.argv.includes('--poles');   // with part wires only; until those are out, not by default
if (MODE && POLES && existsSync(WIRES_PLAN)) for (const p of JSON.parse(readFileSync(WIRES_PLAN, 'utf8')).poles) rows.push({ kind: 'utility_pole', n: [0, p.y, 0, p.heading, 1, p.look], x: p.x, z: p.z, key: p.key });
// the nearest first, so that a look is chosen where it is seen best
rows.sort((a, b) => away(a.x, a.z) - away(b.x, b.z));

// street names: one picture per name (props_blades.py), drawn before the blades are placed
const bladeLength = (text, big) => { const n = text.length + 2.5; return big ? Math.min(1.83, Math.max(1.07, n * 0.118)) : Math.min(0.92, Math.max(0.61, n * 0.075)); };
const bladeName = (n) => ({ text: String(n[6] ?? ''), block: Number(n[7] ?? 0), big: n[5] === 1 });
const bladeFile = (b) => join(CACHE, 'blades', `${b.text.replace(/[^A-Z0-9]+/gi, '_')}_${b.block}_${b.big ? 'big' : 'post'}.png`);
{
  const jobs = new Map();
  for (const { kind, n, x, z } of rows) if (kind === 'street_blade' && ringOf(x, z) <= RINGS && mine(x, z)) { const b = bladeName(n); if (b.text) jobs.set(bladeFile(b), { ...b, out: bladeFile(b) }); }
  if (jobs.size) execFileSync(PYTHON, ['-I', join(import.meta.dirname, 'props_blades.py')], { input: JSON.stringify([...jobs.values()]) });
}

let tris = 0;
// what stands on the ground stands on the drawn ground (GROUND's part): rows within 30 cm of it are set onto it, a tree into its bed
const GROUND_BOX = CELL ? [TILE_BOX[0] - 30, TILE_BOX[1] - 30, TILE_BOX[2] + 30, TILE_BOX[3] + 30] : FAR ? [AREA[0] - 20, AREA[1] - 20, AREA[2] + 20, AREA[3] + 20]
  : [BLOCK[0] - REACH[1] - 20, BLOCK[1] - REACH[1] - 20, BLOCK[2] + REACH[1] + 20, BLOCK[3] + REACH[1] + 20];
const ground = groundAt(GROUND_BOX);
const onGround = (x, y, z) => { const g = ground(x, z, y); return g !== null && Math.abs(g - y) < 0.3 ? g : y; };
/** Places other parts fill: [x, z, kinds, metres, why] (a car whose middle is nearer than that would touch the coupe). */
const fineNodes = new Set();
const LEAVE_OUT = [[863.57, 2194.25, /^parked_car$/, 4.8, "PLAYER's coupe"]];
/** Street trees that part `trees` (engine/export/trees.mjs, ITEMS) plants in rings A and B, from the same rows and by the same rings: left out here.
 *  --own-trees keeps them (a scene without part trees). In the nine tiles every tree and palm is theirs. */
const TREES_PART = new Set(['tree_ficus', 'tree_pittosporum', 'tree_olive', 'tree_young', 'tree_cherry', 'tree_elm', 'tree_brisbane', 'tree_magnolia', 'tree_plane', 'tree_ginkgo', 'tree_plum', 'tree_metrosideros']);
const OWN_TREES = process.argv.includes('--own-trees');
/** Park and grove trees just outside the nine tiles that ITEMS plants in trees@far (world x, z of each, rewritten with every build of theirs): a tree of ours
 *  within 1.5 m of one of them is left out, in every tile mode alike, so that every run chooses its looks in the same order. */
const ITEM_TREES = process.env.SF_ITEM_TREES ?? join(homedir(), 'scratch-ref/sf-drive/work/items/trees/stage/trees@far/rows.json');
const itemTrees = MODE && existsSync(ITEM_TREES) ? JSON.parse(readFileSync(ITEM_TREES, 'utf8')).map((t) => [t.x, t.z]) : [];
const byItems = (x, z) => itemTrees.some(([tx, tz]) => (tx - x) ** 2 + (tz - z) ** 2 < 1.5 * 1.5);
const theirs = (kind, x, z, ring) => !OWN_TREES && (MODE ? /^(tree|palm)_/.test(kind) && (inBox(NINE, x, z) || byItems(x, z)) : ring <= 1 && TREES_PART.has(kind));

/**
 * Drive lanes (the round's road graph, as network.ts lays them): a parked car whose middle comes nearer than 2.3 m to a lane's line, alongside it (less
 * than half a metre between it and a car driving there), stands where the traffic drives (the kerb lane of a street whose lanes fill it at rush hour): left out. In the tiles' modes only.
 */
const LANE_ROOM = 2.3, laneSegs = new Map();
if (MODE) {
  const graph0 = JSON.parse(readFileSync(join(R7, 'data/roadgraph.json'), 'utf8'));
  for (const e of graph0.edges) {
    if (e.level !== 0 || !e.points.some(([x, z]) => fromNine(x, z) < 60)) continue;
    const whole = e.points.reduce((t, q, i) => (i ? t + Math.hypot(q[0] - e.points[i - 1][0], q[1] - e.points[i - 1][1]) : 0), 0);
    for (const l of e.lanes) {
      if (l.kind !== 'drive') continue;
      const L = strip(e, 0, whole, l.offset);
      for (let k = 1; k < L.length; k++) {
        const [ax, az] = L[k - 1], [bx, bz] = L[k];
        for (let gx = Math.floor(Math.min(ax, bx) / 16) - 1; gx <= Math.floor(Math.max(ax, bx) / 16) + 1; gx++)
          for (let gz = Math.floor(Math.min(az, bz) / 16) - 1; gz <= Math.floor(Math.max(az, bz) / 16) + 1; gz++) { const key = gx * 100003 + gz; (laneSegs.get(key) ?? laneSegs.set(key, []).get(key)).push([ax, az, bx, bz]); }
      }
    }
  }
}
/** the nearest drive lane's line beside a parked car at (x, z) heading h (alongside: its line within 30 degrees of the car's), metres; Infinity if none */
function laneBeside(x, z, h) {
  const fx = Math.sin(h), fz = Math.cos(h);
  let best = Infinity;
  for (const [ax, az, bx, bz] of laneSegs.get(Math.floor(x / 16) * 100003 + Math.floor(z / 16)) ?? []) {
    const ex = bx - ax, ez = bz - az, l = Math.hypot(ex, ez);
    if (l < 1e-6 || Math.abs((ex * fx + ez * fz) / l) < 0.87) continue;
    const t = ((x - ax) * ex + (z - az) * ez) / (l * l);
    if (t < -0.1 || t > 1.1) continue;
    best = Math.min(best, Math.abs((x - ax) * ez - (z - az) * ex) / l);
  }
  return best;
}

// The looks: chosen for every row in the same order in every run (what was chosen near by counts), and only then drawn where this run draws.
const chosen = [];
for (const row of rows) {
  const { kind, n, x, z } = row, ring = ringOf(x, z);
  if (ring > RINGS) continue;
  if (theirs(kind, x, z, ring)) { if (mine(x, z)) bump(count, `${kind} ${'ABC'[ring]}: part trees`); continue; }
  const out = LEAVE_OUT.find(([lx, lz, k, r]) => k.test(kind) && Math.hypot(x - lx, z - lz) < r);
  if (out) { if (mine(x, z)) bump(count, `left out for ${out[4]}`); continue; }
  if (MODE && kind === 'parked_car' && laneBeside(x, z, n[3]) < LANE_ROOM) { if (mine(x, z)) bump(count, 'parked cars left out of a drive lane'); continue; }
  const tall = /^(tree|palm)_/.test(kind);
  const t = tall ? tree(kind, x, z, n[4], ring) : null;
  let key = (row.key in man.kinds ? row.key : null) ?? t?.key ?? look(`${kind}.v${n[5] ?? 0}`, x, z) ?? look(kind, x, z) ?? resolve(kind, n[5] ?? 0);
  if (!key) { if (mine(x, z)) bump(fell, kind); continue; }
  if (!used.has(key) && usedOf(kind) >= capOf(kind)) { // one of those there, of the same body if there is one
    const all = [...used].filter((k) => k.startsWith(`${kind}.`)), same = all.filter((k) => body(k) === body(key)), pool = same.length ? same : all;
    key = pool[placeHash(x, z) % pool.length];
  }
  remember(key, x, z);
  used.add(key);
  let tint = null;
  if (kind === 'parked_car') {
    // near the block more colour than the city's mostly white, black and grey: half of them from the colours one also sees
    let h = placeHash(x, z);
    h = Math.imul(h ^ (h >>> 16), 2246822519) >>> 0;
    const want = ring === 0 && (h & 255) < 140 ? COLOURFUL[(h >>> 8) % COLOURFUL.length] : n[6] ?? 0xeceae5;
    tint = paintFor(key, want, x, z);
    cars.push({ key, x, z, tint });
  }
  if (mine(x, z)) chosen.push({ ...row, ring, key, scale: t?.scale, tint });
}

for (const { kind, n, x, z, ring, key, scale, tint } of chosen) {
  const tall = /^(tree|palm)_/.test(kind), car = /^(parked_car|scooter|cable_)/.test(kind), isLamp = kind.startsWith('lamp_');
  const e = man.kinds[key];
  if (ring === 2 && e.max[1] < 2.5) continue;
  const [file, node] = await form(key, ring);
  let sx = 1, name = null;
  if (kind === 'street_blade') { name = bladeName(n); sx = bladeLength(name.text, name.big); } // the model is 1 m long
  const M = matrix(x, onGround(x, n[1], z), z, n[3], scale ?? n[4], car ? n[7] ?? 0 : 0, car ? n[8] ?? 0 : 0, sx);
  const lit = isLamp || kind in LENS ? await lamp(key.replace(/\.v\d+.*$/, ''), key, file, node, M) : null;
  const named = name?.text ? { tag: `blade ${name.text} ${name.block}${name.big ? ' big' : ''}`, override: (slot, mat) => (slot === 'blade_face' ? { ...mat, color: part.picture(bladeFile(name)), base: [1, 1, 1] } : mat) } : null;
  const wheels = kind === 'parked_car' && ring === 0 && node.endsWith('.l0') ? frontWheels(key) : null;
  // small sprigs for big leaf cards in ring A; in ring B the same tree takes that form too where it is made already (the nearest come first)
  if (tall && ring === 0 && node.endsWith('.l0')) fineNodes.add(`${file}>${node}`);
  const fine = tall && ring <= 1 && fineNodes.has(`${file}>${node}`) ? (name, geo, mats) => fineLeaves(name, geo, mats, leafStats) : null;
  const m = await mesh(file, node, fine ? 'fine' : (lit ?? named)?.tag, (lit ?? named)?.override, wheels, fine);
  if (m === undefined) { bump(fell, `${key} (empty)`); continue; }
  const more = {};
  if (kind === 'parked_car') {
    let h = placeHash(x, z);
    h = Math.imul(h ^ (h >>> 16), 2246822519) >>> 0;
    more.x = carWord(tint, 0.15 + ((h >>> 20) & 255) / 255 * 0.8);
    if (wheels) {
      // front wheels as San Francisco wants them on a hill: downhill into the kerb, uphill away from it; on the flat a little either way, or straight
      const hd = n[3], side = (d) => ground(x + Math.cos(hd) * d, z - Math.sin(hd) * d, n[1]) ?? n[1];
      const kerb = side(1.6) > side(-1.6) ? 1 : -1, pitch = n[7] ?? 0, d = ((h >>> 4) & 255) / 255;
      const a = Math.abs(pitch) > 0.03 ? kerb * (pitch > 0 ? 1 : -1) * (0.38 + 0.14 * d) : (d < 0.45 ? 0 : (d - 0.72) * 0.5);
      const got = pieces.get(`${file}>${node}>${(lit ?? named)?.tag ?? ''}>cut`);
      for (const w of wheels) if (got?.has(`${node} ${w.name}`)) part.instance(got.get(`${node} ${w.name}`), turned(M, w.pivot, a), { x: more.x });
      bump(count, Math.abs(a) > 0.3 ? 'parked wheels into or away from the kerb' : a ? 'parked wheels turned a little' : 'parked wheels straight');
    }
    if (ring === 0 && node.endsWith('.l0')) await dressCar(file, node, key, M, more.x, h);
  }
  part.instance(m, M, more);
  if (ring === 0 && POLE.test(kind)) await dressPole(kind, key, file, node, M, placeHash(x, z));
  bump(count, `${kind} ${'ABC'[ring]}`);
  tris += part.json.meshes[m].tris;
}

// ---------------------------------------------------------------- the trees round Coit Tower, beyond the round's lists: the crowns of the 2023 lidar (LANDMARKS)

const CROWNS = process.env.SF_CROWNS ?? join(homedir(), 'scratch-ref/sf-drive/work/landmarks/pts/coit_crowns.json');
if (RINGS >= 2 && (!MODE || FAR) && existsSync(CROWNS)) {   // in the nine tiles part trees has them
  // kept clear: the base, the terraces in front of it, and the floodlights 15.5 and 21 m out at 6-10 m, at 22.5 + 45 k degrees from the front
  const TOWER = [883.04, 2678.62], BASE = 85.6, FRONT = (346 * Math.PI) / 180, fx = Math.sin(FRONT), fz = Math.cos(FRONT), lamps = [];
  for (let k = 0; k < 8; k++) { const b = FRONT + ((22.5 + 45 * k) * Math.PI) / 180; for (const d of [15.5, 21]) for (const up of [6, 8, 10]) lamps.push([TOWER[0] + Math.sin(b) * d, TOWER[1] + Math.cos(b) * d, BASE + up]); }
  /** The floodlight that a crown (from 35 % of its height to its top, r wide) comes within a metre of, if any. */
  const lampIn = (x, z, gy, h, r) => lamps.find(([lx, lz, ly]) => ((lx - x) ** 2 + (lz - z) ** 2) / (r + 1) ** 2 + (ly - gy - 0.675 * h) ** 2 / (0.325 * h + 1) ** 2 < 1);
  // what grows on Telegraph Hill: tall blue gums and Monterey pines, wide cypresses, and small trees under them
  const kindOf = (h, r, u) => (h >= 20 ? (u < 0.7 ? 'tree_eucalyptus' : 'tree_pine') : h >= 9 ? (r / h > 0.38 ? 'tree_cypress' : u < 0.5 ? 'tree_pine' : u < 0.75 ? 'tree_eucalyptus' : 'tree_cypress')
    : ['tree_pittosporum', 'tree_metrosideros', 'tree_olive'][Math.floor(u * 3)]);
  const tally = new Map(), hill = groundAt([TOWER[0] - 90, TOWER[1] - 90, TOWER[0] + 90, TOWER[1] + 90]);   // GROUND's far tiles there, once they come
  for (const [cx, cz, gy, top, cr] of JSON.parse(readFileSync(CROWNS, 'utf8')).crowns) {
    const dx = cx - TOWER[0], dz = cz - TOWER[1], along = dx * fx + dz * fz, across = dx * fz - dz * fx;
    if (Math.hypot(dx, dz) < 12.1 || (along > 0 && along < 32 && Math.abs(across) < 7.2)) { bump(tally, 'on the base or the terraces: left out'); continue; }
    // a crown round a floodlight moves away from it by up to 4 m, else it is a little smaller, else it goes
    let got = null;
    for (const s of [1, 0.85, 0.72]) {
      for (let m = 0; m <= 4 && !got; m++) {
        const near = lampIn(cx, cz, gy, (top - gy) * s, cr * s), [lx, lz] = near ?? [cx - 1, cz], l = Math.hypot(cx - lx, cz - lz) || 1;
        const x = cx + ((cx - lx) / l) * m, z = cz + ((cz - lz) / l) * m;
        if (!lampIn(x, z, gy, (top - gy) * s, cr * s)) got = { x, z, h: (top - gy) * s, r: cr * s, why: s < 1 ? 'smaller for a floodlight' : m ? 'moved for a floodlight' : 'as the lidar has it' };
      }
      if (got) break;
    }
    if (!got) { bump(tally, 'round a floodlight: left out'); continue; }
    if (byItems(got.x, got.z)) { bump(tally, 'in trees@far: left out'); continue; }
    // the look as tall and as wide as the lidar says (not only the few that the streets use: these stand alone on the skyline)
    const u = (placeHash(got.x, got.z) % 1000) / 1000, kind = kindOf(got.h, got.r, u);
    let t = null, least = Infinity, hh = placeHash(got.z, got.x);
    for (let k = 0, n = man.looks[kind] ?? 0; k < n; k++) {
      const key = `${kind}.v${k}`, e = man.kinds[key];
      if (!e?.size) continue;
      hh = Math.imul(hh ^ (hh >>> 15), 2246822519) >>> 0;
      const cost = Math.abs(Math.log(got.h / e.size[1])) + 0.5 * Math.abs(Math.log((got.r * 2 * e.size[1]) / got.h / Math.max(1, e.size[0]))) + (used.has(key) ? 0 : 0.12) + (hh / 4294967296) * 0.15;
      if (cost < least) [t, least] = [{ key, scale: Math.min(1.35, Math.max(0.75, got.h / e.size[1])) }, cost];
    }
    if (!t) { bump(fell, kind); continue; }
    remember(t.key, got.x, got.z);
    used.add(t.key);
    const [file, node] = await form(t.key, 2), m = await mesh(file, node);
    if (m === undefined) continue;
    const y = hill(got.x, got.z, gy);
    part.instance(m, matrix(got.x, y ?? gy - 0.2, got.z, (u * 43.98) % 6.2832, t.scale));
    bump(tally, got.why);
    if (y === null) bump(tally, 'on the lidar\'s ground (no part ground there)');
    bump(count, `${kind} by Coit Tower`);
    tris += part.json.meshes[m].tris;
  }
  console.log(`trees round Coit Tower: ${[...tally].map(([k, v]) => `${v} ${k}`).join(', ')}`);
}

// ---------------------------------------------------------------- signals, as src/world/signals.ts shows them at TIME seconds

const sig = JSON.parse(readFileSync(join(R7, 'data/signals.json'), 'utf8'));
const groups = new Map();
for (const p of sig.intersections ?? sig.plans ?? []) p.phases.forEach((ph, i) => { for (const a of ph.approaches) { const g = groups.get(String(a)) ?? groups.set(String(a), { plan: p, phases: [] }).get(String(a)); g.phases.push(i); } });
function state(id) {
  const g = groups.get(String(id));
  if (!g) return { light: 'green', left: 99 };
  const { plan } = g;
  let t = (((TIME + plan.offset) % plan.cycle) + plan.cycle) % plan.cycle;
  for (let i = 0; i < plan.phases.length; i++) {
    const p = plan.phases[i], len = p.green + p.yellow + p.allred;
    if (t < len) {
      if (!g.phases.includes(i)) return { light: 'red', left: 0 };
      if (t < p.green) return { light: 'green', left: p.green - t };
      return t < p.green + p.yellow ? { light: 'yellow', left: 0 } : { light: 'red', left: 0 };
    }
    t -= len;
  }
  return { light: 'red', left: 0 };
}
/** Unless --standing, part traffic lights the lenses of the heads within its reach that follow a plan (engine/export/traffic.mjs: the same test). */
const moved = (h) => MOVING && groups.has(String(h.group)) && (MODE ? inBox(NINE, h.x, h.z) : Math.hypot(h.x - 830, h.z - 2135) < 250);
const lightOf = (h) => {
  const s = state(h.group);
  if (h.kind === 'signal_head_ped') return s.light !== 'green' ? 'ped_hand' : s.left > 11 ? 'ped_walk' : 'ped_hand'; // the flashing hand, caught lit
  return `lens_${s.light}`;
};
const heads = [];
for (const h of sig.heads) {
  const ring = ringOf(h.x, h.z);
  if (ring > Math.min(RINGS, 1) || !mine(h.x, h.z)) continue; // a lit lens is seen far, but a head is 30 cm: B is enough
  const key = look(`${h.kind}.v${h.variant ?? 0}`, h.x, h.z) ?? resolve(h.kind, h.variant ?? 0);
  if (!key) { bump(fell, h.kind); continue; }
  const [file, node] = await form(key, ring), on = moved(h) ? '' : lightOf(h);
  const m = await mesh(file, node, on, (slot, mat) => {
    if (slot !== on) return mat;
    const [nits, c] = LIT[slot];
    return { ...mat, emit: c.map((v) => +(v * nits).toFixed(1)) };
  });
  const HM = matrix(h.x, h.y, h.z, h.heading, 1);
  part.instance(m, HM);
  const [f0, n0] = await form(key, 0);
  heads.push({ group: String(h.group), kind: h.kind, key, node: n0, file: f0, x: h.x, z: h.z, m: HM.map((v) => +v.toFixed(5)) }); // for part traffic's lit lenses
  bump(count, `${h.kind} ${'ABC'[ring]}`);
  tris += part.json.meshes[m].tris;
}

// ---------------------------------------------------------------- traffic: cars standing in their lanes at TIME, as they would be

const graph = JSON.parse(readFileSync(join(R7, 'data/roadgraph.json'), 'utf8'));
const nodeOf = new Map(graph.nodes.map((q) => [q.id, q]));
const stops = new Map((sig.intersections ?? []).flatMap((p) => p.approaches ?? []).map((a) => [`${a.edge}:${a.end}`, a]));
const OFF_ROAD = new Set(['busway', 'service', 'motorway', 'motorway_link', 'trunk_link']);
const BUSY = { primary: 0.9, secondary: 0.75, tertiary: 0.6, residential: 0.3, unclassified: 0.3, living_street: 0.1, trunk: 0.9 };
// src/world/traffic/traffic.ts PAINT: colour and how common
const TRAFFIC_PAINT = [[0xeceae5, 21], [0x17181b, 17], [0x4c5054, 15], [0x9ea2a5, 14], [0x2a2d31, 7], [0x1d2f4d, 7], [0x2f5b8c, 4], [0x6e1416, 5], [0xb3282a, 2],
  [0x35443a, 2], [0x5d6b52, 1], [0x8a7d66, 2], [0xc9c0ad, 2], [0x7f3a1d, 1], [0xd9a520, 0.5], [0x71858f, 2]];
const PAINT_SUM = TRAFFIC_PAINT.reduce((a, b) => a + b[1], 0);
let seed = 0x5eed;
const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8) / 16777216;

/** network.ts strip(): the line of a lane, `off` metres to the right of the edge's line, from s0 to s1 metres along it */
function strip(e, s0, s1, off) {
  const P = e.points, n = P.length, out = [], right = [], seg = [];
  for (let i = 0; i < n - 1; i++) { const dx = P[i + 1][0] - P[i][0], dz = P[i + 1][1] - P[i][1], l = Math.hypot(dx, dz) || 1; seg.push([dz / l, -dx / l]); }
  for (let i = 0; i < n; i++) { const a = seg[Math.max(0, i - 1)], b = seg[Math.min(n - 2, i)], k = 1 / Math.max(0.5, 1 + a[0] * b[0] + a[1] * b[1]); right.push([(a[0] + b[0]) * k, (a[1] + b[1]) * k]); }
  let run = 0;
  const put = (i, t) => { const rx = right[i][0] + (right[i + 1][0] - right[i][0]) * t, rz = right[i][1] + (right[i + 1][1] - right[i][1]) * t; out.push([P[i][0] + (P[i + 1][0] - P[i][0]) * t + rx * off, P[i][1] + (P[i + 1][1] - P[i][1]) * t + rz * off]); };
  for (let i = 0; i < n - 1; i++) {
    const l = Math.hypot(P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1]) || 1e-6;
    if (run <= s0 && s0 < run + l) put(i, (s0 - run) / l);
    if (run + l > s0 && run + l < s1) put(i, 1);
    if (run < s1 && s1 <= run + l + 1e-6) { put(i, Math.min(1, (s1 - run) / l)); break; }
    run += l;
  }
  return out;
}
const lengthOf = (L) => L.reduce((s, p, i) => (i ? s + Math.hypot(p[0] - L[i - 1][0], p[1] - L[i - 1][1]) : 0), 0);
/** place and heading `d` metres along a line */
function along(L, d) {
  for (let i = 1; i < L.length; i++) {
    const l = Math.hypot(L[i][0] - L[i - 1][0], L[i][1] - L[i - 1][1]);
    if (d <= l || i === L.length - 1) { const t = Math.min(1, Math.max(0, d / (l || 1))); return [L[i - 1][0] + (L[i][0] - L[i - 1][0]) * t, L[i - 1][1] + (L[i][1] - L[i - 1][1]) * t, Math.atan2(L[i][0] - L[i - 1][0], L[i][1] - L[i - 1][1])]; }
    d -= l;
  }
  return null;
}

const bodies = Object.keys(man.kinds).filter((k) => /^car\.v\d+$/.test(k) && man.kinds[k].wheels?.length === 4 && !man.kinds[k].doors);
const TRAFFIC_CAP = 5, usedBodies = []; // a body at its finest is 80 000 triangles, twice (brake lamps on and off)
function pickBody(big) {
  const pool = bodies.filter((k) => (man.kinds[k].size[2] > 8) === big);
  let k = pool[Math.floor(rnd() * pool.length)];
  if ((man.kinds[k].share ?? 1) < 1 && rnd() > man.kinds[k].share) k = pool[Math.floor(rnd() * pool.length)];
  if (!usedBodies.includes(k)) { if (usedBodies.length >= TRAFFIC_CAP) { const same = usedBodies.filter((q) => (man.kinds[q].size[2] > 8) === big); if (same.length) return same[Math.floor(rnd() * same.length)]; } usedBodies.push(k); }
  return k;
}
const pickPaint = () => { let r = rnd() * PAINT_SUM; for (const [c, w] of TRAFFIC_PAINT) if ((r -= w) <= 0) return c; return TRAFFIC_PAINT[0][0]; };

/** Lamps of a car: head lamps lit at night (with lights), tail lamps at night, brake lamps when it stands at a red light. */
const carLamps = (stopped, hazard) => (slot, m) => {
  if (slot === 'head') return { ...m, flags: [...m.flags, 'lit'], when: 'night', emit: [24000, 23500, 22000] };
  if (slot === 'tail') return { ...m, when: 'night', emit: [380, 20, 8] };
  if (slot === 'brake' && stopped) return { ...m, emit: [2600, 140, 50] };
  if ((slot === 'blink_l' || slot === 'blink_r') && hazard) return { ...m, emit: [3200, 1250, 90] }; // caught in the lit half of the blink
  return m;
};

/** One car in a lane, `centre` metres along it (its own origin), standing on its four wheels on the drawn road (traffic.ts pose). */
async function placeCar(key, lane, centre, { paint, stopped = false, hazard = false } = {}) {
  const k = man.kinds[key], p = along(lane.L, centre);
  if (!p) return false;
  const [x, z, hd] = p, r = ringOf(x, z);
  paint ??= r === 0 && rnd() < 0.4 ? COLOURFUL[Math.floor(rnd() * COLOURFUL.length)] : pickPaint(); // near the block as many colours as the parked cars
  const hubs = k.wheels ?? [[-0.8, 0.33, 1.4], [0.8, 0.33, 1.4], [-0.8, 0.33, -1.4], [0.8, 0.33, -1.4]];
  const base = hubs[0][2] - hubs[2][2], w = 0.76, sh = Math.sin(hd), ch = Math.cos(hd), zc = (hubs[0][2] + hubs[2][2]) / 2;
  const gy = (f, s2) => ground(x + sh * f + ch * s2, z + ch * f - sh * s2) ?? ground(x, z) ?? 0;
  const fl = gy(zc + base / 2, -w), fr = gy(zc + base / 2, w), rl = gy(zc - base / 2, -w), rr = gy(zc - base / 2, w);
  const pitch = -Math.atan2((fl + fr - rl - rr) / 2, base), roll = -Math.atan2((fl + rl - fr - rr) / 2, 2 * w), y = (fl + fr + rl + rr) / 4;
  const M = matrix(x, y, z, hd, 1, pitch, roll);
  const [file, node, lev] = await form(key, r), slots = k.lods[lev].slots;
  const brake = stopped && slots.includes('brake'), blink = hazard && slots.includes('blink_l'); // coarse forms have no brake lamps
  const m = await mesh(file, node, `${brake ? 'stopped' : 'going'}${blink ? ' hazard' : ''}`, carLamps(brake, blink));
  const word = carWord(paint, 0.1 + rnd() * 0.7);
  part.instance(m, M, { x: word });
  tris += part.json.meshes[m].tris;
  if (r <= 1) { // somebody has to drive it: where, for part people
    const [f0, n0] = await form(key, 0), seat = driverSeat(await carShape(f0, n0)); // the finest form has the inside
    if (seat) drivers.push({ car: key, ring: 'ABC'[r], stopped, heading: +hd.toFixed(4), pitch: +pitch.toFixed(4), roll: +roll.toFixed(4), ...Object.fromEntries(Object.entries(seat).map(([q, v]) => [q, apply(M, v).map((c) => +c.toFixed(3))])) });
    else bump(count, `traffic without a seat found (${key})`);
  }
  // wheels: the left ones turned round to show their outside
  if (`${key}.wheel` in man.kinds) {
    const [wf, wn] = await form(`${key}.wheel`, r), wm = await mesh(wf, wn);
    for (const hub of hubs) {
      const f = hub[0] < 0 ? -1 : 1, H = apply(M, hub);
      part.instance(wm, [M[0] * f, M[1], M[2] * f, H[0], M[4] * f, M[5], M[6] * f, H[1], M[8] * f, M[9], M[10] * f, H[2]], { x: word });
      tris += part.json.meshes[wm].tris;
    }
  }
  // head lamps at night: two beams a little down the road
  if (r === 0 && slots.includes('head')) {
    const fx = k.size[0] / 2 - 0.36, fz = k.max[2] - 0.12, fy = Math.min(0.75, k.size[1] * 0.45);
    for (const sx of [-fx, fx]) {
      const pos = apply(M, [sx, fy, fz]), d = [M[2], M[6] - 0.03, M[10]], dl = Math.hypot(...d);
      part.light({ kind: 'spot', pos: pos.map((q) => +q.toFixed(3)), dir: d.map((q) => +(q / dl).toFixed(4)), radius: 0.05, angle: [14, 38], lumens: 1100, kelvin: 5600, when: 'night', why: `head lamp (${key})` });
    }
  }
  lane.taken.push([centre + k.min[2] - 1, centre + k.max[2] + 1]);
  bump(count, `traffic ${'ABC'[r] ?? 'D'}${stopped ? ' stopped' : ''}`);
  return true;
}

// the drive lanes of ring A and B, with what their signal shows
const lanes = [];
for (const e of graph.edges) {
  const a = nodeOf.get(e.a), b = nodeOf.get(e.b);
  if (!a || !b || e.level !== 0 || OFF_ROAD.has(e.cls)) continue;
  const whole = lengthOf(e.points), [t0, t1] = e.trim;
  if (whole - t0 - t1 < 6) continue;
  let nth = 0;
  for (const l of e.lanes) {
    if (l.kind !== 'drive') continue;
    nth++;
    let L = strip(e, t0, whole - t1, l.offset);
    if (l.dir < 0) L = L.reverse();
    if (L.length < 2) continue;
    const len = lengthOf(L), mid = along(L, len / 2), ring = ringOf(mid[0], mid[1]);
    if (ring > 1) continue;
    const end = l.dir > 0 ? 1 : 0, c = e.ctl[end], ap = stops.get(`${e.id}:${end}`);
    const line = Math.min(len, Math.max(1, ap ? (end ? ap.stop - t0 : whole - t1 - ap.stop) : len - 1.2));
    const group = c?.group ?? ap?.group ?? null, ctl = c?.type === 'signal' && group ? 'signal' : c?.type ?? 'none';
    lanes.push({ e, l, nth, L, len, line, ctl, light: ctl === 'signal' ? state(group).light : 'green', taken: [] });
  }
}
/** the lane of `edge` with the offset nearest `off` (metres right of the edge's line), and how far along it (x, z) lies */
function laneAt(edge, off, x, z) {
  const lane = lanes.filter((q) => q.e.id === edge).sort((p, q) => Math.abs(p.l.offset - off) - Math.abs(q.l.offset - off))[0];
  if (!lane) return null;
  let best = [Infinity, 0], run = 0;
  for (let i = 1; i < lane.L.length; i++) {
    const [ax, az] = lane.L[i - 1], [bx, bz] = lane.L[i], dx = bx - ax, dz = bz - az, l2 = dx * dx + dz * dz || 1e-9, t = Math.min(1, Math.max(0, ((x - ax) * dx + (z - az) * dz) / l2));
    const d = Math.hypot(ax + dx * t - x, az + dz * t - z);
    if (d < best[0]) best = [d, run + t * Math.sqrt(l2)];
    run += Math.sqrt(l2);
  }
  return { lane, at: best[1] };
}

// The first view (797, 2193, looking 135 degrees down Columbus) at the default time: Columbus has green, Broadway red.
// A cab waits at the red light on Broadway westbound, a bus and two cars come up Columbus towards the crossing, a delivery van stands double parked
// with its hazard lamps on. The cab is the parked cab look (roof sign, its company's colours), so it has no brake lamps of its own.
const STAGED = [
  { what: 'cab at the red light on Broadway', key: 'parked_car.v10.v3', edge: 5552, off: -2.85, stop: true, stopped: true, paint: 0xdc9a12 },
  { what: 'bus up Columbus', key: 'car.v19', edge: 5677, off: 5.89, x: 893, z: 2107, paint: 0xe6e7e4 },
  { what: 'car up Columbus', key: 'car.v4', edge: 2219, off: -1.38, x: 836, z: 2158, paint: 0x2f5b8c },
  { what: 'car up Columbus', key: 'car.v9', edge: 5677, off: 2.27, x: 874, z: 2124, paint: 0x6e1416 },
  { what: 'delivery van double parked', key: 'car.v16', edge: 2892, off: 0.54, x: 840, z: 2140, hazard: true, paint: 0xd8c59b },
];
if (!MOVING && !process.argv.includes('--no-stage') && TIME === DEFAULT_TIME)
  for (const s of STAGED) {
    if (!(s.key in man.kinds)) { bump(fell, s.key); continue; }
    const got = s.stop ? (() => { const lane = lanes.filter((q) => q.e.id === s.edge).sort((p, q) => Math.abs(p.l.offset - s.off) - Math.abs(q.l.offset - s.off))[0]; return lane && { lane, at: lane.line - 1.2 - man.kinds[s.key].max[2] }; })() : laneAt(s.edge, s.off, s.x, s.z);
    if (!got) { console.log(`no lane for the ${s.what}`); continue; }
    if (await placeCar(s.key, got.lane, got.at, s)) bump(count, `staged: ${s.what}`);
  }

// the others, from the stop line backwards: a queue before a red light or a stop sign, cars on their way behind it
for (const lane of MOVING ? [] : lanes) {
  const { e, l, nth, L, line, light, ctl } = lane, busy = BUSY[e.cls] ?? 0.4, v = e.speed * 0.447;
  seed = (e.id * 7919 + nth * 104729 + l.dir * 13) >>> 0;
  let at = line - 1.0 - rnd() * 0.6, queue = light !== 'green' ? Math.floor(rnd() * (1.5 + 6 * busy)) : ctl === 'stop' ? (rnd() < 0.5 ? 1 : 0) : 0;
  if (light === 'green') at -= rnd() * v * 4;
  while (at > 3) {
    const big = e.cls !== 'residential' && rnd() < 0.04, key = pickBody(big), k = man.kinds[key], stopped = queue > 0, centre = at - k.max[2];
    if (centre + k.min[2] < 0) break;
    const s0 = centre + k.min[2] - 1, s1 = centre + k.max[2] + 1, clash = lane.taken.find(([a, b]) => s0 < b && a < s1);
    if (clash) { at = clash[0] - (stopped ? 1.6 : v * 2); continue; }                      // behind a staged one
    if (!(await placeCar(key, lane, centre, { stopped }))) break;
    const gap = stopped ? 1.4 + rnd() * 1.8 : v * (1.4 + rnd() * (5 - 3.5 * busy));
    at = centre + k.min[2] - gap;
    if (queue > 0) queue--;
    else if (!stopped && rnd() > 0.35 + busy * 0.5) at -= v * (3 + rnd() * 10); // a gap in the traffic
  }
}

// the drivers' places, world minus ORIGIN like everything in the part: wheel = steering wheel centre, hip, eye; heading as the car's
writeFileSync(join(part.dir, 'heads.json'), JSON.stringify({ why: 'signal heads as drawn here, for the lit lenses of part traffic', moving: MOVING, heads }));
writeFileSync(join(part.dir, 'drivers.json'), JSON.stringify({ why: 'traffic of part props; a driver in each, from part people', frame: 'world minus ORIGIN, metres, y up', drivers }, null, 0));
part.done();
console.log([...count].sort().map(([k, v]) => `${k} ${v}`).join(', '));
if (fell.size) console.log('without a model:', [...fell].map(([k, v]) => `${k} ${v}`).join(', '));
console.log(`${(tris / 1e6).toFixed(2)} M triangles drawn`);
if (leafStats.cards) console.log(`trees in ring A: ${leafStats.cards} big leaf cards became ${leafStats.sprigs} sprigs on ${leafStats.twigTris} twig triangles; ${(leafStats.before / 1e6).toFixed(2)} M -> ${(leafStats.after / 1e6).toFixed(2)} M triangles`);
