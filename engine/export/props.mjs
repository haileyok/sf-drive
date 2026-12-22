/**
 * Part `props`: what stands in the street round the Columbus block (engine/CONTRACT.md). Parked cars, trees, poles, lamps with their lights, signals
 * showing their colours at one moment, hydrants, meters, bins, signs, Muni stops: from the props tiles of round7 (pipeline/streets*.py) and signals.json.
 *
 *   node engine/export/props.mjs [--time 20] [--rings 2]
 *
 * Which form where: ring A (the block and 25 m round it) the finest; ring B (to 120 m) the near form, unless that one leaves out a material the finest has
 * (a tree's trunk), then the finest; ring C (to 400 m) the middle form, and only what stands higher than 2.5 m.
 * Looks are chosen as src/world/props.ts does (the same hash of the place, not the same look within 45 m), trees by height, cars get the paint of the map.
 */
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { Part, ORIGIN } from './part.mjs';
import { addGlb, readManifest, openGlb, flatten } from './glb.mjs';

const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
const arg = (name, d) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : d; };
const TIME = +arg('time', 20), RINGS = +arg('rings', 2), NAME = arg('part', 'props');
const TILE = 256, BLOCK = [700, 2010, 960, 2260], REACH = [25, 120, 400];

/** metres from the block */
const away = (x, z) => Math.hypot(Math.max(BLOCK[0] - x, 0, x - BLOCK[2]), Math.max(BLOCK[1] - z, 0, z - BLOCK[3]));
const ringOf = (x, z) => { const d = away(x, z); return d <= REACH[0] ? 0 : d <= REACH[1] ? 1 : d <= REACH[2] ? 2 : 3; };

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
const part = new Part(NAME);
const count = new Map(), fell = new Map();
const bump = (m, k, n = 1) => m.set(k, (m.get(k) ?? 0) + n);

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
async function mesh(file, node, tag = '', override) {
  const k = `${file}>${node}>${tag}`;
  if (!meshes.has(k)) {
    const both = (slot, m, g) => (override ? override(slot, always(slot, m), g) : always(slot, m));
    const r = await addGlb(part, file, { nodes: [node], materials: man.materials, tag, override: both, prefix: tag ? `${tag} ` : '' });
    meshes.set(k, r.meshes.get(node));
  }
  return meshes.get(k);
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

const T = [Math.floor((BLOCK[0] - REACH[2]) / TILE), Math.floor((BLOCK[1] - REACH[2]) / TILE), Math.floor((BLOCK[2] + REACH[2]) / TILE), Math.floor((BLOCK[3] + REACH[2]) / TILE)];
const rows = [];
for (let j = T[1]; j <= T[3]; j++)
  for (let i = T[0]; i <= T[2]; i++) {
    const f = join(R7, 'data/props', `${i}_${j}.json`);
    if (!existsSync(f)) continue;
    for (const [kind, list] of Object.entries(JSON.parse(readFileSync(f, 'utf8')))) for (const n of list) rows.push({ kind, n, x: n[0] + i * TILE, z: n[2] + j * TILE });
  }
// the nearest first, so that a look is chosen where it is seen best
rows.sort((a, b) => away(a.x, a.z) - away(b.x, b.z));

let tris = 0;
for (const { kind, n, x, z } of rows) {
  const ring = ringOf(x, z);
  if (ring > RINGS) continue;
  const tall = /^(tree|palm)_/.test(kind), car = /^(parked_car|scooter|cable_)/.test(kind), isLamp = kind.startsWith('lamp_');
  const t = tall ? tree(kind, x, z, n[4], ring) : null;
  let key = t?.key ?? look(`${kind}.v${n[5] ?? 0}`, x, z) ?? look(kind, x, z) ?? resolve(kind, n[5] ?? 0);
  if (!key) { bump(fell, kind); continue; }
  if (!used.has(key) && usedOf(kind) >= capOf(kind)) { // one of those there, of the same body if there is one
    const all = [...used].filter((k) => k.startsWith(`${kind}.`)), same = all.filter((k) => body(k) === body(key)), pool = same.length ? same : all;
    key = pool[placeHash(x, z) % pool.length];
  }
  remember(key, x, z);
  used.add(key);
  const e = man.kinds[key];
  if (ring === 2 && e.max[1] < 2.5) continue;
  const [file, node] = await form(key, ring);
  let sx = 1;
  if (kind === 'street_blade') sx = Math.max(0.6, 0.085 * String(n[6] ?? '').length + 0.3); // the model is 1 m long; the name isn't written yet
  const M = matrix(x, n[1], z, n[3], t?.scale ?? n[4], car ? n[7] ?? 0 : 0, car ? n[8] ?? 0 : 0, sx);
  const lit = isLamp || kind in LENS ? await lamp(key.replace(/\.v\d+.*$/, ''), key, file, node, M) : null;
  const m = await mesh(file, node, lit?.tag, lit?.override);
  if (m === undefined) { bump(fell, `${key} (empty)`); continue; }
  const more = {};
  if (kind === 'parked_car') {
    const tint = paintFor(key, n[6] ?? 0xeceae5, x, z);
    cars.push({ key, x, z, tint });
    more.x = (tint >>> 0) || 1; // the paint, 0xRRGGBB, for the car_paint family (0 would mean the material's own)
  }
  part.instance(m, M, more);
  bump(count, `${kind} ${'ABC'[ring]}`);
  tris += part.json.meshes[m].tris;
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
const lightOf = (h) => {
  const s = state(h.group);
  if (h.kind === 'signal_head_ped') return s.light !== 'green' ? 'ped_hand' : s.left > 11 ? 'ped_walk' : 'ped_hand'; // the flashing hand, caught lit
  return `lens_${s.light}`;
};
for (const h of sig.heads) {
  const ring = ringOf(h.x, h.z);
  if (ring > Math.min(RINGS, 1)) continue; // a lit lens is seen far, but a head is 30 cm: B is enough
  const key = look(`${h.kind}.v${h.variant ?? 0}`, h.x, h.z) ?? resolve(h.kind, h.variant ?? 0);
  if (!key) { bump(fell, h.kind); continue; }
  const [file, node] = await form(key, ring), on = lightOf(h);
  const m = await mesh(file, node, on, (slot, mat) => {
    if (slot !== on) return mat;
    const [nits, c] = LIT[slot];
    return { ...mat, emit: c.map((v) => +(v * nits).toFixed(1)) };
  });
  part.instance(m, matrix(h.x, h.y, h.z, h.heading, 1));
  bump(count, `${h.kind} ${'ABC'[ring]}`);
  tris += part.json.meshes[m].tris;
}

part.done();
console.log([...count].sort().map(([k, v]) => `${k} ${v}`).join(', '));
if (fell.size) console.log('without a model:', [...fell].map(([k, v]) => `${k} ${v}`).join(', '));
console.log(`${(tris / 1e6).toFixed(2)} M triangles drawn`);
