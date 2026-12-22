#!/usr/bin/env node
/**
 * Part `traffic` (engine/CONTRACT.md, "Things that move"): the cars that drive round the Columbus block and the colours of its signals.
 * Meshes that stand nowhere by themselves (`moving`): for each body one mesh with all its materials (paint as car_paint, lamps as car_lamp, whose
 * instance word says which burn) at 40 to 60 thousand triangles, one wheel; for each signal group within reach its lit lenses, one mesh per colour,
 * in scene coordinates, a few millimetres in front of the unlit lenses that part props draws. moves.json: what engine/src/moves/traffic.ts needs:
 * lanes and turns over the city's nine tiles (world x 446 to 1214, z 1751 to 2519; src/world/traffic/network.ts, built here once), the ground
 * under them, signal plans, bus stops, bodies. The cars are spawned round the eye as before (traffic.ts), 80 at most.
 *   node engine/export/traffic.mjs [--part traffic]
 * Reads the heads.json of parts props@i_j (the heads as drawn there; part props where there are no tiles) and part ground (heights): run after both.
 */
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join, relative } from 'node:path';
import { homedir } from 'node:os';
import { MeshoptSimplifier } from 'meshoptimizer';
import { Part, ORIGIN, PARTS } from './part.mjs';
import { addGlb, readManifest, openGlb, flatten } from './glb.mjs';
import { groundAt } from './props_ground.mjs';
import { carShape, driverSeat } from './props_cars.mjs';
import { Network, at } from '../../src/world/traffic/network.ts';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
/** The cars as built again (blender/props/cars, export.py): where a kind is there it takes the place of round7's. */
const CARS = process.env.SF_CARS ?? join(homedir(), 'scratch-ref/sf-drive/work/props/cars/out8');
const NAME = arg('part', 'traffic');
/** The block's middle, and the square round it where cars drive: the nine tiles of CONTRACT.md (props.mjs NINE), metres. */
const CENTRE = [830, 2135], HALF = 384, REACH = HALF;
const inNine = (x, z) => x >= CENTRE[0] - HALF && x < CENTRE[0] + HALF && z >= CENTRE[1] - HALF && z < CENTRE[1] + HALF;
/** Bodies: 9 cars, a cab, a van, a bus; how many triangles their near form keeps; how often each is seen (the bus only on its lines). */
const BODIES = [
  ['car.v0', 'car'], ['car.v1', 'car'], ['car.v2', 'car'], ['car.v3', 'car'], ['car.v4', 'car'], ['car.v5', 'car'], ['car.v8', 'car'], ['car.v9', 'car'], ['car.v10', 'car'],
  ['car.v12', 'taxi'], ['car.v16', 'van'], ['car.v19', 'bus'],
];
const KEEP = { car: 1e9, taxi: 1e9, van: 1e9, bus: 1e9 }, SHARE = { car: 1, taxi: 0.45, van: 0.3, bus: 1 };
/** Beyond 100 m (traffic.ts NEAR_WHEELS) a car is one mesh with its four wheels standing in it, thinned to so many triangles. */
const WHOLE = { car: 16000, taxi: 16000, van: 18000, bus: 22000 };
/** Lamps: role for car_lamp.wgsl and how bright they burn, cd/m2 by channel (as part props' standing traffic). */
const LAMPS = {
  head: [0, [24000, 23500, 22000]], tail: [1, [380, 20, 8]], brake: [2, [2600, 140, 50]], blink_l: [3, [3200, 1250, 90]], blink_r: [4, [3200, 1250, 90]],
  reverse: [5, [1800, 1800, 1700]], cab_light: [6, [900, 720, 330]], sign_led: [7, [520, 300, 40]],
};
/** Lit lenses of the signal heads (props.mjs LIT), cd/m2 and colour. */
const LIT = { lens_red: [7000, [1, 0.06, 0.02]], lens_yellow: [9000, [1, 0.42, 0.02]], lens_green: [8000, [0.08, 1, 0.62]], ped_hand: [3000, [1, 0.38, 0.06]], ped_walk: [3000, [0.86, 0.92, 1]], ped_count: [2600, [1, 0.38, 0.06]] };
const STATE = { lens_red: 'red', lens_yellow: 'yellow', lens_green: 'green', ped_walk: 'walk', ped_hand: 'hand', ped_count: 'count' };

const man = readManifest(join(R7, 'assets/props'));
if (existsSync(join(CARS, 'manifest.json'))) {
  const c = readManifest(CARS, { trees: false }), rel = (f) => f && relative(man.dir, join(CARS, f));
  for (const [k, e] of Object.entries(c.kinds)) if (/^car\.v\d+/.test(k)) man.kinds[k] = { ...e, glb: rel(e.glb), near: rel(e.near), mid: rel(e.mid) };
  Object.assign(man.materials, c.materials);
}
const part = new Part(NAME);
const scene = ([x, z]) => [+(x - ORIGIN[0]).toFixed(2), +(z - ORIGIN[2]).toFixed(2)];
const r2 = (v) => Math.round(v * 100) / 100;

// ---------------------------------------------------------------- bodies

await MeshoptSimplifier.ready;
/** A reshape hook for addGlb: each material's triangles thinned on their own to share * target, borders kept, attributes weighed. */
const simplify = (target, stats) => (name, geo) => {
  const nt = geo.idx.length / 3;
  if (nt <= target) return geo;
  const nv = geo.pos.length / 3, attr = new Float32Array(nv * 5);
  for (let i = 0; i < nv; i++) { attr[i * 5] = geo.nrm[i * 3]; attr[i * 5 + 1] = geo.nrm[i * 3 + 1]; attr[i * 5 + 2] = geo.nrm[i * 3 + 2]; if (geo.uv) { attr[i * 5 + 3] = geo.uv[i * 2]; attr[i * 5 + 4] = geo.uv[i * 2 + 1]; } }
  const groups = new Map();
  for (let t = 0; t < nt; t++) (groups.get(geo.m16[t]) ?? groups.set(geo.m16[t], []).get(geo.m16[t])).push(t);
  const ratio = target / nt, outI = [], outM = [];
  for (const [mat, ts] of groups) {
    const idx = new Uint32Array(ts.length * 3);
    ts.forEach((t, i) => { idx[i * 3] = geo.idx[t * 3]; idx[i * 3 + 1] = geo.idx[t * 3 + 1]; idx[i * 3 + 2] = geo.idx[t * 3 + 2]; });
    let got = idx;
    if (ts.length > 300) [got] = MeshoptSimplifier.simplifyWithAttributes(idx, geo.pos, 3, attr, 5, [0.25, 0.25, 0.25, 0.5, 0.5], null, Math.max(3, Math.floor(ts.length * ratio) * 3), 0.004, ['LockBorder']);
    for (const v of got) outI.push(v);
    for (let k = 0; k < got.length / 3; k++) outM.push(mat);
  }
  // only the vertices still in use
  const map = new Int32Array(nv).fill(-1), order = [];
  for (const v of outI) if (map[v] < 0) { map[v] = order.length; order.push(v); }
  const P = new Float32Array(order.length * 3), N = new Float32Array(order.length * 3), U = geo.uv && new Float32Array(order.length * 2), C = geo.col && new Uint8Array(order.length * 4);
  order.forEach((v, i) => { P.set(geo.pos.subarray(v * 3, v * 3 + 3), i * 3); N.set(geo.nrm.subarray(v * 3, v * 3 + 3), i * 3); if (U) U.set(geo.uv.subarray(v * 2, v * 2 + 2), i * 2); if (C) C.set(geo.col.subarray(v * 4, v * 4 + 4), i * 4); });
  stats.push(`${name} ${nt} -> ${outI.length / 3}`);
  return { pos: P, nrm: N, uv: U, col: C, idx: Uint32Array.from(outI, (v) => map[v]), m16: Uint16Array.from(outM) };
};
/** Paint as a coat over flakes coloured by the instance (unless the body has its own, a cab's yellow); lamps that the instance word lights. */
function override(slot, m) {
  if (slot === 'paint' || slot.startsWith('paint_'))
    return { ...m, family: 'car_paint', rough: 1, metal: 1, p: [0, 1, 0.55, 0.38, slot === 'paint' ? 0 : 1, 0, 0, 0, 0, 0, 0, 0] };
  const l = LAMPS[slot];
  if (!l) return m;
  const { when, ...rest } = m; void when;
  const flags = (m.flags ?? []).filter((f) => f !== 'lit');
  if (slot === 'head') flags.push('lit');                                  // the head lamps are lights of their own (lights()): their lenses don't shade them
  return { ...rest, family: 'car_lamp', flags, emit: l[1], p: [l[0], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}
function formOf(key, l = 0) {
  const e = man.kinds[key], node = e.lods[Math.min(l, e.lods.length - 1)].node;
  for (const f of [e.near, e.mid, e.glb].filter(Boolean)) {
    const file = join(man.dir, f);
    if (existsSync(file) && openGlbSync(file).has(node)) return [file, node];
  }
  throw new Error(`${key}: ${node} not found`);
}
const nodeSets = new Map();
function openGlbSync(file) { return nodeSets.get(file); }
for (const [key] of BODIES) for (const k of [key, `${key}.wheel`]) {
  const e = man.kinds[k];
  for (const f of [e.near, e.mid, e.glb].filter(Boolean)) { const file = join(man.dir, f); if (existsSync(file) && !nodeSets.has(file)) nodeSets.set(file, new Set((await openGlb(file)).json.nodes.map((n) => n.name))); }
}

/** The body with its four wheels standing in it, at the hubs (those on the left turned half round, as traffic.ts puts them). */
function whole(body, wheel, hubs) {
  const parts = [[body, null], ...hubs.map((h) => [wheel, h])];
  const nv = parts.reduce((s, [g]) => s + g.pos.length / 3, 0), nt = parts.reduce((s, [g]) => s + g.idx.length / 3, 0);
  const pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3), uv = new Float32Array(nv * 2), col = new Uint8Array(nv * 4).fill(255), idx = new Uint32Array(nt * 3), m16 = new Uint16Array(nt);
  let v0 = 0, t0 = 0;
  for (const [g, h] of parts) {
    const n = g.pos.length / 3, fl = h && h[0] < 0 ? -1 : 1, o = h ?? [0, 0, 0];
    for (let i = 0; i < n; i++) {
      pos[(v0 + i) * 3] = fl * g.pos[i * 3] + o[0]; pos[(v0 + i) * 3 + 1] = g.pos[i * 3 + 1] + o[1]; pos[(v0 + i) * 3 + 2] = fl * g.pos[i * 3 + 2] + o[2];
      nrm[(v0 + i) * 3] = fl * g.nrm[i * 3]; nrm[(v0 + i) * 3 + 1] = g.nrm[i * 3 + 1]; nrm[(v0 + i) * 3 + 2] = fl * g.nrm[i * 3 + 2];
      if (g.uv) { uv[(v0 + i) * 2] = g.uv[i * 2]; uv[(v0 + i) * 2 + 1] = g.uv[i * 2 + 1]; }
      if (g.col) col.set(g.col.subarray(i * 4, i * 4 + 4), (v0 + i) * 4);
    }
    const k = g.idx.length / 3;
    for (let t = 0; t < k * 3; t++) idx[t0 * 3 + t] = g.idx[t] + v0;
    for (let t = 0; t < k; t++) m16[t0 + t] = g.m16 ? g.m16[t] : g.mat ?? 0;
    v0 += n; t0 += k;
  }
  return { pos, nrm, uv: body.uv || wheel.uv ? uv : undefined, col: body.col || wheel.col ? col : undefined, idx, m16 };
}
/** Two wheels from one: at x = l (turned half round, its outside to the left) and at x = r. */
function axle(g, l, r) {
  const nv = g.pos.length / 3, nt = g.idx.length / 3, pos = new Float32Array(nv * 6), nrm = new Float32Array(nv * 6), idx = new Uint32Array(nt * 6), mats = new Uint16Array(nt * 2);
  const uv = g.uv && new Float32Array(nv * 4), col = g.col && new Uint8Array(nv * 8);
  for (let i = 0; i < nv; i++) {
    const x = g.pos[i * 3], y = g.pos[i * 3 + 1], z = g.pos[i * 3 + 2], a = g.nrm[i * 3], b = g.nrm[i * 3 + 1], c = g.nrm[i * 3 + 2];
    pos.set([-x + l, y, -z], i * 3); nrm.set([-a, b, -c], i * 3);
    pos.set([x + r, y, z], (nv + i) * 3); nrm.set([a, b, c], (nv + i) * 3);
    if (uv) { uv.set(g.uv.subarray(i * 2, i * 2 + 2), i * 2); uv.set(g.uv.subarray(i * 2, i * 2 + 2), (nv + i) * 2); }
    if (col) { col.set(g.col.subarray(i * 4, i * 4 + 4), i * 4); col.set(g.col.subarray(i * 4, i * 4 + 4), (nv + i) * 4); }
  }
  for (let t = 0; t < nt * 3; t++) { idx[t] = g.idx[t]; idx[nt * 3 + t] = g.idx[t] + nv; }
  mats.set(g.m16, 0); mats.set(g.m16, nt);
  const one = mats.every((m) => m === mats[0]);
  return { pos, nrm, uv, col, idx, ...(one ? { mat: mats[0] } : { mats }) };
}
const bodies = [], moving = [], thinned = [];
// somebody at the wheel: the driver modelled for car.v11, moved in every body so that the hands lie where its steering wheel is (driverSeat finds it the same way in each)
for (const k of ['car.v11', 'car.v11.driver']) { const e = man.kinds[k]; for (const f of [e.near, e.mid, e.glb].filter(Boolean)) { const file = join(man.dir, f); if (existsSync(file) && !nodeSets.has(file)) nodeSets.set(file, new Set((await openGlb(file)).json.nodes.map((n) => n.name))); } }
const [df, dn] = formOf('car.v11.driver'), [sf, sn] = formOf('car.v11'), sat = driverSeat(await carShape(sf, sn)).wheel;
let person = null;
const dr = await addGlb(part, df, { nodes: [dn], materials: man.materials, override, reshape: (n, geo) => (person = geo) });
part.json.meshes[dr.meshes.get(dn)].name = 'driver';
moving.push('driver');
// more people from the same one: other skin, hair, shirt and trousers, as vertex colours (stored values of the model's own: skin, hair, shirt, trousers)
const BASE = { skin: [132, 98, 75], hair: [79, 61, 46], shirt: [69, 79, 101], trousers: [64, 73, 93] };
const PEOPLE = [
  { skin: [92, 64, 47], hair: [30, 27, 25], shirt: [196, 196, 192], trousers: [34, 34, 38] },
  { skin: [160, 122, 98], hair: [150, 118, 74], shirt: [128, 32, 34], trousers: [88, 78, 62] },
  { skin: [58, 39, 29], hair: [24, 22, 21], shirt: [44, 74, 52], trousers: [46, 56, 84] },
  { skin: [146, 110, 84], hair: [122, 120, 117], shirt: [158, 142, 116], trousers: [28, 28, 31] },
  { skin: [118, 84, 60], hair: [92, 48, 28], shirt: [24, 24, 27], trousers: [70, 70, 73] },
];
const near1 = (c, b, d) => Math.abs(c[0] - b[0]) + Math.abs(c[1] - b[1]) + Math.abs(c[2] - b[2]) <= d;
function kindOf(r, g, b, y) {
  const c = [r, g, b];
  if (near1(c, BASE.shirt, 8)) return 'shirt';
  if (near1(c, BASE.trousers, 6)) return 'trousers';
  if (r > 180 || (y > 0.98 && r < 50 && Math.abs(r - b) < 8 && y < 1.03)) return null;  // the whites and the pupils of the eyes, teeth
  if (y > 0.92 && r < 92) return 'hair';
  if (r >= 92 && r - b > 25) return 'skin';
  return null;
}
const drivers = ['driver'];
if (person?.col) {
  const nv = person.pos.length / 3, kinds = Array.from({ length: nv }, (_, i) => kindOf(person.col[i * 4], person.col[i * 4 + 1], person.col[i * 4 + 2], person.pos[i * 3 + 1]));
  PEOPLE.forEach((look, j) => {
    const col = Uint8Array.from(person.col);
    for (let i = 0; i < nv; i++) {
      const k = kinds[i];
      if (!k) continue;
      for (let ch = 0; ch < 3; ch++) col[i * 4 + ch] = Math.max(0, Math.min(255, Math.round(person.col[i * 4 + ch] * look[k][ch] / BASE[k][ch])));
    }
    const one = person.m16.every((m) => m === person.m16[0]);
    part.mesh({ name: `driver ${j + 1}`, pos: person.pos, nrm: person.nrm, uv: person.uv, col, idx: person.idx, ...(one ? { mat: person.m16[0] } : { mats: person.m16 }) });
    moving.push(`driver ${j + 1}`);
    drivers.push(`driver ${j + 1}`);
  });
  const tally = {};
  for (const k of kinds) tally[k ?? 'kept'] = (tally[k ?? 'kept'] ?? 0) + 1;
  console.log(`drivers: ${drivers.length} looks from one; vertices by kind ${JSON.stringify(tally)}`);
}
for (const [key, kind] of BODIES) {
  const e = man.kinds[key], [file, node] = formOf(key);
  let near = null;
  const r = await addGlb(part, file, { nodes: [node], materials: man.materials, override, reshape: (n, geo) => (near = simplify(KEEP[kind], thinned)(n, geo)) });
  const body = r.meshes.get(node);
  part.json.meshes[body].name = `${key} body`;
  let got = null;
  const [wf, wn] = formOf(`${key}.wheel`), w = await addGlb(part, wf, { nodes: [wn], materials: man.materials, override, reshape: (n, geo) => { got = geo; return geo; } });
  const wheel = w.meshes.get(wn);
  part.json.meshes[wheel].name = `${key} wheel`;
  const hubs = e.wheels, seat = driverSeat(await carShape(file, node));
  // the rear wheels as one mesh, the two of them about the middle of their axle: they turn together and never steer (one place fewer for each car)
  part.mesh({ name: `${key} rear`, ...axle(got, hubs[2][0], hubs[3][0]) });
  const far = simplify(WHOLE[kind], thinned)(`${key} whole`, whole(near, got, hubs)), one = far.m16.every((m) => m === far.m16[0]);
  const wholeMesh = part.mesh({ name: `${key} whole`, pos: far.pos, nrm: far.nrm, uv: far.uv, col: far.col, idx: far.idx, ...(one ? { mat: far.m16[0] } : { mats: far.m16 }) });
  moving.push(`${key} body`, `${key} wheel`, `${key} rear`, `${key} whole`);
  bodies.push({
    key, kind, body: `${key} body`, wheel: `${key} wheel`, rear: `${key} rear`, whole: `${key} whole`, length: r2(e.size[2]), width: r2(e.size[0]), height: r2(e.size[1]), base: r2(Math.abs(hubs[0][2] - hubs[2][2])), front: r2(e.max[2]), back: r2(-e.min[2]),
    hubs, radius: e.radius ?? 0.33, share: SHARE[kind], own: e.lods[0].slots.some((s) => s.startsWith('paint_')), seat, lamp: [0, r2(e.size[1] * 0.42), r2(e.max[2] - 0.15)],
    driver: seat ? seat.wheel.map((v, i) => r2(v - sat[i])) : null,
    tris: part.json.meshes[body].tris, wheelTris: part.json.meshes[wheel].tris, wholeTris: part.json.meshes[wholeMesh].tris,
  });
}

// ---------------------------------------------------------------- the lanes round the block, as the game's traffic has them

const graph = JSON.parse(readFileSync(join(R7, 'data/roadgraph.json'), 'utf8'));
const sig = JSON.parse(readFileSync(join(R7, 'data/signals.json'), 'utf8'));
const laid = existsSync(join(R7, 'data/turns.json')) ? JSON.parse(readFileSync(join(R7, 'data/turns.json'), 'utf8')) : {};
const halts = existsSync(join(R7, 'data/halts.json')) ? JSON.parse(readFileSync(join(R7, 'data/halts.json'), 'utf8')) : {};
const inside = (p) => inNine(p[0], p[1]);
const edges = graph.edges.filter((e) => e.points.some(inside));
const ids = new Set(edges.flatMap((e) => [e.a, e.b]));
const plans = sig.intersections ?? sig.plans ?? [];
const net = new Network({ nodes: graph.nodes.filter((n) => ids.has(n.id)), edges }, plans.flatMap((p) => p.approaches ?? []), laid);
for (const p of net.paths) if (p.turn) net.conflicts(p);

const ground = groundAt([CENTRE[0] - REACH - 80, CENTRE[1] - REACH - 80, CENTRE[0] + REACH + 80, CENTRE[1] + REACH + 80]);
const height = join(R7, 'data/height.json'), grid = JSON.parse(readFileSync(height, 'utf8')), gridBin = readFileSync(join(R7, 'data/height.bin'));
/** The 2 m grid of the round where part ground has nothing (beyond its tiles). */
function coarse(x, z) {
  const { x0, z0, step, nx, nz, base, scale } = grid;
  const i = Math.max(0, Math.min(nx - 1, Math.round((x - x0) / step))), k = Math.max(0, Math.min(nz - 1, Math.round((z - z0) / step)));
  return base + gridBin.readUInt16LE((k * nx + i) * 2) * scale;
}
let fromGrid = 0, samples = 0;
const yAt = (x, z, near) => { samples++; const g = ground(x, z, near); if (g !== null) return g; fromGrid++; return coarse(x, z); };
const spot = { x: 0, z: 0, dx: 0, dz: 0 };
/** The ground under a path every metre: [left, middle, right] 0.78 m to either side, world y. */
/** ...as moves.json carries it (`yc`): cm, each the difference from the one a metre before on the same side (the first three as they are); a third of the size packed */
const yc = (y) => y.map((v, i) => Math.round(v * 100) - (i < 3 ? 0 : Math.round(y[i - 3] * 100)));
function under(p) {
  const out = [], n = Math.max(1, Math.ceil(p.len));
  let last = null;
  for (let i = 0; i <= n; i++) {
    at(p, Math.min(p.len, i), spot);
    const rx = spot.dz, rz = -spot.dx, mid = yAt(spot.x, spot.z, last ?? undefined);
    last = mid;
    out.push(r2(yAt(spot.x - rx * 0.78, spot.z - rz * 0.78, mid)), r2(mid), r2(yAt(spot.x + rx * 0.78, spot.z + rz * 0.78, mid)));
  }
  return out;
}
const into = new Map();
for (const p of net.paths) if (p.turn) into.set(p.turn.to, (into.get(p.turn.to) ?? 0) + 1);
// Stop lines pulled back (4 m at most) where a way through the junction from another lane sweeps within 2.2 m of a car waiting at them (narrow two-way streets).
const sweeps = net.paths.filter((p) => p.turn);
const off = (x, z, P) => { let best = 1e9; for (let i = 0; i + 3 < P.length; i += 2) { const ax = P[i], az = P[i + 1], ex = P[i + 2] - ax, ez = P[i + 3] - az, l = ex * ex + ez * ez, u = l > 0 ? Math.max(0, Math.min(1, ((x - ax) * ex + (z - az) * ez) / l)) : 0; best = Math.min(best, Math.hypot(x - ax - ex * u, z - az - ez * u)); } return best; };
let pulled = 0, pulledBy = 0;
for (const p of net.paths) {
  if (!p.lane || !p.lane.turns.length) continue;
  const l = p.lane, n = p.pts.length, ex = p.pts[n - 2], ez = p.pts[n - 1];
  const near = sweeps.filter((t) => t.turn.from !== p && t.turn.to !== p && off(ex, ez, t.pts) < 12);
  const clear = (s1) => { for (let s = s1 - 5.5; s <= s1; s += 0.5) { at(p, Math.max(0, Math.min(p.len, s)), spot); for (const t of near) if (off(spot.x, spot.z, t.pts) < 2.2) return false; } return true; };
  let s1 = l.stop;
  while (s1 > l.stop - 4 && s1 > 6 && !clear(s1)) s1 -= 0.25;
  if (s1 < l.stop && clear(s1)) { pulledBy = Math.max(pulledBy, l.stop - s1); l.stop = s1; pulled++; }
}
const paths = net.paths.map((p) => {
  const pts = [];
  for (let i = 0; i < p.pts.length; i += 2) pts.push(...scene([p.pts[i], p.pts[i + 1]]));
  const o = { id: p.id, pts, speed: r2(p.speed), junction: p.junction, yc: yc(under(p)) };
  if (p.bends) o.bends = Array.from(p.bends, r2);
  if (p.lane) {
    const l = p.lane;
    o.lane = { name: l.name, street: l.edge.name ?? '', ctl: l.ctl, group: l.group, left: l.left, stop: r2(l.stop), busy: l.busy, turns: l.turns.map((t) => t.id), entry: !into.get(p), halts: halts[l.name] ?? null };
  } else {
    const t = p.turn;
    o.turn = { from: t.from.id, to: t.to.id, way: t.way, skip: r2(t.skip), lead: t.lead ? Array.from(t.lead, r2) : null, trail: t.trail ? Array.from(t.trail, r2) : null, conflicts: (t.conflicts ?? []).map((c) => c.id) };
  }
  return o;
});

// ---------------------------------------------------------------- signals: plans, and the lit lenses of the heads that part props draws

/** Seconds of the green in which the hand flashes (src/world/signals.ts). */
const CLEAR = 11;
const groupPlan = new Map();                                              // group -> { plan, phases it is green in }
for (const p of plans) p.phases.forEach((ph, i) => { for (const a of ph.approaches) { const id = String(a); (groupPlan.get(id) ?? groupPlan.set(id, { plan: p, phases: [] }).get(id)).phases.push(i); } });
const headFiles = [];
for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) { const f = join(PARTS, `props@${i}_${j}`, 'heads.json'); if (existsSync(f)) headFiles.push(f); }
if (!headFiles.length && existsSync(join(PARTS, 'props', 'heads.json'))) headFiles.push(join(PARTS, 'props', 'heads.json'));
const heads = headFiles.flatMap((f) => JSON.parse(readFileSync(f, 'utf8')).heads);
if (!heads.length) console.log(`no heads.json in ${PARTS}/props@i_j: run props.mjs first; no lit lenses`);
else console.log(`heads: ${heads.length} from ${headFiles.length} parts`);
// the heads whose lenses this part lights: props.mjs `moved()` leaves them dark (the same test)
const near = heads.filter((h) => groupPlan.has(h.group) && inNine(h.x, h.z));
const used = new Set(net.lanes.flatMap((p) => [p.lane.group, p.lane.left]).filter(Boolean).map(String));
for (const h of near) used.add(h.group);
const planList = plans.filter((p) => p.phases.some((ph) => ph.approaches.some((a) => used.has(String(a)))))
  .map((p) => ({ id: String(p.id), cycle: p.cycle, offset: p.offset, phases: p.phases.map((ph) => ({ green: ph.green, yellow: ph.yellow, allred: ph.allred, approaches: ph.approaches.map(String) })) }));

const lensMats = new Map();
function lensMaterial(slot) {
  if (!lensMats.has(slot)) {
    const d = man.materials[slot] ?? {}, [nits, c] = LIT[slot];
    lensMats.set(slot, part.material({ name: `lit ${slot}`, base: (d.color && typeof d.color !== 'string') ? d.color : [0.2, 0.2, 0.2], rough: 0.25, metal: 0, flags: ['lit', 'nocast'], emit: c.map((v) => +(v * nits).toFixed(1)) }));
  }
  return lensMats.get(slot);
}
const glbs = new Map();
async function lensesOf(file, node) {
  const k = `${file}>${node}`;
  if (!glbs.has(k)) {
    const g = await openGlb(file), out = {};
    for (const n of flatten(g, (q) => q === node)) for (const p of n.prims) {
      const slot = (g.json.materials[p.material]?.name ?? '').replace(/\.\d+$/, '');
      if (slot in LIT) (out[slot] ??= []).push(p);
    }
    glbs.set(k, out);
  }
  return glbs.get(k);
}
/** A head's lens of one colour in scene coordinates, 3 mm in front of the unlit one that part props draws, so that a ray meets the lit one first. */
async function lensOf(h, slot) {
  const prims = (await lensesOf(h.file, h.node))[slot] ?? [], M = h.m, pos = [], nrm = [], idx = [];
  for (const p of prims) {
    const base = pos.length / 3;
    for (let i = 0; i < p.pos.length; i += 3) {
      const x = p.pos[i], y = p.pos[i + 1], z = p.pos[i + 2], nx = p.nrm[i], ny = p.nrm[i + 1], nz = p.nrm[i + 2];
      const wx = M[0] * nx + M[1] * ny + M[2] * nz, wy = M[4] * nx + M[5] * ny + M[6] * nz, wz = M[8] * nx + M[9] * ny + M[10] * nz;
      pos.push(M[0] * x + M[1] * y + M[2] * z + M[3] + wx * 0.003, M[4] * x + M[5] * y + M[6] * z + M[7] + wy * 0.003, M[8] * x + M[9] * y + M[10] * z + M[11] + wz * 0.003);
      nrm.push(wx, wy, wz);
    }
    for (const v of p.idx) idx.push(base + v);
  }
  return { pos, nrm, idx };
}
/** What a car head shows in a piece of its plan's cycle. */
function carShows(h, phase, piece) {
  const mine = groupPlan.get(h.group).phases.includes(phase);
  return `lens_${!mine || piece === 'allred' ? 'red' : piece === 'yellow' ? 'yellow' : 'green'}`;
}
const made = new Map(), lensCache = new Map();
let lensTris = 0;
/** One mesh of all these lit lenses [index in near, slot], each slot with its material; the same set of lenses is made once. */
async function meshFor(tag, lit) {
  if (!lit.length) return null;
  const key = lit.map(([i, s]) => `${i}:${s}`).sort().join(',');
  if (made.has(key)) return made.get(key);
  const pos = [], nrm = [], idx = [], mats = [];
  for (const [i, slot] of lit) {
    const lk = `${i}:${slot}`, l = lensCache.get(lk) ?? lensCache.set(lk, await lensOf(near[i], slot)).get(lk), base = pos.length / 3;
    for (const v of l.pos) pos.push(v);
    for (const v of l.nrm) nrm.push(v);
    for (const v of l.idx) idx.push(base + v);
    for (let t = 0; t < l.idx.length / 3; t++) mats.push(lensMaterial(slot));
  }
  if (!idx.length) { made.set(key, null); return null; }
  const name = `signal ${tag} ${made.size}`;
  part.mesh({ name, pos: Float32Array.from(pos), nrm: Float32Array.from(nrm), idx: Uint32Array.from(idx), ...(new Set(mats).size > 1 ? { mats: Uint16Array.from(mats) } : { mat: mats[0] }) });
  lensTris += idx.length / 3;
  moving.push(name);
  made.set(key, name);
  return name;
}
// Car heads: one place for each plan, and a mesh for every piece of its cycle with the lenses lit then (a red lens is in several of them).
const carLenses = [], pedLenses = [];
for (const plan of plans) {
  const mine = near.map((h, i) => [h, i]).filter(([h]) => h.kind !== 'signal_head_ped' && groupPlan.get(h.group).plan === plan);
  if (!mine.length) continue;
  const segs = [];
  let t = 0;
  for (let i = 0; i < plan.phases.length; i++) {
    const ph = plan.phases[i];
    for (const [piece, len] of [['green', ph.green], ['yellow', ph.yellow], ['allred', ph.allred]]) {
      if (len <= 0) continue;
      t += len;
      segs.push([+t.toFixed(3), await meshFor(`${plan.id}`, mine.map(([h, k]) => [k, carShows(h, i, piece)]))]);
    }
  }
  carLenses.push({ plan: String(plan.id), heads: mine.length, segs });
}
// Heads for people on foot: one place for each group (they follow its green): walk; hand; in the last CLEAR seconds of the green the count, and the hand flashing.
for (const group of new Set(near.filter((h) => h.kind === 'signal_head_ped').map((h) => h.group))) {
  const mine = near.map((h, i) => [h, i]).filter(([h]) => h.kind === 'signal_head_ped' && h.group === group), all = (slots) => mine.flatMap(([, k]) => slots.map((s) => [k, s]));
  pedLenses.push({ group, heads: mine.length, walk: await meshFor(`ped ${group}`, all(['ped_walk'])), hand: await meshFor(`ped ${group}`, all(['ped_hand'])), flash: await meshFor(`ped ${group}`, all(['ped_hand', 'ped_count'])), count: await meshFor(`ped ${group}`, all(['ped_count'])) });
}

// ---------------------------------------------------------------- moves.json

const PAINT = [[0xeceae5, 21], [0x17181b, 17], [0x4c5054, 15], [0x9ea2a5, 14], [0x2a2d31, 7], [0x1d2f4d, 7], [0x2f5b8c, 4], [0x6e1416, 5], [0xb3282a, 2],
  [0x35443a, 2], [0x5d6b52, 1], [0x8a7d66, 2], [0xc9c0ad, 2], [0x7f3a1d, 1], [0xd9a520, 0.5], [0x71858f, 2],
  // near the block as many colours as the parked cars (props.mjs COLOURFUL)
  [0x7a1f22, 2], [0x9b2a1f, 2], [0x23466b, 2], [0x3c6e8f, 2], [0x2e4a3a, 2], [0x5f7a52, 1.5], [0xb89b6a, 1.5], [0x8c5a2b, 1], [0xd8c7a0, 1.5], [0x4b2e4f, 1], [0x1f5c5a, 1.5], [0xc46a2a, 1], [0xe2c13a, 0.7], [0x6c8f9e, 2], [0x5a3a22, 1], [0x30507a, 2]];
const data = {
  why: 'part traffic: engine/src/moves/traffic.ts', frame: 'scene: world minus ORIGIN, metres; y world', origin: ORIGIN, centre: scene(CENTRE), reach: REACH,
  bodies, drivers, paints: PAINT, plans: planList, clear: CLEAR, carLenses, pedLenses, paths,
  /** seconds of the signal plans at time 0 of the program: the moment part props showed (props.mjs DEFAULT_TIME) */
  start: 26.6,
  /** how many cars drive at a time by day, and from midnight to five (each takes 4 places: body, two front wheels, rear wheels; 24 more for drivers) */
  cars: 80, night: 32,
  /** the streets most cars come along */
  main: ['Columbus Avenue', 'Broadway'],
};
writeFileSync(join(part.dir, 'moves.json'), JSON.stringify(data));
part.json.moving = moving;
part.json.data = 'moves.json';
part.done();

const lanes = paths.filter((p) => p.lane), turns = paths.filter((p) => p.turn), len = (p) => { let l = 0; for (let i = 2; i < p.pts.length; i += 2) l += Math.hypot(p.pts[i] - p.pts[i - 2], p.pts[i + 1] - p.pts[i - 1]); return l; };
console.log(`bodies: ${bodies.map((b) => `${b.key} ${b.kind} ${b.tris}+${b.wheelTris}, whole ${b.wholeTris}`).join(', ')}`);
console.log(`thinned: ${thinned.join('; ')}`);
console.log(`lanes ${lanes.length} (${(lanes.reduce((s, p) => s + len(p), 0) / 1000).toFixed(1)} km, ${lanes.filter((p) => p.lane.entry).length} entries, ${lanes.filter((p) => !p.lane.turns.length).length} exits), turns ${turns.length}; signal plans ${planList.length}, ${near.length} heads lit in ${carLenses.length} + ${pedLenses.length} places by ${made.size} lens meshes of ${lensTris} triangles; ground from the coarse grid at ${fromGrid} of ${samples} samples`);
console.log(`moves.json ${(JSON.stringify(data).length / 1e6).toFixed(2)} MB; ${pulled} stop lines pulled back, by ${pulledBy.toFixed(2)} m at most`);
