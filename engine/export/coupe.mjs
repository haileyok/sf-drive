#!/usr/bin/env node
/**
 * Part `coupe` (engine/CONTRACT.md, "Things that move"): the coupe that one drives (engine/src/drive.ts, engine/src/moves/coupe.ts).
 * All of it moves, nothing stands: the body with its lamps (car_lamp, lit by the instance word) and a glass dome on each projector, one wheel (the left
 * ones turned round), a brake caliper for each side, the steering wheel, the two doors, the needles of the speed and rev dials, the driver.
 * moves.json (moves_coupe.json in the scene): the model's layout as measured here (hubs, steering wheel, hinges, dials, lamps, size), where it waits;
 * the collision map and the drawn ground as heights (engine/export/coupe_solid.mjs writes both: every 0.5 m round the block, every 2 m out to ring C) lie in
 * moves.near.bin (round where it waits) and moves.far.bin (all), engine/export/coupe_moves.mjs.
 *   node engine/export/coupe.mjs [--part coupe] [--from <export.py --drive folder>] [--solid <solid.bin>] [--ground <ground.json>]
 * The model: blender/props/cars (body "sport", hero.py), built with build.py sport --drive and written by export.py --drive --textures.
 * Then engine/export/coupe_seen.py and engine/export/coupe_trim.mjs take out the triangles that nobody ever sees (14 % of them).
 */
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { Part, ORIGIN } from './part.mjs';
import { addGlb, readManifest } from './glb.mjs';
import { writeMoves } from './coupe_moves.mjs';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const NAME = arg('part', 'coupe');
const WORK = join(homedir(), 'scratch-ref/sf-drive/work/props/coupe');
const FROM = arg('from', process.env.SF_COUPE ?? join(WORK, 'out'));
const SOLID = arg('solid', join(WORK, 'solid.bin')), GROUND = arg('ground', join(WORK, 'ground.json'));
const KEY = 'car.v11';
/** Where it waits: the old game's coupe (part people's stage coupe.json), world x, z and heading (radians clockwise from north). */
const START = { x: 863.57, z: 2194.25, yaw: -1.728 };
/** Its red, sRGB (the old game's), and how much road film it carries (0..15, car_paint.wgsl). */
const PAINT = 0x6e0d10, DIRT = 2;
/** Lamps: role for car_lamp.wgsl, cd/m2 by channel (as traffic.mjs); p[1] = 1 marks the coupe's lamps, whose reversing lamps the instance's bit 0 lights. */
const LAMPS = { head: [0, [24000, 23500, 22000]], tail: [1, [380, 20, 8]], brake: [2, [2600, 140, 50]], blink_l: [3, [3200, 1250, 90]], blink_r: [4, [3200, 1250, 90]], reverse: [5, [1800, 1800, 1700]] };
/** What each end of the model is called in the part (engine/src/drive.ts LAYOUT.meshes). */
const MESHES = {
  [`${KEY}.l0`]: 'coupe body', [`${KEY}.wheel.l0`]: 'coupe wheel', [`${KEY}.brake_l.l0`]: 'coupe brake l', [`${KEY}.brake_r.l0`]: 'coupe brake r', [`${KEY}.steer.l0`]: 'coupe steer',
  [`${KEY}.door_l.l0`]: 'coupe door l', [`${KEY}.door_r.l0`]: 'coupe door r', [`${KEY}.needle1.l0`]: 'coupe needle speed', [`${KEY}.needle2.l0`]: 'coupe needle revs', [`${KEY}.driver.l0`]: 'coupe driver',
};

const lin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const r4 = (v) => Math.round(v * 1e4) / 1e4;

/** At night, while the lamps are on (car_lamp.wgsl role 8), cd/m2: the dials' figures (their picture glows), the needles, the screen's map. */
const DIALS = [16, 15.5, 14.5], NEEDLE = [24, 7, 1.5], SCREEN = [36, 36, 38];
/** Where the atlas (blender/props/cars/tex.py, 2048 square) has the swatches and areas that become materials of their own, as uv (v down). */
const SWATCH = (i) => [((i % 8) * 60 + 30) / 2048, (1290 + Math.floor(i / 8) * 60 + 30) / 2048];
const MIRROR_UV = SWATCH(15), RED_UV = SWATCH(14), MAP_UV = [1320 / 2048, 1784 / 2048, 1720 / 2048, 1904 / 2048];

function override(slot, m) {
  // the dials: their picture glows at night, figures bright and face dark; lit, so that they don't count as a light of the street
  if (slot === 'dials') return { ...m, family: 'car_lamp', flags: [...(m.flags ?? []).filter((f) => f !== 'lit'), 'lit'], emissive: m.color, emit: DIALS, p: [8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
  // clear coat over a metallic red that is the material's own (p[4]), so that the instance word's colour bits are free for the reversing lamps
  if (slot === 'paint') return { ...m, family: 'car_paint', rough: 1, metal: 1, base: [(PAINT >> 16) & 255, (PAINT >> 8) & 255, PAINT & 255].map((c) => r4(lin(c / 255))), p: [0, 1, 1, 0.3, 1, 0, 0, 0, 0, 0, 0, 0] };
  const l = LAMPS[slot];
  if (!l) return m;
  const { when, ...rest } = m; void when;
  const flags = (m.flags ?? []).filter((f) => f !== 'lit');
  if (slot === 'head') {
    // the bowl, the projector and the LED dots behind the clear cover: an aluminised reflector while it is dark (as part people's coupe has it); lit, a
    // light of its own (Drive.lights), so its lenses don't shade it
    const { color, ...bare } = rest; void color;
    return { ...bare, family: 'car_lamp', flags: [...flags, 'lit'], base: [0.85, 0.85, 0.84], rough: 0.06, metal: 1, emit: l[1], p: [l[0], 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
  }
  return { ...rest, family: 'car_lamp', flags, emit: l[1], p: [l[0], 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}

const man = readManifest(FROM, { trees: false }), e = man.kinds[KEY];
if (!e) throw new Error(`${FROM}: no ${KEY} (export.py <builds> <out> sport --drive --textures)`);
const part = new Part(NAME);
const lens = part.material({ name: 'coupe projector lens', flags: ['glass'], base: [0.92, 0.92, 0.92], rough: 0.02, metal: 0 });
let domes = 0;
/** The glass of the door mirrors and of the one inside: true mirrors (silver behind glass, as smooth as glass), traced sharp; in the atlas they were one swatch
 *  among others, whose roughness the smaller steps of the picture blur. */
const mirror = part.material({ name: 'coupe mirror', base: [0.8, 0.81, 0.82], rough: 0.02, metal: 1 });
let mirrors = 0, needles = 0, screens = 0, needle = -1, screen = -1;
const near = (uv, a, c) => Math.abs(uv[a * 2] - c[0]) < 0.004 && Math.abs(uv[a * 2 + 1] - c[1]) < 0.004;
/** Materials of their own for some triangles of car_parts: the mirrors' glass; the needles (red) and the screen (the map) that glow at night. */
function ownMaterials(name, geo, mats) {
  const { uv, idx, m16, pos } = geo;
  if (!uv) return;
  const parts = mats.findIndex((m) => m.name === 'car_parts');
  if (parts < 0) return;
  for (let t = 0; t < m16.length; t++) {
    if (m16[t] !== parts) continue;
    const a = idx[t * 3];
    if (near(uv, a, MIRROR_UV) && (/door_[lr]/.test(name) || (name === `${KEY}.l0` && pos[a * 3 + 2] < 1))) { m16[t] = mirror; mirrors++; }   // not the head lamps' bowls
    else if (/needle/.test(name) && near(uv, a, RED_UV)) {
      if (needle < 0) needle = part.material({ ...mats[parts], name: 'coupe needle', family: 'car_lamp', flags: ['lit'], emit: NEEDLE, p: [8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] });
      m16[t] = needle; needles++;
    } else if (name === `${KEY}.l0` && uv[a * 2] > MAP_UV[0] && uv[a * 2] < MAP_UV[2] && uv[a * 2 + 1] > MAP_UV[1] && uv[a * 2 + 1] < MAP_UV[3]) {
      if (screen < 0) screen = part.material({ ...mats[parts], name: 'coupe screen', family: 'car_lamp', flags: ['lit'], emissive: mats[parts].color, emit: SCREEN, p: [8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] });
      m16[t] = screen; screens++;
    }
  }
}
/** Each head lamp's projector gets its lens: a glass dome 2 mm before the disc it sits on (the model has the disc only: 26 mm across, at the middle
 *  of each lamp, facing ahead), in the body's mesh. */
function withLenses(name, geo, mats) {
  ownMaterials(name, geo, mats);
  if (name !== `${KEY}.l0`) return geo;
  const { pos, nrm, uv, col, idx, m16 } = geo, add = [];
  for (let t = 0; t < m16.length; t++) {
    if (mats[m16[t]]?.name !== 'head') continue;
    const c = [idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]];
    if (c.every((v) => Math.abs(Math.abs(pos[v * 3]) - 0.65) < 0.016 && Math.abs(pos[v * 3 + 1] - 0.647) < 0.016 && pos[v * 3 + 2] > 1.89)) add.push(...c);
  }
  if (!add.length) return geo;
  const nv = pos.length / 3, map = new Map(), order = [];
  for (const v of add) if (!map.has(v)) { map.set(v, nv + order.length); order.push(v); }
  const n2 = nv + order.length, P = new Float32Array(n2 * 3), N = new Float32Array(n2 * 3), U = uv && new Float32Array(n2 * 2), C = col && new Uint8Array(n2 * 4).fill(255);
  P.set(pos); N.set(nrm); if (U) U.set(uv); if (C) C.set(col);
  order.forEach((v, i) => {
    for (let k = 0; k < 3; k++) { P[(nv + i) * 3 + k] = pos[v * 3 + k] + nrm[v * 3 + k] * 0.002; N[(nv + i) * 3 + k] = nrm[v * 3 + k]; }
    if (U) { U[(nv + i) * 2] = uv[v * 2]; U[(nv + i) * 2 + 1] = uv[v * 2 + 1]; }
  });
  const I = new Uint32Array(idx.length + add.length), M = new Uint16Array(m16.length + add.length / 3);
  I.set(idx); add.forEach((v, k) => { I[idx.length + k] = map.get(v); }); M.set(m16); M.fill(lens, m16.length);
  domes = add.length / 3;
  return { pos: P, nrm: N, uv: U, col: C, idx: I, m16: M };
}
const file = join(man.dir, e.near ?? e.glb);
const got = await addGlb(part, file, { nodes: Object.keys(MESHES), materials: man.materials, override, reshape: withLenses });
const moving = [];
for (const [node, name] of Object.entries(MESHES)) {
  const k = got.meshes.get(node);
  if (k === undefined) { console.log(`no ${node} in ${file}`); continue; }
  part.json.meshes[k].name = name;
  moving.push(name);
}
// the layout as the model has it (model axes: x right, y up, z ahead, the ground midway between the axles under the origin)
const layout = {
  hubs: e.wheels, radius: e.radius, helm: e.helm, doors: e.doors, dials: e.dials,
  lamps: [0.655, 0.645, r4(e.max[2] - 0.30)],
  foot: [r4(-e.helm[0]), 0.49, 0.44],                                     // under the dash before each seat, 2 cm below its lower edge
  size: [r4(e.size[0] / 2), r4(e.max[1]), r4(e.size[2] / 2)], centre: r4((e.max[2] + e.min[2]) / 2),
  meshes: Object.fromEntries([['body', 'coupe body'], ['wheel', 'coupe wheel'], ['brakeL', 'coupe brake l'], ['brakeR', 'coupe brake r'], ['steer', 'coupe steer'], ['doorL', 'coupe door l'], ['doorR', 'coupe door r'], ['speed', 'coupe needle speed'], ['revs', 'coupe needle revs'], ['driver', 'coupe driver']]),
};
const solid = existsSync(SOLID) ? readFileSync(SOLID) : null;
const { ground = null, coarse = null } = existsSync(GROUND) ? JSON.parse(readFileSync(GROUND, 'utf8')) : {};
const data = {
  why: 'part coupe: engine/src/moves/coupe.ts and engine/src/drive.ts', frame: 'scene: world minus ORIGIN, metres; y world', origin: ORIGIN,
  layout, start: { x: 0.4, z: 15.96, yaw: 2.276 },      // at the kerb on Columbus before the first view (src/main.ts), not where the old game parked it
  paint: PAINT, dirt: DIRT, solid, ground, coarse,
};
part.json.files = writeMoves(part.dir, data);
part.json.moving = moving;
part.json.data = 'moves.json';
part.done();
console.log(`coupe: ${moving.length} moving meshes, ${got.tris} triangles (${moving.map((n) => `${n} ${part.json.meshes.find((m) => m.name === n).tris}`).join(', ')}); projector lenses ${domes} triangles; mirror glass ${mirrors}, glowing needles ${needles} and screen ${screens} triangles; slots ${[...got.materials.keys()].join(' ')}; solid ${solid ? `${(solid.length / 1024).toFixed(0)} kB` : 'none'}; ground ${ground ? `${ground.nx} x ${ground.nz} and ${coarse.nx} x ${coarse.nz}` : 'none'}`);
