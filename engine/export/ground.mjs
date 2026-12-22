/**
 * Part `ground`, the plain version: the round7 tiles as they are, with full-size scans in the `pbr` family.
 *   ring A and B (tiles within 120 m of the block): the near tiles and their markings (paint, rails)
 *   ring C and D: the far tiles; beyond the city's tiles the land and sea of far_land.sfm
 * Pictures come from engine/export/ground_tex.py (run it first, into $SF_GROUND_TEX), far_land unfolded by ground_land.py (into $SF_GROUND_LAND).
 *
 *   node engine/export/ground.mjs
 */
import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { Part, ORIGIN } from './part.mjs';

const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
const TEX = process.env.SF_GROUND_TEX ?? join(homedir(), 'scratch-ref/sf-drive/engine/cache/ground_tex');
const TILE = 256;
const BLOCK = [700, 2010, 960, 2260];          // x0, z0, x1, z1
const NEAR = 120;                              // m from the block: near tiles up to here
const FINE = process.env.SF_GROUND_FINE ?? join(homedir(), 'scratch-ref/sf-drive/engine/cache/fine');   // ring A rebuilt by fine/build.py

/** SFM1: [{name, material, attrs: {position, normal, uv, ...}: {data, size}, index}] */
function readSfm(file) {
  const raw = readFileSync(file);
  if (raw.toString('latin1', 0, 4) !== 'SFM1') throw new Error(`${file}: not SFM1`);
  const n = raw.readUInt32LE(4), js = JSON.parse(raw.toString('utf8', 8, 8 + n)), base = 8 + n;
  const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  const out = [];
  for (const m of js.meshes) {
    if (m.blocks || m.index?.type !== 'u32') { console.warn(`${file}: ${m.name} skipped (not a plain mesh)`); continue; }
    const attrs = {};
    for (const [k, a] of Object.entries(m.attributes)) {
      const T = { f32: Float32Array, i8n: Int8Array, u8n: Uint8Array }[a.type];
      attrs[k] = { data: new T(ab, base + a.offset, m.vertices * a.size), size: a.size };
    }
    out.push({ name: m.name, material: m.material, verts: m.vertices, attrs, index: new Uint32Array(ab, base + m.index.offset, m.indices) });
  }
  return out;
}

const scans = JSON.parse(readFileSync(join(TEX, 'scans.json'), 'utf8'));

// our materials: scan, reflectance it should have on average, roughness scale, tint
const KINDS = {
  asphalt: { scan: 'asphalt_02', refl: 0.10 },
  walk: { scan: 'granular_concrete', refl: 0.30, tint: [0.97, 0.98, 1.02] },
  kerb: { scan: 'granular_concrete', refl: 0.33 },
  lot: { scan: 'dirty_concrete', refl: 0.22 },
  paving: { scan: 'floor_pavement', refl: 0.28 },
  brick: { scan: 'floor_pavement', refl: 0.18, tint: [1.0, 0.55, 0.42] },
  grass: { scan: 'Grass004', refl: 0.08 },
  wild: { scan: 'Grass004', refl: 0.06, tint: [0.85, 0.9, 0.7] },
  dirt: { scan: 'park_dirt', refl: 0.12 },
  soil: { scan: 'park_dirt', refl: 0.08, tint: [0.9, 0.85, 0.8] },
  joint: { scan: 'dirty_concrete', refl: 0.14 },
  rock: { scan: 'granular_concrete', refl: 0.20 },
  concrete: { scan: 'concrete_wall_008', refl: 0.35 },
  tactile: { plain: [0.50, 0.36, 0.05], rough: 0.6 },
  water: { plain: [0.02, 0.025, 0.025], rough: 0.05 },
  terrain: { scan: 'park_dirt', refl: 0.10, tint: [0.8, 0.9, 0.6] },
  paint_white: { plain: [0.65, 0.65, 0.63], rough: 0.55 },
  paint_yellow: { plain: [0.62, 0.45, 0.08], rough: 0.55 },
  paint_red: { plain: [0.45, 0.06, 0.05], rough: 0.55 },
  paint_green: { plain: [0.08, 0.30, 0.10], rough: 0.55 },
  steel: { plain: [0.60, 0.60, 0.58], rough: 0.35, metal: 1 },
};
const BY_NAME = {
  road: 'asphalt', parking: 'asphalt', sidewalk: 'walk', median: 'walk', ramp: 'walk', curb: 'kerb', kerb: 'kerb', tactile: 'tactile',
  brick: 'brick', path: 'paving', pitch: 'paving', grass: 'grass', meadow: 'grass', ivy: 'wild', weeds: 'wild', dirt: 'dirt', mulch: 'dirt',
  rock: 'rock', retaining: 'concrete', parapet: 'concrete', column: 'concrete', deck: 'concrete', girder: 'concrete', seawall: 'concrete',
  water: 'water', pond: 'water', paint_white: 'paint_white', paint_yellow: 'paint_yellow', paint_red: 'paint_red', paint_green: 'paint_green',
  rail: 'steel', stairs_rail: 'steel', well_rail: 'steel', terrain: 'terrain', sea: 'water',
  slab: 'walk', 'slab side': 'walk', joint: 'joint', 'bed soil': 'soil', 'bed side': 'walk',
};
const BY_MATERIAL = { lot: 'lot', path: 'paving', grass: 'grass', dirt: 'dirt', structure: 'concrete', asphalt: 'asphalt', sidewalk: 'walk', water: 'water', backdrop: 'terrain' };
const kindOf = (m) => (m.name === 'lot' || m.name === 'yard' || m.name === 'stairs' ? BY_MATERIAL[m.material] : BY_NAME[m.name] ?? BY_MATERIAL[m.material]) ?? 'concrete';

const part = new Part('ground');
const matId = {};
for (const [k, d] of Object.entries(KINDS)) {
  if (d.plain) { matId[k] = part.material({ name: k, base: d.plain, rough: d.rough, metal: d.metal ?? 0 }); continue; }
  const s = scans[d.scan], t = d.tint ?? [1, 1, 1], b = d.refl / s.mean;
  matId[k] = part.material({
    name: k, color: part.picture(join(TEX, s.color)), detail: part.picture(join(TEX, s.detail)),
    base: t.map((v) => +(v * b).toFixed(4)), rough: 1, metal: 1, bump: 1,
  });
}
const metres = (k) => (KINDS[k].scan ? scans[KINDS[k].scan].metres : 1);

/** One mesh of many sfm meshes: positions moved by `off` and then by -ORIGIN, normals unpacked, uv from the place, a material per triangle. */
function merge(name, list, off) {
  let nv = 0, nt = 0;
  for (const m of list) { nv += m.verts; nt += m.index.length / 3; }
  if (!nt) return null;
  const pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3), uv = new Float32Array(nv * 2), idx = new Uint32Array(nt * 3), mats = new Uint16Array(nt);
  let v0 = 0, t0 = 0;
  for (const m of list) {
    const k = kindOf(m), id = matId[k], s = metres(k);
    const P = m.attrs.position.data, N = m.attrs.normal?.data, ns = m.attrs.normal?.size ?? 0;
    for (let i = 0; i < m.verts; i++) {
      const x = P[i * 3] + off[0] - ORIGIN[0], y = P[i * 3 + 1] + off[1] - ORIGIN[1], z = P[i * 3 + 2] + off[2] - ORIGIN[2];
      let a = 0, b = 1, c = 0;
      if (N) { a = N[i * ns] / 127; b = N[i * ns + 1] / 127; c = N[i * ns + 2] / 127; const l = Math.hypot(a, b, c) || 1; a /= l; b /= l; c /= l; }
      const o = (v0 + i) * 3;
      pos[o] = x; pos[o + 1] = y; pos[o + 2] = z;
      nrm[o] = a; nrm[o + 1] = b; nrm[o + 2] = c;
      const u = (v0 + i) * 2;
      if (Math.abs(b) >= 0.6) { uv[u] = x / s; uv[u + 1] = -z / s; }
      else if (Math.abs(a) > Math.abs(c)) { uv[u] = z / s; uv[u + 1] = -y / s; }
      else { uv[u] = x / s; uv[u + 1] = -y / s; }
    }
    for (let j = 0; j < m.index.length; j++) idx[t0 * 3 + j] = m.index[j] + v0;
    mats.fill(id, t0, t0 + m.index.length / 3);
    v0 += m.verts; t0 += m.index.length / 3;
  }
  return part.mesh({ name, pos, nrm, uv, idx, mats });
}

const dist = (x0, z0, x1, z1) => Math.hypot(Math.max(BLOCK[0] - x1, 0, x0 - BLOCK[2]), Math.max(BLOCK[1] - z1, 0, z0 - BLOCK[3]));
const tiles = readdirSync(join(R7, 'data/ground')).filter((f) => /^-?\d+_-?\d+\.sfm$/.test(f)).map((f) => f.slice(0, -4).split('_').map(Number));
let grid = [Infinity, Infinity, -Infinity, -Infinity], near = 0, far = 0;
for (const [i, j] of tiles) {
  grid = [Math.min(grid[0], i * TILE), Math.min(grid[1], j * TILE), Math.max(grid[2], (i + 1) * TILE), Math.max(grid[3], (j + 1) * TILE)];
  const d = dist(i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE), off = [i * TILE, 0, j * TILE];
  if (d <= NEAR) {
    const fine = join(FINE, `${i}_${j}.sfm`);
    const list = existsSync(fine) ? readSfm(fine) : readSfm(join(R7, `data/ground/${i}_${j}.sfm`));
    const mk = join(R7, `data/markings/${i}_${j}.sfm`);
    if (!existsSync(fine) && existsSync(mk)) list.push(...readSfm(mk));
    const m = merge(`ground ${i}_${j} near`, list, off);
    if (m !== null) { part.instance(m); near++; }
  } else {
    const f = join(R7, `data/ground/${i}_${j}_far.sfm`);
    if (!existsSync(f)) continue;
    const m = merge(`ground ${i}_${j} far`, readSfm(f), off);
    if (m !== null) { part.instance(m); far++; }
  }
}
// what fine/build.py rebuilt in ring A, in world coordinates
if (existsSync(join(FINE, 'fine.sfm'))) {
  const f = readSfm(join(FINE, 'fine.sfm'));
  for (const m of f) { const k = merge(`ring A ${m.name}`, [m], [0, 0, 0]); if (k !== null) part.instance(k); }
}
// the land and the sea around the city, but not what lies wholly over its tiles
const land = readSfm(process.env.SF_GROUND_LAND ?? join(homedir(), 'scratch-ref/sf-drive/engine/cache/far_land_plain.sfm')).filter((m) => {
  const P = m.attrs.position.data;
  let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < P.length; i += 3) { x0 = Math.min(x0, P[i]); x1 = Math.max(x1, P[i]); z0 = Math.min(z0, P[i + 2]); z1 = Math.max(z1, P[i + 2]); }
  return !(x0 >= grid[0] && x1 <= grid[2] && z0 >= grid[1] && z1 <= grid[3]);
});
for (let k = 0; k < land.length; k += 64) { const m = merge(`far land ${k / 64}`, land.slice(k, k + 64), [0, 0, 0]); if (m !== null) part.instance(m); }
console.log(`near tiles ${near}, far tiles ${far}, far land pieces ${land.length}`);
part.done();
