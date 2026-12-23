/**
 * Part `ground`: the round7 tiles, ring A rebuilt at its finest by fine/build.py, all in the `ground` surface program (engine/wgsl/surfaces/ground.wgsl)
 * with full-size scans laid at their real size in metres of the world.
 *   ring A and B (tiles within 120 m of the block): the near tiles and their markings (paint, rails), in ring A fine/build.py's tiles and fine.sfm
 *   ring C and D: the far tiles (where engine/export/tunnel.py mended one, its copy), north of the city's tiles those of engine/export/north
 *   ($SF_GROUND_NORTH); beyond them the land and sea of far_land.sfm
 * Pictures come from engine/export/ground_tex.py (run it first, into $SF_GROUND_TEX), far_land unfolded by ground_land.py (into $SF_GROUND_LAND),
 * the ground map of ring A from fine/map.py (into the fine folder).
 *
 * The city in tiles of 256 m (CONTRACT.md, "Tiles of the city"), from a region that fine/build.py rebuilt and fine/split.py cut
 * ($SF_GROUND_REGION): SF_TILE=i,j makes part `ground@i_j`, only what lies in that tile, its ground map (fine/map.py --tile, in map/i_j.png
 * of the region) and the heights for whoever walks (map/i_j.bin, as `ground.bin`); SF_TILE=far makes `ground@far`, everything beyond the
 * region's tiles: the region's rest by cell, the round's tiles round it, north, far land.
 *
 *   node engine/export/ground.mjs
 *   SF_TILE=0,-1 node engine/export/ground.mjs
 */
import { readFileSync, readdirSync, existsSync, copyFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { Part, ORIGIN } from './part.mjs';

const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
const TEX = process.env.SF_GROUND_TEX ?? join(homedir(), 'scratch-ref/sf-drive/engine/cache/ground_tex2048c');   // python engine/export/ground_tex.py <it> 2048 (c: the asphalts' stones calmed)
const TILE = 256;
const BLOCK = [700, 2010, 960, 2260];          // x0, z0, x1, z1
const NEAR = 120;                              // m from the block: near tiles up to here
const FINE = process.env.SF_GROUND_FINE ?? join(homedir(), 'scratch-ref/sf-drive/engine/cache/fine');   // ring A rebuilt by fine/build.py
const PATCH = process.env.SF_GROUND_PATCH ?? join(homedir(), 'scratch-ref/sf-drive/engine/cache/patch');  // far tiles mended for the engine (tunnel.py)
const REGION = process.env.SF_GROUND_REGION ?? join(homedir(), 'scratch-ref/sf-drive/engine/cache/tiles_r6');   // fine/build.py and split.py
// (made by: fine/build.py <dir> --box 406,1711,1254,2559; fine/cutout.py <dir> fine/cutout_pyramid.json; fine/split.py <dir> -1,1,-1,1;
// tunnel.py on <dir>/rest/-2_0.sfm, frame 830,2135; fine/map.py <dir>/map/<i>_<j>.png <dir> --tile i,j --bin <dir>/map/<i>_<j>.bin for each of the nine;
// fine/floor.py <dir> <parts>/landmarks@1_-1 fine/cutout_pyramid.json: the plaza's floor in the bins)
const MODE = process.env.SF_TILE;               // unset: ring A as it was; 'i,j': the city's tile i, j; 'far': all beyond the region's tiles
const CELL = MODE && MODE !== 'far' ? MODE.split(',').map(Number) : null;
if (CELL && (CELL.length !== 2 || !CELL.every(Number.isInteger))) throw new Error(`SF_TILE=${MODE}: i,j or far`);
const CITY0 = [702, 2007], CITY = 256;          // city tile (i, j) covers x 702 + 256 i .. + 256, z 2007 + 256 j .. + 256
const SRC = MODE ? REGION : FINE;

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

// our materials: kind in the ground program (0 plain, 1 asphalt, 2 walk, 3 paint, 4 kerb, 5 joint, 6 steel, 7 tar, 8 tactile, 9 gutter), scan and the reflectance it should
// have on average, a second scan (and its reflectance) mixed in, a third (asphalt: the road's own 30 m scan; walk: stains), how much it strays at
// large, how much darker it gets when wet, `scale` how much larger than its own size the scan is laid; `plain` stays in the pbr family
const KINDS = {
  asphalt: { kind: 1, scan: 'asphalt_02c', refl: 0.10, b: ['clean_asphalt', 0.093], c: 'aerial_asphalt_01', vary: 0.12, soak: 0.3 },
  tar: { kind: 7, scan: 'asphalt_02c', refl: 0.10, b: ['clean_asphalt', 0.093], c: 'aerial_asphalt_01', vary: 0.12, soak: 0.3, ownUv: true },
  // patches: the road's own asphalt laid a little coarser (its stones don't run on across the cut), their age a tint (fine/mend.py); the
  // new ones of the calmer, finer scan, as rough as the road (a smoother one shines with the sky)
  patch: { kind: 1, scan: 'asphalt_02c', scale: 1.13, refl: 0.10, b: ['clean_asphalt', 0.093], c: 'aerial_asphalt_01', vary: 0.12, soak: 0.3 },
  patch_new: { kind: 1, scan: 'clean_asphalt', refl: 0.10, rough: 1.15, b: ['asphalt_02c', 0.10], c: 'aerial_asphalt_01', vary: 0.12, soak: 0.25 },
  walk: { kind: 2, scan: 'granular_concrete', refl: 0.30, tint: [0.98, 0.98, 1.0], b: ['gravel_concrete', 0.30], c: 'concrete_floor_02', vary: 0.07, soak: 0.45 },
  kerb: { kind: 4, scan: 'granular_concrete', refl: 0.33, b: ['gravel_concrete', 0.33], vary: 0.06, soak: 0.45 },
  kerb_a: { kind: 4, scan: 'granular_concrete', refl: 0.33, b: ['gravel_concrete', 0.33], vary: 0.06, soak: 0.45, ownUv: true, letters: true },
  lot: { kind: 0, scan: 'dirty_concrete', refl: 0.22, b: ['concrete_floor_02', 0.2], vary: 0.1, soak: 0.4 },
  paving: { kind: 0, scan: 'floor_pavement', refl: 0.28, vary: 0.06, soak: 0.4 },
  brick: { kind: 0, scan: 'floor_pavement', refl: 0.18, tint: [1.0, 0.55, 0.42], vary: 0.08, soak: 0.4 },
  grass: { kind: 0, scan: 'Grass004', refl: 0.08, vary: 0.15, soak: 0.2 },
  wild: { kind: 0, scan: 'Grass004', refl: 0.06, tint: [0.85, 0.9, 0.7], vary: 0.2, soak: 0.2 },
  dirt: { kind: 0, scan: 'park_dirt', refl: 0.12, vary: 0.12, soak: 0.45 },
  soil: { kind: 0, scan: 'park_dirt', refl: 0.08, tint: [0.9, 0.85, 0.8], vary: 0.1, soak: 0.45 },
  joint: { kind: 5, scan: 'dirty_concrete', refl: 0.14, vary: 0.1, soak: 0.4 },
  rock: { kind: 0, scan: 'granular_concrete', refl: 0.20, vary: 0.1, soak: 0.3 },
  concrete: { kind: 0, scan: 'concrete_wall_008', refl: 0.35, b: ['dirty_concrete', 0.3], vary: 0.08, soak: 0.4 },
  collar: { kind: 0, scan: 'dirty_concrete', refl: 0.2, b: ['concrete_floor_02', 0.18], vary: 0.1, soak: 0.4 },
  paver: { kind: 0, scan: 'concrete_floor_02', refl: 0.22, tint: [1.0, 0.52, 0.40], b: ['dirty_concrete', 0.2], vary: 0.05, soak: 0.5 },
  flag: { kind: 0, scan: 'granular_concrete', refl: 0.30, tint: [0.96, 0.96, 0.98], b: ['gravel_concrete', 0.3], vary: 0.04, soak: 0.25 },
  pothole: { kind: 0, scan: 'dirty_concrete', refl: 0.2, b: ['gravel_concrete', 0.18], vary: 0.12, soak: 0.45 },
  gutter: { kind: 9, scan: 'dirty_concrete', refl: 0.25, b: ['concrete_floor_02', 0.22], vary: 0.08, soak: 0.4, ownUv: true },
  tactile: { kind: 8, scan: 'granular_concrete', refl: 0.3, color: [0.60, 0.36, 0.025], rough: 0.58, soak: 0.08, ownUv: true },
  water: { plain: [0.02, 0.025, 0.025], rough: 0.05 },
  terrain: { kind: 0, scan: 'park_dirt', refl: 0.10, tint: [0.8, 0.9, 0.6], vary: 0.15, soak: 0.3 },
  paint_white: { kind: 3, paint: [0.65, 0.65, 0.63], rough: 0.5 },
  paint_yellow: { kind: 3, paint: [0.62, 0.45, 0.08], rough: 0.5 },
  paint_red: { kind: 3, paint: [0.45, 0.06, 0.05], rough: 0.5 },
  paint_green: { kind: 3, paint: [0.08, 0.30, 0.10], rough: 0.5 },
  steel: { kind: 6, scan: 'rusty_metal_02', refl: 0.3, metal: 1 },
  kerb_steel: { kind: 6, scan: 'rusty_metal_02', refl: 0.25, metal: 1, rough: 0.9, vary: 0.6 },
};
const BY_NAME = {
  road: 'asphalt', parking: 'asphalt', sidewalk: 'walk', median: 'walk', ramp: 'walk', curb: 'kerb', kerb: 'kerb_a', tactile: 'tactile',
  brick: 'brick', path: 'paving', pitch: 'paving', grass: 'grass', meadow: 'grass', ivy: 'wild', weeds: 'wild', dirt: 'dirt', mulch: 'dirt',
  rock: 'rock', retaining: 'concrete', parapet: 'concrete', column: 'concrete', deck: 'concrete', girder: 'concrete', seawall: 'concrete',
  water: 'water', pond: 'water', paint_white: 'paint_white', paint_yellow: 'paint_yellow', paint_red: 'paint_red', paint_green: 'paint_green',
  rail: 'steel', stairs_rail: 'steel', well_rail: 'steel', terrain: 'terrain', sea: 'water',
  slab: 'walk', 'slab side': 'walk', joint: 'joint', 'bed soil': 'soil', 'bed side': 'walk', tar: 'tar', seam: 'tar', patch: 'patch', 'patch new': 'patch_new', domes: 'tactile', 'kerb steel': 'kerb_steel', 'box floor': 'joint', collar: 'collar', gutter: 'gutter', pothole: 'pothole', 'pothole wall': 'asphalt', 'pothole fill': 'patch', 'pothole stones': 'asphalt', plate: 'tactile', 'plate bed': 'joint', 'plate bed side': 'joint',
  paver: 'paver', 'paver joint': 'joint', flag: 'flag', 'flag joint': 'joint', step: 'walk', 'step riser': 'walk', 'step side': 'walk',
};
const BY_MATERIAL = { lot: 'lot', path: 'paving', grass: 'grass', dirt: 'dirt', structure: 'concrete', asphalt: 'asphalt', sidewalk: 'walk', water: 'water', backdrop: 'terrain' };
const kindOf = (m) => (m.name === 'lot' || m.name === 'yard' || m.name === 'stairs' ? BY_MATERIAL[m.material] : BY_NAME[m.name] ?? BY_MATERIAL[m.material]) ?? 'concrete';

const part = new Part(MODE ? `ground@${CELL ? CELL.join('_') : 'far'}` : 'ground');
const matId = {};
const extra = new Map();
/** The number in the part's textures of a scan's colour (its detail is the next number). */
function scanTex(name) {
  if (!extra.has(name)) {
    const sc = scans[name], k = part.texture(part.picture(join(TEX, sc.color)), 'color');
    part.texture(part.picture(join(TEX, sc.detail)), 'detail');
    extra.set(name, k);
  }
  return extra.get(name);
}
// the ground map: ring A's, or the tile's. A tile's says in p[10] which tile it covers: its number in the textures + 512 ((i + 64) 128 + j + 64)
const MAP = CELL ? join(REGION, 'map', `${CELL[0]}_${CELL[1]}.png`) : MODE ? '' : join(FINE, 'ground_map.png');
if (CELL && !existsSync(MAP)) throw new Error(`${MAP}: run fine/map.py --tile first`);
const mapTex = MAP && existsSync(MAP) ? part.texture(part.picture(MAP), 'linear') : -1;
const mapRef = mapTex < 0 ? -1 : CELL ? mapTex + 512 * ((CELL[0] + 64) * 128 + CELL[1] + 64) : mapTex;
// the stencils on the kerbs (fine/stencils.py): a square picture, 1.44 m across, 16 rows of 9 cm
const LETTERS = join(SRC, 'kerb_letters.png');
const lettersTex = existsSync(LETTERS) ? part.texture(part.picture(LETTERS), 'linear') : -1;
for (const [k, d] of Object.entries(KINDS)) {
  if (d.plain) { matId[k] = part.material({ name: k, base: d.plain, rough: d.rough, metal: d.metal ?? 0 }); continue; }
  const own = d.paint ? KINDS.asphalt : d, s = scans[own.scan];
  const p = [d.kind, s.metres * (own.scale ?? 1), own.refl / s.mean, -1, 1, 1, -1, 1, 1, own.vary ?? 0, mapRef, d.paint ? 0.1 : own.soak ?? 0.3];
  if (own.b) { const b = scans[own.b[0]]; p[3] = scanTex(own.b[0]); p[4] = b.metres; p[5] = own.b[1] / b.mean; }
  if (own.c) { const c = scans[own.c]; p[6] = scanTex(own.c); p[7] = c.metres; p[8] = c.mean; }
  if (d.letters && lettersTex >= 0) { p[6] = lettersTex; p[7] = 1.44; p[8] = 0.09; }
  matId[k] = part.material({
    name: k, family: 'ground', color: part.picture(join(TEX, s.color)), detail: part.picture(join(TEX, s.detail)),
    base: d.paint ?? d.color ?? d.tint ?? [1, 1, 1], rough: d.rough ?? 1, metal: d.metal ?? 0, bump: 1, p: p.map((v) => +v.toFixed(5)),
  });
}

/** col.a of a mesh that brings none, by kind (a missing col reads as white with a = 1): a walk some dirt, a kerb no paint, paint little wear. */
const NO_COL_A = { 2: 64, 3: 26, 4: 0 };

/** One mesh of many sfm meshes: positions moved by `off` and then by -ORIGIN, normals unpacked, uv from the place, a material per triangle. */
function merge(name, list, off) {
  let nv = 0, nt = 0;
  for (const m of list) { nv += m.verts; nt += m.index.length / 3; }
  if (!nt) return null;
  const pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3), uv = new Float32Array(nv * 2), idx = new Uint32Array(nt * 3), mats = new Uint16Array(nt);
  const hasCol = list.some((m) => m.attrs.color || NO_COL_A[KINDS[kindOf(m)].kind] !== undefined), col = hasCol ? new Uint8Array(nv * 4).fill(255) : undefined;
  const xw = list.some((m) => m.attrs.word) ? new Uint32Array(nv) : undefined;           // the vertex word (kerbs: what is stencilled there)
  let v0 = 0, t0 = 0;
  for (const m of list) {
    const k = kindOf(m), id = matId[k], s = 1;               // uv in metres: the ground program lays each scan at its size
    if (col && m.attrs.color) { const C = m.attrs.color.data, cs = m.attrs.color.size; for (let i = 0; i < m.verts; i++) for (let c = 0; c < 4; c++) col[(v0 + i) * 4 + c] = c < cs ? C[i * cs + c] : 255; }
    else if (col && NO_COL_A[KINDS[k].kind] !== undefined) for (let i = 0; i < m.verts; i++) col[(v0 + i) * 4 + 3] = NO_COL_A[KINDS[k].kind];
    if (xw && m.attrs.word) { const X = m.attrs.word.data; for (let i = 0; i < m.verts; i++) xw[v0 + i] = Math.round(X[i]); }
    const P = m.attrs.position.data, N = m.attrs.normal?.data, ns = m.attrs.normal?.size ?? 0;
    for (let i = 0; i < m.verts; i++) {
      const x = P[i * 3] + off[0] - ORIGIN[0], y = P[i * 3 + 1] + off[1] - ORIGIN[1], z = P[i * 3 + 2] + off[2] - ORIGIN[2];
      let a = 0, b = 1, c = 0;
      if (N) { a = N[i * ns] / 127; b = N[i * ns + 1] / 127; c = N[i * ns + 2] / 127; const l = Math.hypot(a, b, c) || 1; a /= l; b /= l; c /= l; }
      const o = (v0 + i) * 3;
      pos[o] = x; pos[o + 1] = y; pos[o + 2] = z;
      nrm[o] = a; nrm[o + 1] = b; nrm[o + 2] = c;
      const u = (v0 + i) * 2;
      if (KINDS[k].ownUv && m.attrs.uv) { uv[u] = m.attrs.uv.data[i * 2]; uv[u + 1] = m.attrs.uv.data[i * 2 + 1]; }
      else if (Math.abs(b) >= 0.6) { uv[u] = x / s; uv[u + 1] = -z / s; }
      else if (Math.abs(a) > Math.abs(c)) { uv[u] = z / s; uv[u + 1] = -y / s; }
      else { uv[u] = x / s; uv[u + 1] = -y / s; }
    }
    for (let j = 0; j < m.index.length; j++) idx[t0 * 3 + j] = m.index[j] + v0;
    mats.fill(id, t0, t0 + m.index.length / 3);
    v0 += m.verts; t0 += m.index.length / 3;
  }
  return part.mesh({ name, pos, nrm, uv, col, idx, mats, ...(xw ? { x: xw } : {}) });
}

/** One mesh per name of a list of sfm meshes (in the scene's frame, as split.py writes them). */
function byName(prefix, list) {
  const by = new Map();
  for (const m of list) { if (!by.has(m.name)) by.set(m.name, []); by.get(m.name).push(m); }
  let n = 0;
  for (const [name, ms] of [...by].sort((p, q) => (p[0] < q[0] ? -1 : 1))) { const k = merge(`${prefix} ${name}`, ms, ORIGIN); if (k !== null) { part.instance(k); n++; } }
  return n;
}

if (CELL) {
  // one city tile: what split.py cut out for it, and its heights for whoever walks
  const [ci, cj] = CELL, f = join(REGION, 'tile', `${ci}_${cj}.sfm`);
  if (!existsSync(f)) throw new Error(`${f}: run fine/split.py first`);
  const n = byName(`ground ${ci}_${cj}`, readSfm(f));
  const bin = join(REGION, 'map', `${ci}_${cj}.bin`);
  if (existsSync(bin)) {
    copyFileSync(bin, join(part.dir, 'ground.bin'));
    const x0 = CITY0[0] + CITY * ci, z0 = CITY0[1] + CITY * cj;
    part.json.ground = {
      file: 'ground.bin', x0, z0, sceneX0: x0 - ORIGIN[0], sceneZ0: z0 - ORIGIN[2], step: 0.25, n: 1024,
      layout: 'n * n f32 heights (world y of the highest flat ground in the middle of each cell, bridges\' decks and walls\' tops left out, NaN where none: buildings), row k at z0 + (k + 0.5) step, '
        + 'column c at x0 + (c + 0.5) step; then n * n u8 kinds in the same order: 0 other ground, 1 road, 2 kerb top, 3 walk, 255 none',
    };
  }
  // what the others need from the ground (fine/build.py's places.json), of this tile: wells and lids by their middle, kerbs' feet by the
  // stations in the tile (one more at each end, so that the pieces of a line meet), flights and walks that reach into it
  const pl = join(REGION, 'places.json');
  if (existsSync(pl)) {
    const P = JSON.parse(readFileSync(pl, 'utf8')), x0 = CITY0[0] + CITY * ci, z0 = CITY0[1] + CITY * cj;
    const inT = (x, z) => x >= x0 && x < x0 + CITY && z >= z0 && z < z0 + CITY;
    const kerbs = [];
    for (const k of P.kerbs) {
      const on = k.foot.map(([x, z]) => inT(x, z));
      for (let i = 0; i < on.length;) {
        if (!on[i]) { i++; continue; }
        let j = i; while (j + 1 < on.length && on[j + 1]) j++;
        const a = Math.max(0, i - 1), b = Math.min(on.length - 1, j + 1), s = (v) => v.slice(a, b + 1);
        kerbs.push({ foot: s(k.foot), y_foot: s(k.y_foot), y_top: s(k.y_top), paint: s(k.paint) });
        i = j + 1;
      }
    }
    const reaches = (ring) => Math.min(...ring.map((v) => v[0])) < x0 + CITY && Math.max(...ring.map((v) => v[0])) >= x0
      && Math.min(...ring.map((v) => v[1])) < z0 + CITY && Math.max(...ring.map((v) => v[1])) >= z0;
    const mine = {
      frame: P.frame, tile: [ci, cj], box: [x0, z0, x0 + CITY, z0 + CITY],
      wells: P.wells.filter((w) => inT(w.x, w.z)), lids: P.lids.filter((l) => inT(l.x, l.z)), kerbs,
      flights: P.flights.filter((f) => reaches(f.ring)), paving: P.paving.filter((f) => reaches(f.ring)),
      kinds: { paint: 'kerb paint: 0 bare, 1 red, 2 yellow, 3 white, 4 green, 5 blue', lid_where: 'road, walk or other' },
    };
    writeFileSync(join(part.dir, 'places.json'), JSON.stringify(mine));
    part.json.places = { file: 'places.json', wells: mine.wells.length, lids: mine.lids.length, kerbs: kerbs.length, flights: mine.flights.length, paving: mine.paving.length };
  }
  console.log(`tile ${ci}, ${cj}: ${n} meshes${existsSync(bin) ? ', ground.bin' : ''}${part.json.places ? `, places (${JSON.stringify(part.json.places)})` : ''}`);
  part.done();
  process.exit(0);
}

// the region's tiles (far): the round's tiles it rebuilt are left out, what of them lies beyond the city's tiles comes from split.py's rest
const reg = MODE === 'far' ? JSON.parse(readFileSync(join(REGION, 'rest', 'tiles.json'), 'utf8')) : null;
const taken = new Set((reg?.tiles ?? []).map(([i, j]) => `${i}_${j}`));
const AREA = reg ? [CITY0[0] + CITY * reg.cells[0], CITY0[1] + CITY * reg.cells[2], CITY0[0] + CITY * (reg.cells[1] + 1), CITY0[1] + CITY * (reg.cells[3] + 1)] : BLOCK;
const dist = (x0, z0, x1, z1) => Math.hypot(Math.max(AREA[0] - x1, 0, x0 - AREA[2]), Math.max(AREA[1] - z1, 0, z0 - AREA[3]));
const tiles = readdirSync(join(R7, 'data/ground')).filter((f) => /^-?\d+_-?\d+\.sfm$/.test(f)).map((f) => f.slice(0, -4).split('_').map(Number));
let grid = [Infinity, Infinity, -Infinity, -Infinity], near = 0, far = 0;
for (const [ci, cj] of reg?.rest ?? []) {
  const m = merge(`ground rest ${ci}_${cj}`, readSfm(join(REGION, 'rest', `${ci}_${cj}.sfm`)), ORIGIN);
  if (m !== null) { part.instance(m); near++; }
}
for (const [i, j] of tiles) {
  grid = [Math.min(grid[0], i * TILE), Math.min(grid[1], j * TILE), Math.max(grid[2], (i + 1) * TILE), Math.max(grid[3], (j + 1) * TILE)];
  if (taken.has(`${i}_${j}`)) continue;
  const d = dist(i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE), off = [i * TILE, 0, j * TILE];
  if (d <= NEAR) {
    const fine = MODE ? '' : join(FINE, `${i}_${j}.sfm`);
    const list = existsSync(fine) ? readSfm(fine) : readSfm(join(R7, `data/ground/${i}_${j}.sfm`));
    const mk = join(R7, `data/markings/${i}_${j}.sfm`);
    if (!existsSync(fine) && existsSync(mk)) list.push(...readSfm(mk));
    const m = merge(`ground ${i}_${j} near`, list, off);
    if (m !== null) { part.instance(m); near++; }
  } else {
    const patched = join(PATCH, `${i}_${j}_far.sfm`), f = existsSync(patched) ? patched : join(R7, `data/ground/${i}_${j}_far.sfm`);
    if (!existsSync(f)) continue;
    const m = merge(`ground ${i}_${j} far`, readSfm(f), off);
    if (m !== null) { part.instance(m); far++; }
  }
}
// north of the city's tiles (z 2560 on: Telegraph Hill, Washington Square, North Beach down to the wharves) ring C and D from the same pipeline
// run on a core of its own (engine/export/north): far tiles like the others, cut out of far_land below
const NORTH = process.env.SF_GROUND_NORTH ?? join(homedir(), 'scratch-ref/sf-drive/engine/north/data/ground');
const north = [];
for (const f of existsSync(NORTH) ? readdirSync(NORTH).sort() : []) {
  const g = /^(-?\d+)_(-?\d+)_far\.sfm$/.exec(f);
  if (!g) continue;
  const r = [+g[1] * TILE, +g[2] * TILE, (+g[1] + 1) * TILE, (+g[2] + 1) * TILE];
  if (r[0] >= grid[0] && r[2] <= grid[2] && r[1] >= grid[1] && r[3] <= grid[3]) continue;     // the city's own tiles win
  const m = merge(`ground ${g[1]}_${g[2]} far`, readSfm(join(NORTH, f)), [r[0], 0, r[1]]);
  if (m !== null) { part.instance(m); far++; north.push(r); }
}

/** A mesh of far_land with the rectangle r = [x0, z0, x1, z1] cut out: triangles across its edge clipped to the four pieces round it, and from
 *  the cut a skirt `skirt` m down, as the land there may stand higher than the tiles' edge (at x 0 by 0.75 m). */
function cutOut(m, r, skirt = 3) {
  const P = m.attrs.position.data, N = m.attrs.normal.data, ns = m.attrs.normal.size, I = m.index;
  let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < P.length; i += 3) { x0 = Math.min(x0, P[i]); x1 = Math.max(x1, P[i]); z0 = Math.min(z0, P[i + 2]); z1 = Math.max(z1, P[i + 2]); }
  if (x1 <= r[0] || x0 >= r[2] || z1 <= r[1] || z0 >= r[3]) return m;
  const V = [], T = [];                                     // the mesh's own corners first, then those the cut makes
  for (let i = 0; i < m.verts; i++) V.push(P[i * 3], P[i * 3 + 1], P[i * 3 + 2], N[i * ns], N[i * ns + 1], N[i * ns + 2]);
  const put = (v) => { V.push(...v); return V.length / 6 - 1; };
  const clip = (poly, axis, at, keep) => {                  // keep: +1 the side >= at, -1 the side <= at; v = [x, y, z, nx, ny, nz]
    const out = [];
    for (let k = 0; k < poly.length; k++) {
      const a = poly[k], b = poly[(k + 1) % poly.length], da = keep * (a[axis] - at), db = keep * (b[axis] - at);
      if (da >= 0) out.push(a);
      if ((da > 0 && db < 0) || (da < 0 && db > 0)) { const t = da / (da - db); out.push(a.map((v, c) => v + (b[c] - v) * t)); }
    }
    return out;
  };
  for (let t = 0; t < I.length; t += 3) {
    const tri = [0, 1, 2].map((c) => { const i = I[t + c]; return [P[i * 3], P[i * 3 + 1], P[i * 3 + 2], N[i * ns], N[i * ns + 1], N[i * ns + 2]]; });
    const xs = tri.map((v) => v[0]), zs = tri.map((v) => v[2]);
    const out = Math.max(...xs) <= r[0] || Math.min(...xs) >= r[2] || Math.max(...zs) <= r[1] || Math.min(...zs) >= r[3];
    const inside = Math.min(...xs) >= r[0] && Math.max(...xs) <= r[2] && Math.min(...zs) >= r[1] && Math.max(...zs) <= r[3];
    if (inside) continue;
    if (out) { T.push(I[t], I[t + 1], I[t + 2]); continue; }
    const pieces = [
      clip(tri, 0, r[0], -1),
      clip(tri, 0, r[2], 1),
      clip(clip(clip(tri, 0, r[0], 1), 0, r[2], -1), 2, r[1], -1),
      clip(clip(clip(tri, 0, r[0], 1), 0, r[2], -1), 2, r[3], 1),
    ];
    for (const q of pieces) {
      if (q.length < 3) continue;
      const ids = q.map(put);
      for (let k = 1; k + 1 < ids.length; k++) {
        const a = q[0], b = q[k], c = q[k + 1];
        if (Math.abs((b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0])) < 1e-6) continue;
        T.push(ids[0], ids[k], ids[k + 1]);
      }
      const on = (v, w) => (Math.abs(v[0] - r[0]) < 1e-4 && Math.abs(w[0] - r[0]) < 1e-4) || (Math.abs(v[0] - r[2]) < 1e-4 && Math.abs(w[0] - r[2]) < 1e-4)
        ? Math.min(v[2], w[2]) >= r[1] - 1e-4 && Math.max(v[2], w[2]) <= r[3] + 1e-4
        : ((Math.abs(v[2] - r[1]) < 1e-4 && Math.abs(w[2] - r[1]) < 1e-4) || (Math.abs(v[2] - r[3]) < 1e-4 && Math.abs(w[2] - r[3]) < 1e-4))
          && Math.min(v[0], w[0]) >= r[0] - 1e-4 && Math.max(v[0], w[0]) <= r[2] + 1e-4;
      for (let k = 0; k < q.length; k++) {
        const a = q[k], b = q[(k + 1) % q.length];
        if (Math.hypot(b[0] - a[0], b[2] - a[2]) < 1e-3 || !on(a, b)) continue;
        const ia = ids[k], ib = ids[(k + 1) % q.length], ja = put([a[0], a[1] - skirt, a[2], ...a.slice(3)]), jb = put([b[0], b[1] - skirt, b[2], ...b.slice(3)]);
        T.push(ia, ja, ib, ib, ja, jb);                       // (the engine draws both sides)
      }
    }
  }
  const nv = V.length / 6, pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3);
  for (let i = 0; i < nv; i++) for (let c = 0; c < 3; c++) { pos[i * 3 + c] = V[i * 6 + c]; nrm[i * 3 + c] = V[i * 6 + 3 + c]; }
  return { name: m.name, material: m.material, verts: nv, index: new Uint32Array(T), attrs: { position: { data: pos, size: 3 }, normal: { data: nrm, size: 3 } } };
}

// what fine/build.py rebuilt in ring A, in world coordinates
if (!MODE && existsSync(join(FINE, 'fine.sfm'))) {
  const f = readSfm(join(FINE, 'fine.sfm'));
  for (const m of f) { const k = merge(`ring A ${m.name}`, [m], [0, 0, 0]); if (k !== null) part.instance(k); }
}
// the land and the sea around the city, but not what lies wholly over its tiles, and with the north tiles cut out (in one if they make a rectangle)
const nb = north.reduce((b, r) => [Math.min(b[0], r[0]), Math.min(b[1], r[1]), Math.max(b[2], r[2]), Math.max(b[3], r[3])], [Infinity, Infinity, -Infinity, -Infinity]);
const holes = north.length && north.length * TILE * TILE === (nb[2] - nb[0]) * (nb[3] - nb[1]) ? [nb] : north;
const land = readSfm(process.env.SF_GROUND_LAND ?? join(homedir(), 'scratch-ref/sf-drive/engine/cache/far_land_plain.sfm')).filter((m) => {
  const P = m.attrs.position.data;
  let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < P.length; i += 3) { x0 = Math.min(x0, P[i]); x1 = Math.max(x1, P[i]); z0 = Math.min(z0, P[i + 2]); z1 = Math.max(z1, P[i + 2]); }
  return !(x0 >= grid[0] && x1 <= grid[2] && z0 >= grid[1] && z1 <= grid[3]);
}).map((m) => holes.reduce((a, r) => cutOut(a, r), m)).filter((m) => m.index.length);
for (let k = 0; k < land.length; k += 64) { const m = merge(`far land ${k / 64}`, land.slice(k, k + 64), [0, 0, 0]); if (m !== null) part.instance(m); }
console.log(`near tiles ${near}, far tiles ${far} (${north.length} of them north), far land pieces ${land.length}`);
part.done();
