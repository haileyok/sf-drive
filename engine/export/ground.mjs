/**
 * Part `ground` for any city tile (engine/CONTRACT.md, "The whole map"), in the `ground` surface program (engine/wgsl/surfaces/ground.wgsl)
 * with full-size scans laid at their real size in metres of the world (engine/export/ground_tex.py makes them, into $SF_GROUND_TEX).
 *
 *   SF_FINISH=plain SF_TILES="0,0 1,-3" node engine/export/ground.mjs     plain: the round's near tiles as they are, cut at the tile's border
 *                                                                          (engine/export/ground_plain.py, run from here) -> parts_plain/ground@i_j
 *   SF_TILE=0,-1 node engine/export/ground.mjs                             fine: what fine/build.py rebuilt and fine/split.py cut ($SF_GROUND_REGION)
 *                                                                          -> parts/ground@i_j; any tile alone: fine/tile.py <out> "i,j ..." first,
 *                                                                          then SF_GROUND_REGION=<out>
 *   SF_TILE=far node engine/export/ground.mjs                              everything beyond the map's tiles -> parts/ground@far
 *
 * A tile's part holds its ground, cut exactly at its border with a skirt 40 cm deep, its ground map (polish, oil, grime, hollows: fine/map.py)
 * and the heights for whoever walks: `ground.pak` (packed, fine/map.py write_pak) and, where fine/map.py made it, `ground.bin` as it was;
 * where a deck of LANDMARKS' plan runs over the tile, ground.pak has the street below it and `deck.pak` the deck's top (fine/decks.py), and where
 * one deck runs under another, `deck2.pak` the lower one.
 * SF_PARTS still says where parts go; plain ones go to parts_plain unless it does. SF_GROUND_PREPPED=1: ground_plain.py has run already.
 */
import { readFileSync, readdirSync, existsSync, copyFileSync, writeFileSync, linkSync } from 'node:fs';
import { join, basename } from 'node:path';
import { homedir } from 'node:os';
import { execFileSync } from 'node:child_process';
import { gunzipSync } from 'node:zlib';

const FINISH = process.env.SF_FINISH ?? 'fine';
if (FINISH !== 'fine' && FINISH !== 'plain') throw new Error(`SF_FINISH=${FINISH}: plain or fine`);
const LIST = (process.env.SF_TILES ?? process.env.SF_TILE ?? '').trim().split(/[\s;]+/).filter(Boolean);
if (!LIST.length) throw new Error('SF_TILE=i,j, SF_TILES="i,j i,j ..." or SF_TILE=far');
for (const t of LIST) if (t !== 'far' && !/^-?\d+,-?\d+$/.test(t)) throw new Error(`tile ${t}: i,j or far`);
if (FINISH === 'plain' && LIST.includes('far')) throw new Error('far has no finish: SF_TILE=far without SF_FINISH');
if (FINISH === 'plain' && !process.env.SF_PARTS) process.env.SF_PARTS = join(homedir(), 'scratch-ref/sf-drive/engine/parts_plain');
const { Part, ORIGIN } = await import('./part.mjs');

const TEX = process.env.SF_GROUND_TEX ?? join(homedir(), 'scratch-ref/sf-drive/engine/cache/ground_tex2048c');   // python engine/export/ground_tex.py <it> 2048 (c: the asphalts' stones calmed)
const TILE = 256;                              // the round's tiles: a, b covers 256 a .. 256 (a + 1)
const REGION = process.env.SF_GROUND_REGION ?? join(homedir(), 'scratch-ref/sf-drive/engine/cache/tiles_r6');   // fine/build.py and split.py
// (made by: fine/build.py <dir> --box 406,1711,1254,2559; fine/cutout.py <dir> fine/cutout_pyramid.json; fine/split.py <dir> -1,1,-1,1;
// tunnel.py on <dir>/rest/-2_0.sfm, frame 830,2135; fine/map.py <dir>/map/<i>_<j>.png <dir> --tile i,j --bin <dir>/map/<i>_<j>.bin for each of the nine;
// fine/floor.py <dir> <parts>/landmarks@1_-1 fine/cutout_pyramid.json: the plaza's floor in the bins)
const PLAIN = process.env.SF_GROUND_PLAIN ?? join(homedir(), 'scratch-ref/sf-drive/work/ground/plain');          // ground_plain.py's pieces
const PYTHON = process.env.SF_PYTHON ?? join(homedir(), 'scratch-ref/sf-drive/venv/bin/python');
const CITY0 = [702, 2007], CITY = 256;          // city tile (i, j) covers x 702 + 256 i .. + 256, z 2007 + 256 j .. + 256
const MAP = [-17, 5, -21, 1];                   // the map's tiles: i0, i1, j0, j1
const PAK = 'gzip of a header of 32 bytes (SFG1, u32 n, f32 cell, f32 x0, f32 z0 (scene: the tile\'s south-west corner), f32 base, f32 step, u32 0), then n * n u8 kinds '
  + '(0 other ground, 1 road, 2 kerb top, 3 walk, 4 water: the bay, lakes and ponds, where nobody stands, its shore where the land, a pier or a quay ends, 255 none: in a building), then the heights as n * n u16 steps q (height = base + step q) given as what a predictor leaves: '
  + 'd = q - p mod 2^16 as a signed number, p = left + below - below-left mod 2^16 (the first row from the left only, the first column from below only, the first cell from 0), '
  + 'zigzagged (z = 2 d for d >= 0, -2 d - 1 below); first all n * n low bytes of z, then all high bytes. Row k at z0 + (k + 0.5) cell from the south, column c at '
  + 'x0 + (c + 0.5) cell from the west. A cell of kind 255 holds the predicted height, which means nothing. Decoder: engine/src/groundpak.ts';
const DECKS = PAK.replace('(0 other ground, 1 road, 2 kerb top, 3 walk, 4 water: the bay, lakes and ponds, where nobody stands, its shore where the land, a pier or a quay ends, 255 none: in a building)', '(1 road: a freeway\'s deck, 3 walk: any other deck, 255 none: no deck)');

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

// our materials: kind in the ground program (0 plain, 1 asphalt, 2 walk, 3 paint, 4 kerb, 5 joint, 6 steel, 7 tar, 8 tactile, 9 gutter, 10 scored walk, 11 plain in fields,
// 12 units: slabs, brick, setts, pavers, 13 walk in fields),
// scan and the reflectance it should
// have on average, a second scan (and its reflectance) mixed in, a third (asphalt: the road's own 30 m scan; walk: stains), how much it strays at
// large, how much darker it gets when wet, `scale` how much larger than its own size the scan is laid; `plain` stays in the pbr family.
// `map`: it reads the tile's ground map (fine/map.py: tyre polish and oil on the road and the paint on it, grime at the kerb, the hollows
// puddles fill on road and walk, their joints among them), so it is the tile's own; the others are the same in every tile
const KINDS = {
  asphalt: { map: true, kind: 1, scan: 'asphalt_02c', refl: 0.10, b: ['clean_asphalt', 0.093], c: 'aerial_asphalt_01', vary: 0.12, soak: 0.3 },
  tar: { map: true, kind: 7, scan: 'asphalt_02c', refl: 0.10, b: ['clean_asphalt', 0.093], c: 'aerial_asphalt_01', vary: 0.12, soak: 0.3, ownUv: true },
  // patches: the road's own asphalt laid a little coarser (its stones don't run on across the cut), their age a tint (fine/mend.py); the
  // new ones of the calmer, finer scan, as rough as the road (a smoother one shines with the sky)
  patch: { map: true, kind: 1, scan: 'asphalt_02c', scale: 1.13, refl: 0.10, b: ['clean_asphalt', 0.093], c: 'aerial_asphalt_01', vary: 0.12, soak: 0.3 },
  patch_new: { map: true, kind: 1, scan: 'clean_asphalt', refl: 0.10, rough: 1.15, b: ['asphalt_02c', 0.10], c: 'aerial_asphalt_01', vary: 0.12, soak: 0.25 },
  walk: { map: true, kind: 2, scan: 'granular_concrete', refl: 0.30, tint: [0.98, 0.98, 1.0], b: ['gravel_concrete', 0.30], c: 'concrete_floor_02', vary: 0.07, soak: 0.45 },
  // the round's walks, not cut into slabs: the program scores them in squares of 3 ft along the block's side (their uv is the round's frame of it)
  scored: { map: true, kind: 10, scan: 'granular_concrete', refl: 0.30, tint: [0.98, 0.98, 1.0], b: ['gravel_concrete', 0.30], c: 'concrete_floor_02', vary: 0.07, soak: 0.45, ownUv: true },
  kerb: { map: true, kind: 4, scan: 'granular_concrete', refl: 0.33, b: ['gravel_concrete', 0.33], vary: 0.06, soak: 0.45 },
  kerb_a: { map: true, kind: 4, scan: 'granular_concrete', refl: 0.33, b: ['gravel_concrete', 0.33], vary: 0.06, soak: 0.45, ownUv: true, letters: true },
  // car parks and the yards that are mostly car park (fine/squares.py `lot asphalt`): the road's asphalt, more of it older and greyer; their
  // oil in the bays is in the ground map (fine/map.py, roadwear's `bays` strips), their paint fine/lots.py's
  lot_asphalt: { map: true, kind: 1, scan: 'asphalt_02c', refl: 0.105, b: ['clean_asphalt', 0.098], c: 'aerial_asphalt_01', vary: 0.16, soak: 0.3 },
  // a filling station's forecourt (fine/lots.py): poured concrete in fields of 16 ft, stained, spotted with drips
  forecourt: { map: true, kind: 13, scan: 'gravel_concrete', refl: 0.29, tint: [0.97, 0.97, 0.98], b: ['granular_concrete', 0.27], c: 'dirty_concrete', vary: 0.08, soak: 0.45, ownUv: true },
  // wheel stops at the bays' heads (fine/lots.py): precast concrete, a kerb's program (col: the paint of some, yellow)
  wheel_stop: { kind: 4, scan: 'granular_concrete', refl: 0.3, b: ['dirty_concrete', 0.26], vary: 0.1, soak: 0.45 },
  // lots and yards of concrete: in fields of slabs where the round's uv.y says so (their direction + 4 * their size), drawn by the program
  lot: { kind: 11, scan: 'dirty_concrete', refl: 0.22, b: ['concrete_floor_02', 0.2], vary: 0.1, soak: 0.4, ownUv: true },
  // the round's plain paths, yards, stairs and pitches: poured concrete (floor_pavement's tiles a hand wide made them a bathroom floor)
  paving: { kind: 0, scan: 'gravel_concrete', refl: 0.28, b: ['granular_concrete', 0.28], vary: 0.07, soak: 0.45 },
  brick: { kind: 0, scan: 'floor_pavement', refl: 0.18, tint: [1.0, 0.55, 0.42], vary: 0.08, soak: 0.4 },
  grass: { kind: 0, scan: 'Grass004', refl: 0.08, vary: 0.15, soak: 0.2 },               // (rough and colour: ground.wgsl ground_what)
  wild: { kind: 0, scan: 'Grass004', refl: 0.06, tint: [0.85, 0.9, 0.7], vary: 0.2, soak: 0.2 },
  dirt: { kind: 0, scan: 'park_dirt', refl: 0.12, vary: 0.12, soak: 0.45 },
  soil: { kind: 0, scan: 'park_dirt', refl: 0.08, tint: [0.9, 0.85, 0.8], vary: 0.1, soak: 0.45 },
  joint: { map: true, kind: 5, scan: 'dirty_concrete', refl: 0.14, vary: 0.1, soak: 0.4 },
  rock: { kind: 0, scan: 'granular_concrete', refl: 0.20, vary: 0.1, soak: 0.3 },
  concrete: { kind: 0, scan: 'concrete_wall_008', refl: 0.35, b: ['dirty_concrete', 0.3], vary: 0.08, soak: 0.4 },
  collar: { kind: 0, scan: 'dirty_concrete', refl: 0.2, b: ['concrete_floor_02', 0.18], vary: 0.1, soak: 0.4 },
  paver: { map: true, kind: 0, scan: 'concrete_floor_02', refl: 0.22, tint: [1.0, 0.52, 0.40], b: ['dirty_concrete', 0.2], vary: 0.05, soak: 0.5 },
  flag: { map: true, kind: 0, scan: 'granular_concrete', refl: 0.30, tint: [0.96, 0.96, 0.98], b: ['gravel_concrete', 0.3], vary: 0.04, soak: 0.25 },
  pothole: { map: true, kind: 0, scan: 'dirty_concrete', refl: 0.2, b: ['gravel_concrete', 0.18], vary: 0.12, soak: 0.45 },
  gutter: { map: true, kind: 9, scan: 'dirty_concrete', refl: 0.25, b: ['concrete_floor_02', 0.22], vary: 0.08, soak: 0.4, ownUv: true },
  tactile: { kind: 8, scan: 'granular_concrete', refl: 0.3, color: [0.60, 0.36, 0.025], rough: 0.58, soak: 0.08, ownUv: true },
  // the bay and the ponds: their own program (wgsl/surfaces/water.wgsl): waves by the wind, colour by how near the shore is (the ground map's b
  // on water), foam at the shore; p: wind (0: by the hour), the waves' way (east), colour deep, colour by the shore, foam, 0, map, fetch
  water: { family: 'water', map: true, p: [0, 1.65, 0.014, 0.024, 0.022, 0.045, 0.055, 0.04, 0.8, 0, 0, 1] },
  pond: { family: 'water', map: true, p: [0, 1.65, 0.012, 0.02, 0.012, 0.035, 0.04, 0.025, 0.25, 0, 0, 0.15] },
  terrain: { kind: 0, scan: 'park_dirt', refl: 0.10, tint: [0.8, 0.9, 0.6], vary: 0.15, soak: 0.3 },
  // the freeways' decks: the ground map is of the streets below them, so their asphalt and lane lines (fine/decklines.py) read none
  deck_asphalt: { kind: 1, scan: 'asphalt_02c', refl: 0.10, b: ['clean_asphalt', 0.093], c: 'aerial_asphalt_01', vary: 0.12, soak: 0.3 },
  deck_paint_white: { kind: 3, paint: [0.65, 0.65, 0.63], rough: 0.5 },
  deck_paint_yellow: { kind: 3, paint: [0.62, 0.45, 0.08], rough: 0.5 },
  paint_white: { map: true, kind: 3, paint: [0.65, 0.65, 0.63], rough: 0.5 },
  paint_yellow: { map: true, kind: 3, paint: [0.62, 0.45, 0.08], rough: 0.5 },
  paint_red: { map: true, kind: 3, paint: [0.36, 0.034, 0.024], rough: 0.6 },              // the transit lanes' red (ground_paint: it wears less)
  paint_green: { map: true, kind: 3, paint: [0.08, 0.30, 0.10], rough: 0.5 },
  paint_blue: { map: true, kind: 3, paint: [0.03, 0.09, 0.33], rough: 0.5 },              // the places for wheelchairs in the car parks
  // squares, paths, play, beds (fine/squares.py): units the program lays (kind 12: uv.x the pattern, uv.y direction + 4 * variant, ground_units),
  // concrete in fields with the walk's look (kind 13, ground_fields), the rest scans as they are
  granite: { kind: 12, scan: 'granular_concrete', refl: 0.34, tint: [0.95, 0.965, 1.0], b: ['gravel_concrete', 0.32], vary: 0.05, soak: 0.3, ownUv: true },
  brick_pavers: { kind: 12, scan: 'granular_concrete', refl: 0.17, tint: [1.0, 0.42, 0.27], vary: 0.06, soak: 0.45, ownUv: true },
  setts: { kind: 12, scan: 'granular_concrete', refl: 0.22, tint: [0.96, 0.96, 0.98], b: ['gravel_concrete', 0.2], vary: 0.08, soak: 0.35, ownUv: true },
  lid: { kind: 12, scan: 'concrete_floor_02', refl: 0.26, b: ['granular_concrete', 0.26], vary: 0.08, soak: 0.4, ownUv: true },
  pavers: { kind: 12, scan: 'granular_concrete', refl: 0.27, tint: [0.98, 0.96, 0.93], b: ['gravel_concrete', 0.26], vary: 0.05, soak: 0.45, ownUv: true },
  path_concrete: { kind: 13, scan: 'gravel_concrete', refl: 0.32, tint: [0.9, 0.93, 0.98], b: ['granular_concrete', 0.3], vary: 0.07, soak: 0.45, ownUv: true },
  aggregate: { kind: 13, scan: 'granular_concrete', refl: 0.25, tint: [1.0, 0.98, 0.95], b: ['gravel_concrete', 0.25], vary: 0.06, soak: 0.45, ownUv: true },
  path_asphalt: { kind: 1, scan: 'asphalt_02c', refl: 0.115, b: ['clean_asphalt', 0.105], c: 'aerial_asphalt_01', vary: 0.14, soak: 0.3 },
  dg: { kind: 0, scan: 'gravelly_sand', refl: 0.24, tint: [0.97, 0.93, 0.86], b: ['park_dirt', 0.18], vary: 0.08, soak: 0.45 },
  rubber: { kind: 0, scan: 'granular_concrete', refl: 0.09, tint: [1.0, 0.42, 0.3], vary: 0.12, soak: 0.2, rough: 1.0 },
  sand: { kind: 0, scan: 'gravelly_sand', refl: 0.3, tint: [1.0, 0.97, 0.9], vary: 0.1, soak: 0.5 },
  mulch: { kind: 0, scan: 'wood_chips', refl: 0.07, vary: 0.15, soak: 0.5 },
  ivy: { kind: 0, scan: 'Grass004', refl: 0.045, tint: [0.6, 0.8, 0.5], b: ['park_dirt', 0.05], vary: 0.2, soak: 0.2 },
  gravel: { kind: 0, scan: 'gravel_floor_02', refl: 0.3, rough: 1.8, vary: 0.08, soak: 0.35 },
  weeds: { kind: 0, scan: 'park_dirt', refl: 0.1, b: ['Grass004', 0.07], vary: 0.15, soak: 0.4 },
  // where a lawn meets paving: a concrete mow strip, a granite kerb, an edge of weathering steel
  edge_concrete: { kind: 4, scan: 'granular_concrete', refl: 0.33, b: ['gravel_concrete', 0.33], vary: 0.06, soak: 0.45 },
  edge_stone: { kind: 4, scan: 'granular_concrete', refl: 0.3, tint: [0.95, 0.965, 1.0], b: ['gravel_concrete', 0.3], vary: 0.05, soak: 0.3 },
  edge_steel: { kind: 6, scan: 'rusty_metal_02', refl: 0.2, tint: [0.75, 0.5, 0.38], metal: 0, rough: 0.9 },
  // raised pavement markers (fine/markers.py): plastic housings, their faces the reflectors
  marker_white: { plain: [0.7, 0.7, 0.68], rough: 0.3 },
  marker_yellow: { plain: [0.72, 0.5, 0.05], rough: 0.3 },
  marker_blue: { plain: [0.02, 0.08, 0.4], rough: 0.3 },
  steel: { kind: 6, scan: 'rusty_metal_02', refl: 0.3, metal: 1 },
  stair: { kind: 2, scan: 'granular_concrete', refl: 0.3, tint: [0.97, 0.97, 0.99], b: ['gravel_concrete', 0.3], c: 'concrete_floor_02', vary: 0.08, soak: 0.45 },
  // the handrails of public stairs: galvanised pipe, its zinc grey (col, the steel program's paint) worn to the steel on top where hands go
  rail_galv: { kind: 6, scan: 'rusty_metal_02', refl: 0.3, metal: 1, rough: 0.9, vary: 0.5, col: [150, 153, 152, 230] },
  kerb_steel: { kind: 6, scan: 'rusty_metal_02', refl: 0.25, metal: 1, rough: 0.9, vary: 0.6 },
};
const BY_NAME = {
  road: 'asphalt', parking: 'asphalt', sidewalk: 'scored', median: 'scored', ramp: 'walk', curb: 'kerb', kerb: 'kerb_a', tactile: 'tactile',
  brick: 'brick', path: 'paving', pitch: 'paving', grass: 'grass', meadow: 'grass', ivy: 'wild', weeds: 'wild', dirt: 'dirt', mulch: 'dirt',
  rock: 'rock', retaining: 'concrete', parapet: 'concrete', column: 'concrete', deck: 'concrete', girder: 'concrete', seawall: 'concrete',
  water: 'water', pond: 'pond', paint_white: 'paint_white', paint_yellow: 'paint_yellow', paint_red: 'paint_red', paint_green: 'paint_green',
  rail: 'steel', stairs_rail: 'rail_galv', well_rail: 'steel', terrain: 'terrain', sea: 'water', 'deck road': 'deck_asphalt',
  slab: 'walk', 'slab side': 'walk', joint: 'joint', 'bed soil': 'soil', 'bed side': 'walk', tar: 'tar', seam: 'tar', patch: 'patch', 'patch new': 'patch_new', domes: 'tactile', 'kerb steel': 'kerb_steel', 'box floor': 'joint', collar: 'collar', gutter: 'gutter', pothole: 'pothole', 'pothole wall': 'asphalt', 'pothole fill': 'patch', 'pothole stones': 'asphalt', plate: 'tactile', 'plate bed': 'joint', 'plate bed side': 'joint',
  paver: 'paver', 'paver joint': 'joint', flag: 'flag', 'flag joint': 'joint', step: 'walk', 'step riser': 'walk', 'step side': 'walk',
  bed: 'soil',
  'plaza granite': 'granite', 'plaza brick': 'brick_pavers', 'plaza setts': 'setts', 'plaza lid': 'lid', 'path concrete': 'path_concrete', 'path aggregate': 'aggregate',
  'path asphalt': 'path_asphalt', 'path dg': 'dg', 'path earth': 'dirt', 'path pavers': 'pavers', 'path brick': 'brick_pavers', 'path setts': 'setts',
  'path granite': 'granite', 'path mulch': 'mulch', 'path rubber': 'rubber', 'play rubber': 'rubber', 'play sand': 'sand', 'yard mulch': 'mulch',
  'yard ivy': 'ivy', 'yard gravel': 'gravel', 'yard weeds': 'weeds', 'edge concrete': 'edge_concrete', 'edge stone': 'edge_stone', 'edge steel': 'edge_steel',
  'lot asphalt': 'lot_asphalt', forecourt: 'forecourt', 'wheel stop': 'wheel_stop',
};
const BY_MATERIAL = { lot: 'lot', path: 'paving', grass: 'grass', dirt: 'dirt', structure: 'concrete', asphalt: 'asphalt', sidewalk: 'walk', water: 'water', backdrop: 'terrain' };
// the round's public stairs: their flights poured as the walks are (worn, stained, gum on the treads), their landings and the rest by material
const STAIRS = { ...BY_MATERIAL, structure: 'stair' };
// (paint goes by its material: roadwear's parking bays are `bays` of paint_white and paint_yellow; lots, yards and stairs by theirs)
const kindOf = (m) => m.bank ? 'wild' : (m.material.startsWith('marker_') ? m.material : m.material.startsWith('paint_') ? (m.name === 'deck lines' ? `deck_${m.material}` : m.material)
  : m.name === 'stairs' ? STAIRS[m.material] : m.name === 'lot' || m.name === 'yard' ? BY_MATERIAL[m.material] : BY_NAME[m.name] ?? BY_MATERIAL[m.material]) ?? 'concrete';

/** Nobody pours concrete on a bank: what of a lot or yard is steeper than STEEP (metres a metre, by its corners' normals) is wild ground, dry
 *  grass on the hills (surfaces/ground.wgsl). -> the mesh, or its flat and its steep part with only their own corners */
const STEEP = 0.3;
function banks(m) {
  const N = m.attrs.normal?.data, ns = m.attrs.normal?.size ?? 0; if (!N || !['lot', 'dirt'].includes(BY_MATERIAL[m.material]) || !['lot', 'yard'].includes(m.name)) return [m];
  const nq = N instanceof Float32Array ? 1 : 127, up = Math.cos(Math.atan(STEEP)), is = [[], []];
  for (let t = 0; t < m.index.length; t += 3) { let y = 0; for (let c = 0; c < 3; c++) { const o = m.index[t + c] * ns, l = Math.hypot(N[o], N[o + 1], N[o + 2]) || 1; y += N[o + 1] / l; } is[y / 3 < up && y > 0.6 ? 1 : 0].push(m.index[t], m.index[t + 1], m.index[t + 2]); }
  if (!is[1].length) return [m];
  return is.map((l, bank) => {
    const to = new Map(), from = []; const index = Uint32Array.from(l, (v) => { let n = to.get(v); if (n === undefined) { to.set(v, (n = from.length)); from.push(v); } return n; });
    const attrs = Object.fromEntries(Object.entries(m.attrs).filter(([k]) => !bank || (k !== 'uv' && k !== 'color')).map(([k, a]) => { const data = new a.data.constructor(from.length * a.size); from.forEach((v, i) => { for (let c = 0; c < a.size; c++) data[i * a.size + c] = a.data[v * a.size + c]; }); return [k, { ...a, data }]; }));
    return { ...m, index, verts: from.length, attrs, ...(bank ? { bank: true } : {}) };
  }).filter((q) => q.index.length);
}

/** col.a of a mesh that brings none, by kind (a missing col reads as white with a = 1): a walk some dirt, a kerb no paint, paint little wear. */
const NO_COL_A = { 2: 64, 3: 26, 4: 0, 10: 64 };

/** A new part with all our materials. map: the ground map's picture or '' (its tile `cell` goes into the code in p[10]); letters: the
 *  kerbs' stencils or ''. Returns the part and how to put sfm meshes into it. */
function begin(name, map, cell, letters) {
  const part = new Part(name);
  // the scans are the same files in every tile: linked, not copied (they are some 160 MB; a tile's own part is a few)
  const copy = part.picture.bind(part);
  part.picture = (file, as = basename(file)) => {
    if (!file.startsWith(TEX)) return copy(file, as);
    const key = `${file}>${as}`;
    if (!part.known.has(key)) {
      try { linkSync(file, join(part.dir, 'tex', as)); } catch { copyFileSync(file, join(part.dir, 'tex', as)); }
      part.known.set(key, `tex/${as}`);
    }
    return part.known.get(key);
  };
  const matId = {};
  const extra = new Map();
  /** The number in the part's textures of a scan's colour (its detail is the next number). */
  const scanTex = (sn) => {
    if (!extra.has(sn)) {
      const sc = scans[sn], k = part.texture(part.picture(join(TEX, sc.color)), 'color');
      part.texture(part.picture(join(TEX, sc.detail)), 'detail');
      extra.set(sn, k);
    }
    return extra.get(sn);
  };
  // the part's list of textures is the same in every tile (the scans that are mixed in, in one order; the fine finish adds the kerbs' stencils,
  // which are the same in every tile too), so that a material which doesn't read the ground map is the same in every tile and the city keeps it
  // once (tools/world.ts knows a material by its numbers, its pictures and its part's list)
  for (const d of Object.values(KINDS)) { if (d.b) scanTex(d.b[0]); if (d.c) scanTex(d.c); }
  // the stencils on the kerbs (fine/stencils.py): a square picture, 1.44 m across, 16 rows of 9 cm
  const lettersTex = letters ? part.texture(part.picture(letters), 'linear') : -1;
  // the ground map: the material's own picture (`height`) in those that read it (KINDS' `map`), and in p[10] which tile it covers:
  // 512 ((i + 64) 128 + j + 64), 0 for ring A's
  const mapPic = map ? part.picture(map, 'ground_map.png') : '';
  const mapCode = !map ? -1 : cell ? 512 * ((cell[0] + 64) * 128 + cell[1] + 64) : 0;
  /** The material of kind k, made the first time a mesh wants it (a tile brings only those it uses). */
  const matOf = (k) => {
    if (matId[k] !== undefined) return matId[k];
    const d = KINDS[k];
    if (d.plain) return (matId[k] = part.material({ name: k, base: d.plain, rough: d.rough, metal: d.metal ?? 0 }));
    if (d.family) {
      const reads = d.map && mapCode >= 0, p = [...d.p];
      p[10] = reads ? mapCode : -1;
      return (matId[k] = part.material({ name: k, family: d.family, base: [1, 1, 1], rough: 1, metal: 0, ...(reads ? { height: mapPic } : {}), p }));
    }
    const own = d.paint ? KINDS.asphalt : d, s = scans[own.scan], reads = d.map && mapCode >= 0;
    const p = [d.kind, s.metres * (own.scale ?? 1), own.refl / s.mean, -1, 1, 1, -1, 1, 1, own.vary ?? 0, reads ? mapCode : -1, d.paint ? 0.1 : own.soak ?? 0.3];
    if (own.b) { const b = scans[own.b[0]]; p[3] = scanTex(own.b[0]); p[4] = b.metres; p[5] = own.b[1] / b.mean; }
    if (own.c) { const c = scans[own.c]; p[6] = scanTex(own.c); p[7] = c.metres; p[8] = c.mean; }
    if (d.letters && lettersTex >= 0) { p[6] = lettersTex; p[7] = 1.44; p[8] = 0.09; }
    return (matId[k] = part.material({
      name: k, family: 'ground', color: part.picture(join(TEX, s.color)), detail: part.picture(join(TEX, s.detail)), ...(reads ? { height: mapPic } : {}),
      base: d.paint ?? d.color ?? d.tint ?? [1, 1, 1], rough: d.rough ?? 1, metal: d.metal ?? 0, bump: 1, p: p.map((v) => +v.toFixed(5)),
    }));
  };

  /** what lies flat or stands no higher than a kerb */
  const LOW = new Set(['kerb', 'kerb steel', 'joint', 'slab', 'slab side', 'gutter', 'gutter lip', 'curb', 'sidewalk', 'median', 'paint_white', 'paint_yellow']);
  /** One mesh of many sfm meshes: positions moved by `off` and then by -ORIGIN, normals unpacked, uv from the place, a material per triangle. */
  function merge(mname, list, off) {
    let nv = 0, nt = 0;
    for (const m of list) { nv += m.verts; nt += m.index.length / 3; }
    if (!nt) return null;
    let gone = 0;
    const pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3), uv = new Float32Array(nv * 2), idx = new Uint32Array(nt * 3), mats = new Uint16Array(nt);
    const hasCol = list.some((m) => m.attrs.color || KINDS[kindOf(m)].col || NO_COL_A[KINDS[kindOf(m)].kind] !== undefined), col = hasCol ? new Uint8Array(nv * 4).fill(255) : undefined;
    const xw = list.some((m) => m.attrs.word) ? new Uint32Array(nv) : undefined;           // the vertex word (kerbs: what is stencilled there)
    let v0 = 0, t0 = 0;
    for (const m of list) {
      const k = kindOf(m), id = matOf(k), s = 1;               // uv in metres: the ground program lays each scan at its size
      if (col && m.attrs.color) { const C = m.attrs.color.data, cs = m.attrs.color.size; for (let i = 0; i < m.verts; i++) for (let c = 0; c < 4; c++) col[(v0 + i) * 4 + c] = c < cs ? C[i * cs + c] : 255; }
      else if (col && KINDS[k].col) for (let i = 0; i < m.verts; i++) for (let c = 0; c < 4; c++) col[(v0 + i) * 4 + c] = KINDS[k].col[c];
      else if (col && NO_COL_A[KINDS[k].kind] !== undefined) for (let i = 0; i < m.verts; i++) col[(v0 + i) * 4 + 3] = NO_COL_A[KINDS[k].kind];
      if (xw && m.attrs.word) { const X = m.attrs.word.data; for (let i = 0; i < m.verts; i++) xw[v0 + i] = Math.round(X[i]); }
      const P = m.attrs.position.data, N = m.attrs.normal?.data, ns = m.attrs.normal?.size ?? 0, nq = N instanceof Float32Array ? 1 : 127;
      for (let i = 0; i < m.verts; i++) {
        const x = P[i * 3] + off[0] - ORIGIN[0], y = P[i * 3 + 1] + off[1] - ORIGIN[1], z = P[i * 3 + 2] + off[2] - ORIGIN[2];
        let a = 0, b = 1, c = 0;
        if (N) { a = N[i * ns] / nq; b = N[i * ns + 1] / nq; c = N[i * ns + 2] / nq; const l = Math.hypot(a, b, c) || 1; a /= l; b /= l; c /= l; }
        const o = (v0 + i) * 3;
        pos[o] = x; pos[o + 1] = y; pos[o + 2] = z;
        nrm[o] = a; nrm[o + 1] = b; nrm[o + 2] = c;
        const u = (v0 + i) * 2;
        if (KINDS[k].ownUv) { uv[u] = m.attrs.uv ? m.attrs.uv.data[i * 2] : 0; uv[u + 1] = m.attrs.uv ? m.attrs.uv.data[i * 2 + 1] : 0; }   // (none: no joints)
        else if (Math.abs(b) >= 0.6) { uv[u] = x / s; uv[u + 1] = -z / s; }
        else if (Math.abs(a) > Math.abs(c)) { uv[u] = z / s; uv[u + 1] = -y / s; }
        else { uv[u] = x / s; uv[u + 1] = -y / s; }
      }
      // Where a street runs under another one the lines of its kerbs and joints jump from the one to the other: a red curtain hung across Geary under Fillmore, one of 35 m by
      // the freeway at 18th Street. No kerb, slab or joint is a wall: what stands up steeper and taller than LOW does not get in
      const low = LOW.has(m.name) ? 1.2 : 0;
      for (let j = 0; j < m.index.length; j += 3) {
        const a = m.index[j] + v0, b = m.index[j + 1] + v0, c = m.index[j + 2] + v0;
        if (low) {
          const y0 = Math.min(pos[a * 3 + 1], pos[b * 3 + 1], pos[c * 3 + 1]), y1 = Math.max(pos[a * 3 + 1], pos[b * 3 + 1], pos[c * 3 + 1]);
          if (y1 - y0 > low && y1 - y0 > 0.9 * Math.max(Math.hypot(pos[a * 3] - pos[b * 3], pos[a * 3 + 2] - pos[b * 3 + 2]), Math.hypot(pos[a * 3] - pos[c * 3], pos[a * 3 + 2] - pos[c * 3 + 2]))) { gone++; continue; }
        }
        idx[t0 * 3] = a; idx[t0 * 3 + 1] = b; idx[t0 * 3 + 2] = c; mats[t0] = id; t0++;
      }
      v0 += m.verts;
    }
    if (gone) { console.log(`${mname}: ${gone} triangles of curtains left out`); if (!t0) return null; }
    return part.mesh({ name: mname, pos, nrm, uv, col, idx: idx.subarray(0, t0 * 3), mats: mats.subarray(0, t0), ...(xw ? { x: xw } : {}) });
  }

  /** One mesh per name of a list of sfm meshes (in the scene's frame, as split.py and ground_plain.py write them). */
  function byName(prefix, list) {
    const by = new Map();
    for (const m of list.flatMap(banks)) { if (!by.has(m.name)) by.set(m.name, []); by.get(m.name).push(m); }
    let n = 0;
    for (const [nm, ms] of [...by].sort((p, q) => (p[0] < q[0] ? -1 : 1))) { const k = merge(`${prefix} ${nm}`, ms, ORIGIN); if (k !== null) { part.instance(k); n++; } }
    return n;
  }
  return { part, merge, byName };
}

/** One city tile: what split.py (fine) or ground_plain.py (plain) cut out for it, its map and its heights for whoever walks. */
function tilePart(ci, cj) {
  const t0 = Date.now();
  const src = FINISH === 'plain' ? PLAIN : REGION, f = join(src, 'tile', `${ci}_${cj}.sfm`);
  if (!existsSync(f)) {
    if (FINISH === 'plain') { console.log(`tile ${ci}, ${cj}: no ground, no part`); return; }
    throw new Error(`${f}: run fine/split.py first`);
  }
  const map = join(src, 'map', `${ci}_${cj}.png`);
  if (!existsSync(map)) throw new Error(`${map}: ${FINISH === 'plain' ? 'ground_plain.py' : 'fine/map.py --tile'} first`);
  const letters = FINISH === 'fine' && existsSync(join(src, 'kerb_letters.png')) ? join(src, 'kerb_letters.png') : '';
  const { part, byName } = begin(`ground@${ci}_${cj}`, map, [ci, cj], letters);
  const n = byName(`ground ${ci}_${cj}`, readSfm(f));
  const x0 = CITY0[0] + CITY * ci, z0 = CITY0[1] + CITY * cj;
  const pak = join(src, 'map', `${ci}_${cj}.pak`), bin = join(src, 'map', `${ci}_${cj}.bin`);
  if (existsSync(pak)) {
    copyFileSync(pak, join(part.dir, 'ground.pak'));
    part.json.ground = { file: 'ground.pak', x0, z0, sceneX0: x0 - ORIGIN[0], sceneZ0: z0 - ORIGIN[2], step: 0.25, n: 1024, layout: PAK };
    // water: whether any cell is the bay's, a lake's or a pond's (kind 4), and how much of the tile
    const kinds = gunzipSync(readFileSync(pak)).subarray(32, 32 + 1024 * 1024);
    let wet = 0;
    for (const k of kinds) if (k === 4) wet++;
    part.json.water = wet > 0;
    if (wet) part.json.ground.water = Math.round(wet / kinds.length * 1e4) / 1e4;
  }
  // the decks' tops (fine/decks.py), where a deck runs over the tile: ground.pak has the street below them
  const deck = join(src, 'map', `${ci}_${cj}.deck.pak`);
  if (existsSync(deck)) {
    copyFileSync(deck, join(part.dir, 'deck.pak'));
    part.json.deck = { file: 'deck.pak', x0, z0, sceneX0: x0 - ORIGIN[0], sceneZ0: z0 - ORIGIN[2], step: 0.25, n: 1024, layout: DECKS };
  }
  // where one deck runs under another (a freeway's branch under the next, more than 2 m lower): the lower one, deck.pak having the upper
  const deck2 = join(src, 'map', `${ci}_${cj}.deck2.pak`);
  if (existsSync(deck) && existsSync(deck2)) {
    copyFileSync(deck2, join(part.dir, 'deck2.pak'));
    part.json.deck2 = { file: 'deck2.pak', x0, z0, sceneX0: x0 - ORIGIN[0], sceneZ0: z0 - ORIGIN[2], step: 0.25, n: 1024, layout: DECKS + '; only where a deck runs under the one in deck.pak (255 elsewhere)' };
  }
  if (existsSync(bin)) {
    copyFileSync(bin, join(part.dir, 'ground.bin'));
    const raw = {
      file: 'ground.bin', x0, z0, sceneX0: x0 - ORIGIN[0], sceneZ0: z0 - ORIGIN[2], step: 0.25, n: 1024,
      layout: 'n * n f32 heights (world y of the highest flat ground in the middle of each cell, bridges\' decks and walls\' tops left out, NaN where none: buildings), row k at z0 + (k + 0.5) step, '
        + 'column c at x0 + (c + 0.5) step; then n * n u8 kinds in the same order: 0 other ground, 1 road, 2 kerb top, 3 walk, 4 water, 255 none',
    };
    if (part.json.ground) part.json.groundRaw = raw; else part.json.ground = raw;
  }
  // what the others need from the ground (fine/build.py's places.json), of this tile: wells and lids by their middle, kerbs' feet by the
  // stations in the tile (one more at each end, so that the pieces of a line meet), flights and walks that reach into it. A tile built
  // alone (fine/tile.py) has its own in places/i_j.json; a region built whole has one for all
  const own = join(src, 'places', `${ci}_${cj}.json`), pl = existsSync(own) ? own : join(src, 'places.json');
  if (FINISH === 'fine' && existsSync(pl)) {
    const P = JSON.parse(readFileSync(pl, 'utf8'));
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
      flights: P.flights.filter((fl) => reaches(fl.ring)), paving: P.paving.filter((fl) => reaches(fl.ring)),
      kinds: { paint: 'kerb paint: 0 bare, 1 red, 2 yellow, 3 white, 4 green, 5 blue', lid_where: 'road, walk or other' },
    };
    writeFileSync(join(part.dir, 'places.json'), JSON.stringify(mine));
    part.json.places = { file: 'places.json', wells: mine.wells.length, lids: mine.lids.length, kerbs: kerbs.length, flights: mine.flights.length, paving: mine.paving.length };
  }
  part.json.finish = FINISH;
  part.done();
  console.log(`tile ${ci}, ${cj} (${FINISH}): ${n} meshes${part.json.ground ? `, ${part.json.ground.file}` : ''}${part.json.places ? `, places (${JSON.stringify(part.json.places)})` : ''}; ${((Date.now() - t0) / 1000).toFixed(1)} s`);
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

/** Beyond the map's tiles: the round's near tiles where they reach past them (ground_plain.py --rest: north of z 2519 and east of x 2238),
 *  the far tiles north of the round (engine/export/north), the land and the sea round it all with the map and those cut out. */
function farPart() {
  const { part, merge } = begin('ground@far', '', null, '');
  const MAPBOX = [CITY0[0] + CITY * MAP[0], CITY0[1] + CITY * MAP[2], CITY0[0] + CITY * (MAP[1] + 1), CITY0[1] + CITY * (MAP[3] + 1)];
  const rest = join(PLAIN, 'rest');
  if (!process.env.SF_GROUND_PREPPED) execFileSync(PYTHON, [join(import.meta.dirname, 'ground_plain.py'), PLAIN, '--rest'], { stdio: 'inherit' });
  const info = JSON.parse(readFileSync(join(rest, 'rest.json'), 'utf8')), round = info.round;
  let near = 0, far = 0;
  for (const [ci, cj] of info.cells) {
    const m = merge(`ground rest ${ci}_${cj}`, readSfm(join(rest, `${ci}_${cj}.sfm`)), ORIGIN);
    if (m !== null) { part.instance(m); near++; }
  }
  const NORTH = process.env.SF_GROUND_NORTH ?? join(homedir(), 'scratch-ref/sf-drive/engine/north/data/ground');
  const north = [];
  for (const f of existsSync(NORTH) ? readdirSync(NORTH).sort() : []) {
    const g = /^(-?\d+)_(-?\d+)_far\.sfm$/.exec(f);
    if (!g) continue;
    const r = [+g[1] * TILE, +g[2] * TILE, (+g[1] + 1) * TILE, (+g[2] + 1) * TILE];
    if (r[0] >= round[0] && r[2] <= round[2] && r[1] >= round[1] && r[3] <= round[3]) continue;     // the round's own tiles win
    const m = merge(`ground ${g[1]}_${g[2]} far`, readSfm(join(NORTH, f)), [r[0], 0, r[1]]);
    if (m !== null) { part.instance(m); far++; north.push(r); }
  }
  // the land and the sea: not under the map, nor the round's strips beyond it, nor the north tiles (in one if they make a rectangle)
  const nb = north.reduce((b, r) => [Math.min(b[0], r[0]), Math.min(b[1], r[1]), Math.max(b[2], r[2]), Math.max(b[3], r[3])], [Infinity, Infinity, -Infinity, -Infinity]);
  const holes = [MAPBOX, [MAPBOX[2], round[1], round[2], round[3]], [round[0], MAPBOX[3], MAPBOX[2], round[3]],
    ...(north.length && north.length * TILE * TILE === (nb[2] - nb[0]) * (nb[3] - nb[1]) ? [nb] : north)].filter((r) => r[2] > r[0] && r[3] > r[1]);
  const land = readSfm(process.env.SF_GROUND_LAND ?? join(homedir(), 'scratch-ref/sf-drive/engine/cache/far_land_plain.sfm'))
    .map((m) => holes.reduce((a, r) => cutOut(a, r), m)).filter((m) => m.index.length);
  for (let k = 0; k < land.length; k += 64) { const m = merge(`far land ${k / 64}`, land.slice(k, k + 64), [0, 0, 0]); if (m !== null) part.instance(m); }
  console.log(`far: ${near} cells of the round beyond the map, ${far} far tiles north, ${land.length} pieces of land and sea`);
  part.done();
}

// plain: the pieces of all tiles first (one python, for its start is slow), then a part for each
const tiles = LIST.filter((t) => t !== 'far').map((t) => t.split(',').map(Number));
if (FINISH === 'plain' && tiles.length && !process.env.SF_GROUND_PREPPED) execFileSync(PYTHON, [join(import.meta.dirname, 'ground_plain.py'), PLAIN, tiles.map((t) => t.join(',')).join(' ')], { stdio: 'inherit' });
for (const [ci, cj] of tiles) tilePart(ci, cj);
if (LIST.includes('far')) farPart();
