#!/usr/bin/env node
/**
 * What she (engine/src/her.ts) and the coupe (engine/src/drive.ts) stand on and bump into, for one tile of the city (CONTRACT.md, "The whole map"):
 * part walk@i_j, one file walk.bin, made for any tile alone and in any order from the parts the build draws there (each kind fine where it has
 * part.json, else plain, else none; a missing kind is no error).
 *   heights  the drawn ground every 0.5 m over the tile, its borders included: 513 x 513 samples, the first and last rows and columns on the borders
 *            (scene x0 = 256 i - 128, z0 = 256 j - 128). A sample's height is that of the tile it lies in (one on a border lies in the tile east or
 *            north of it), as engine/export/props_ground.mjs reads it there: between the four 25 cm cells round it that are of the kind of the one
 *            east and north of it (parts ground@i_j, ground.bin or ground.pak); where that tile has no ground part, the round's 2 m heights (road level). So two
 *            neighbours have the same heights on their common border. Inside houses there is none, but for 3 rings of samples round what there is,
 *            which take the mean of their known neighbours, so that a foot or a wheel by a wall still finds the ground.
 *   kinds    of the 25 cm cell east and north of each sample: 0 other, 1 road, 2 kerb top, 3 walk, 4 water, 255 none; 0 where the heights are the round's
 *            (the page makes walls of the water: engine/src/where_tiles.ts waterBoxes())
 *   solid    the collision map (engine/src/solid.ts reads it; SOL2 as engine/export/solid_file.mjs writes it), the rules of engine/export/coupe_solid.mjs:
 *            houses as their outlines (the round's buildings that part houses@i_j draws), landmarks as the hulls of their feet (landmarks@i_j, else
 *            the pieces of part landmarks whose hull's middle lies in the tile); what stands as a circle or a box from items@i_j, props@i_j and
 *            trees@i_j. Heavy things (poles, trees, parked cars, planters, news boxes, benches) from what of each mesh lies between 0.15 and 1.25 m
 *            above its foot; light ones (café tables and chairs, boards, crates, bikes, wheelie bins) from what of each lies below 1.6 m, if it stands
 *            on the ground and is between 0.12 and 3 m across. A thing belongs to the tile of its part and may hang over the border. Left out: what
 *            stands inside a house (this tile's or a neighbour's), what new stands before a door (but the street's own furniture), and what cuts off
 *            ground that one reaches with the outlines alone (the walk check below).
 * The walk check, on the tile's 25 cm cells (none where the heights are the round's): a cell is shut where a shape comes within BODY of its middle
 * and stands between 0.1 and 1.6 m above the ground there (her.ts asks that band). Ground reached with the outlines alone (a flood from every open
 * walk cell) must stay reached with the things added: a bit that they cut off from the rest (at least LEAST m2, or any bit before a door; a bit at
 * the tile's border may be reached from beyond it) is opened again by taking out what stands between it and the rest, light things first, then the
 * smallest.
 *
 * walk.bin, little-endian: u32 length of the head, the head (JSON, padded with spaces to a multiple of 4), then the blocks it names, each on a
 * 4-byte boundary, `at: { name: [offset from the file's start, bytes] }`:
 *   head     { tile: [i, j], finish, x0, z0, step: 0.5, n: 513, base, scale, solidAt: [256 i, 256 j], heights: "ground" | "round", sources: { kind: "fine" | "plain" | null
 *              (landmarks: "whole" where they come from part landmarks) },
 *              at: { heights, kinds, solid (null: nothing to bump into) }, counts }
 *   heights  n * n u16, row k at z0 + k step, column c at x0 + c step: (y - base) / scale (scale 0.001, 1 mm, unless the tile's ground rises more
 *            than 65 m), 65535 where there is no ground; each stored as its difference (mod 65536) from the plane through the one to its left, the one
 *            below and the one below left (the first row from the one to its left, the first column from the one below): engine/src/solid.ts unpack()
 *   kinds    n * n u8, same order
 *   solid    SOL2, its positions measured from solidAt (the tile's middle), so 2 cm steps on every tile
 *
 *   SF_TILE=0,0 node engine/export/walk_tile.mjs
 *   SF_TILES="0,0 1,-1" SF_FINISH=plain SF_WALK_OUT=<folder> node engine/export/walk_tile.mjs
 *   SF_TILES="0,0 1,-1" SF_CROWD_ONLY=1 node engine/export/walk_tile.mjs     (only walk@i_j/crowd.bin anew)
 * A tile over a tunnel gets `ways` in its head: the tunnel's bores from engine/export/tunnels.json.
 * SF_PARTS (fine parts), SF_PARTS_PLAIN (plain ones), SF_WALK_OUT (where walk@i_j goes: else the fine or plain parts as SF_FINISH says), SF_ROUND,
 * SF_HOUSES_WORK (the shops' doors). Scene coordinates (world minus ORIGIN) unless said otherwise.
 */
import { readFileSync, writeFileSync, existsSync, openSync, readSync, closeSync, mkdirSync, readdirSync, renameSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { gzipSync, gunzipSync } from 'node:zlib';
import { PARTS, ORIGIN } from './part.mjs';
import { encode, round, stepOf } from './solid_file.mjs';
import { BODY, LEAST, DOOR } from './coupe_walk.mjs';
import { crowdTile } from './crowd_tile.mjs';

const PLAIN = process.env.SF_PARTS_PLAIN ?? join(homedir(), 'scratch-ref/sf-drive/engine/parts_plain');
const FINISH = process.env.SF_FINISH || 'fine';
if (FINISH !== 'fine' && FINISH !== 'plain') throw new Error(`SF_FINISH=${FINISH}: fine or plain`);
const OUT = process.env.SF_WALK_OUT ?? (FINISH === 'fine' ? PARTS : PLAIN);
const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
const HOUSES = process.env.SF_HOUSES_WORK ?? join(homedir(), 'scratch-ref/sf-drive/work/houses');

const TILE = 256, STEP = 0.5, N = 513;
const WAYS = JSON.parse(readFileSync(new URL('./tunnels.json', import.meta.url), 'utf8'));
/** world corner (west, south) of tile (0, 0) */
const CITY0 = [ORIGIN[0] - TILE / 2, ORIGIN[2] - TILE / 2];
/** samples beyond each border that are made too, so that the rings grown into houses come out the same on both sides of it */
const PAD = 3, GROW = 3;
/** cells of the collision map (m); how far beyond the tile the neighbours' outlines and doors count for the checks (m) */
const CELL = 8, MARGIN = 8;
/** the round's heights at sea level: a tile without a ground part whose heights are all within this of 0 is open water */
const SEA = 0.01;
const KINDS = ['ground', 'houses', 'items', 'props', 'trees', 'landmarks'];

// ---------------------------------------------------------------- the rules of what stands (as engine/export/coupe_solid.mjs has them)

/** the band of a thing's height that counts, above its foot; what is wider than this is not one thing (merged, or a mistake) */
const BAND = [0.15, 1.25], WIDEST = 9;
/** what does not stop a car */
const SOFT = /grass|weed|flower|leaves|leaf|litter|paper|sticker|flyer|tape|hose|cable|wire|ivy|vine|moss|puddle|stain|shadow|marking|chalk|graffiti|poster|blade|sign_face/i;
/**
 * Part items' kinds that a car goes through or never meets, by their group in blender/items/recipes*.py: what grows (but a little tree's trunk stops it), what hangs on a
 * wall, a window or a roof, what stands inside a shop, what lies flat, what is light enough to be knocked aside, and animals.
 */
const LIGHT = new Set(['skyline', 'paint', 'flowers', 'greens', 'plants', 'bush', 'scrub', 'nature', 'tree_bed', 'weeds', 'wild', 'paper', 'litter', 'sky', 'wires', 'bird', 'window',
  'window_sill', 'shop_window', 'cafe_inside', 'shelf', 'counter', 'shop goods', 'over the street', 'wall_high', 'wall_door', 'wall_shop', 'wall_climb', 'roof', 'aerial', 'awning',
  'lamp', 'washing', 'balcony', 'office_lobby', 'kitchen', 'electronics', 'books', 'records', 'children', 'household', 'home', 'garage_top', 'sidewalk_flat', 'paving', 'yarn',
  'tiny', 'sign', 'shop_fascia', 'shop front', 'clothes', 'barber', 'bars', 'laundry', 'stall', 'store']);
const ANIMAL = /^(dog|cat|coyote|raccoon|squirrel|skunk|sea_lion|pelican|cormorant|small_birds|gulls|crows|owl_decoy|ducks|pigeons|geese|heron|parrots)$/;
/** and what a car knocks over without slowing: boards, cones, café chairs and tables, crates, wheelie bins */
const KNOCKED = /^(sandwich_board|traffic_cone|cafe_chair|cafe_table|folding_chair|wood_chair|bar_stool|chair_stack|milk_crate|produce_crate|bin_black|bin_blue|bin_green|bin_fallen|bucket|flex_posts|crowd_barrier|work_sign|kerb_chairs|easel_painting|picture_stack|moving_box|trash_bags|cardboard_bundle|lost_glove|feather_flag)$/;
/** Light things: her (engine/src/her.ts) stops at them, the coupe knocks them aside (engine/src/drive.ts). Each needs its foot within FOOT of the ground, to be higher
 *  than LOW and ACROSS wide at its widest; its shape is round what of it lies below HIGH above its foot (an umbrella's canopy, a sign or a crown overhead don't count). */
const FOOT = 0.25, LOW = 0.25, ACROSS = [0.12, 3], HIGH = 1.6;
const LIGHTWEIGHT = new RegExp('^(.*chair.*|.*stool.*|cafe_table|.*_table|bistro_set|patio_set|patio_sofa|sofa|sun_lounger|adirondack|bean_bag|mattress|sandwich_board|day_board|bed_sign|welcome_board|' +
  'magnet_board|message_board|balloon_sign|lawn_sign|slow_sign|site_sign|wet_floor|garden_flag|marker_flags|feather_flag|.*crates?|.*_box|.*boxes|bicycle|.*_bike|bike_.*|.*scooter|' +
  'traffic_cone|traffic_drum|flex_posts|crowd_barrier|barricade|work_sign|bucket|mop_bucket|bin_(black|blue|green|fallen)|record_bin|melon_bin|trash_bags|.*_bags?|.*sacks|' +
  'cardboard_bundle|news_bundles|parcels|suitcase|guitar_case|pet_carrier|picture_stack|easel_painting|stroller|.*_cart|hand_truck|roll_cage|folding_wagon|wheelbarrow|walker|' +
  'ride_on_car|scoot_car|robot_courier|bread_trays|water_jugs|watering_can|bottles|paint_tins|rain_boots|shoe_rack|broom|umbrella_stand|dumbbells|basket_stack|' +
  'terracotta_stack|luggage_stack|hifi_stack|flower_buckets|milk_can|snow_gear|garden_trug|garden_gnome|pinwheel|step_ladder|clothes_rail|floor_lantern|tote_rack|cap_spinner|' +
  'scarf_ladder|postcard_rack|souvenir_tins|dried_goods|trinket_bins|basin_stack|broom_barrel|toy_tiers|ball_net|magazine_rack|sock_rack|hat_stand|kiddie_ride|lucky_bamboo|' +
  'produce_tiers|fruit_stand|toy_share|play_ball|roller_skates|yoga_mats|cornhole|grocery_drop|door_delivery|log_stools)$');
/** heavy whatever their names say */
const FIXED = /^(news_box|phone_box|transformer_box|sand_box|signal_box|utility_box|fuse_box|mailbox|bike_rack|bikeshare|bike_stand|motorbike|moped|portable_toilet|church_board|.*cabinet)$/;
/** what stands on a café's table (light): nothing to bump into */
const ON_TABLES = /^(table_things|iced_drink|succulent_bowl)$/;
/** pots and planters are heavy, though some names of theirs read as plants */
const POT = /_pots?$|planter|barrel|trough/;
/** what grows: a shrub at least SHRUB high is light, lower ones she walks through (items' groups, and what recipes mark as grown) */
const PLANTS = new Set(['flowers', 'greens', 'plants', 'bush', 'scrub', 'nature', 'tree_bed', 'weeds', 'wild', 'park']), SHRUB = 0.9;
const GREEN = /grass|weed|flower|leaves|leaf|ivy|vine|moss/;
const itemLight = new Set(), itemPlant = new Set();
{
  const dir = new URL('../../blender/items/', import.meta.url).pathname;
  for (const f of ['recipes.py', ...(existsSync(dir) ? readdirSync(dir) : []).filter((f) => /^recipes_.*\.py$/.test(f))]) {
    if (!existsSync(join(dir, f))) continue;
    for (const line of readFileSync(join(dir, f), 'utf8').split('\n')) {
      const m = line.match(/@kind\("([a-z_0-9]+)",[^"]*"([a-z_ ]+)"/);
      if (!m) continue;
      if (LIGHT.has(m[2]) || ANIMAL.test(m[1]) || (/grown=True/.test(line) && !/tree|maple/.test(m[1]))) itemLight.add(m[1]);
      if (PLANTS.has(m[2]) || /grown=True/.test(line)) itemPlant.add(m[1]);
    }
  }
  for (const a of ['dog', 'cat', 'coyote', 'sandwich_board']) itemLight.add(a);
}

/**
 * What a mesh is: 'light', 'heavy' (from the band above its foot, else as light things are), 'shrub' (light if high enough), 'old' (heavy from the band, nothing
 * else: trees), or null (nothing to bump into).
 */
function sortOf(part, name) {
  const kind = name.replace(/^fine /, '').replace(/[.\s].*$/, '');
  if (part === 'trees') return SOFT.test(name) ? null : 'old';
  if (ON_TABLES.test(kind)) return null;
  if (FIXED.test(kind)) return 'heavy';
  if (LIGHTWEIGHT.test(kind)) return 'light';
  if (POT.test(kind)) return 'heavy';
  const plant = itemPlant.has(kind) || GREEN.test(kind);
  if (SOFT.test(name) || KNOCKED.test(kind) || (part === 'items' && itemLight.has(kind))) return ANIMAL.test(kind) ? null : plant ? 'shrub' : SOFT.test(name) ? null : 'light';
  return 'heavy';
}

/** Per mesh: its box between BAND above its foot (model y = 0) and its top, or null if it has none there. */
function bandBox(P) {
  let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9, lo = 1e9, top = -1e9;
  for (let v = 0; v < P.length; v += 3) {
    const y = P[v + 1];
    top = Math.max(top, y);
    if (y < BAND[0] || y > BAND[1]) continue;
    x0 = Math.min(x0, P[v]); x1 = Math.max(x1, P[v]); z0 = Math.min(z0, P[v + 2]); z1 = Math.max(z1, P[v + 2]); lo = Math.min(lo, y);
  }
  return x0 > x1 ? null : { x0, x1, z0, z1, lo, top };
}
/** Per mesh and scale (ay): its lowest and highest point, and the box (model x, z) of what lies from 4 cm to HIGH above its lowest point, corners and where its
 *  triangles' sides cross those heights (a pole's side from foot to top is one triangle). */
function lowBox(P, I, ay) {
  let low = 1e9, top = -1e9;
  for (let v = 1; v < P.length; v += 3) { low = Math.min(low, P[v]); top = Math.max(top, P[v]); }
  const base = low + 0.04 / ay, cut = low + HIGH / ay;
  let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9;
  const add = (x, z) => { if (x < x0) x0 = x; if (x > x1) x1 = x; if (z < z0) z0 = z; if (z > z1) z1 = z; };
  for (let v = 0; v < P.length; v += 3) if (P[v + 1] >= base && P[v + 1] <= cut) add(P[v], P[v + 2]);
  for (let t = 0; t < I.length; t += 3) for (let e = 0; e < 3; e++) {
    const a = I[t + e] * 3, b = I[t + ((e + 1) % 3)] * 3, ya = P[a + 1], yb = P[b + 1];
    if ((ya - cut) * (yb - cut) < 0) { const f = (cut - ya) / (yb - ya); add(P[a] + (P[b] - P[a]) * f, P[a + 2] + (P[b + 2] - P[a + 2]) * f); }
    if ((ya - base) * (yb - base) < 0) { const f = (base - ya) / (yb - ya); add(P[a] + (P[b] - P[a]) * f, P[a + 2] + (P[b + 2] - P[a + 2]) * f); }
  }
  return x0 > x1 ? null : { x0, x1, z0, z1, low, top };
}

// ---------------------------------------------------------------- what the build takes, and what several tiles share

/** part <kind>@i_j as the build takes it: fine where it has part.json, else plain, else none */
function partOf(kind, i, j) {
  for (const [finish, root] of [['fine', PARTS], ['plain', PLAIN]]) {
    const dir = join(root, `${kind}@${i}_${j}`);
    if (existsSync(join(dir, 'part.json'))) return { finish, dir };
  }
  return null;
}
/** a small store of what was read, so that tiles made in one process read what they share once; the oldest goes first */
function store(most) {
  const m = new Map();
  return (key, make) => {
    if (m.has(key)) { const v = m.get(key); m.delete(key); m.set(key, v); return v; }
    const v = make();
    m.set(key, v);
    if (m.size > most) m.delete(m.keys().next().value);
    return v;
  };
}
const keptGround = store(24), keptJsons = store(32), keptBuildings = store(160), kept = store(48);
const json = (file) => JSON.parse(readFileSync(file, 'utf8'));
const keptJson = (file) => keptJsons(file, () => json(file));

/** The round's heights (road level): 2 m grid, world, row k at z0 + k step (south to north). */
let roundGrid = null;
function roundAt(x, z) {
  if (!roundGrid) {
    const g = json(join(R7, 'data/height.json')), b = readFileSync(join(R7, 'data/height.bin'));
    roundGrid = { ...g, q: new Uint16Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), 0, g.nx * g.nz) };
  }
  const g = roundGrid, fx = Math.min(g.nx - 1, Math.max(0, (x - g.x0) / g.step)), fz = Math.min(g.nz - 1, Math.max(0, (z - g.z0) / g.step));
  const i0 = Math.min(g.nx - 2, Math.floor(fx)), k0 = Math.min(g.nz - 2, Math.floor(fz)), u = fx - i0, v = fz - k0, o = k0 * g.nx + i0, q = g.q;
  return g.base + g.scale * ((q[o] * (1 - u) + q[o + 1] * u) * (1 - v) + (q[o + g.nx] * (1 - u) + q[o + g.nx + 1] * u) * v);
}

/**
 * A tile's heights for whoever walks (its ground part's `ground`: ground.bin, n * n f32 world heights and n * n u8 kinds; or ground.pak, gzipped SFG1 as
 * engine/src/groundpak.ts reads it): {finish, x0, z0 (world), step, n, size, h: world y (NaN none), k: kinds}, or null.
 */
function groundOf(i, j) {
  return keptGround(`${i}_${j}`, () => {
    const p = partOf('ground', i, j);
    if (!p) return null;
    const g = json(join(p.dir, 'part.json')).ground;
    if (!g || !existsSync(join(p.dir, g.file))) { console.log(`ground@${i}_${j} (${p.finish}) has no heights for whoever walks`); return null; }
    let b = readFileSync(join(p.dir, g.file));
    if (b[0] === 0x1f && b[1] === 0x8b) b = gunzipSync(b);
    if (b.toString('latin1', 0, 4) === 'SFG1') {
      // SFG1: n, cell, x0, z0 (scene), base, step; kinds; heights in steps as what the predictor (left + below - below left) leaves, zigzagged, low bytes then high
      const n = b.readUInt32LE(4), cell = b.readFloatLE(8), x0 = b.readFloatLE(12), z0 = b.readFloatLE(16), base = b.readFloatLE(20), step = b.readFloatLE(24), NN = n * n;
      if (b.length < 32 + 3 * NN) throw new Error(`ground@${i}_${j}: ${g.file} is short`);
      const k = Uint8Array.from(b.subarray(32, 32 + NN)), lo = b.subarray(32 + NN, 32 + 2 * NN), hi = b.subarray(32 + 2 * NN, 32 + 3 * NN), q = new Uint16Array(NN), h = new Float32Array(NN);
      for (let y = 0, o = 0; y < n; y++) for (let x = 0; x < n; x++, o++) {
        const pr = y === 0 ? (x === 0 ? 0 : q[o - 1]) : x === 0 ? q[o - n] : q[o - 1] + q[o - n] - q[o - n - 1];
        const z = lo[o] | (hi[o] << 8), r = z & 1 ? -((z + 1) >> 1) : z >> 1;
        q[o] = (pr + r) & 0xffff;
        h[o] = k[o] === 255 ? NaN : base + step * q[o];
      }
      return { finish: p.finish, x0: x0 + ORIGIN[0], z0: z0 + ORIGIN[2], step: cell, n, size: cell * n, h, k };
    }
    const ab = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
    if (ab.byteLength < g.n * g.n * 5) throw new Error(`ground@${i}_${j}: ${g.file} is short`);
    return { finish: p.finish, x0: g.x0, z0: g.z0, step: g.step, n: g.n, size: g.step * g.n, h: new Float32Array(ab, 0, g.n * g.n), k: new Uint8Array(ab, g.n * g.n * 4, g.n * g.n) };
  });
}

/** A tile's height at world (x, z), as engine/export/props_ground.mjs has it: bilinear between the four nearest cells of the kind of the cell (x, z) lies in, else
 *  that cell's own, else the nearest of the eight round it; null where there is no ground (buildings). */
function tileAt(t, x, z) {
  const n = t.n, fx = (x - t.x0) / t.step - 0.5, fz = (z - t.z0) / t.step - 0.5;
  const ci = Math.min(n - 1, Math.max(0, Math.floor(fx + 0.5))), cj = Math.min(n - 1, Math.max(0, Math.floor(fz + 0.5)));
  const kind = t.k[cj * n + ci];
  const i0 = Math.floor(fx), j0 = Math.floor(fz), u = fx - i0, v = fz - j0;
  let s = 0, w = 0;
  for (const [di, dj, wt] of [[0, 0, (1 - u) * (1 - v)], [1, 0, u * (1 - v)], [0, 1, (1 - u) * v], [1, 1, u * v]]) {
    const i = Math.min(n - 1, Math.max(0, i0 + di)), j = Math.min(n - 1, Math.max(0, j0 + dj)), y = t.h[j * n + i];
    if (t.k[j * n + i] !== kind || !Number.isFinite(y) || kind === 255) continue;
    s += wt * y; w += wt;
  }
  if (w > 1e-6) return s / w;
  for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
    const i = ci + di, j = cj + dj;
    if (i < 0 || j < 0 || i >= n || j >= n) continue;
    const y = t.h[j * n + i];
    if (Number.isFinite(y)) return y;
  }
  return null;
}
/** the tile a world point lies in (on a border: the one east or north of it) */
const tileOfX = (x) => Math.floor((x - CITY0[0]) / TILE), tileOfZ = (z) => Math.floor((z - CITY0[1]) / TILE);
/** The ground at a world point: [y (NaN: none), kind], from the tile it lies in (its ground part, else the round's heights with kind 0). */
function groundPoint(x, z) {
  const t = groundOf(tileOfX(x), tileOfZ(z));
  if (!t) return [roundAt(x, z), 0];
  const y = tileAt(t, x, z), ci = Math.min(t.n - 1, Math.max(0, Math.floor((x - t.x0) / t.step))), cj = Math.min(t.n - 1, Math.max(0, Math.floor((z - t.z0) / t.step)));
  return [y ?? NaN, t.k[cj * t.n + ci]];
}

/**
 * The tile's samples with PAD more beyond each border: { M (a side), h: world y (NaN: none) after GROW rings, kind, none (samples of the tile without ground
 * before growing), grown }. Every sample is a function of its place and the ground parts alone, and the rings grown at a border depend only on samples within
 * PAD of it, so neighbours agree there bit for bit.
 */
function samples(i, j) {
  const M = N + 2 * PAD, wx0 = CITY0[0] + TILE * i, wz0 = CITY0[1] + TILE * j;
  const h = new Float64Array(M * M), kind = new Uint8Array(M * M);
  let none = 0;
  for (let k = 0; k < M; k++) {
    const z = wz0 + (k - PAD) * STEP;
    for (let c = 0; c < M; c++) {
      const [y, kd] = groundPoint(wx0 + (c - PAD) * STEP, z);
      h[k * M + c] = y; kind[k * M + c] = kd;
      if (y !== y) none++;
    }
  }
  const inTile = (o) => { const k = (o / M) | 0, c = o % M; return k >= PAD && k < PAD + N && c >= PAD && c < PAD + N; };
  let noneTile = 0;
  for (let o = 0; o < M * M; o++) if (h[o] !== h[o] && inTile(o)) noneTile++;
  let left = none;
  for (let ring = 0; ring < GROW && left > 0; ring++) {
    const was = h.slice();
    let filled = 0;
    for (let k = 0; k < M; k++) for (let c = 0; c < M; c++) {
      if (!Number.isNaN(was[k * M + c])) continue;
      let sum = 0, n = 0;
      for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) { const cc = c + a, kk = k + b; if (cc < 0 || kk < 0 || cc >= M || kk >= M) continue; const v = was[kk * M + cc]; if (!Number.isNaN(v)) { sum += v; n++; } }
      if (n) { h[k * M + c] = sum / n; filled++; }
    }
    left -= filled;
    if (!filled) break;
  }
  let stillNone = 0;
  for (let o = 0; o < M * M; o++) if (h[o] !== h[o] && inTile(o)) stillNone++;
  return { M, h, kind, none: noneTile, grown: noneTile - stillNone, wx0, wz0 };
}

// ---------------------------------------------------------------- outlines: houses and landmarks

/** the round's buildings of game tile (gi, gj) (tiles of 256 m from world 0; rings relative to the tile's corner) */
const buildingsOf = (gi, gj) => keptBuildings(`${gi}_${gj}`, () => { const f = join(R7, 'data/buildings', `${gi}_${gj}.json`); return existsSync(f) ? json(f).buildings ?? [] : []; });
const centroid = (c) => {
  let a = 0, x = 0, z = 0;
  for (let p = 0, q = c.length - 2; p < c.length; q = p, p += 2) { const w = c[q] * c[p + 1] - c[p] * c[q + 1]; a += w; x += (c[q] + c[p]) * w; z += (c[q + 1] + c[p + 1]) * w; }
  if (Math.abs(a) < 1e-9) { let sx = 0, sz = 0; for (let p = 0; p < c.length; p += 2) { sx += c[p]; sz += c[p + 1]; } return [sx / (c.length / 2), sz / (c.length / 2)]; }
  return [x / (3 * a), z / (3 * a)];
};
const boxOf = (c) => { let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity; for (let p = 0; p < c.length; p += 2) { x0 = Math.min(x0, c[p]); x1 = Math.max(x1, c[p]); z0 = Math.min(z0, c[p + 1]); z1 = Math.max(z1, c[p + 1]); } return [x0, z0, x1, z1]; };
/** the tile's box in scene coordinates, grown by m */
const sceneBox = (i, j, m = 0) => [TILE * i - TILE / 2 - m, TILE * j - TILE / 2 - m, TILE * i + TILE / 2 + m, TILE * j + TILE / 2 + m];
const overlaps = (a, b) => a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
const inTileXZ = (i, j, x, z) => tileOfX(x + ORIGIN[0]) === i && tileOfZ(z + ORIGIN[2]) === j;

/**
 * The houses that part houses@i_j draws, as outlines: each part of each building, { c: [x, z, ...] corners (scene), lo, hi, box }. Which buildings: those its
 * meshes name (`house <id>`, as engine/export/houses.ts makes them), else those of which a part's middle lies in the tile; never one under a landmark.
 */
function housesOf(i, j) {
  return kept(`houses ${i}_${j}`, () => {
    const p = partOf('houses', i, j);
    if (!p) return null;
    const ids = new Set(keptJson(join(p.dir, 'part.json')).meshes.map((m) => /^house (\S+)$/.exec(m.name)?.[1]).filter(Boolean));
    const wx0 = CITY0[0] + TILE * i, wz0 = CITY0[1] + TILE * j, polys = [], found = new Set();
    for (let gj = Math.floor(wz0 / TILE) - 1; gj <= Math.floor((wz0 + TILE) / TILE) + 1; gj++)
      for (let gi = Math.floor(wx0 / TILE) - 1; gi <= Math.floor((wx0 + TILE) / TILE) + 1; gi++)
        for (const b of buildingsOf(gi, gj)) {
          if (b.landmark || (ids.size && !ids.has(String(b.id)))) continue;
          for (const q of b.parts ?? []) {
            const r = q.ring;
            if (!r || r.length < 6) continue;
            const c = [];
            for (let k = 0; k < r.length; k += 2) c.push(r[k] + gi * TILE - ORIGIN[0], r[k + 1] + gj * TILE - ORIGIN[2]);
            if (!ids.size) { const [x, z] = centroid(c); if (!inTileXZ(i, j, x, z)) continue; }
            polys.push({ c, lo: q.y0 - 1, hi: q.y1, box: boxOf(c), what: 'house' });
            found.add(String(b.id));
          }
        }
    return { finish: p.finish, dir: p.dir, polys, named: ids.size, found: found.size };
  });
}

const SKIP_LANDMARK = /far land|^bay$|^bridge|tunnel|water|sea/;
/** the names of the landmarks that have parts for tiles of their own (landmarks@i_j, fine or plain): part landmarks' copies of them are left out */
let tiledNames = null;
function tiledLandmarks() {
  if (tiledNames) return tiledNames;
  tiledNames = new Set();
  for (const root of [PARTS, PLAIN]) for (const d of existsSync(root) ? readdirSync(root) : []) {
    if (!/^landmarks@-?\d+_-?\d+$/.test(d) || !existsSync(join(root, d, 'part.json'))) continue;
    for (const m of keptJson(join(root, d, 'part.json')).meshes) tiledNames.add(m.name);
  }
  return tiledNames;
}
const landmarkBoxes = new Map(), landmarkPieces = new Map();
/**
 * The buildings in a landmarks part whose instances come near a box (scene), as engine/export/coupe_solid.mjs finds them: each mesh split into the pieces joined by
 * triangles, then pieces whose boxes come within 1.5 m; each such building's outline the hull of its points up to 4 m above its lowest, standing from 0.5 m below
 * that to its top. { c, lo, hi, box, mid: the hull's middle, what }. Kept for the process, by part and instance.
 */
function landmarksIn(dir, near, skip) {
  const J = keptJson(join(dir, 'part.json')), out = [];
  let fd = null;
  const read = (at, n, T) => { const b = Buffer.alloc(n * T.BYTES_PER_ELEMENT); readSync(fd, b, 0, b.length, at); return new T(b.buffer, b.byteOffset, n); };
  J.instances.forEach((q, qi) => {
    const m = J.meshes[q.mesh];
    if (SKIP_LANDMARK.test(m.name) || skip?.has(m.name)) return;
    const key = `${dir}#${qi}`;
    let box = landmarkBoxes.get(key);
    if (box && !overlaps(box, near)) return;
    if (!landmarkPieces.has(key)) {
      fd ??= openSync(join(dir, J.bin ?? 'part.bin'), 'r');
      const f = Float32Array.from(read(m.pos, m.verts * 3, Float32Array)), T = q.m;
      if (T.some((v, k) => v !== [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0][k]))
        for (let v = 0; v < f.length; v += 3) { const x = f[v], y = f[v + 1], z = f[v + 2]; f[v] = T[0] * x + T[1] * y + T[2] * z + T[3]; f[v + 1] = T[4] * x + T[5] * y + T[6] * z + T[7]; f[v + 2] = T[8] * x + T[9] * y + T[10] * z + T[11]; }
      box = [Infinity, Infinity, -Infinity, -Infinity];
      for (let v = 0; v < f.length; v += 3) { box[0] = Math.min(box[0], f[v]); box[2] = Math.max(box[2], f[v]); box[1] = Math.min(box[1], f[v + 2]); box[3] = Math.max(box[3], f[v + 2]); }
      landmarkBoxes.set(key, box);
      if (!overlaps(box, near)) return;
      landmarkPieces.set(key, pieces(f, read(m.idx, m.tris * 3, Uint32Array), m.verts, m.name));
    }
    for (const p of landmarkPieces.get(key)) if (overlaps(p.box, near)) out.push(p);
  });
  if (fd !== null) closeSync(fd);
  return out;
}
function pieces(f, I, verts, name) {
  const hull = (P) => {
    P.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]), lo = [], up = [];
    for (const p of P) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    for (let i = P.length - 1; i >= 0; i--) { const p = P[i]; while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
    return lo.slice(0, -1).concat(up.slice(0, -1));
  };
  const up = new Int32Array(verts).map((_, i) => i), root = (i) => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; };
  const join2 = (a, b) => { a = root(a); b = root(b); if (a !== b) up[a] = b; };
  for (let t = 0; t < I.length; t += 3) { join2(I[t], I[t + 1]); join2(I[t], I[t + 2]); }
  const box = new Map();
  for (let v = 0; v < verts; v++) {
    const r = root(v), x = f[v * 3], y = f[v * 3 + 1], z = f[v * 3 + 2], b = box.get(r);
    if (!b) box.set(r, [x, z, x, z, y]); else { b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], z); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], z); b[4] = Math.min(b[4], y); }
  }
  const cell = new Map();
  for (const [r, b] of box)
    for (let gx = Math.floor(b[0] - 0.75); gx <= Math.floor(b[2] + 0.75); gx++)
      for (let gz = Math.floor(b[1] - 0.75); gz <= Math.floor(b[3] + 0.75); gz++) {
        const key = (gx + 8192) * 16384 + gz + 8192, o = cell.get(key);
        if (o === undefined) cell.set(key, r); else join2(o, r);
      }
  const low = new Map(), top = new Map(), pts = new Map();
  for (const [r, b] of box) { const g = root(r); low.set(g, Math.min(low.get(g) ?? Infinity, b[4])); }
  for (let v = 0; v < verts; v++) {
    const g = root(v), y = f[v * 3 + 1];
    top.set(g, Math.max(top.get(g) ?? -Infinity, y));
    if (y <= low.get(g) + 4) (pts.get(g) ?? pts.set(g, []).get(g)).push([f[v * 3], f[v * 3 + 2]]);
  }
  const out = [];
  for (const [g, P] of pts) {
    if (P.length < 3) continue;
    const h = hull(P);
    if (h.length < 3 || top.get(g) - low.get(g) < 0.3) continue;
    const c = h.flat();
    out.push({ c, lo: low.get(g) - 0.5, hi: top.get(g), box: boxOf(c), mid: centroid(c), what: `landmark ${name}` });
  }
  return out;
}

// ---------------------------------------------------------------- doors (as engine/export/coupe_walk.mjs finds them)

/**
 * Doors of the houses that part houses@i_j draws, as places to keep free: rectangles of four corners (scene). Shops' doors (houses' rooms_for_items@i_j.json, plain:
 * rooms_for_items_plain@i_j.json: the doorway and DOOR m before it) and the door mats, entry floors and gates of the part (each patch of them and 0.2 m round it).
 */
function doorsOf(i, j) {
  return kept(`doors ${i}_${j}`, () => {
    const out = [], from = { shop: 0, mat: 0 }, hp = partOf('houses', i, j);
    if (!hp) return { rects: out, from };
    const f = join(HOUSES, hp.finish === 'fine' ? `rooms_for_items@${i}_${j}.json` : `rooms_for_items_plain@${i}_${j}.json`);
    for (const s of existsSync(f) ? json(f).shops ?? [] : []) {
      const d = s.door;
      if (!d) continue;
      const [nx, nz] = s.normal, ax = d.to[0] - d.from[0], az = d.to[1] - d.from[1], l = Math.hypot(ax, az) || 1, ux = ax / l, uz = az / l, back = (d.recess ?? 0) + 0.2, ahead = DOOR;
      const p = (t, o) => [d.from[0] + ux * t + nx * o, d.from[1] + uz * t + nz * o];
      out.push([...p(0, -back), ...p(l, -back), ...p(l, ahead), ...p(0, ahead)]); from.shop++;
    }
    const J = keptJson(join(hp.dir, 'part.json')), want = new Set(J.materials.map((m, k) => (/^(door mat|entry |gate paint)/.test(m.name) ? k : -1)).filter((k) => k >= 0));
    if (!want.size) return { rects: out, from };
    const fd = openSync(join(hp.dir, J.bin ?? 'part.bin'), 'r');
    for (const q of J.instances) {
      const m = J.meshes[q.mesh];
      if (m.mats === undefined) continue;
      const mb = Buffer.alloc(m.tris * 2); readSync(fd, mb, 0, mb.length, m.mats);
      const M = new Uint16Array(mb.buffer, mb.byteOffset, m.tris), tris = [];
      for (let t = 0; t < m.tris; t++) if (want.has(M[t])) tris.push(t);
      if (!tris.length) continue;
      const ib = Buffer.alloc(m.tris * 12); readSync(fd, ib, 0, ib.length, m.idx);
      const I = new Uint32Array(ib.buffer, ib.byteOffset, m.tris * 3), pb = Buffer.alloc(m.verts * 12); readSync(fd, pb, 0, pb.length, m.pos);
      const P = new Float32Array(pb.buffer, pb.byteOffset, m.verts * 3), T = q.m;
      // patches: triangles whose boxes come within 0.3 m of each other
      const boxes = tris.map((t) => {
        let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
        for (let e = 0; e < 3; e++) { const v = I[t * 3 + e] * 3, x = T[0] * P[v] + T[1] * P[v + 1] + T[2] * P[v + 2] + T[3], z = T[8] * P[v] + T[9] * P[v + 1] + T[10] * P[v + 2] + T[11]; x0 = Math.min(x0, x); x1 = Math.max(x1, x); z0 = Math.min(z0, z); z1 = Math.max(z1, z); }
        return [x0, z0, x1, z1];
      });
      const up = boxes.map((_, k) => k), root = (k) => { while (up[k] !== k) k = up[k] = up[up[k]]; return k; };
      const cell = new Map();
      boxes.forEach((b, k) => { for (let gx = Math.floor(b[0] / 2); gx <= Math.floor(b[2] / 2); gx++) for (let gz = Math.floor(b[1] / 2); gz <= Math.floor(b[3] / 2); gz++) { const key = `${gx},${gz}`; (cell.get(key) ?? cell.set(key, []).get(key)).push(k); } });
      for (const ks of cell.values()) for (let a = 0; a < ks.length; a++) for (let b = a + 1; b < ks.length; b++) {
        const p = boxes[ks[a]], r = boxes[ks[b]];
        if (p[0] - 0.3 <= r[2] && r[0] - 0.3 <= p[2] && p[1] - 0.3 <= r[3] && r[1] - 0.3 <= p[3]) up[root(ks[a])] = root(ks[b]);
      }
      const patch = new Map();
      boxes.forEach((b, k) => { const r = root(k), p = patch.get(r); if (!p) patch.set(r, b.slice()); else { p[0] = Math.min(p[0], b[0]); p[1] = Math.min(p[1], b[1]); p[2] = Math.max(p[2], b[2]); p[3] = Math.max(p[3], b[3]); } });
      const m2 = 0.2;
      for (const [x0, z0, x1, z1] of patch.values()) { out.push([x0 - m2, z0 - m2, x1 + m2, z0 - m2, x1 + m2, z1 + m2, x0 - m2, z1 + m2]); from.mat++; }
    }
    closeSync(fd);
    return { rects: out, from };
  });
}

/** whether a shape (['c', ...] or ['b', ...], scene) and a rectangle (4 corners) overlap: separating axes */
function meets(s, R) {
  const pts = s[0] === 'c' ? null : (() => { const [, x, z, hl, hw, c, sn] = s; return [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([f, r]) => [x + sn * f * hl + c * r * hw, z + c * f * hl - sn * r * hw]); })();
  const rp = [[R[0], R[1]], [R[2], R[3]], [R[4], R[5]], [R[6], R[7]]];
  if (!pts) {
    // a circle: inside the rectangle (on one side of all four sides, either way round), or within r of a side
    const [, x, z, r] = s;
    let inside = true, outside = true, d2 = Infinity;
    for (let a = 0; a < 4; a++) {
      const [ax, az] = rp[a], [bx, bz] = rp[(a + 1) % 4], ex = bx - ax, ez = bz - az, l2 = ex * ex + ez * ez;
      if (ex * (z - az) - ez * (x - ax) < 0) inside = false;
      if (ex * (z - az) - ez * (x - ax) > 0) outside = false;
      let t = l2 > 0 ? ((x - ax) * ex + (z - az) * ez) / l2 : 0; t = t < 0 ? 0 : t > 1 ? 1 : t;
      d2 = Math.min(d2, (ax + ex * t - x) ** 2 + (az + ez * t - z) ** 2);
    }
    return inside || outside || d2 < r * r;
  }
  for (const poly of [pts, rp]) for (let a = 0; a < 4; a++) {
    const [ax, az] = poly[a], [bx, bz] = poly[(a + 1) % 4], nx = az - bz, nz = bx - ax;
    let p0 = Infinity, p1 = -Infinity, q0 = Infinity, q1 = -Infinity;
    for (const [x, z] of pts) { const d = x * nx + z * nz; p0 = Math.min(p0, d); p1 = Math.max(p1, d); }
    for (const [x, z] of rp) { const d = x * nx + z * nz; q0 = Math.min(q0, d); q1 = Math.max(q1, d); }
    if (p1 < q0 || q1 < p0) return false;
  }
  return true;
}
const rectBox = (R) => [Math.min(R[0], R[2], R[4], R[6]), Math.min(R[1], R[3], R[5], R[7]), Math.max(R[0], R[2], R[4], R[6]), Math.max(R[1], R[3], R[5], R[7])];

// ---------------------------------------------------------------- the walk check

/**
 * Marks the cells of a tile's ground (G: x0, z0 world, step, n, h world y) that a shape shuts: add(cell) for each. Shapes in scene coordinates: ['c', x, z, r, lo, hi],
 * ['b', x, z, hl, hw, c, s, lo, hi], ['p', first, count, lo, hi] with corners.
 */
function cellsOf(G, s, corners, add) {
  const { x0, z0, step, n, h } = G, B = BODY;
  const ox = ORIGIN[0] - x0, oz = ORIGIN[2] - z0;                                // scene -> grid metres
  const band = (c, lo, hi) => { const y = h[c]; return y === y && lo <= y + 1.6 && hi >= y + 0.1; };
  const span = (ax0, az0, ax1, az1, test) => {
    const i0 = Math.max(0, Math.floor((ax0 + ox) / step - 0.5)), i1 = Math.min(n - 1, Math.ceil((ax1 + ox) / step - 0.5));
    const k0 = Math.max(0, Math.floor((az0 + oz) / step - 0.5)), k1 = Math.min(n - 1, Math.ceil((az1 + oz) / step - 0.5));
    for (let k = k0; k <= k1; k++) for (let i = i0; i <= i1; i++) if (test((i + 0.5) * step - ox, (k + 0.5) * step - oz, k * n + i)) add(k * n + i);
  };
  if (s[0] === 'c') {
    const [, x, z, r, lo, hi] = s, R = r + B;
    span(x - R, z - R, x + R, z + R, (px, pz, c) => (px - x) ** 2 + (pz - z) ** 2 < R * R && band(c, lo, hi));
  } else if (s[0] === 'b') {
    const [, x, z, hl, hw, c, sn, lo, hi] = s, ex = Math.abs(sn) * hl + Math.abs(c) * hw + B, ez = Math.abs(c) * hl + Math.abs(sn) * hw + B;
    span(x - ex, z - ez, x + ex, z + ez, (px, pz, cell) => { const dx = px - x, dz = pz - z; return Math.abs(dx * sn + dz * c) < hl + B && Math.abs(dx * c - dz * sn) < hw + B && band(cell, lo, hi); });
  } else {
    const [, first, count, lo, hi] = s;
    let ax0 = Infinity, az0 = Infinity, ax1 = -Infinity, az1 = -Infinity;
    for (let q = first; q < first + count; q++) { ax0 = Math.min(ax0, corners[q * 2]); ax1 = Math.max(ax1, corners[q * 2]); az0 = Math.min(az0, corners[q * 2 + 1]); az1 = Math.max(az1, corners[q * 2 + 1]); }
    // inside: each row's crossings
    const k0 = Math.max(0, Math.floor((az0 + oz) / step - 0.5)), k1 = Math.min(n - 1, Math.ceil((az1 + oz) / step - 0.5)), xs = [];
    for (let k = k0; k <= k1; k++) {
      const pz = (k + 0.5) * step - oz;
      xs.length = 0;
      for (let a = 0, b = count - 1; a < count; b = a++) {
        const xa = corners[(first + a) * 2], za = corners[(first + a) * 2 + 1], xb = corners[(first + b) * 2], zb = corners[(first + b) * 2 + 1];
        if (za > pz !== zb > pz) xs.push(xa + ((pz - za) * (xb - xa)) / (zb - za));
      }
      xs.sort((p, q) => p - q);
      for (let q = 0; q + 1 < xs.length; q += 2) {
        const i0 = Math.max(0, Math.ceil((xs[q] + ox) / step - 0.5)), i1 = Math.min(n - 1, Math.floor((xs[q + 1] + ox) / step - 0.5));
        for (let i = i0; i <= i1; i++) { const c = k * n + i; if (band(c, lo, hi)) add(c); }
      }
    }
    // and within BODY of its sides
    for (let a = 0, b = count - 1; a < count; b = a++) {
      const xa = corners[(first + a) * 2], za = corners[(first + a) * 2 + 1], xb = corners[(first + b) * 2], zb = corners[(first + b) * 2 + 1], ex = xb - xa, ez = zb - za, l2 = ex * ex + ez * ez;
      span(Math.min(xa, xb) - B, Math.min(za, zb) - B, Math.max(xa, xb) + B, Math.max(za, zb) + B, (px, pz, c) => {
        let t = l2 > 0 ? ((px - xa) * ex + (pz - za) * ez) / l2 : 0; t = t < 0 ? 0 : t > 1 ? 1 : t;
        return (xa + ex * t - px) ** 2 + (za + ez * t - pz) ** 2 < B * B && band(c, lo, hi);
      });
    }
  }
}

/** circle [x, z, r, lo, hi] or box [x, z, hl, hw, c, s, lo, hi] as cellsOf takes it */
const shapeOf = (kind, v) => (kind === 'c' ? ['c', v[0], v[1], v[2], v[3], v[4]] : ['b', ...v.slice(0, 8)]);

/**
 * What goes before doors: the shapes (kind 'c' or 'b', number) of level 2 or 3 (see check) that meet a door's rectangle. Returns the Set of 'c<n>' and 'b<n>'.
 */
function beforeDoors(circles, boxes, rects, level) {
  const drop = new Set(), idx = new Map(), C = 8;
  rects.forEach((R) => { const b = rectBox(R); for (let gx = Math.floor(b[0] / C); gx <= Math.floor(b[2] / C); gx++) for (let gz = Math.floor(b[1] / C); gz <= Math.floor(b[3] / C); gz++) { const k = `${gx},${gz}`; (idx.get(k) ?? idx.set(k, []).get(k)).push(R); } });
  for (const [kind, L] of [['c', circles], ['b', boxes]]) L.forEach((e, n) => {
    if (level(kind, n) < 2) return;
    const s = shapeOf(kind, e.v), r = s[0] === 'c' ? s[3] : Math.hypot(s[3], s[4]);
    // a small shape looks at the doors of its own 8 m cell; a large one at all doors within its reach
    const rs = r > 1 ? rects.filter((R) => { const b = rectBox(R); return s[1] + r >= b[0] && s[1] - r <= b[2] && s[2] + r >= b[1] && s[2] - r <= b[3]; }) : idx.get(`${Math.floor(s[1] / C)},${Math.floor(s[2] / C)}`);
    if (rs?.some((R) => meets(s, R))) drop.add(kind + n);
  });
  return drop;
}

/**
 * The flood: which of the things have to go so that ground reached with the outlines alone stays reached. G: the tile's 25 cm cells; outlines: [{ c, lo, hi }] (the
 * tile's and its neighbours' near it); circles, boxes: [{ v }] (scene, as the file will have them); drop: what already goes (before doors), added to; rects: doors;
 * level(kind, n): 1 the street's own furniture, 2 another heavy thing, 3 a light one (to open her way the light ones go first). Returns a report.
 */
function flood(G, outlines, circles, boxes, drop, rects, level, name) {
  const t0 = Date.now(), n = G.n, NN = n * n, walk = (c) => G.k[c] !== 255 && G.h[c] === G.h[c];
  const atDoor = new Uint8Array(NN);
  for (const R of rects) {
    const l = Math.hypot(R[6] - R[0], R[7] - R[1]) || 1, w = Math.hypot(R[2] - R[0], R[3] - R[1]);
    cellsOf(G, ['b', (R[0] + R[4]) / 2, (R[1] + R[5]) / 2, l / 2 - BODY, w / 2 - BODY, (R[7] - R[1]) / l, (R[6] - R[0]) / l, -1e9, 1e9], null, (c) => { atDoor[c] = 1; });
  }
  // the outlines alone: what is reached from the open walk cells
  const fixed = new Uint8Array(NN);
  for (const o of outlines) cellsOf(G, ['p', 0, o.c.length / 2, o.lo, o.hi], o.c, (c) => { fixed[c] = 1; });
  const open0 = (c) => walk(c) && !fixed[c];
  const reach = new Uint8Array(NN), q = new Int32Array(NN);
  {
    let head = 0, tail = 0;
    for (let c = 0; c < NN; c++) if (G.k[c] === 3 && open0(c)) { reach[c] = 1; q[tail++] = c; }
    while (head < tail) {
      const c = q[head++], i = c % n;
      if (i > 0 && !reach[c - 1] && open0(c - 1)) { reach[c - 1] = 1; q[tail++] = c - 1; }
      if (i < n - 1 && !reach[c + 1] && open0(c + 1)) { reach[c + 1] = 1; q[tail++] = c + 1; }
      if (c >= n && !reach[c - n] && open0(c - n)) { reach[c - n] = 1; q[tail++] = c - n; }
      if (c < NN - n && !reach[c + n] && open0(c + n)) { reach[c + n] = 1; q[tail++] = c + n; }
    }
  }
  // each part of what is reached by itself (reached ground that the outlines split)
  const part = new Int32Array(NN).fill(-1);
  let parts = 0;
  for (let c0 = 0; c0 < NN; c0++) {
    if (!reach[c0] || part[c0] >= 0) continue;
    let head = 0, tail = 0; q[tail++] = c0; part[c0] = parts;
    while (head < tail) {
      const c = q[head++], i = c % n;
      for (const d of [i > 0 ? c - 1 : -1, i < n - 1 ? c + 1 : -1, c - n, c + n]) if (d >= 0 && d < NN && reach[d] && part[d] < 0) { part[d] = parts; q[tail++] = d; }
    }
    parts++;
  }
  // the things: how many shut each cell
  const count = new Uint8Array(NN), cellsOfShape = new Map();
  for (const [kind, L] of [['c', circles], ['b', boxes]]) L.forEach((e, k) => {
    if (drop.has(kind + k)) return;
    const mine = [];
    cellsOf(G, shapeOf(kind, e.v), null, (c) => { if (count[c] < 255) count[c]++; mine.push(c); });
    if (mine.length) cellsOfShape.set(kind + k, { cells: Int32Array.from(mine), level: level(kind, k) });
  });
  const least = LEAST / (G.step * G.step), comp = new Int32Array(NN);
  let rounds = 0, cut = 0, lostArea = 0, small = 0, doorBits = 0, stuck = 0;
  const gone = {};
  for (; rounds < 30; rounds++) {
    // the open cells of what was reached, in pieces: in each part, the pieces at the tile's border and else the largest are reached; the rest is cut off
    comp.fill(-1);
    const size = [], edge = [], door = [], of = [];
    for (let c0 = 0; c0 < NN; c0++) {
      if (!reach[c0] || count[c0] || comp[c0] >= 0) continue;
      const id = size.length;
      let head = 0, tail = 0, d = 0, e = false; q[tail++] = c0; comp[c0] = id;
      while (head < tail) {
        const c = q[head++], i = c % n;
        d |= atDoor[c];
        if (i === 0 || i === n - 1 || c < n || c >= NN - n) e = true;
        for (const x of [i > 0 ? c - 1 : -1, i < n - 1 ? c + 1 : -1, c - n, c + n]) if (x >= 0 && x < NN && reach[x] && !count[x] && comp[x] < 0) { comp[x] = id; q[tail++] = x; }
      }
      size.push(tail); edge.push(e); door.push(d); of.push(part[c0]);
    }
    const main = new Uint8Array(size.length), biggest = new Map();
    size.forEach((s, k) => { if (edge[k]) main[k] = 1; const b = biggest.get(of[k]); if (b === undefined || s > size[b]) biggest.set(of[k], k); });
    const atEdge = new Set(of.filter((p, k) => edge[k]));
    for (const [p, k] of biggest) if (!atEdge.has(p)) main[k] = 1;
    const big = size.map((s, k) => !main[k] && (s >= least || door[k] === 1));
    small = size.reduce((a, s, k) => a + (!main[k] && !big[k] ? s : 0), 0) * G.step * G.step;
    if (rounds === 0) { lostArea = size.reduce((a, s, k) => a + (big[k] ? s : 0), 0) * G.step * G.step; doorBits = size.filter((s, k) => big[k] && door[k] && s < least).length; }
    if (!big.some(Boolean)) break;
    // for each bit cut off: the things beside it, and of those the ones that also touch what is reached; the light ones first, then the smallest
    const best = new Map();
    for (const [key, { cells, level: lv }] of cellsOfShape) {
      if (drop.has(key)) continue;
      let touches = -1, reaches = false;
      for (const c of cells) {
        const i = c % n;
        for (const x of [i > 0 ? c - 1 : -1, i < n - 1 ? c + 1 : -1, c - n, c + n]) {
          if (x < 0 || x >= NN || comp[x] < 0) continue;
          if (big[comp[x]]) touches = comp[x];
          if (main[comp[x]]) reaches = true;
        }
      }
      if (touches < 0) continue;
      const score = (reaches ? 0 : 1e9) + (3 - lv) * 1e6 + cells.length, b = best.get(touches);
      if (!b || score < b[1]) best.set(touches, [key, score]);
    }
    if (!best.size) { stuck = big.filter(Boolean).length; break; }
    for (const [, [key]] of best) {
      drop.add(key); cut++;
      for (const c of cellsOfShape.get(key).cells) count[c]--;
      const nm = name(key[0], +key.slice(1));
      gone[nm] = (gone[nm] ?? 0) + 1;
    }
  }
  let reached = 0, pavement = 0;
  for (let c = 0; c < NN; c++) if (reach[c]) { reached++; if (G.k[c] === 3) pavement++; }
  const a = G.step * G.step;
  return {
    text: `${((reached * a) / 1e3).toFixed(1)} thousand m2 reached with the outlines (${((pavement * a) / 1e3).toFixed(1)} of it pavement); the things first cut off ${lostArea.toFixed(1)} m2 in bits of ${LEAST} m2 or more or before a door (${doorBits} small ones before doors), ${cut} taken out in ${rounds} rounds${stuck ? `, ${stuck} bits cut off that no thing touches` : ''}; ${small.toFixed(1)} m2 left in smaller pockets; ${((Date.now() - t0) / 1000).toFixed(1)} s`,
    cut, gone, lostArea, small, stuck,
  };
}

// ---------------------------------------------------------------- one tile

function tile(i, j) {
  const t0 = Date.now(), key = `${i}_${j}`, tally = {};
  const bump = (k, n = 1) => { tally[k] = (tally[k] ?? 0) + n; };
  const sources = Object.fromEntries(KINDS.map((k) => [k, partOf(k, i, j)?.finish ?? null]));
  const ground = groundOf(i, j);
  sources.ground = ground?.finish ?? null;

  // ------------------------------------------------ heights and kinds
  const S = samples(i, j), M = S.M;
  const at = (c, k) => (k + PAD) * M + c + PAD;
  let lo = Infinity, hi = -Infinity, sea = true;
  for (let k = 0; k < N; k++) for (let c = 0; c < N; c++) { const y = S.h[at(c, k)]; if (y === y) { lo = Math.min(lo, y); hi = Math.max(hi, y); if (Math.abs(y) > SEA) sea = false; } }
  if (lo === Infinity) { lo = 0; hi = 0; }
  const baseDm = Math.floor(lo * 10), base = baseDm / 10;
  // units of 1 mm, or 2, 4 ... where the ground rises more than 65 m in the tile
  let per = 1;
  while ((hi - base) * (1000 / per) > 65534) per *= 2;
  // whole units of the world's heights less whole units of the base, so that two tiles with other bases store the same heights on their border
  const U = 1000 / per, off = (baseDm * U) / 10, offWhole = Number.isInteger(off), H = new Uint16Array(N * N), K = new Uint8Array(N * N);
  for (let k = 0; k < N; k++) for (let c = 0; c < N; c++) {
    const y = S.h[at(c, k)], o = k * N + c;
    H[o] = y === y ? Math.max(0, Math.min(65534, offWhole ? Math.round(y * U) - off : Math.round((y - base) * U))) : 65535;
    K[o] = S.kind[at(c, k)];
  }

  /** the ground under a thing that stands, scene (x, z): the nearest sample, else the nearest within 2 round it that has ground; NaN where there is none */
  const sampleY = (c, k) => (c >= -PAD && k >= -PAD && c < N + PAD && k < N + PAD ? S.h[at(c, k)] : groundPoint(S.wx0 + c * STEP, S.wz0 + k * STEP)[0]);
  const groundY = (x, z) => {
    const c = Math.round((x + ORIGIN[0] - S.wx0) / STEP), k = Math.round((z + ORIGIN[2] - S.wz0) / STEP);
    let y = sampleY(c, k);
    for (let d = 1; Number.isNaN(y) && d <= 2; d++) for (let a = -d; a <= d && Number.isNaN(y); a++) for (let b = -d; b <= d && Number.isNaN(y); b++) y = sampleY(c + a, k + b);
    return y;
  };
  /** the ground for the light things' rule, world (x, z): as props_ground.mjs's groundAt; null where there is none */
  const groundExact = (x, z) => { const y = groundPoint(x, z)[0]; return y === y ? y : null; };

  // ------------------------------------------------ outlines: this tile's, and its neighbours' near it for the checks
  const near = sceneBox(i, j, MARGIN), own = [], context = [];
  const houses = housesOf(i, j);
  if (houses) { own.push(...houses.polys.map((p) => ({ ...p }))); bump('house parts', houses.polys.length); if (houses.named && houses.found < houses.named) bump('houses named without a building of the round', houses.named - houses.found); }
  for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) {
    if (!a && !b) continue;
    const h = housesOf(i + a, j + b);
    if (h) for (const p of h.polys) if (overlaps(p.box, near)) context.push(p);
  }
  // landmarks: the tile's own part, else those of part landmarks whose hull's middle lies in the tile (but those that have tiles' parts of their own)
  const lp = partOf('landmarks', i, j);
  if (lp) for (const p of landmarksIn(lp.dir, [-Infinity, -Infinity, Infinity, Infinity], null)) { own.push({ ...p }); bump(p.what); }
  const whole = [PARTS, PLAIN].map((r) => join(r, 'landmarks')).find((d) => existsSync(join(d, 'part.json')));
  if (whole) for (const p of landmarksIn(whole, near, tiledLandmarks())) {
    if (inTileXZ(i, j, p.mid[0], p.mid[1])) { own.push({ ...p }); bump(p.what); if (!lp) sources.landmarks = 'whole'; } else context.push(p);
  }
  for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) {
    if (!a && !b) continue;
    const np = partOf('landmarks', i + a, j + b);
    if (np) context.push(...landmarksIn(np.dir, near, null));
  }

  // ------------------------------------------------ things that stand
  /** circles { v: [x, z, r, lo, hi], light, kind, street }, boxes { v: [x, z, half along, half across, cos, sin, lo, hi], ... } */
  const circles = [], boxes = [], dropped = [];
  /** a shape for the map: a circle if small and round, else a box turned as the model is (M its matrix; f a box in model x, z; lo, hi world) */
  const put = (M, f, lo, hi, light, kind, label, street = false) => {
    const ax = Math.hypot(M[0], M[8]), az = Math.hypot(M[2], M[10]);
    const cxl = (f.x0 + f.x1) / 2, czl = (f.z0 + f.z1) / 2, hw = ((f.x1 - f.x0) / 2) * ax, hl = ((f.z1 - f.z0) / 2) * az;
    const x = M[0] * cxl + M[2] * czl + M[3], z = M[8] * cxl + M[10] * czl + M[11];
    if (Math.max(hw, hl) < 0.45 && Math.max(hw, hl) < 1.6 * Math.max(0.02, Math.min(hw, hl))) {
      circles.push({ v: [x, z, Math.max(0.05, Math.max(hw, hl)), lo, hi], light, kind, street, label });
      bump(`${label} ${light ? 'light ' : ''}circle`);
    } else {
      const s = M[2] / az, c = M[10] / az;
      boxes.push({ v: [x, z, Math.max(0.05, hl), Math.max(0.05, hw), c, s, lo, hi], light, kind, street, label });
      bump(`${label} ${light ? 'light ' : ''}box`);
    }
  };
  for (const base of ['props', 'items', 'trees']) {
    const p = partOf(base, i, j);
    if (!p) continue;
    const J = json(join(p.dir, 'part.json')), fd = openSync(join(p.dir, J.bin ?? 'part.bin'), 'r');
    const meshes = new Map(), lows = new Map();
    const mesh = (k) => {
      let m = meshes.get(k);
      if (m === undefined) {
        const d = J.meshes[k], sort = sortOf(base, d.name);
        m = { name: d.name, kind: d.name.replace(/^fine /, '').replace(/[.\s].*$/, ''), sort, P: null, I: null, band: null };
        if (sort) {
          const b = Buffer.alloc(d.verts * 12); readSync(fd, b, 0, b.length, d.pos);
          m.P = new Float32Array(b.buffer, b.byteOffset, d.verts * 3);
          if (sort === 'heavy' || sort === 'old') m.band = bandBox(m.P);
        }
        meshes.set(k, m);
      }
      return m;
    };
    const low = (k, ay) => {
      const lk = `${k}:${ay.toFixed(2)}`;
      let f = lows.get(lk);
      if (f === undefined) {
        const m = mesh(k), d = J.meshes[k];
        if (!m.I) { const b = Buffer.alloc(d.tris * 12); readSync(fd, b, 0, b.length, d.idx); m.I = new Uint32Array(b.buffer, b.byteOffset, d.tris * 3); }
        f = lowBox(m.P, m.I, ay);
        lows.set(lk, f);
      }
      return f;
    };
    for (const q of J.instances) {
      // every instance of the tile's part belongs to the tile, though a few stand just over its border
      if (!inTileXZ(i, j, q.m[3], q.m[11])) bump(`${base}: standing over the border`);
      const m = mesh(q.mesh);
      if (!m.sort) continue;
      const M = q.m, ax = Math.hypot(M[0], M[8]), az = Math.hypot(M[2], M[10]), ay = Math.hypot(M[1], M[5], M[9]);
      if (!(ax > 0 && az > 0)) continue;
      // heavy: the band above its foot
      if ((m.sort === 'heavy' || m.sort === 'old') && m.band) {
        const f = m.band, hw = ((f.x1 - f.x0) / 2) * ax, hl = ((f.z1 - f.z0) / 2) * az;
        const x = M[0] * (f.x0 + f.x1) / 2 + M[2] * (f.z0 + f.z1) / 2 + M[3], z = M[8] * (f.x0 + f.x1) / 2 + M[10] * (f.z0 + f.z1) / 2 + M[11];
        if (hw > WIDEST || hl > WIDEST) { bump(`${base}: too wide`); continue; }
        // on a roof, a wall or a sill, or where nothing is drawn to drive on: out of a car's reach
        const g = groundY(x, z);
        if (Number.isNaN(g)) { bump(`${base}: no ground under`); continue; }
        if (M[7] + f.lo * ay > g + 1.6) { bump(`${base}: above the street`); continue; }
        put(M, f, M[7] + f.lo * ay, M[7] + Math.min(f.top * ay, 8), false, m.kind, base, base !== 'items');
        continue;
      }
      if (m.sort === 'old') continue;
      // the rule for what she meets: on the ground, high enough, neither a stick nor a wall
      const f = low(q.mesh, ay);
      if (!f) continue;
      const foot = M[7] + f.low * ay, gx = M[0] * (f.x0 + f.x1) / 2 + M[2] * (f.z0 + f.z1) / 2 + M[3], gz = M[8] * (f.x0 + f.x1) / 2 + M[10] * (f.z0 + f.z1) / 2 + M[11];
      const g = groundExact(gx + ORIGIN[0], gz + ORIGIN[2]), high = (f.top - f.low) * ay, wide = Math.max((f.x1 - f.x0) * ax, (f.z1 - f.z0) * az);
      if (g === null || Math.abs(foot - g) > FOOT) { bump(`${base}: not on the ground`); continue; }
      if (high <= LOW) { bump(`${base}: flat`); continue; }
      if (wide < ACROSS[0] || wide > ACROSS[1]) { bump(`${base}: too ${wide < ACROSS[0] ? 'thin' : 'wide'}`); continue; }
      if (m.sort === 'shrub' && high < SHRUB) { bump(`${base}: low plant`); continue; }
      put(M, f, foot, foot + Math.min(high, 2.5), m.sort !== 'heavy', m.kind, base, base !== 'items' && m.sort === 'heavy');
    }
    closeSync(fd);
  }

  // ------------------------------------------------ what stands inside a house (this tile's or a neighbour's) is out of reach
  const outlines = [...own, ...context];
  {
    const C = 16, idx = new Map();
    outlines.forEach((p, n) => { for (let gx = Math.floor(p.box[0] / C); gx <= Math.floor(p.box[2] / C); gx++) for (let gz = Math.floor(p.box[1] / C); gz <= Math.floor(p.box[3] / C); gz++) { const k = `${gx},${gz}`; (idx.get(k) ?? idx.set(k, []).get(k)).push(n); } });
    const inside = (x, z) => {
      for (const n of idx.get(`${Math.floor(x / C)},${Math.floor(z / C)}`) ?? []) {
        const { c, box: b } = outlines[n];
        if (x < b[0] || x > b[2] || z < b[1] || z > b[3]) continue;
        let o = false;
        for (let p = 0, q = c.length - 2; p < c.length; q = p, p += 2) if (c[p + 1] > z !== c[q + 1] > z && x < ((c[q] - c[p]) * (z - c[p + 1])) / (c[q + 1] - c[p + 1]) + c[p]) o = !o;
        if (o) return true;
      }
      return false;
    };
    const nc = circles.length, nb = boxes.length;
    for (const [kind, L] of [['c', circles], ['b', boxes]]) { let w = 0; for (const e of L) if (!inside(e.v[0], e.v[1])) L[w++] = e; else dropped.push([kind, e, 'inside a house']); L.length = w; }
    bump('inside a house', nc - circles.length + nb - boxes.length);
  }

  // ------------------------------------------------ nothing new before a door or across her way
  // as the file will have them, so that what is checked here holds for it
  // positions go into the file from the tile's middle (head.solidAt), so that a far tile's steps are as fine as a near one's (2 cm, which 256 m divides)
  const corners = own.flatMap((p) => p.c), OX = TILE * i, OZ = TILE * j, from = (v) => [v[0] - OX, v[1] - OZ];
  const step = stepOf(circles.map((e) => from(e.v)), boxes.map((e) => from(e.v)), corners.map((v, k) => v - (k & 1 ? OZ : OX)));
  round(circles.map((e) => e.v), boxes.map((e) => e.v), corners, step);
  { let k = 0; for (const p of own) { p.c = corners.slice(k, k + p.c.length); k += p.c.length; } }
  const level = (kind, n) => { const e = (kind === 'c' ? circles : boxes)[n]; return e.light ? 3 : e.street ? 1 : 2; };
  const D = doorsOf(i, j), rects = [...D.rects];
  for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) if (a || b) for (const R of doorsOf(i + a, j + b).rects) if (overlaps(rectBox(R), near)) rects.push(R);
  const drop = beforeDoors(circles, boxes, rects, level);
  const byDoor = drop.size, gone = {}, doorKeys = new Set(drop);
  for (const k of drop) { const e = (k[0] === 'c' ? circles : boxes)[+k.slice(1)]; gone[e.kind] = (gone[e.kind] ?? 0) + 1; }
  let walkText = 'no 25 cm ground: no flood', floodGone = {};
  if (ground) {
    const G = { x0: ground.x0, z0: ground.z0, step: ground.step, n: ground.n, h: ground.h, k: ground.k };
    const r = flood(G, outlines, circles, boxes, drop, rects, level, (kind, n) => (kind === 'c' ? circles : boxes)[n].kind);
    walkText = r.text; floodGone = r.gone;
  }
  for (const [k, n] of Object.entries(floodGone)) gone[k] = (gone[k] ?? 0) + n;
  for (const [kind, L] of [['c', circles], ['b', boxes]]) { let w = 0; L.forEach((e, n) => { if (!drop.has(kind + n)) L[w++] = e; else dropped.push([kind, e, doorKeys.has(kind + n) ? 'before a door' : 'cuts off ground']); }); L.length = w; }
  // heavy ones first, then the light ones (solid.ts: the circles and boxes from heavyCircles, heavyBoxes on are light)
  for (const L of [circles, boxes]) L.sort((a, b) => a.light - b.light);
  const heavyC = circles.filter((e) => !e.light).length, heavyB = boxes.filter((e) => !e.light).length;

  // ------------------------------------------------ the map's cells
  let solid = null;
  if (circles.length || boxes.length || own.length) {
    let bx0 = Infinity, bz0 = Infinity, bx1 = -Infinity, bz1 = -Infinity;
    const grow = (x0, z0, x1, z1) => { bx0 = Math.min(bx0, x0); bz0 = Math.min(bz0, z0); bx1 = Math.max(bx1, x1); bz1 = Math.max(bz1, z1); };
    const reachOf = ([x, z, hl, hw, c, s]) => [Math.abs(s) * hl + Math.abs(c) * hw, Math.abs(c) * hl + Math.abs(s) * hw];
    for (const { v: [x, z, r] } of circles) grow(x - r, z - r, x + r, z + r);
    for (const { v } of boxes) { const [ex, ez] = reachOf(v); grow(v[0] - ex, v[1] - ez, v[0] + ex, v[1] + ez); }
    for (const p of own) { const b = boxOf(p.c); grow(b[0], b[1], b[2], b[3]); }
    const X0 = Math.floor(bx0 / CELL) * CELL, Z0 = Math.floor(bz0 / CELL) * CELL, NX = Math.max(1, Math.ceil((bx1 - X0) / CELL)), NZ = Math.max(1, Math.ceil((bz1 - Z0) / CELL));
    const cells = Array.from({ length: NX * NZ }, () => []);
    const into = (x0, z0, x1, z1, e) => {
      const i0 = Math.max(0, Math.floor((x0 - X0) / CELL)), i1 = Math.min(NX - 1, Math.floor((x1 - X0) / CELL)), k0 = Math.max(0, Math.floor((z0 - Z0) / CELL)), k1 = Math.min(NZ - 1, Math.floor((z1 - Z0) / CELL));
      for (let k = k0; k <= k1; k++) for (let i2 = i0; i2 <= i1; i2++) cells[k * NX + i2].push(e);
    };
    circles.forEach(({ v: [x, z, r] }, n) => into(x - r, z - r, x + r, z + r, (n << 2) | 0));
    boxes.forEach(({ v }, n) => { const [ex, ez] = reachOf(v); into(v[0] - ex, v[1] - ez, v[0] + ex, v[1] + ez, (n << 2) | 1); });
    own.forEach((p, n) => { const b = boxOf(p.c); into(b[0], b[1], b[2], b[3], (n << 2) | 2); });
    const start = new Uint32Array(cells.length + 1);
    cells.forEach((c, k) => { start[k + 1] = start[k] + c.length; });
    const P = new Uint32Array(own.length * 4), PH = new Float32Array(P.buffer);
    let first = 0;
    own.forEach((p, n) => { P[n * 4] = first; P[n * 4 + 1] = p.c.length / 2; PH[n * 4 + 2] = p.lo; PH[n * 4 + 3] = p.hi; first += p.c.length / 2; });
    solid = encode({
      circles: Float32Array.from(circles.flatMap((c) => [...from(c.v), ...c.v.slice(2)])), boxes: Float32Array.from(boxes.flatMap((b) => [...from(b.v), ...b.v.slice(2)])), polys: P, polyH: PH,
      corners: Float32Array.from(own.flatMap((p) => p.c.map((v, k) => v - (k & 1 ? OZ : OX)))), x0: X0 - OX, z0: Z0 - OZ, cell: CELL, nx: NX, nz: NZ, start, list: Uint32Array.from(cells.flat()), heavyCircles: heavyC, heavyBoxes: heavyB, step,
    });
  }

  const missing = KINDS.filter((k) => !sources[k]);
  const counts = {
    circles: circles.length, lightCircles: circles.length - heavyC, boxes: boxes.length, lightBoxes: boxes.length - heavyB, outlines: own.length, corners: corners.length / 2,
    houses: own.filter((p) => p.what === 'house').length, landmarks: own.filter((p) => p.what !== 'house').length, noGround: S.none, grown: S.grown,
    doors: D.from, beforeDoors: byDoor, opened: Object.values(floodGone).reduce((a, n) => a + n, 0),
  };
  const sec = () => ((Date.now() - t0) / 1000).toFixed(1), mb = () => (process.resourceUsage().maxRSS / 1024).toFixed(0);
  // open water: no ground part, nothing that stands, the round's heights all at sea level
  if (!ground && !solid && sea) { console.log(`walk@${key}: open water, no ground part and nothing that stands: no part (${sec()} s, ${mb()} MB at most)`); return null; }

  // ------------------------------------------------ the file
  const blocks = [['heights', (() => {
    const d = new Uint16Array(N * N);
    for (let c = 0; c < N; c++) d[c] = (H[c] - (c ? H[c - 1] : 0)) & 0xffff;
    for (let o = N; o < N * N; o += N) { d[o] = (H[o] - H[o - N]) & 0xffff; for (let c = 1; c < N; c++) d[o + c] = (H[o + c] - H[o + c - 1] - H[o + c - N] + H[o + c - N - 1]) & 0xffff; }
    return new Uint8Array(d.buffer);
  })()], ['kinds', K], ['solid', solid ? new Uint8Array(solid.buffer, solid.byteOffset, solid.length) : null]];
  const head = { tile: [i, j], finish: FINISH, x0: TILE * i - TILE / 2, z0: TILE * j - TILE / 2, step: STEP, n: N, base, scale: per / 1000, solidAt: [OX, OZ], heights: ground ? 'ground' : 'round', sources, at: {}, counts };
  // the tunnels' bores that touch this tile (export/tunnels.py): where_tiles.ts makes their floor and walls
  const ways = WAYS.filter((w) => w.line.some(([x, z], q) => { const [x1, z1] = w.line[q + 1] ?? [x, z]; return Math.min(x, x1) - 12 < ORIGIN[0] + head.x0 + TILE && Math.max(x, x1) + 12 > ORIGIN[0] + head.x0 && Math.min(z, z1) - 12 < ORIGIN[2] + head.z0 + TILE && Math.max(z, z1) + 12 > ORIGIN[2] + head.z0; }));
  if (ways.length) head.ways = ways;
  // the head's length decides where the blocks start, and they are written in it: until it stays the same
  let text = Buffer.alloc(0), size = 0;
  for (let len = 0; ; ) {
    let o = 4 + len;
    for (const [name, b] of blocks) { if (!b) { head.at[name] = null; continue; } o = (o + 3) & ~3; head.at[name] = [o, b.length]; o += b.length; }
    text = Buffer.from(JSON.stringify(head));
    const padded = (text.length + 3) & ~3;
    size = o;
    if (padded === len) break;
    len = padded;
  }
  const file = Buffer.alloc((size + 3) & ~3), headBytes = (text.length + 3) & ~3;
  file.writeUInt32LE(headBytes, 0);
  file.fill(0x20, 4, 4 + headBytes);
  text.copy(file, 4);
  for (const [name, b] of blocks) if (b) file.set(b, head.at[name][0]);
  const name = `walk@${key}`, dir = join(OUT, name), fresh = join(OUT, `${name}.new`);
  rmSync(fresh, { recursive: true, force: true });
  mkdirSync(fresh, { recursive: true });
  writeFileSync(join(fresh, 'walk.bin'), file);
  // where the crowd walks in the tile (crowd_tile.mjs), with the same ground
  const crowd = crowdTile(i, j, groundPoint);
  if (crowd) writeFileSync(join(fresh, 'crowd.bin'), crowd.file);
  writeFileSync(join(fresh, 'part.json'), JSON.stringify({ part: name, walk: 'walk.bin', ...(crowd ? { crowd: 'crowd.bin' } : {}), meshes: [], instances: [], materials: [] }));
  if (!existsSync(dir)) renameSync(fresh, dir);
  else {
    for (const f of ['walk.bin', 'part.json', ...(crowd ? ['crowd.bin'] : [])]) renameSync(join(fresh, f), join(dir, f));
    if (!crowd) rmSync(join(dir, 'crowd.bin'), { force: true });
    rmSync(fresh, { recursive: true, force: true });
  }

  const gz = gzipSync(file, { level: 9 }).length;
  const goneText = Object.entries(gone).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${k} ${n}`).join(', ') || 'nothing';
  console.log(`${name}: ${sec()} s, ${mb()} MB at most, ${file.length} bytes (${gz} gzipped), heights ${head.heights} ${(base).toFixed(1)}..${hi.toFixed(1)} m${per > 1 ? ` in ${per} mm` : ''} (${S.none} samples without ground, ${S.grown} grown), ` +
    `${circles.length} circles (${circles.length - heavyC} light), ${boxes.length} boxes (${boxes.length - heavyB} light), ${own.length} outlines of ${corners.length / 2} corners (${counts.houses} house parts, ${counts.landmarks} landmark pieces; ${context.length} of the neighbours' near it), ` +
    `step ${step} m; missing: ${missing.join(', ') || 'nothing'}; doors: ${D.from.shop} shop doors and ${D.from.mat} mats, entries and gates (${rects.length - D.rects.length} of the neighbours' near it), ${byDoor} things before them taken out; walk: ${walkText}; taken out: ${goneText}`);
  // WALK_DEBUG=<file> ({tile} in it becomes i_j): what each kept circle and box is, and what was taken out and why, for looking into it
  if (process.env.WALK_DEBUG) writeFileSync(process.env.WALK_DEBUG.replace("{tile}", key), JSON.stringify({
    kept: Object.fromEntries([['c', circles], ['b', boxes]].map(([k, L]) => [k, L.map((e) => [...e.v.map((v) => +v.toFixed(4)), e.kind, e.light ? 1 : 0, e.street ? 1 : 0, e.label])])),
    dropped: dropped.map(([k, e, why]) => [k, ...e.v.map((v) => +v.toFixed(4)), e.kind, e.light ? 1 : 0, e.street ? 1 : 0, e.label, why]),
  }));
  if (crowd) console.log(`${name}: ${crowd.text}`);
  if (process.env.WALK_TALLY) console.log(Object.entries(tally).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${k} ${n}`).join(', '));
  return { file: join(dir, 'walk.bin'), bytes: file.length, gz };
}

/** SF_CROWD_ONLY=1: only the crowd's file of a tile anew (crowd_tile.mjs, on the ground as drawn), beside its walk.bin as that is (part.json told of it if it wasn't) */
function crowdOnly(i, j) {
  const t0 = Date.now(), name = `walk@${i}_${j}`, dir = join(OUT, name), crowd = crowdTile(i, j, groundPoint);
  if (!crowd) { console.log(`${name}: no lines have their middle in it, no crowd file`); return; }
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'crowd.bin.new'), crowd.file); renameSync(join(dir, 'crowd.bin.new'), join(dir, 'crowd.bin'));
  const pj = join(dir, 'part.json');
  if (existsSync(pj)) { const j_ = JSON.parse(readFileSync(pj, 'utf8')); if (!j_.crowd) { j_.crowd = 'crowd.bin'; writeFileSync(pj, JSON.stringify(j_)); } }
  console.log(`${name}: ${crowd.text} (${((Date.now() - t0) / 1000).toFixed(1)} s)`);
}

// ---------------------------------------------------------------- the tiles asked for

const asked = (process.env.SF_TILES ?? process.env.SF_TILE ?? '').trim().split(/\s+/).filter(Boolean).map((s) => {
  const t = s.split(',').map(Number);
  if (t.length !== 2 || !t.every(Number.isInteger)) throw new Error(`tile ${s}: i,j`);
  return t;
});
if (!asked.length) { console.error('SF_TILE=i,j or SF_TILES="i,j i,j ..." (SF_FINISH=fine|plain, SF_WALK_OUT=<folder>)'); process.exit(1); }
mkdirSync(OUT, { recursive: true });
const all = Date.now();
for (const [i, j] of asked) {
  if (i < -17 || i > 5 || j < -21 || j > 1) console.log(`walk@${i}_${j}: beyond the map's tiles (i -17..5, j -21..1), made anyway`);
  if (process.env.SF_CROWD_ONLY) crowdOnly(i, j); else tile(i, j);
}
if (asked.length > 1) console.log(`${asked.length} tiles in ${((Date.now() - all) / 1000).toFixed(0)} s, ${(process.resourceUsage().maxRSS / 1024).toFixed(0)} MB at most`);
