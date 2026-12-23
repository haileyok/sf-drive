#!/usr/bin/env node
/**
 * What the coupe (engine/src/drive.ts) runs into and drives on, for part coupe (engine/export/coupe.mjs puts both into its moves.json):
 *   solid.bin    the collision map that engine/src/solid.ts reads (format there): houses as their outlines (the tiles that part houses is built from),
 *                landmarks as the hulls of their feet (part landmarks); what stands as a circle or a box: in the nine tiles of the running city from
 *                the parts it draws there (items@i_j, props@i_j, trees@i_j, people), beyond them from parts props, items and trees. Heavy things
 *                (poles, trees, parked cars, planters, news boxes, benches) from what of each mesh lies between 0.15 and 1.25 m above its foot (a tree's
 *                trunk, a pole's shaft, a car's body; not a crown, a sign overhead or a kerb's drain); light ones (café tables and chairs, boards, crates,
 *                bikes, wheelie bins, people: her.ts stops at them, drive.ts knocks them aside) from what of each lies below 1.6 m, if it stands on the
 *                ground and is between 0.12 and 3 m across. Left out: what stands inside a house, and what new would stand before a door or cut off
 *                ground that one reaches with the map before (engine/export/coupe_walk.mjs: solid.before.bin, kept from the first run)
 *   ground.json  part ground's own surface as heights (solid.ts Heights): every 0.5 m round the block (rings A and B), every 2 m out to ring C
 *   node engine/export/coupe_solid.mjs [--out folder] [--before <solid.bin>]
 * Scene coordinates (world minus ORIGIN).
 */
import { readFileSync, writeFileSync, existsSync, openSync, readSync, closeSync, mkdirSync, readdirSync, copyFileSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { PARTS, ORIGIN } from './part.mjs';
import { groundAt } from './props_ground.mjs';
import { check, readSolid } from './coupe_walk.mjs';
import { encode, round, stepOf } from './solid_file.mjs';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const OUT = arg('out', join(homedir(), 'scratch-ref/sf-drive/work/props/coupe'));
const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
const BLOCK = [700, 2010, 960, 2260], TILE = 256;
/** how far round the block things go into the map (ring C), and the fine ground (rings A and B) */
const REACH = 460, FINE = 135;
const BOX = [BLOCK[0] - REACH, BLOCK[1] - REACH, BLOCK[2] + REACH, BLOCK[3] + REACH];
/** the band of a thing's height that counts, above its foot; what is wider than this is not one thing (merged, or a mistake) */
const BAND = [0.15, 1.25], WIDEST = 9;
/** what does not stop a car */
const SOFT = /grass|weed|flower|leaves|leaf|litter|paper|sticker|flyer|tape|hose|cable|wire|ivy|vine|moss|puddle|stain|shadow|marking|chalk|graffiti|poster|blade|sign_face/i;
const CELL = 8;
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
/** the nine tiles of the running city, world: there the scene draws parts items@i_j, props@i_j, trees@i_j and people, beyond them the old parts props, items, trees */
const NINE = [ORIGIN[0] - 1.5 * TILE, ORIGIN[2] - 1.5 * TILE, ORIGIN[0] + 1.5 * TILE, ORIGIN[2] + 1.5 * TILE];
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
  for (const f of ['recipes.py', ...readdirSync(dir).filter((f) => /^recipes_.*\.py$/.test(f))]) {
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

mkdirSync(OUT, { recursive: true });
const sx = (x) => x - ORIGIN[0], sz = (z) => z - ORIGIN[2];
/** circles { v: [x, z, r, lo, hi], light, kind, fresh }, boxes { v: [x, z, half along, half across, cos, sin, lo, hi], ... }; fresh: not in the map before */
const circles = [], boxes = [], polys = [], corners = [];
const tally = {};
const bump = (k) => { tally[k] = (tally[k] ?? 0) + 1; };

// ---------------------------------------------------------------- buildings

/** the tiles of part houses: round7's, and ring C's rows north of them (houses.ts) */
const NORTH = join(homedir(), 'scratch-ref/sf-drive/work/houses/ringc/out/buildings');
for (let j = Math.floor(BOX[1] / TILE); j <= Math.floor(BOX[3] / TILE); j++)
  for (let i = Math.floor(BOX[0] / TILE); i <= Math.floor(BOX[2] / TILE); i++) {
    const f = [join(R7, 'data/buildings', `${i}_${j}.json`), join(NORTH, `${i}_${j}.json`)].find(existsSync);
    if (!f) continue;
    for (const b of JSON.parse(readFileSync(f, 'utf8')).buildings ?? []) {
      if (b.landmark) { bump('house under a landmark'); continue; }
      for (const p of b.parts ?? []) {
        const r = p.ring;
        if (!r || r.length < 6) continue;
        let inBox = false;
        for (let k = 0; k < r.length; k += 2) { const x = r[k] + i * TILE, z = r[k + 1] + j * TILE; if (x > BOX[0] && x < BOX[2] && z > BOX[1] && z < BOX[3]) inBox = true; }
        if (!inBox) continue;
        const first = corners.length / 2;
        for (let k = 0; k < r.length; k += 2) corners.push(sx(r[k] + i * TILE), sz(r[k + 1] + j * TILE));
        polys.push([first, r.length / 2, p.y0 - 1, p.y1]);
        bump('house part');
      }
    }
  }

/**
 * Landmarks (part landmarks, drawn in scene coordinates): each mesh split into the buildings it holds as houses.ts does (pieces joined by triangles, then pieces whose boxes
 * come within 1.5 m), and each such building's outline is the hull of its points up to 4 m above its lowest: what a car meets at its foot.
 */
function landmarks() {
  const D = join(PARTS, 'landmarks');
  if (!existsSync(join(D, 'part.json'))) { console.log('no part landmarks'); return; }
  const j = JSON.parse(readFileSync(join(D, 'part.json'), 'utf8')), bin = readFileSync(join(D, j.bin ?? 'part.bin'));
  const S = [sx(BOX[0]), sz(BOX[1]), sx(BOX[2]), sz(BOX[3])];
  const hull = (P) => {
    P.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]), lo = [], up = [];
    for (const p of P) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    for (let i = P.length - 1; i >= 0; i--) { const p = P[i]; while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
    return lo.slice(0, -1).concat(up.slice(0, -1));
  };
  for (const m of j.meshes) {
    if (/far land|^bay$|^bridge|tunnel|water|sea/.test(m.name)) continue;
    const f = new Float32Array(bin.buffer, bin.byteOffset + m.pos, m.verts * 3), I = new Uint32Array(bin.buffer, bin.byteOffset + m.idx, m.tris * 3);
    let any = false;
    for (let v = 0; v < m.verts && !any; v++) any = f[v * 3] > S[0] && f[v * 3] < S[2] && f[v * 3 + 2] > S[1] && f[v * 3 + 2] < S[3];
    if (!any) continue;
    const up = new Int32Array(m.verts).map((_, i) => i), root = (i) => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; };
    const join2 = (a, b) => { a = root(a); b = root(b); if (a !== b) up[a] = b; };
    for (let t = 0; t < I.length; t += 3) { join2(I[t], I[t + 1]); join2(I[t], I[t + 2]); }
    const box = new Map();
    for (let v = 0; v < m.verts; v++) {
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
    for (let v = 0; v < m.verts; v++) {
      const g = root(v), y = f[v * 3 + 1];
      top.set(g, Math.max(top.get(g) ?? -Infinity, y));
      if (y <= low.get(g) + 4) (pts.get(g) ?? pts.set(g, []).get(g)).push([f[v * 3], f[v * 3 + 2]]);
    }
    for (const [g, P] of pts) {
      if (P.length < 3) continue;
      const h = hull(P);
      if (h.length < 3) continue;
      if (!h.some(([x, z]) => x > S[0] && x < S[2] && z > S[1] && z < S[3])) continue;
      if (top.get(g) - low.get(g) < 0.3) continue;
      const first = corners.length / 2;
      for (const [x, z] of h) corners.push(x, z);
      polys.push([first, h.length, low.get(g) - 0.5, top.get(g)]);
      bump(`landmark ${m.name}`);
    }
  }
}
landmarks();

// ---------------------------------------------------------------- the drawn ground as heights

/**
 * Heights of part ground's surface on a grid over a world box, mm above its lowest; 65535 where it has none (inside houses). `grow` rings of cells round what there
 * is take the mean of their known neighbours, so that a wheel by a wall still finds the ground (Infinity: every cell, for the last grid, so that the car never asks
 * beyond it inside ring C).
 */
function heights(box, step, grow) {
  const g = groundAt(box), nx = Math.floor((box[2] - box[0]) / step) + 1, nz = Math.floor((box[3] - box[1]) / step) + 1, h = new Float64Array(nx * nz);
  let lo = 1e9, none = 0;
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { const y = g(box[0] + i * step, box[1] + k * step); h[k * nx + i] = y ?? NaN; if (y === null) none++; else lo = Math.min(lo, y); }
  for (let ring = 0; ring < grow && none > 0; ring++) {
    const was = h.slice();
    let filled = 0;
    for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
      if (!Number.isNaN(was[k * nx + i])) continue;
      let sum = 0, n = 0;
      for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) { const ii = i + a, kk = k + b; if (ii < 0 || kk < 0 || ii >= nx || kk >= nz) continue; const v = was[kk * nx + ii]; if (!Number.isNaN(v)) { sum += v; n++; } }
      if (n) { h[k * nx + i] = sum / n; filled++; }
    }
    none -= filled;
    if (!filled) break;
  }
  const base = Math.floor(lo * 10) / 10, H = new Uint16Array(nx * nz);
  for (let n = 0; n < H.length; n++) H[n] = Number.isNaN(h[n]) ? 65535 : Math.max(0, Math.min(65534, Math.round((h[n] - base) * 1000)));
  return { x0: sx(box[0]), z0: sz(box[1]), step, nx, nz, base, data: Buffer.from(H.buffer).toString('base64'), none, h };
}
const t0 = Date.now();
const fine = heights([BLOCK[0] - FINE, BLOCK[1] - FINE, BLOCK[2] + FINE, BLOCK[3] + FINE], 0.5, 3);
const coarse = heights(BOX, 2, Infinity);
writeFileSync(join(OUT, 'ground.json'), JSON.stringify({ ground: { ...fine, h: undefined }, coarse: { ...coarse, h: undefined } }));
/** the drawn ground's height at a scene point (the nearest sample, fine before coarse), NaN where there is none */
const groundY = (x, z) => {
  for (const G of [fine, coarse]) {
    const i = Math.round((x - G.x0) / G.step), k = Math.round((z - G.z0) / G.step);
    if (i < 0 || k < 0 || i >= G.nx || k >= G.nz) continue;
    let y = G.h[k * G.nx + i];
    // a thing's foot stands at a kerb or a wall's foot: the nearest drawn sample round it counts too
    for (let d = 1; Number.isNaN(y) && d <= 2; d++) for (let a = -d; a <= d && Number.isNaN(y); a++) for (let b = -d; b <= d && Number.isNaN(y); b++) { const ii = i + a, kk = k + b; if (ii >= 0 && kk >= 0 && ii < G.nx && kk < G.nz) y = G.h[kk * G.nx + ii]; }
    if (!Number.isNaN(y)) return y;
  }
  return NaN;
};



// ---------------------------------------------------------------- things that stand

/** the map before (what she walks through now): its circles and boxes, to tell what is new (coupe_walk.mjs takes out only new things) */
const BEFORE = arg('before', join(OUT, 'solid.before.bin'));
if (!existsSync(BEFORE) && existsSync(join(OUT, 'solid.bin'))) copyFileSync(join(OUT, 'solid.bin'), BEFORE);
const before = existsSync(BEFORE) ? readSolid(readFileSync(BEFORE)) : { circles: [], boxes: [], polys: [], corners: [] };
const twinKey = (x, z) => `${Math.round(x * 20)},${Math.round(z * 20)}`;
const had = { c: new Set(before.circles.map((e) => twinKey(e[0], e[1]))), b: new Set(before.boxes.map((e) => twinKey(e[0], e[1]))) };
/** the ground for the light things' rule: the tiles' heights for whoever walks (props_ground.mjs) */
const groundExact = groundAt(BOX);

/**
 * What a mesh is: 'light', 'heavy' (from the band above its foot as before, else as light things are), 'shrub' (light if high enough), 'old' (the old rule: heavy
 * from the band, nothing else), or null (nothing to bump into).
 */
function sortOf(part, name) {
  if (part === 'people') return /^(near: [^']+|the café woman)$/.test(name) ? 'light' : null;     // not her old figure, nor the coupe that stood there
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

/** Per mesh: its box between BAND above its foot (model y = 0) and its top (the old rule), or null if it has none there. */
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

/** the parts to read, and which of their instances count: in the nine tiles the tiled parts, beyond them the old ones */
const SOURCES = [];
for (const base of ['props', 'items', 'trees']) {
  for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) SOURCES.push({ part: `${base}@${i}_${j}`, base, nine: true });
  SOURCES.push({ part: base, base, nine: false });
}
SOURCES.push({ part: 'people', base: 'people', nine: true });
const inNine = (x, z) => x >= NINE[0] && x < NINE[2] && z >= NINE[1] && z < NINE[3];

/** a shape for the map: a circle if small and round, else a box turned as the model is (M its matrix; f a box in model x, z; lo, hi world) */
function put(M, f, lo, hi, light, kind, label, street = false) {
  const ax = Math.hypot(M[0], M[8]), az = Math.hypot(M[2], M[10]);
  const cxl = (f.x0 + f.x1) / 2, czl = (f.z0 + f.z1) / 2, hw = ((f.x1 - f.x0) / 2) * ax, hl = ((f.z1 - f.z0) / 2) * az;
  const x = M[0] * cxl + M[2] * czl + M[3], z = M[8] * cxl + M[10] * czl + M[11];
  if (Math.max(hw, hl) < 0.45 && Math.max(hw, hl) < 1.6 * Math.max(0.02, Math.min(hw, hl))) {
    circles.push({ v: [x, z, Math.max(0.05, Math.max(hw, hl)), lo, hi], light, kind, street, fresh: light || !had.c.has(twinKey(x, z)) });
    bump(`${label} ${light ? 'light ' : ''}circle ${kind}`);
  } else {
    const s = M[2] / az, c = M[10] / az;
    boxes.push({ v: [x, z, Math.max(0.05, hl), Math.max(0.05, hw), c, s, lo, hi], light, kind, street, fresh: light || !had.b.has(twinKey(x, z)) });
    bump(`${label} ${light ? 'light ' : ''}box ${kind}`);
  }
}

for (const { part, base, nine } of SOURCES) {
  const dir = join(PARTS, part);
  if (!existsSync(join(dir, 'part.json'))) { console.log(`no part ${part}`); continue; }
  const j = JSON.parse(readFileSync(join(dir, 'part.json'), 'utf8')), fd = openSync(join(dir, j.bin ?? 'part.bin'), 'r');
  const take = (q) => { const x = q.m[3] + ORIGIN[0], z = q.m[11] + ORIGIN[2]; return x > BOX[0] && x < BOX[2] && z > BOX[1] && z < BOX[3] && (base === 'people' || nine === inNine(x, z)); };
  const meshes = new Map(), lows = new Map();
  const mesh = (k) => {
    let m = meshes.get(k);
    if (m === undefined) {
      const d = j.meshes[k], sort = sortOf(base, d.name);
      m = { name: d.name, kind: base === 'people' ? 'person' : d.name.replace(/^fine /, '').replace(/[.\s].*$/, ''), sort, P: null, I: null, band: null };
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
    const key = `${k}:${ay.toFixed(2)}`;
    let f = lows.get(key);
    if (f === undefined) {
      const m = mesh(k), d = j.meshes[k];
      if (!m.I) { const b = Buffer.alloc(d.tris * 12); readSync(fd, b, 0, b.length, d.idx); m.I = new Uint32Array(b.buffer, b.byteOffset, d.tris * 3); }
      f = lowBox(m.P, m.I, ay);
      lows.set(key, f);
    }
    return f;
  };
  for (const q of j.instances) {
    if (!take(q)) continue;
    const m = mesh(q.mesh);
    if (!m.sort) continue;
    const M = q.m, ax = Math.hypot(M[0], M[8]), az = Math.hypot(M[2], M[10]), ay = Math.hypot(M[1], M[5], M[9]);
    if (!(ax > 0 && az > 0)) continue;
    // as before: the band above its foot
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

// ---------------------------------------------------------------- what stands inside a house is out of reach

{
  const C = 16, idx = new Map(), bb = [];
  polys.forEach(([first, count], n) => {
    let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9;
    for (let k = first; k < first + count; k++) { x0 = Math.min(x0, corners[k * 2]); x1 = Math.max(x1, corners[k * 2]); z0 = Math.min(z0, corners[k * 2 + 1]); z1 = Math.max(z1, corners[k * 2 + 1]); }
    bb.push([x0, z0, x1, z1]);
    for (let gx = Math.floor(x0 / C); gx <= Math.floor(x1 / C); gx++) for (let gz = Math.floor(z0 / C); gz <= Math.floor(z1 / C); gz++) { const k = `${gx},${gz}`; (idx.get(k) ?? idx.set(k, []).get(k)).push(n); }
  });
  const inside = (x, z) => {
    for (const n of idx.get(`${Math.floor(x / C)},${Math.floor(z / C)}`) ?? []) {
      const b = bb[n];
      if (x < b[0] || x > b[2] || z < b[1] || z > b[3]) continue;
      const [first, count] = polys[n];
      let o = false;
      for (let i = 0, k = count - 1; i < count; k = i++) {
        const xi = corners[(first + i) * 2], zi = corners[(first + i) * 2 + 1], xk = corners[(first + k) * 2], zk = corners[(first + k) * 2 + 1];
        if (zi > z !== zk > z && x < ((xk - xi) * (z - zi)) / (zk - zi) + xi) o = !o;
      }
      if (o) return true;
    }
    return false;
  };
  const nc = circles.length, nb = boxes.length;
  for (const L of [circles, boxes]) { let w = 0; for (const e of L) if (!inside(e.v[0], e.v[1])) L[w++] = e; L.length = w; }
  tally['inside a house'] = nc - circles.length + nb - boxes.length;
}

// ---------------------------------------------------------------- nothing new before a door or across her way

// as the file will have them, so that what is checked here holds for it
const STEP = stepOf(circles.map((e) => e.v), boxes.map((e) => e.v), corners);
round(circles.map((e) => e.v), boxes.map((e) => e.v), corners, STEP);
{
  const { drop, report } = check(before, { circles: circles.map((e) => e.v), boxes: boxes.map((e) => e.v), polys, corners }, (kind, n) => { const e = (kind === 'c' ? circles : boxes)[n]; return !e.fresh ? 0 : e.light ? 3 : e.street ? 1 : 2; }, console.log, (kind, n) => (kind === 'c' ? circles : boxes)[n].kind);
  const gone = {};
  for (const [kind, L] of [['c', circles], ['b', boxes]]) { let w = 0; L.forEach((e, n) => { if (drop.has(kind + n)) gone[e.kind] = (gone[e.kind] ?? 0) + 1; else L[w++] = e; }); L.length = w; }
  console.log(`walk: ${report.doors}`); console.log(`walk: ${report.flood}`);
  console.log(`walk: taken out ${Object.entries(gone).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${k} ${n}`).join(', ') || 'nothing'}`);
}
// heavy ones first, then the light ones (solid.ts: the circles and boxes from heavyCircles, heavyBoxes on are light)
for (const L of [circles, boxes]) L.sort((a, b) => a.light - b.light);
const heavyC = circles.findIndex((e) => e.light), heavyB = boxes.findIndex((e) => e.light);

// ---------------------------------------------------------------- the map's cells and the file

const X0 = sx(BOX[0]), Z0 = sz(BOX[1]), NX = Math.ceil((BOX[2] - BOX[0]) / CELL), NZ = Math.ceil((BOX[3] - BOX[1]) / CELL);
const cells = Array.from({ length: NX * NZ }, () => []);
const into = (x0, z0, x1, z1, e) => {
  const i0 = Math.max(0, Math.floor((x0 - X0) / CELL)), i1 = Math.min(NX - 1, Math.floor((x1 - X0) / CELL)), k0 = Math.max(0, Math.floor((z0 - Z0) / CELL)), k1 = Math.min(NZ - 1, Math.floor((z1 - Z0) / CELL));
  for (let k = k0; k <= k1; k++) for (let i = i0; i <= i1; i++) cells[k * NX + i].push(e);
};
circles.forEach(({ v: [x, z, r] }, n) => into(x - r, z - r, x + r, z + r, (n << 2) | 0));
boxes.forEach(({ v: [x, z, hl, hw, c, s] }, n) => { const ex = Math.abs(s) * hl + Math.abs(c) * hw, ez = Math.abs(c) * hl + Math.abs(s) * hw; into(x - ex, z - ez, x + ex, z + ez, (n << 2) | 1); });
polys.forEach(([first, count], n) => {
  let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9;
  for (let k = first; k < first + count; k++) { x0 = Math.min(x0, corners[k * 2]); x1 = Math.max(x1, corners[k * 2]); z0 = Math.min(z0, corners[k * 2 + 1]); z1 = Math.max(z1, corners[k * 2 + 1]); }
  into(x0, z0, x1, z1, (n << 2) | 2);
});
const start = new Uint32Array(cells.length + 1);
cells.forEach((c, k) => { start[k + 1] = start[k] + c.length; });
const P = new Uint32Array(polys.length * 4), PH = new Float32Array(P.buffer);
polys.forEach(([first, count, lo, hi], n) => { P[n * 4] = first; P[n * 4 + 1] = count; PH[n * 4 + 2] = lo; PH[n * 4 + 3] = hi; });
const map = {
  circles: Float32Array.from(circles.flatMap((c) => c.v)), boxes: Float32Array.from(boxes.flatMap((b) => b.v)), polys: P, polyH: PH, corners: Float32Array.from(corners),
  x0: X0, z0: Z0, cell: CELL, nx: NX, nz: NZ, start, list: Uint32Array.from(cells.flat()),
  heavyCircles: heavyC < 0 ? circles.length : heavyC, heavyBoxes: heavyB < 0 ? boxes.length : heavyB, step: STEP,
};
const file = encode(map);
writeFileSync(join(OUT, 'solid.bin'), file);
// SOLID_KINDS=<file>: what each circle and box of the file is, for looking into it
if (process.env.SOLID_KINDS) writeFileSync(process.env.SOLID_KINDS, JSON.stringify(Object.fromEntries([['c', circles], ['b', boxes]].map(([k, L]) => [k, L.map((e) => `${e.kind}${e.street ? ' (street)' : ''}${e.fresh ? '' : ' (before)'}`)]))));

console.log(`solid.bin: ${circles.length} circles (${circles.length - map.heavyCircles} light), ${boxes.length} boxes (${boxes.length - map.heavyBoxes} light), ${polys.length} outlines of ${corners.length / 2} corners, ${NX} x ${NZ} cells of ${CELL} m, ${(file.length / 1024).toFixed(0)} kB`);
console.log(`ground.json: ${fine.nx} x ${fine.nz} at ${fine.step} m (${fine.none} without ground), ${coarse.nx} x ${coarse.nz} at ${coarse.step} m (${coarse.none} without), ${((fine.data.length + coarse.data.length) / 1e6).toFixed(2)} MB of base64, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
console.log(Object.entries(tally).sort((a, b) => b[1] - a[1]).slice(0, 90).map(([k, n]) => `${k} ${n}`).join(', '));
console.log(Object.entries(tally).filter(([k]) => k.startsWith('landmark')).map(([k, n]) => `${k} ${n}`).join(', '));
