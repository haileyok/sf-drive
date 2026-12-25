/**
 * Part `props@i_j` in either finish (CONTRACT.md, "The whole map"): what stands in the street of any of the city's tiles, from round7's props rows
 * (pipeline/streets*.py) and signals.json, in near forms, every one a thing of one fixed library: parked cars in the map's paint, signals and stop signs
 * where the data has them, lamps with their lights (at night), hydrants, meters, bins, signs, blades with the street's name, Muni stops, poles.
 * Trees and palms are part trees@i_j's. Signal lenses stay dark where part traffic lights them (every head whose group has a plan); heads.json says
 * where the heads stand. The lenses of a head whose group has a plan shine by themselves, each lit while its plan says so (signal_lenses.mjs,
 * wgsl/surfaces/signal.wgsl), near and far; with SF_LENSES=traffic they are dark and part traffic lights the nearest.
 *   SF_FINISH=plain SF_TILES="0,0 1,-3" node engine/export/props_plain.mjs      -> parts_plain/props@i_j
 *   SF_FINISH=fine SF_TILES="2,-3 -5,-9" node engine/export/props_plain.mjs       -> parts/props@i_j
 * Plain: near forms, street names at 512. Fine: the finest forms, names at full size, parked cars' front wheels turned as on a hill, roof racks and
 * stickers, poles dressed with stickers, bands and conduit (props_cars.mjs, props_poles.mjs). A row is the same thing of the same look in both, only
 * finer, the nine tiles round Columbus as all the others. A tile with nothing in it gets no part.
 *
 * Looks are chosen by a hash of the place, never by what else was made: the same row gives the same thing in every run, and a mesh that several tiles
 * use has the same name and content in each. The library is fixed: of the props manifest every look, but of parked cars one or two looks a body, of
 * scooters and parklets two (a parked car's near form is some 14 000 triangles; all looks of all bodies would be 640 000). On top of it a tile may have
 * a few more looks of parked cars and motorcycles, as its part of the city has them ("parked cars by district" below): cabs and company vans downtown,
 * vans and pick-ups in the Mission and the flats, small cars on the hills, cars under a cover, rows of motorcycles, now and then a boot on a wheel.
 * Parked cars whose middle comes nearer than 2.3 m to a drive lane's line, alongside it, are left out (they would stand where the traffic drives).
 */
import { readFileSync, existsSync, writeFileSync, rmSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join, relative } from 'node:path';
import { homedir } from 'node:os';
import { Part, ORIGIN, PARTS, FINISH, tilesOf, tileBox } from './part.mjs';
import { addGlb, readManifest, openGlb, flatten, PYTHON, CACHE } from './glb.mjs';
import { groundAt } from './props_ground.mjs';
import { utilityPoles, poleFoot } from './wires_poles.mjs';
import { CARD, lensesOf, lensWord, cardMaterial } from './signal_lenses.mjs';
import { carShape, rackMesh, decalMesh, bootMesh } from './props_cars.mjs';
import { POLE, poleDresser } from './props_poles.mjs';

const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
const CARS = process.env.SF_CARS ?? join(homedir(), 'scratch-ref/sf-drive/work/props/cars/out8');
const BASE_NAME = 'props', TILE7 = 256;
/** the moment of the signal plans that heads without a plan in part traffic show (props.mjs DEFAULT_TIME) */
const TIME = 26.6;
const FINE = FINISH === 'fine';
const TILES = tilesOf();
if (!TILES.length) throw new Error('SF_TILES="i,j i,j ..." or SF_TILE=i,j');

// ---------------------------------------------------------------- the library

const man = readManifest(join(R7, 'assets/props'));
if (existsSync(join(CARS, 'manifest.json'))) {
  const c = readManifest(CARS, { trees: false }), rel = (f) => f && relative(man.dir, join(CARS, f));
  for (const [k, e] of Object.entries(c.kinds)) if (/^(parked_)?car\.v\d+/.test(k)) man.kinds[k] = { ...e, glb: rel(e.glb), near: rel(e.near), mid: rel(e.mid) };
  for (const [k, n] of Object.entries(c.looks ?? {})) if (/^parked_car\.v\d+$/.test(k)) man.looks[k] = n;
  Object.assign(man.materials, c.materials);
}
/** Of these the library holds only the looks named (each with its own share): a body's common look; for vans and cabs a second with their livery. */
const ONLY = {
  'parked_car.v0': ['parked_car.v0.v0'], 'parked_car.v1': ['parked_car.v1.v0'], 'parked_car.v2': ['parked_car.v2.v0'], 'parked_car.v3': ['parked_car.v3.v0'],
  'parked_car.v4': ['parked_car.v4.v0'], 'parked_car.v5': ['parked_car.v5.v0'], 'parked_car.v6': ['parked_car.v6.v0'], 'parked_car.v7': ['parked_car.v7.v0', 'parked_car.v7.v3'],
  'parked_car.v8': ['parked_car.v8.v0'], 'parked_car.v9': ['parked_car.v9.v0'], 'parked_car.v10': ['parked_car.v10.v0', 'parked_car.v10.v3'],
  'scooter.v0': ['scooter.v0.v0'], 'scooter.v1': ['scooter.v1.v0'], 'parklet.v0': ['parklet.v0.v0', 'parklet.v0.v1'],
};
/**
 * Signs on one pole hang one over the other. The city's inventory tells what hangs on a pole but not how high, and on every third pole two signs crossed, or a sign and a signal
 * head. Heads and street names stay where they are; stop signs, then the bigger ones, choose first; each moves up or down by as little as it takes, not lower than one walks under
 * (2 m; 1.5 m where there is no other way) and not over the top of its post. The same sign twice in one place, facing one way, is one sign;
 * one that finds no room at all (one in fifteen on the crowded poles of signals) is left out.
 */
const HEAD_BOX = { signal_head_ped: [-0.25, 0.25, -0.22, 0.1, 0.3], signal_head_8: [-0.14, 0.14, -0.22, 0.26, 0.47], signal_head_12: [-0.18, 0.18, -0.22, 0.35, 0.62], signal_head_12bp: [-0.3, 0.3, -0.39, 0.35, 0.67] };
const POST_TOP = { sign_post: 3.05, signal_post: 3.6, bus_stop_pole: 3.0, meter: 1.6 };
function stacked(rows, heads, say) {
  const at = (x, y, z, hd, [x0, x1, z0, z1, h]) => ({ x, y, z, c: Math.cos(hd), s: Math.sin(hd), x0, x1, z0, z1, h });
  /** their outlines from above touch (separating axes, 1.5 cm between them) */
  const meet = (a, b) => {
    const pts = (q) => [[q.x0, q.z0], [q.x1, q.z0], [q.x1, q.z1], [q.x0, q.z1]].map(([u, v]) => [q.x + u * q.c + v * q.s, q.z - u * q.s + v * q.c]), A = pts(a), B = pts(b);
    for (const q of [a, b]) for (const [ux, uz] of [[q.c, -q.s], [q.s, q.c]]) { const on = (P) => P.map((p) => p[0] * ux + p[1] * uz), pa = on(A), pb = on(B); if (Math.min(...pa) > Math.max(...pb) + 0.015 || Math.min(...pb) > Math.max(...pa) + 0.015) return false; }
    return true;
  };
  const fixed = heads.map((h) => at(h.x, h.y, h.z, h.heading, HEAD_BOX[h.kind] ?? HEAD_BOX.signal_head_12)), posts = [], signs = [];
  for (const r of rows) {
    const { kind, n, x, z } = r, k = n[4] ?? 1;
    if (kind === 'street_blade') { const b = bladeName(n), l = bladeLength(b.text, b.big); fixed.push(at(x, n[1], z, n[3], b.big ? [-1.09 * l, 0.08 * l, -0.06, 0.01, 0.16] : [-0.5 * l, 0.5 * l, -0.04, 0.04, 0.16])); }
    else if (kind === 'sign') { const key = keyOf(kind, n[5] ?? 0, x, z), size = key && man.kinds[key]?.size; if (size) signs.push({ r, v: n[5] ?? 0, b: at(x, n[1], z, n[3], [-size[0] / 2 * k, size[0] / 2 * k, -0.02, 0, size[1] / 2 * k]) }); }
    else if (kind in POST_TOP || /_pole$|_post$|^lamp_|_mast$/.test(kind)) posts.push(r);
  }
  const cell = (b) => `${Math.round(b.x / 3)} ${Math.round(b.z / 3)}`, grid = new Map(), put = (b) => { const k = cell(b); (grid.get(k) ?? grid.set(k, []).get(k)).push(b); };
  const near = (b) => { const o = [], i = Math.round(b.x / 3), j = Math.round(b.z / 3); for (let u = -1; u < 2; u++) for (let v = -1; v < 2; v++) o.push(...(grid.get(`${i + u} ${j + v}`) ?? [])); return o; };
  fixed.forEach(put); const area = (q) => q.b.h * (q.b.x1 - q.b.x0); signs.sort((p, q) => (q.v === 0) - (p.v === 0) || area(q) - area(p) || q.b.y - p.b.y || p.b.x - q.b.x);
  for (const q of signs) {
    const b = q.b, round_ = near(b), hits = (o, y) => o.some((e) => Math.abs(e.y - y) < e.h + b.h + 0.015), others = round_.filter((o) => meet(o, b));
    if (hits(others, b.y)) {
      const twin = others.find((o) => o.v === q.v && o.c * b.c + o.s * b.s > 0.94 && Math.abs(o.y - b.y) < 0.12);
      if (twin) { q.r.n[1] = -1e4; say('signs twice in one place'); continue; }
      let post = null, d = 0.6; for (const p of posts) { const e = Math.hypot(p.x - b.x, p.z - b.z); if (e < d) { d = e; post = p; } }
      const foot = post ? post.n[1] : b.y - b.h - 2.1, top = foot + (post ? POST_TOP[post.kind] ?? 5.2 : 3.2), side = Math.max(0, b.x1 - 0.05), x = b.x, z = b.z; let to = null;
      // straight before the post, or held by its edge beside it
      for (const least of [2, 1.5]) for (const go of [0, side, -side]) {
        if (to !== null) break; b.x = x + go * b.c; b.z = z - go * b.s; const o = go ? round_.filter((e) => meet(e, b)) : others;
        for (let k = 0; k < 90 && to === null; k++) for (const y of [b.y - k * 0.02, b.y + k * 0.02]) if (y - b.h >= foot + least && y + b.h <= top && !hits(o, y)) { to = y; break; }
      }
      if (to === null && q.v !== 0) { q.r.n[1] = -1e4; say('signs left out, no room on their pole'); continue; }
      if (to === null) { b.x = x; b.z = z; say('stop signs that still cross'); } else { say(b.x === x ? 'signs moved up or down' : 'signs moved beside the post'); b.y = to; q.r.n[1] = to; q.r.x = b.x; q.r.z = b.z; }
    }
    b.v = q.v; put(b);
  }
  for (let i = rows.length - 1; i >= 0; i--) if (rows[i].kind === 'sign' && rows[i].n[1] === -1e4) rows.splice(i, 1);
}
/** Not this part's: trees and palms (part trees@i_j), their beds. */
const NOT_MINE = /^(tree|palm)_|^tree(bed|foot)$/;
const placeHash = (x, z) => (Math.imul(Math.round(x * 10), 73856093) ^ Math.imul(Math.round(z * 10), 19349663)) >>> 0;
const mix = (h) => { h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0; return Math.imul(h ^ (h >>> 13), 3266489917) >>> 0; };
/** The looks of a family (`hydrant.v0`): the library's, else the manifest's when it has two or more; null if none. */
function looksOf(fam) {
  if (ONLY[fam]) return ONLY[fam].filter((k) => k in man.kinds);
  const n = man.looks[fam] ?? 0;
  if (n < 2) return null;
  const out = [];
  for (let k = 0; k < n; k++) if (`${fam}.v${k}` in man.kinds) out.push(`${fam}.v${k}`);
  return out.length ? out : null;
}
/** One of a family's looks, by the place and each look's share. */
function pick(fam, x, z) {
  const list = looksOf(fam);
  if (!list) return null;
  const w = list.map((k) => man.kinds[k].share ?? 1), sum = w.reduce((a, b) => a + b, 0);
  let u = (mix(placeHash(x, z) ^ 0x9e3779b9) / 4294967296) * sum;
  for (let i = 0; i < list.length; i++) if ((u -= w[i]) < 0) return list[i];
  return list[list.length - 1];
}
function resolve(kind, variant) {
  const k = man.kinds;
  return `${kind}.v${variant}` in k ? `${kind}.v${variant}` : kind in k ? kind : `${kind}.v0` in k ? `${kind}.v0` : null;
}
/** The library's key for a row: its family's look, else the kind's, else the kind itself. Parked cars, scooters and parklets only from the library. */
function keyOf(kind, variant, x, z) {
  const key = pick(`${kind}.v${variant}`, x, z) ?? pick(kind, x, z) ?? resolve(kind, variant);
  if (key && /^(parked_car|scooter|parklet)\./.test(key) && !Object.values(ONLY).some((l) => l.includes(key))) return pick(`${kind}.v0`, x, z);
  return key;
}

// ---------------------------------------------------------------- parked cars by district

/**
 * Which cars park where. The round gives every parked car a body (row n[5]); here some of them take another, by the part of the city they stand in:
 * vans and pick-ups in the Mission and in the flats of SoMa, Mission Bay, Showplace Square and Dogpatch (company vans among them), cabs and delivery vans
 * downtown, small cars where the street is steep, now and then one under a cover in the quiet streets of the west. A car takes another body only where it
 * fits: its box, 15 cm wider all round, may not touch the largest box that any car beside it may have (decided by that car's place alone, in whichever
 * tile it stands: the same answer in every run and on both sides of a tile's edge). At the end of a row of cars, where nothing stands for some metres,
 * motorcycles and scooters stand across the kerb in a row instead of a car, on the busier streets; now and then a car has a boot on a wheel on the
 * street side. Every look named here is one of the manifests' (cars: out8, motorcycles: round7's props), every company on them invented; the looks
 * beyond the library add at most EXTRA_TRIS triangles of near forms to a tile.
 */
const DISTRICTS = {
  downtown: { at: [[1150, 1150, 750], [950, 750, 500], [1450, 700, 450]], change: 0.5, moto: 0.07,
    mix: [['parked_car.v0.v4', 0.13], ['parked_car.v2.v4', 0.07], ['parked_car.v10.v3', 0.06], ['parked_car.v7.v3', 0.1], ['parked_car.v7.v6', 0.07], ['parked_car.v7.v8', 0.05],
      ['parked_car.v0.v0', 0.14], ['parked_car.v4.v0', 0.14], ['parked_car.v2.v0', 0.12], ['parked_car.v1.v0', 0.12]] },
  mission: { at: [[-420, -1600, 650], [-250, -2500, 750]], change: 0.45, moto: 0.06,
    mix: [['parked_car.v7.v0', 0.12], ['parked_car.v7.v1', 0.08], ['parked_car.v7.v4', 0.04], ['parked_car.v7.v6', 0.04], ['parked_car.v6.v0', 0.14], ['parked_car.v6.v1', 0.1],
      ['parked_car.v10.v0', 0.1], ['parked_car.v9.v0', 0.08], ['parked_car.v0.v0', 0.1], ['parked_car.v1.v0', 0.1], ['parked_car.v2.v0', 0.1]] },
  flats: { at: [[1000, -550, 600], [550, -150, 450], [1550, -1900, 800], [1450, -2850, 700]], change: 0.5, moto: 0.03,
    mix: [['parked_car.v7.v0', 0.14], ['parked_car.v7.v2', 0.1], ['parked_car.v7.v5', 0.06], ['parked_car.v7.v8', 0.05], ['parked_car.v6.v0', 0.16], ['parked_car.v6.v2', 0.1],
      ['parked_car.v3.v0', 0.1], ['parked_car.v10.v0', 0.09], ['parked_car.v0.v0', 0.1], ['parked_car.v9.v0', 0.1]] },
  steep: { change: 0.55, moto: 0,
    mix: [['parked_car.v8.v0', 0.3], ['parked_car.v8.v1', 0.12], ['parked_car.v1.v0', 0.28], ['parked_car.v4.v0', 0.1], ['parked_car.v2.v0', 0.1], ['parked_car.v0.v0', 0.1]] },
};
/** cars under a cover: of every car, so many (more in the west); a boot on a wheel; motorcycles and scooters, of their rows */
const COVERED = [['parked_car.v8.v2', 0.5], ['parked_car.v9.v2', 0.5]], COVER = 0.012, COVER_WEST = 0.035, BOOT = 0.004, BOOT_DOWNTOWN = 0.009;
const MOTOS = [['scooter.v1.v0', 0.3], ['scooter.v1.v2', 0.25], ['scooter.v1.v3', 0.15], ['scooter.v0.v0', 0.15], ['scooter.v0.v1', 0.15]];
const MOTO_PAINT = [0x101010, 0x101010, 0xe8e6e0, 0x8a1c1c, 0x1c2f5a, 0x5c6066, 0x9fd3c7, 0xc9a227, 0x2d4a2b];
/** how much of a district a place is in, 0..1: its nearest middle, the full weight within half its radius, nothing beyond it */
function districtOf(name, x, z) {
  let w = 0;
  for (const [cx, cz, r] of DISTRICTS[name].at) w = Math.max(w, Math.min(1, Math.max(0, (1 - Math.hypot(x - cx, z - cz) / r) * 2)));
  return w;
}
/** the west's quiet streets: from x -1200 m westwards */
const westOf = (x) => Math.min(1, Math.max(0, (-1200 - x) / 800));
const sizeOf = (key) => man.kinds[key]?.size ?? [2.1, 1.5, 4.7];
/** one of a list of [key, weight] by u in 0..1 */
const draw = (list, u) => { const sum = list.reduce((a, [, w]) => a + w, 0); let t = u * sum; for (const [k, w] of list) if ((t -= w) < 0) return k; return list[list.length - 1][0]; };
/** the look a parked car would like by its place alone (null: it keeps the round's), and what else it gets */
function wish(n, x, z) {
  const h = mix(placeHash(x, z) ^ 0x2f6b1d), u = (bits) => ((h >>> bits) & 1023) / 1024, h2 = mix(h ^ 0x7a31), v = (bits) => ((h2 >>> bits) & 1023) / 1024;
  const steep = Math.min(1, Math.max(0, (Math.abs(n[7] ?? 0) - 0.07) / 0.08)), west = westOf(x);
  const boot = v(0) < BOOT + (BOOT_DOWNTOWN - BOOT) * districtOf('downtown', x, z);
  if (u(0) < COVER + (COVER_WEST - COVER) * west) return { key: draw(COVERED, u(10)), boot: false, why: 'under a cover' };
  // the district whose turn it is: each by its weight times how many of its cars change
  const low = Math.min(1, Math.max(0, (60 - (n[1] ?? 0)) / 30));     // the flats are low: Potrero Hill, in their circles, is not
  const tries = [['downtown', districtOf('downtown', x, z)], ['mission', districtOf('mission', x, z)], ['flats', districtOf('flats', x, z) * low], ['steep', steep]].map(([d, w]) => [d, w * DISTRICTS[d].change]);
  let t = u(20) * 1.0;
  for (const [d, p] of tries) { if (t < p) return { key: draw(DISTRICTS[d].mix, v(10)), boot, why: d }; t -= p; }
  return { key: null, boot, why: '' };
}
/** a car's box on the ground: middle, half length and width, heading */
const boxOf = (x, z, h, size, grow = 0) => ({ x, z, fx: Math.sin(h), fz: Math.cos(h), l: size[2] / 2 + grow, w: size[0] / 2 + grow });
function touch(a, b) {
  const dx = b.x - a.x, dz = b.z - a.z;
  for (const [nx, nz] of [[a.fx, a.fz], [a.fz, -a.fx], [b.fx, b.fz], [b.fz, -b.fx]]) {
    const ra = a.l * Math.abs(a.fx * nx + a.fz * nz) + a.w * Math.abs(a.fz * nx - a.fx * nz), rb = b.l * Math.abs(b.fx * nx + b.fz * nz) + b.w * Math.abs(b.fz * nx - b.fx * nz);
    if (Math.abs(dx * nx + dz * nz) > ra + rb) return false;
  }
  return true;
}
/**
 * The plan of a tile's parked cars: row -> { key, boot, why } for those that change or get something, and the rows of motorcycles to add. `around`: the
 * parked cars of the tile and some metres round it (their rows: n, x, z), `keyOf` the round's look of a row.
 */
function parkedPlan(rows, around, keyOf, bump) {
  const plan = new Map(), extra = [];
  const near = (r) => around.filter((o) => o !== r && Math.abs(o.x - r.x) < 9 && Math.abs(o.z - r.z) < 9 && Math.hypot(o.x - r.x, o.z - r.z) < 9);
  // the largest box that a car may have: its own look's or the one it wishes for
  const most = (o) => { const a = sizeOf(keyOf(o)), w = wish(o.n, o.x, o.z).key, b = w ? sizeOf(w) : a; return [Math.max(a[0], b[0]), 0, Math.max(a[2], b[2])]; };
  // whether a car would give way to a row of motorcycles, by its place and the cars round it alone: the end of a row (nothing along it within 4 m before or
  // behind its box), a flat street, nobody parked beside it, and the district's share
  const wants = new Map();
  const motoWish = (r) => {
    if (wants.has(r)) return wants.get(r);
    const own = sizeOf(keyOf(r)), others = near(r), fx = Math.sin(r.n[3]), fz = Math.cos(r.n[3]);
    const along = (o) => (o.x - r.x) * fx + (o.z - r.z) * fz, side = (o) => Math.abs((o.x - r.x) * fz - (o.z - r.z) * fx);
    const inRow = others.filter((o) => side(o) < 1.5), gap = (o) => Math.abs(along(o)) - own[2] / 2 - sizeOf(keyOf(o))[2] / 2;
    const lone = !inRow.some((o) => along(o) > 0 && gap(o) < 4) || !inRow.some((o) => along(o) < 0 && gap(o) < 4);
    const busy = Math.max(...['downtown', 'mission', 'flats'].map((d) => districtOf(d, r.x, r.z) * DISTRICTS[d].moto * (d === 'flats' ? Math.min(1, Math.max(0, (60 - r.n[1]) / 30)) : 1))), hm = mix(placeHash(r.x, r.z) ^ 0x6d07a1);
    const ok = lone && Math.abs(r.n[7] ?? 0) < 0.06 && !others.some((o) => side(o) > 1.5 && side(o) < 3.5 && Math.abs(along(o)) < 3) && (hm & 1023) / 1024 < busy;
    const out = ok ? { hm, count: 3 + ((hm >>> 10) % 3), fx, fz } : null;
    wants.set(r, out);
    return out;
  };
  for (const r of rows) {
    if (r.kind !== 'parked_car') continue;
    const w = wish(r.n, r.x, r.z), own = sizeOf(keyOf(r)), others = near(r);
    let key = w.key;
    if (key) {
      const size = sizeOf(key), mine = boxOf(r.x, r.z, r.n[3], size, 0.15);
      if ((size[2] > own[2] + 0.01 || size[0] > own[0] + 0.01) && others.some((o) => touch(mine, boxOf(o.x, o.z, o.n[3], most(o))))) { key = null; bump('parked cars that stay as they were: another would not fit'); }
    }
    // the end of a row on a busier street: motorcycles across the kerb instead, if no other car that would have them stands within 8 m with a smaller hash
    // and their boxes don't touch the largest boxes of the cars beside them
    const m = motoWish(r);
    if (m && !others.some((o) => Math.hypot(o.x - r.x, o.z - r.z) < 8 && motoWish(o) && motoWish(o).hm < m.hm)) {
      const bikes = [];
      for (let k = 0; k < m.count; k++) {
        const off = (k - (m.count - 1) / 2) * 1.05, hk = mix(m.hm ^ (k * 0x9e37)), key2 = draw(MOTOS, (hk & 1023) / 1024);
        bikes.push({ kind: 'scooter', key: key2, moto: true, x: r.x + m.fx * off, z: r.z + m.fz * off, base: r, turn: ((hk >>> 12) & 255) / 255 * 0.16 - 0.08, paint: MOTO_PAINT[(hk >>> 20) % MOTO_PAINT.length] });
      }
      // a bike stands across the row, up to 0.2 m further out than the car's middle (makeTile): its box, 10 cm wider, round that middle grown by 0.2
      const fits = bikes.every((b) => { const sz = sizeOf(b.key), bb = boxOf(b.x, b.z, r.n[3] + Math.PI / 2, [sz[0], 0, sz[2] + 0.4], 0.1); return !others.some((o) => touch(bb, boxOf(o.x, o.z, o.n[3], most(o)))); });
      if (fits) {
        extra.push(...bikes);
        plan.set(r, { key: null, gone: true, why: 'motorcycles' });
        bump(`rows of motorcycles and scooters instead of a car (${m.count})`);
        continue;
      }
      bump('rows of motorcycles that would not fit');
    }
    if (key || w.boot) plan.set(r, { key, boot: w.boot, why: w.why });
    if (key) bump(`parked cars as their district has them: ${w.why}`);
  }
  // the looks beyond the library's, the most wished for first, up to EXTRA_TRIS triangles of forms in the tile: the cars of those over stay as they were,
  // motorcycles over take the library's motorcycle or scooter
  const library = (k) => Object.values(ONLY).some((l) => l.includes(k)), extras = new Map();
  for (const p of [...plan.values(), ...extra]) if (p.key && !library(p.key)) extras.set(p.key, (extras.get(p.key) ?? 0) + 1);
  const keep = new Set();
  let tris = 0;
  for (const [k] of [...extras].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))) { const t = formTris(k); if (tris + t <= EXTRA_TRIS) { keep.add(k); tris += t; } }
  for (const p of plan.values()) if (p.key && extras.has(p.key) && !keep.has(p.key)) { p.key = null; bump('parked cars that stay as they were: too many looks in the tile'); }
  for (const m of extra) if (extras.has(m.key) && !keep.has(m.key)) m.key = m.key.startsWith('scooter.v1') ? 'scooter.v1.v0' : 'scooter.v0.v0';
  return { plan, extra };
}
/** Triangles of near forms that the looks beyond the library may add to a tile: a plain tile's own meshes stay under 0.4 M (they are at most 0.31 M
 *  without them). Counted in near forms in both finishes, so that both choose the same looks; the fine finish's are some six times as many (at most
 *  some 0.5 M on a fine tile's 1.8 M). */
const EXTRA_TRIS = 80000;
const formTris = (key) => { const l = man.kinds[key]?.lods ?? []; return l[Math.min(1, l.length - 1)]?.tris ?? 20000; };

// ---------------------------------------------------------------- forms

const nodesOf = new Map();
async function nodeNames(file) {
  if (!nodesOf.has(file)) nodesOf.set(file, existsSync(file) ? new Set((await openGlb(file)).json.nodes.map((n) => n.name)) : new Set());
  return nodesOf.get(file);
}
/** The near form of a key (its level 1, or its only one): [file, node]. */
async function nearForm(key) {
  const e = man.kinds[key], l = Math.min(1, e.lods.length - 1), node = e.lods[l].node;
  for (const f of [e.mid, e.glb, e.near].filter(Boolean)) {
    const file = join(man.dir, f);
    if ((await nodeNames(file)).has(node)) return [file, node];
  }
  throw new Error(`${key}: ${node} is in none of its files`);
}
/** The finest form of a key (its level 0): [file, node]. */
async function fineForm(key) {
  const e = man.kinds[key], node = e.lods[0].node;
  for (const f of [e.near, e.glb, e.mid].filter(Boolean)) {
    const file = join(man.dir, f);
    if ((await nodeNames(file)).has(node)) return [file, node];
  }
  throw new Error(`${key}: ${node} is in none of its files`);
}
const formOf = FINE ? fineForm : nearForm;

// ---------------------------------------------------------------- the fine finish: turned wheels, racks and stickers on parked cars (as props.mjs)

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
let STICKERS = null;
const stickers = () => (STICKERS ??= JSON.parse(execFileSync(PYTHON, ['-I', join(import.meta.dirname, 'props_stickers.py')], { input: JSON.stringify({ out: join(CACHE, 'stickers') }) }).toString()));
/** What a part dresses its parked cars with: a roof rack on some tall ones, a sticker or a permit in some windows; meshes made once a look (same name, same content in every tile). */
function carDresser(part, bump) {
  const RACK = part.material({ name: 'roof rack', base: [0.03, 0.03, 0.032], rough: 0.42, metal: 0 });
  const stickerMat = new Map(), extras = new Map();
  const stickerOf = (st) => stickerMat.get(st.file) ?? stickerMat.set(st.file, part.material({ name: `sticker ${st.file.replace(/^.*\/|\.png$/g, '')}`, color: part.picture(st.file), rough: 0.32, metal: 0 })).get(st.file);
  const extra = async (what, file, node, make) => { const k = `${what}>${file}>${node}`; if (!extras.has(k)) extras.set(k, make(await carShape(file, node))); return extras.get(k); };
  return async (file, node, key, M, word, h) => {
    const k = man.kinds[key], r = (bits) => ((h >>> bits) & 255) / 255;
    if (k.size[1] > 1.38 && r(3) < 0.25) {
      const m = await extra('rack', file, node, (sh) => rackMesh(part, sh, RACK, `${node} rack`));
      if (m !== null) { part.instance(m, M, { x: word }); bump('parked cars with a roof rack'); }
    }
    for (const [kind, x, chance, bits] of [['sticker', 0.27, 0.3, 11], ['permit', -0.42, 0.35, 19]]) {
      if (r(bits) >= chance) continue;
      const pool = stickers().filter((q) => q.kind === kind), st = pool[Math.floor(r(bits + 3) * pool.length) % pool.length];
      let m = null;
      for (const y of [0.55, 0.5, 0.62, 0.45, 0.7, 0.8]) {
        m = await extra(`${st.file}@${x},${y}`, file, node, (sh) => decalMesh(part, sh, st.w, st.h, x, y, stickerOf(st), `${node} ${kind} ${st.file.replace(/^.*\/|\.png$/g, '')} ${y}`));
        if (m !== null) break;
      }
      if (m !== null) { part.instance(m, M, { x: word }); bump(`parked cars with a ${kind}`); }
    }
  };
}

/** Car paint as a clear coat over flakes, coloured by the instance (engine/wgsl/surfaces/car_paint.wgsl). */
function always(slot, m) {
  if (slot === 'paint' || slot.startsWith('paint_')) return { ...m, family: 'car_paint', rough: 1, metal: 1, p: [0, 1, 0.55, 0.38, slot === 'paint' ? 0 : 1, 0, 0, 0, 0, 0, 0, 0] };
  return m;
}

/** Babylon's yaw-pitch-roll as props.ts make() has it, as the contract's rows of a 3x4 matrix, relative to the origin. */
function matrix(x, y, z, h, s, pitch = 0, roll = 0, sx = 1) {
  const cy = Math.cos(h), sy = Math.sin(h), cp = Math.cos(pitch), sp = Math.sin(pitch), cr = Math.cos(roll), sr = Math.sin(roll);
  const m = [s * (cr * cy + sr * sp * sy) * sx, s * sr * cp * sx, s * (-cr * sy + sr * sp * cy) * sx, s * (-sr * cy + cr * sp * sy), s * cr * cp, s * (sr * sy + cr * sp * cy), s * cp * sy, s * -sp, s * cp * cy];
  return [m[0], m[3], m[6], x - ORIGIN[0], m[1], m[4], m[7], y - ORIGIN[1], m[2], m[5], m[8], z - ORIGIN[2]];
}
const apply = (M, p) => [M[0] * p[0] + M[1] * p[1] + M[2] * p[2] + M[3], M[4] * p[0] + M[5] * p[1] + M[6] * p[2] + M[7], M[8] * p[0] + M[9] * p[1] + M[10] * p[2] + M[11]];
/** The instance word of a car for car_paint.wgsl and car_lamp.wgsl: paint 0xRRGGBB, dirt 0..15 in bits 24-27. */
const carWord = (paint, dirt) => (((paint & 0xffffff) || 1) | (Math.round(Math.min(1, Math.max(0, dirt)) * 15) << 24)) >>> 0;

// ---------------------------------------------------------------- lamps (props.mjs: pipeline/streets_lamps.py LENS and COLOR)

const LENS = {
  lamp_cobra: [[[0, 8.6, 2.5]], 0, 7.0], lamp_cobra_tall: [[[0, 10.4, 3.1]], 1, 13.0], lamp_cobra_double: [[[0, 10.4, 2.6], [0, 10.4, -2.6]], 1, 11.0],
  lamp_wood_arm: [[[0, 7.6, 2.0]], 2, 5.5], lamp_path_of_gold: [[[0, 9.6, 0], [0.75, 8.9, 0], [-0.75, 8.9, 0]], 3, 5.0],
  lamp_golden_triangle: [[[0.55, 4.9, 0], [-0.55, 4.9, 0]], 4, 3.2], lamp_dragon: [[[0, 4.9, 0]], 5, 4.2], lamp_acorn: [[[0, 3.8, 0]], 4, 3.4],
  signal_mast_lamp: [[[2.5, 9.0, 0]], 1, 9.0],
};
const COLOR = [[1.0, 0.76, 0.49], [1.0, 0.87, 0.72], [1.0, 0.55, 0.16], [1.0, 0.66, 0.28], [1.0, 0.74, 0.46], [1.0, 0.62, 0.30]];
const WHY = ['LED street lamp, 3000 K', 'LED street lamp, 4000 K', 'high-pressure sodium', 'Path of Gold globe', 'globe, warm white', 'dragon lantern'];
const SPOT = /^(lamp_cobra|lamp_wood_arm|signal_mast_lamp)/;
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

// Signal lenses, cd/m² when lit (props.mjs LIT)
const LIT = {
  lens_red: [7000, [1, 0.06, 0.02]], lens_yellow: [9000, [1, 0.42, 0.02]], lens_green: [8000, [0.08, 1, 0.62]],
  ped_hand: [3000, [1, 0.38, 0.06]], ped_walk: [3000, [0.86, 0.92, 1]], ped_count: [3000, [1, 0.38, 0.06]],
};
const sig = JSON.parse(readFileSync(join(R7, 'data/signals.json'), 'utf8'));
const groups = new Map();
for (const p of sig.intersections ?? sig.plans ?? []) p.phases.forEach((ph, i) => { for (const a of ph.approaches) { const g = groups.get(String(a)) ?? groups.set(String(a), { plan: p, phases: [] }).get(String(a)); g.phases.push(i); } });
/** What a head without a plan shows (props.mjs state()): green */
const headsByTile = new Map();
for (const h of sig.heads) {
  const i = Math.round((h.x - 830) / 256), j = Math.round((h.z - 2135) / 256), k = `${i},${j}`;
  (headsByTile.get(k) ?? headsByTile.set(k, []).get(k)).push(h);
}

// ---------------------------------------------------------------- the drive lanes, for parked cars in their way (props.mjs laneBeside)

const graph = JSON.parse(readFileSync(join(R7, 'data/roadgraph.json'), 'utf8'));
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
const LANE_ROOM = 2.3, laneSegs = new Map();
for (const e of graph.edges) {
  if (e.level !== 0) continue;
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
/** the nearest drive lane's line beside a parked car at (x, z) heading h (its line within 30 degrees of the car's), metres; Infinity if none */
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
/** which side of a parked car at (x, z) heading h the kerb is on, +1 right, -1 left: away from the nearest drive lane beside it (within 8 m), else the
 *  higher ground 1.6 m out (a kerb beyond a bike lane or a wide gutter, on a crowned street, would fool the ground alone) */
function kerbOf(ground, x, z, h, y) {
  const fx = Math.sin(h), fz = Math.cos(h);
  let best = 8, side = 0;
  for (const [ax, az, bx, bz] of laneSegs.get(Math.floor(x / 16) * 100003 + Math.floor(z / 16)) ?? []) {
    const ex = bx - ax, ez = bz - az, l = Math.hypot(ex, ez);
    if (l < 1e-6 || Math.abs((ex * fx + ez * fz) / l) < 0.87) continue;
    const t = ((x - ax) * ex + (z - az) * ez) / (l * l);
    if (t < -0.1 || t > 1.1) continue;
    const px = ax + ex * t - x, pz = az + ez * t - z, d = Math.hypot(px, pz);
    if (d < best) { best = d; side = px * fz - pz * fx > 0 ? -1 : 1; }        // the lane to the right (fz, -fx): the kerb on the left
  }
  if (side) return side;
  const g = (d) => ground(x + fz * d, z - fx * d, y) ?? y;
  return g(1.6) > g(-1.6) ? 1 : -1;
}

// ---------------------------------------------------------------- street names (props_blades.py, half size: no picture of a tile larger than 512)

const bladeLength = (text, big) => { const n = text.length + 2.5; return big ? Math.min(1.83, Math.max(1.07, n * 0.118)) : Math.min(0.92, Math.max(0.61, n * 0.075)); };
const bladeName = (n) => ({ text: String(n[6] ?? ''), block: Number(n[7] ?? 0), big: n[5] === 1 });
const bladeFile = (b) => join(CACHE, 'blades', `${b.text.replace(/[^A-Z0-9]+/gi, '_')}_${b.block}_${b.big ? 'big' : 'post'}${FINE ? '' : '_512'}.png`);

// ---------------------------------------------------------------- one tile

/** round7's utility poles by tile and row, as part wires has them */
let poles = null;
const poleOf = () => (poles ??= new Map(utilityPoles().poles.map((p) => [`${p.i}_${p.j}_${p.row}`, p])));

async function makeTile(ti, tj) {
  const t0 = Date.now(), box = tileBox(ti, tj), inside = (x, z) => x >= box[0] && x < box[2] && z >= box[1] && z < box[3];
  const name = `${BASE_NAME}@${ti}_${tj}`, count = new Map(), fell = new Map(), bump = (m, k, n = 1) => m.set(k, (m.get(k) ?? 0) + n);
  // the round's rows whose origin lies in the tile; the parked cars of it and of some metres round it (parkedPlan)
  const rows = [], around = [], PAD = 20;
  for (let j = Math.floor((box[1] - PAD) / TILE7); j <= Math.floor((box[3] + PAD - 1e-6) / TILE7); j++)
    for (let i = Math.floor((box[0] - PAD) / TILE7); i <= Math.floor((box[2] + PAD - 1e-6) / TILE7); i++) {
      const f = join(R7, 'data/props', `${i}_${j}.json`);
      if (!existsSync(f)) continue;
      for (const [kind, list] of Object.entries(JSON.parse(readFileSync(f, 'utf8')))) list.forEach((n, row) => {
        const x = n[0] + i * TILE7, z = n[2] + j * TILE7, r = { kind, n, x, z, at: `${i}_${j}_${row}` };
        if (inside(x, z)) rows.push(r);
        if (kind === 'parked_car' && x >= box[0] - PAD && x < box[2] + PAD && z >= box[1] - PAD && z < box[3] + PAD) around.push(r);
      });
    }
  const heads = headsByTile.get(`${ti},${tj}`) ?? [];
  const todo = rows.filter((r) => !NOT_MINE.test(r.kind));
  for (const r of rows) if (NOT_MINE.test(r.kind)) bump(count, 'trees and palms: part trees');
  if (!todo.length && !heads.length) { rmSync(join(PARTS, name), { recursive: true, force: true }); return { name, empty: true, ms: Date.now() - t0 }; }
  // a stable order (the files' order is the round's), so that the part comes out the same in every run
  todo.sort((a, b) => a.x - b.x || a.z - b.z || (a.kind < b.kind ? -1 : a.kind > b.kind ? 1 : 0));
  const { plan, extra } = parkedPlan(todo, around, (r) => keyOf(r.kind, r.n[5] ?? 0, r.x, r.z), (k) => bump(count, k));
  extra.forEach((m, k) => todo.push({ ...m, n: [m.x, m.base.n[1], m.z, m.base.n[3], 1, 0, m.paint, 0, 0], at: `${m.base.at} moto ${k}` }));

  stacked(todo, heads, (k, n) => bump(count, k, n));
  const part = new Part(name), meshes = new Map(), pieces = new Map(), lensMeshes = new Map(), lensMats = new Map();
  const dressCar = FINE ? carDresser(part, (k) => bump(count, k)) : null, dressPole = FINE ? poleDresser(part, (k) => bump(count, k)) : null;
  /** a head form's lenses that shine by themselves for a group: [[mesh, word]], each lens a mesh of its own with the word in its corners (one per form, slot
   *  and word: the same name and content wherever that group's heads stand) */
  const lensForms = new Map();
  const cardLenses = async (file, node, group) => {
    if (!lensForms.has(`${file}>${node}`)) lensForms.set(`${file}>${node}`, await lensesOf(file, node));
    const out = [];
    for (const [slot, g] of Object.entries(lensForms.get(`${file}>${node}`))) {
      const word = lensWord(slot, group), k = `${node} ${slot} ${word.toString(16)}`;
      if (!lensMeshes.has(k)) {
        if (!lensMats.has(slot)) lensMats.set(slot, cardMaterial(part, slot, man));
        lensMeshes.set(k, part.mesh({ name: `signal ${k}`, pos: Float32Array.from(g.pos), nrm: Float32Array.from(g.nrm), x: new Uint32Array(g.pos.length / 3).fill(word), idx: Uint32Array.from(g.idx), mat: lensMats.get(slot) }));
      }
      out.push([lensMeshes.get(k), word]);
    }
    return out;
  };
  const ground = groundAt([box[0] - 30, box[1] - 30, box[2] + 30, box[3] + 30]);
  const onGround = (x, y, z) => { const g = ground(x, z, y); return g !== null && Math.abs(g - y) < 0.3 ? g : y; };
  /** The mesh of a form; `tag` and `override` make a version with other materials (a lit lamp, a blade's name); `cut`: pieces cut out into meshes of their own (a parked car's front wheels), kept in `pieces`. */
  async function mesh(file, node, tag = '', override, cut) {
    const k = `${file}>${node}>${tag}${cut ? '>cut' : ''}`;
    if (!meshes.has(k)) {
      const both = (slot, m, g) => (override ? override(slot, always(slot, m), g) : always(slot, m));
      const r = await addGlb(part, file, { nodes: [node], materials: man.materials, tag: tag ? `${tag} ${node}` : '', override: both, prefix: tag ? `${tag} ` : '', col: true, cut: cut && (() => cut) });
      meshes.set(k, r.meshes.get(node));
      pieces.set(k, r.meshes);
    }
    return meshes.get(k);
  }
  async function lamp(kind, file, node, M) {
    const L = LENS[kind];
    if (!L) return null;
    const [lenses, cls, klm] = L, col = COLOR[cls], area = await areaOf(file, node);
    for (const p of lenses) {
      const pos = apply(M, p), spot = SPOT.test(kind);
      part.light({ kind: spot ? 'spot' : 'point', pos: pos.map((v) => +v.toFixed(3)), dir: [0, -1, 0], radius: spot ? 0.14 : 0.12, ...(spot ? { angle: [50, 76] } : {}), lumens: klm * 1000, color: col, when: 'night', why: `${WHY[cls]} (${kind})` });
    }
    const lm = klm * 1000 * lenses.length, nits = area > 0 ? Math.min(lm / (Math.PI * area), 60000) : 20000;
    return { tag: `${kind} lit`, override: (slot, m) => (slot === 'lamp_glow' ? { ...m, flags: [...m.flags, 'lit'], when: 'night', emit: col.map((c) => +(c * nits).toFixed(1)) } : m) };
  }
  // street names first (one picture per name and block)
  const jobs = new Map();
  for (const { kind, n } of todo) if (kind === 'street_blade') { const b = bladeName(n); if (b.text) jobs.set(bladeFile(b), { ...b, out: bladeFile(b), small: !FINE }); }
  if (jobs.size) execFileSync(PYTHON, ['-I', join(import.meta.dirname, 'props_blades.py')], { input: JSON.stringify([...jobs.values()]) });

  let drawn = 0;
  let BOOT_MAT = null, lastTurn = 0;
  const boots = new Map();
  for (const row of todo) {
    const { kind, n, at } = row, planned = plan.get(row);
    let { x, z } = row;
    if (kind === 'parked_car' && laneBeside(x, z, n[3]) < LANE_ROOM) { bump(count, 'parked cars left out of a drive lane'); continue; }
    if (planned?.gone) continue;
    if (row.moto) {                                                 // across the kerb, backed up to it, the front to the street, each a little turned
      const hd = row.base.n[3], kerb = kerbOf(ground, row.base.x, row.base.z, hd, n[1]);
      n[3] = hd - kerb * Math.PI / 2 + row.turn;
      x -= kerb * Math.cos(hd) * 0.2; z += kerb * Math.sin(hd) * 0.2; n[0] = x; n[2] = z;   // a car's middle is nearer the kerb than half a motorcycle
      // pitched as the ground falls from its back wheel to its front one (a crowned street)
      const L = sizeOf(row.key)[2] / 2 - 0.15, gx = Math.sin(n[3]), gz = Math.cos(n[3]);
      const back = ground(x - gx * L, z - gz * L, n[1]), front = ground(x + gx * L, z + gz * L, n[1]);
      if (back !== null && front !== null) n[7] = Math.max(-0.12, Math.min(0.12, Math.atan2(back - front, 2 * L)));
    }
    // a wooden pole stands, is turned and is of the model as part wires hangs its lines on it (wires_poles.mjs)
    const pole = kind === 'utility_pole' ? poleOf().get(at) : null;
    const key = pole ? pole.key : row.key ?? planned?.key ?? keyOf(kind, n[5] ?? 0, x, z);
    if (!key) { bump(fell, kind); continue; }
    const car = /^(parked_car|scooter|cable_)/.test(kind);
    const [file, node] = await formOf(key);
    let sx = 1, blade = null;
    if (kind === 'street_blade') { blade = bladeName(n); sx = bladeLength(blade.text, blade.big); }   // the model is 1 m long
    const M = pole ? matrix(x, poleFoot(ground, pole), z, pole.heading, 1) : matrix(x, onGround(x, n[1], z), z, n[3], n[4] ?? 1, car ? n[7] ?? 0 : 0, car ? n[8] ?? 0 : 0, sx);
    const lit = kind.startsWith('lamp_') || kind in LENS ? await lamp(key.replace(/\.v\d+.*$/, ''), file, node, M) : null;
    const named = blade?.text ? { tag: `blade ${blade.text} ${blade.block}${blade.big ? ' big' : ''}`, override: (slot, mat) => (slot === 'blade_face' ? { ...mat, color: part.picture(bladeFile(blade)), base: [1, 1, 1] } : mat) } : null;
    const wheels = FINE && kind === 'parked_car' ? frontWheels(key) : null;
    const m = await mesh(file, node, (lit ?? named)?.tag, (lit ?? named)?.override, wheels);
    if (m === undefined) { bump(fell, `${key} (empty)`); continue; }
    const more = {};
    if (kind === 'parked_car' || kind === 'scooter') {
      const h = mix(placeHash(x, z) ^ 0x51ed27);
      more.x = carWord(n[6] ?? 0xeceae5, 0.15 + ((h >>> 20) & 255) / 255 * 0.8);
      if (wheels) {
        // front wheels as San Francisco wants them on a hill: downhill into the kerb, uphill away from it; on the flat a little either way, or straight
        const kerb = kerbOf(ground, x, z, n[3], n[1]), pitch = n[7] ?? 0, d = ((h >>> 4) & 255) / 255;
        const a = Math.abs(pitch) > 0.03 ? kerb * (pitch > 0 ? 1 : -1) * (0.38 + 0.14 * d) : (d < 0.45 ? 0 : (d - 0.72) * 0.5);
        const got = pieces.get(`${file}>${node}>${(lit ?? named)?.tag ?? ''}>cut`);
        lastTurn = a;
        for (const w of wheels) if (got?.has(`${node} ${w.name}`)) { const wm = got.get(`${node} ${w.name}`); part.instance(wm, turned(M, w.pivot, a), { x: more.x }); drawn += part.json.meshes[wm].tris; }
        bump(count, Math.abs(a) > 0.3 ? 'parked wheels into or away from the kerb' : a ? 'parked wheels turned a little' : 'parked wheels straight');
      }
      if (FINE && kind === 'parked_car') await dressCar(file, node, key, M, more.x, h);
      // a boot on the front wheel on the street side, turned with it where the wheels are turned
      const fw = planned?.boot ? frontWheels(key) : null, r = man.kinds[key.replace(/^parked_car(\.v\d+)\..*/, 'car$1')]?.radius;
      if (fw && r) {
        const w = fw.find((q) => Math.sign(q.hub[0]) === -kerbOf(ground, x, z, n[3], n[1]));
        if (w) {
          BOOT_MAT ??= part.material({ name: 'wheel boot', base: [0.8, 0.56, 0.035], rough: 0.5, metal: 0 });
          const sd = Math.sign(w.hub[0]), bk = `boot ${sd > 0 ? 'right' : 'left'} ${r.toFixed(3)}`;
          if (!boots.has(bk)) boots.set(bk, bootMesh(part, BOOT_MAT, `wheel ${bk}`, r, sd));
          const a = wheels ? lastTurn : 0, W = turned(M, w.pivot, a), c = w.hub;
          const B = W.slice(); for (let i = 0; i < 3; i++) B[i * 4 + 3] = W[i * 4] * c[0] + W[i * 4 + 1] * c[1] + W[i * 4 + 2] * c[2] + W[i * 4 + 3];
          part.instance(boots.get(bk), B);
          bump(count, 'parked cars with a boot');
        }
      }
    }
    part.instance(m, M, more);
    if (FINE && POLE.test(kind)) await dressPole(kind, key, file, node, M, placeHash(x, z));
    bump(count, kind);
    drawn += part.json.meshes[m].tris;
  }

  // signal heads where the data has them; part traffic lights the lenses of those whose group has a plan
  const out = [];
  for (const h of heads) {
    const key = pick(`${h.kind}.v${h.variant ?? 0}`, h.x, h.z) ?? resolve(h.kind, h.variant ?? 0);
    if (!key) { bump(fell, h.kind); continue; }
    const [file, node] = await formOf(key), planned = groups.has(String(h.group));
    const on = planned ? '' : h.kind === 'signal_head_ped' ? 'ped_hand' : 'lens_green';
    const m = await mesh(file, node, on, (slot, mat) => (slot !== on ? mat : { ...mat, emit: LIT[slot][1].map((v) => +(v * LIT[slot][0]).toFixed(1)) }));
    const HM = matrix(h.x, h.y, h.z, h.heading, 1);
    part.instance(m, HM);
    if (CARD && planned) for (const [lm, word] of await cardLenses(file, node, groups.get(String(h.group)))) { part.instance(lm, HM, { x: word }); drawn += part.json.meshes[lm].tris; bump(count, 'lenses that shine by themselves'); }
    out.push({ group: String(h.group), kind: h.kind, key, node, file, x: h.x, z: h.z, m: HM.map((v) => +v.toFixed(5)) });
    bump(count, planned ? h.kind : `${h.kind} without a plan, lit`);
    drawn += part.json.meshes[m].tris;
  }
  writeFileSync(join(part.dir, 'heads.json'), JSON.stringify({ why: 'signal heads as drawn here, for the lit lenses of part traffic', moving: true, heads: out }));
  const own = part.json.meshes.reduce((s, q) => s + q.tris, 0);
  part.done();
  return { name, ms: Date.now() - t0, own, drawn, instances: part.json.instances.length, lights: part.json.lights.length, blades: jobs.size, count, fell };
}

for (const [i, j] of TILES) {
  const r = await makeTile(i, j);
  if (r.empty) { console.log(`${r.name}: nothing here (${r.ms} ms)`); continue; }
  console.log(`${r.name}: ${(r.ms / 1000).toFixed(1)} s, ${(r.own / 1e6).toFixed(3)} M triangles once per mesh${!FINE && r.own > 4e5 ? ' (OVER 0.4 M)' : ''}, ${(r.drawn / 1e6).toFixed(2)} M drawn, ${r.instances} instances, ${r.lights} lights, ${r.blades} street name pictures`);
  console.log(`  ${[...r.count].sort().map(([k, v]) => `${k} ${v}`).join(', ')}`);
  if (r.fell.size) console.log(`  without a model: ${[...r.fell].map(([k, v]) => `${k} ${v}`).join(', ')}`);
}
