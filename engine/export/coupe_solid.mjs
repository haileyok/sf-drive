#!/usr/bin/env node
/**
 * What the coupe (engine/src/drive.ts) runs into and drives on, for part coupe (engine/export/coupe.mjs puts both into its moves.json):
 *   solid.bin    the collision map that engine/src/solid.ts reads (format there): houses as their outlines (the tiles that part houses is built from),
 *                landmarks as the hulls of their feet (part landmarks); everything that stands in parts props, items and trees as a circle or a box,
 *                from what of each mesh lies between 0.15 and 1.25 m above its foot (a tree's trunk, a pole's shaft, a car's body, a bench; not a
 *                crown, a sign overhead or a kerb's drain), left out where it stands inside a house
 *   ground.json  part ground's own surface as heights (solid.ts Heights): every 0.5 m round the block (rings A and B), every 2 m out to ring C
 *   node engine/export/coupe_solid.mjs [--out folder]
 * Scene coordinates (world minus ORIGIN).
 */
import { readFileSync, writeFileSync, existsSync, openSync, readSync, closeSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { PARTS, ORIGIN } from './part.mjs';
import { groundAt } from './props_ground.mjs';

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
const itemLight = new Set();
{
  const dir = new URL('../../blender/items/', import.meta.url).pathname;
  for (const f of ['recipes.py', ...readdirSync(dir).filter((f) => /^recipes_.*\.py$/.test(f))]) {
    if (!existsSync(join(dir, f))) continue;
    for (const line of readFileSync(join(dir, f), 'utf8').split('\n')) {
      const m = line.match(/@kind\("([a-z_0-9]+)",[^"]*"([a-z_ ]+)"/);
      if (!m) continue;
      if (LIGHT.has(m[2]) || ANIMAL.test(m[1]) || (/grown=True/.test(line) && !/tree|maple/.test(m[1]))) itemLight.add(m[1]);
    }
  }
  for (const a of ['dog', 'cat', 'coyote', 'sandwich_board']) itemLight.add(a);
}

mkdirSync(OUT, { recursive: true });
const sx = (x) => x - ORIGIN[0], sz = (z) => z - ORIGIN[2];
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

/** Per mesh of a part: the box (model axes x and z) of its corners between BAND above its foot (y = 0), and its top; null if none. */
function footprints(part) {
  const dir = join(PARTS, part);
  if (!existsSync(join(dir, 'part.json'))) { console.log(`no part ${part}`); return null; }
  const j = JSON.parse(readFileSync(join(dir, 'part.json'), 'utf8')), fd = openSync(join(dir, j.bin ?? 'part.bin'), 'r');
  const used = new Set(j.instances.filter((q) => q.m[3] + ORIGIN[0] > BOX[0] && q.m[3] + ORIGIN[0] < BOX[2] && q.m[11] + ORIGIN[2] > BOX[1] && q.m[11] + ORIGIN[2] < BOX[3]).map((q) => q.mesh));
  const out = new Map();
  for (const k of used) {
    const m = j.meshes[k];
    const kind = m.name.replace(/^fine /, '').replace(/[.\s].*$/, '');
    if (SOFT.test(m.name) || KNOCKED.test(kind) || (part === 'items' && itemLight.has(kind))) { out.set(k, null); continue; }
    const b = Buffer.alloc(m.verts * 12); readSync(fd, b, 0, b.length, m.pos);
    const P = new Float32Array(b.buffer, b.byteOffset, m.verts * 3);
    let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9, lo = 1e9, top = -1e9;
    for (let v = 0; v < P.length; v += 3) {
      const y = P[v + 1];
      top = Math.max(top, y);
      if (y < BAND[0] || y > BAND[1]) continue;
      x0 = Math.min(x0, P[v]); x1 = Math.max(x1, P[v]); z0 = Math.min(z0, P[v + 2]); z1 = Math.max(z1, P[v + 2]); lo = Math.min(lo, y);
    }
    out.set(k, x0 > x1 ? null : { x0, x1, z0, z1, lo, top, name: m.name });
  }
  closeSync(fd);
  return { j, out };
}
for (const part of ['props', 'items', 'trees']) {
  const got = footprints(part);
  if (!got) continue;
  const { j, out } = got;
  for (const q of j.instances) {
    const f = out.get(q.mesh);
    if (!f) continue;
    const M = q.m, wx = M[3] + ORIGIN[0], wz = M[11] + ORIGIN[2];
    if (wx < BOX[0] || wx > BOX[2] || wz < BOX[1] || wz > BOX[3]) continue;
    // the model's x and z axes in the scene, and how much they are scaled
    const ax = Math.hypot(M[0], M[8]), az = Math.hypot(M[2], M[10]), ay = Math.hypot(M[1], M[5], M[9]);
    if (!(ax > 0 && az > 0)) continue;
    const cxl = (f.x0 + f.x1) / 2, czl = (f.z0 + f.z1) / 2, hw = ((f.x1 - f.x0) / 2) * ax, hl = ((f.z1 - f.z0) / 2) * az;
    if (hw > WIDEST || hl > WIDEST) { bump(`${part}: too wide`); continue; }
    const x = M[0] * cxl + M[2] * czl + M[3], z = M[8] * cxl + M[10] * czl + M[11], lo = M[7] + f.lo * ay, hi = M[7] + Math.min(f.top * ay, 8);
    // on a roof, a wall or a sill, or where nothing is drawn to drive on: out of a car's reach
    const g = groundY(x, z);
    if (Number.isNaN(g)) { bump(`${part}: no ground under`); continue; }
    const kind = f.name.replace(/^fine /, '').replace(/[.\s].*$/, '');
    if (lo > g + 1.6) { bump(`${part}: above the street`); continue; }
    if (Math.max(hw, hl) < 0.45 && Math.max(hw, hl) < 1.6 * Math.max(0.02, Math.min(hw, hl))) { circles.push([x, z, Math.max(0.05, Math.max(hw, hl)), lo, hi]); bump(`${part} circle ${kind}`); }
    else { const s = M[2] / az, c = M[10] / az; boxes.push([x, z, Math.max(0.05, hl), Math.max(0.05, hw), c, s, lo, hi]); bump(`${part} box ${kind}`); }
  }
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
  for (const L of [circles, boxes]) { let w = 0; for (const e of L) if (!inside(e[0], e[1])) L[w++] = e; L.length = w; }
  tally['inside a house'] = nc - circles.length + nb - boxes.length;
}

// ---------------------------------------------------------------- the map's cells and the file

const X0 = sx(BOX[0]), Z0 = sz(BOX[1]), NX = Math.ceil((BOX[2] - BOX[0]) / CELL), NZ = Math.ceil((BOX[3] - BOX[1]) / CELL);
const cells = Array.from({ length: NX * NZ }, () => []);
const into = (x0, z0, x1, z1, e) => {
  const i0 = Math.max(0, Math.floor((x0 - X0) / CELL)), i1 = Math.min(NX - 1, Math.floor((x1 - X0) / CELL)), k0 = Math.max(0, Math.floor((z0 - Z0) / CELL)), k1 = Math.min(NZ - 1, Math.floor((z1 - Z0) / CELL));
  for (let k = k0; k <= k1; k++) for (let i = i0; i <= i1; i++) cells[k * NX + i].push(e);
};
circles.forEach(([x, z, r], n) => into(x - r, z - r, x + r, z + r, (n << 2) | 0));
boxes.forEach(([x, z, hl, hw, c, s], n) => { const ex = Math.abs(s) * hl + Math.abs(c) * hw, ez = Math.abs(c) * hl + Math.abs(s) * hw; into(x - ex, z - ez, x + ex, z + ez, (n << 2) | 1); });
polys.forEach(([first, count], n) => {
  let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9;
  for (let k = first; k < first + count; k++) { x0 = Math.min(x0, corners[k * 2]); x1 = Math.max(x1, corners[k * 2]); z0 = Math.min(z0, corners[k * 2 + 1]); z1 = Math.max(z1, corners[k * 2 + 1]); }
  into(x0, z0, x1, z1, (n << 2) | 2);
});
const listLen = cells.reduce((s, c) => s + c.length, 0);
const words = 10 + circles.length * 5 + boxes.length * 8 + polys.length * 4 + corners.length + NX * NZ + 1 + listLen;
const buf = new ArrayBuffer(words * 4), U = new Uint32Array(buf), F = new Float32Array(buf);
U[0] = 0x314c4f53; U[1] = circles.length; U[2] = boxes.length; U[3] = polys.length; U[4] = corners.length / 2; F[5] = X0; F[6] = Z0; F[7] = CELL; U[8] = NX; U[9] = NZ;
let at = 10;
for (const c of circles) { F.set(c, at); at += 5; }
for (const b of boxes) { F.set(b, at); at += 8; }
for (const [first, count, lo, hi] of polys) { U[at] = first; U[at + 1] = count; F[at + 2] = lo; F[at + 3] = hi; at += 4; }
F.set(corners, at); at += corners.length;
let off = 0;
for (let c = 0; c < cells.length; c++) { U[at + c] = off; off += cells[c].length; }
U[at + cells.length] = off; at += cells.length + 1;
for (const c of cells) for (const e of c) U[at++] = e;
writeFileSync(join(OUT, 'solid.bin'), new Uint8Array(buf));

console.log(`solid.bin: ${circles.length} circles, ${boxes.length} boxes, ${polys.length} outlines of ${corners.length / 2} corners, ${NX} x ${NZ} cells of ${CELL} m, ${(buf.byteLength / 1024).toFixed(0)} kB`);
console.log(`ground.json: ${fine.nx} x ${fine.nz} at ${fine.step} m (${fine.none} without ground), ${coarse.nx} x ${coarse.nz} at ${coarse.step} m (${coarse.none} without), ${((fine.data.length + coarse.data.length) / 1e6).toFixed(2)} MB of base64, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
console.log(Object.entries(tally).sort((a, b) => b[1] - a[1]).slice(0, 60).map(([k, n]) => `${k} ${n}`).join(', '));
console.log(Object.entries(tally).filter(([k]) => k.startsWith('landmark')).map(([k, n]) => `${k} ${n}`).join(', '));
