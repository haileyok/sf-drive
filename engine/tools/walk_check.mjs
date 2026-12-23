#!/usr/bin/env node
/**
 * Looks into a tile's walk.bin (engine/export/walk_tile.mjs writes it; the format is described there): the head, the heights through the inverse of their
 * predictor (as engine/src/solid.ts unpack() reads them), the kinds, the collision map (engine/export/solid_file.mjs decode), and prints numbers to judge it by:
 * the heights' range, the share without ground, the kinds, the shapes; heights at some samples against engine/export/props_ground.mjs's groundAt at the same
 * places (they agree within 1 mm where the kinds agree and the sample was not grown); the shared border with each neighbour whose walk.bin lies beside it.
 *   node engine/tools/walk_check.mjs <walk.bin or its folder> [--today <solid.bin>]
 * --today: how many of that collision map's circles and boxes whose middles lie in the tile this file has too (the same kind within 5 cm).
 * Scene coordinates (world minus ORIGIN).
 */
import { readFileSync, existsSync, statSync } from 'node:fs';
import { join, dirname, basename } from 'node:path';
import { homedir } from 'node:os';
import { gunzipSync } from 'node:zlib';
import { decode } from '../export/solid_file.mjs';
import { groundAt } from '../export/props_ground.mjs';
import { PARTS, ORIGIN } from '../export/part.mjs';

/** A walk.bin's contents: { head, h: Uint16Array (65535 none), y(c, k): world y or NaN, k: Uint8Array, solid: map or null } */
export function readWalk(file) {
  const b = readFileSync(file), ab = b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
  const len = b.readUInt32LE(0), head = JSON.parse(b.toString('utf8', 4, 4 + len));
  const problems = [];
  if (len % 4) problems.push(`head of ${len} bytes, not a multiple of 4`);
  for (const [k, a] of Object.entries(head.at)) if (a && (a[0] % 4 || a[0] + a[1] > b.length || a[0] < 4 + len)) problems.push(`block ${k} at ${a[0]} of ${a[1]} bytes in a file of ${b.length}`);
  const n = head.n, nn = n * n;
  if (head.at.heights[1] !== nn * 2 || head.at.kinds[1] !== nn) problems.push('blocks of the wrong size');
  const d = new Uint16Array(ab, head.at.heights[0], nn), h = new Uint16Array(nn);
  for (let i = 0; i < n; i++) h[i] = ((i ? h[i - 1] : 0) + d[i]) & 0xffff;
  for (let o = n; o < nn; o += n) {
    h[o] = (h[o - n] + d[o]) & 0xffff;
    for (let i = 1; i < n; i++) h[o + i] = (h[o + i - 1] + h[o + i - n] - h[o + i - n - 1] + d[o + i]) & 0xffff;
  }
  const k = new Uint8Array(ab, head.at.kinds[0], nn);
  const solid = head.at.solid ? decode(new Uint8Array(ab, head.at.solid[0], head.at.solid[1])) : null;
  // positions in the file are from head.solidAt (the tile's middle): back to scene coordinates
  if (solid && head.solidAt) { const [ox, oz] = head.solidAt; for (let q = 0; q < solid.circles.length; q += 5) { solid.circles[q] += ox; solid.circles[q + 1] += oz; } for (let q = 0; q < solid.boxes.length; q += 8) { solid.boxes[q] += ox; solid.boxes[q + 1] += oz; } for (let q = 0; q < solid.corners.length; q += 2) { solid.corners[q] += ox; solid.corners[q + 1] += oz; } solid.x0 += ox; solid.z0 += oz; }
  const scale = head.scale ?? 0.001;
  return { head, h, k, solid, problems, bytes: b.length, y: (c, r) => { const v = h[r * n + c]; return v === 65535 ? NaN : head.base + v * scale; }, mm: (c, r) => { const v = h[r * n + c]; return v === 65535 ? null : Math.round(head.base * 10) * 100 + v * Math.round(scale * 1000); } };
}

/** a little generator of numbers, so that the spots are the same in every run */
function random(seed) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }

/** kinds of the city's tiles' 25 cm cells at a world point, as groundAt picks its tile (fine parts only, as it does); undefined beyond them */
function kindsAt() {
  const tiles = new Map();
  return (x, z) => {
    const i = Math.floor((x - (ORIGIN[0] - 128)) / 256), j = Math.floor((z - (ORIGIN[2] - 128)) / 256), key = `${i}_${j}`;
    if (!tiles.has(key)) {
      const d = join(PARTS, `ground@${key}`), g = existsSync(join(d, 'part.json')) ? JSON.parse(readFileSync(join(d, 'part.json'), 'utf8')).ground : null;
      if (!g || !existsSync(join(d, g.file))) tiles.set(key, null);
      else { const b = readFileSync(join(d, g.file)); tiles.set(key, { ...g, k: new Uint8Array(b.buffer, b.byteOffset + g.n * g.n * 4, g.n * g.n) }); }
    }
    const t = tiles.get(key);
    if (!t) return undefined;
    const ci = Math.min(t.n - 1, Math.max(0, Math.floor((x - t.x0) / t.step))), cj = Math.min(t.n - 1, Math.max(0, Math.floor((z - t.z0) / t.step)));
    return t.k[cj * t.n + ci];
  };
}

const PLAIN = process.env.SF_PARTS_PLAIN ?? join(homedir(), 'scratch-ref/sf-drive/engine/parts_plain');
/**
 * The ground the build takes for each tile (fine where there is a part, else plain), read here on its own: ground.bin, or ground.pak as engine/src/groundpak.ts
 * reads it. at(x, z) world -> [height as props_ground.mjs's tileAt has it (NaN: none), kind] or null where the tile has no ground part.
 */
function ownGround() {
  const tiles = new Map();
  const load = (i, j) => {
    for (const root of [PARTS, PLAIN]) {
      const d = join(root, `ground@${i}_${j}`);
      if (!existsSync(join(d, 'part.json'))) continue;
      const g = JSON.parse(readFileSync(join(d, 'part.json'), 'utf8')).ground;
      if (!g || !existsSync(join(d, g.file))) return null;
      let b = readFileSync(join(d, g.file));
      if (b[0] === 0x1f && b[1] === 0x8b) b = gunzipSync(b);
      if (b.toString('latin1', 0, 4) !== 'SFG1') { const ab = b.buffer.slice(b.byteOffset, b.byteOffset + b.length); return { x0: g.x0, z0: g.z0, step: g.step, n: g.n, h: new Float32Array(ab, 0, g.n * g.n), k: new Uint8Array(ab, g.n * g.n * 4, g.n * g.n) }; }
      const n = b.readUInt32LE(4), cell = b.readFloatLE(8), base = b.readFloatLE(20), step = b.readFloatLE(24), N = n * n, k = b.subarray(32, 32 + N), q = new Uint16Array(N), h = new Float32Array(N);
      for (let y = 0, o = 0; y < n; y++) for (let x = 0; x < n; x++, o++) {
        const p = y === 0 ? (x === 0 ? 0 : q[o - 1]) : x === 0 ? q[o - n] : q[o - 1] + q[o - n] - q[o - n - 1], z = b[32 + N + o] | (b[32 + 2 * N + o] << 8);
        q[o] = (p + (z & 1 ? -((z + 1) >> 1) : z >> 1)) & 0xffff;
        h[o] = k[o] === 255 ? NaN : base + step * q[o];
      }
      return { x0: b.readFloatLE(12) + ORIGIN[0], z0: b.readFloatLE(16) + ORIGIN[2], step: cell, n, h, k };
    }
    return null;
  };
  return (x, z) => {
    const i = Math.floor((x - (ORIGIN[0] - 128)) / 256), j = Math.floor((z - (ORIGIN[2] - 128)) / 256), key = `${i}_${j}`;
    if (!tiles.has(key)) tiles.set(key, load(i, j));
    const t = tiles.get(key);
    if (!t) return null;
    const n = t.n, fx = (x - t.x0) / t.step - 0.5, fz = (z - t.z0) / t.step - 0.5;
    const ci = Math.min(n - 1, Math.max(0, Math.floor(fx + 0.5))), cj = Math.min(n - 1, Math.max(0, Math.floor(fz + 0.5))), kind = t.k[cj * n + ci];
    const i0 = Math.floor(fx), j0 = Math.floor(fz), u = fx - i0, v = fz - j0;
    let s = 0, w = 0;
    for (const [di, dj, wt] of [[0, 0, (1 - u) * (1 - v)], [1, 0, u * (1 - v)], [0, 1, (1 - u) * v], [1, 1, u * v]]) {
      const a = Math.min(n - 1, Math.max(0, i0 + di)), c = Math.min(n - 1, Math.max(0, j0 + dj)), y = t.h[c * n + a];
      if (t.k[c * n + a] !== kind || !Number.isFinite(y) || kind === 255) continue;
      s += wt * y; w += wt;
    }
    if (w > 1e-6) return [s / w, kind];
    for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) { const a = ci + di, c = cj + dj; if (a >= 0 && c >= 0 && a < n && c < n && Number.isFinite(t.h[c * n + a])) return [t.h[c * n + a], kind]; }
    return [NaN, kind];
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const arg = (k) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : undefined; };
  let file = process.argv[2];
  if (!file) { console.error('node engine/tools/walk_check.mjs <walk.bin or its folder> [--today <solid.bin>]'); process.exit(1); }
  if (statSync(file).isDirectory()) file = join(file, 'walk.bin');
  const W = readWalk(file), { head, h, k, solid } = W, n = head.n, nn = n * n;
  const [ti, tj] = head.tile;
  console.log(`${file}: ${W.bytes} bytes; tile ${ti},${tj}, ${head.finish}, heights ${head.heights}, base ${head.base} m, ${head.scale * 1000} mm a unit; sources ${Object.entries(head.sources).map(([a, b]) => `${a} ${b}`).join(', ')}`);
  for (const p of W.problems) console.log(`PROBLEM: ${p}`);
  if (head.x0 !== 256 * ti - 128 || head.z0 !== 256 * tj - 128 || head.step !== 0.5 || n !== 513) console.log(`PROBLEM: grid x0 ${head.x0} z0 ${head.z0} step ${head.step} n ${n}`);

  // heights and kinds
  let lo = Infinity, hi = -Infinity, none = 0;
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) { const y = W.y(c, r); if (y !== y) none++; else { lo = Math.min(lo, y); hi = Math.max(hi, y); } }
  const hist = new Map();
  for (let o = 0; o < nn; o++) hist.set(k[o], (hist.get(k[o]) ?? 0) + 1);
  const KIND = { 0: 'other', 1: 'road', 2: 'kerb top', 3: 'walk', 255: 'none' };
  let noneKindWithHeight = 0, heightNoKind = 0;
  for (let o = 0; o < nn; o++) { if (k[o] === 255 && h[o] !== 65535) noneKindWithHeight++; if (k[o] !== 255 && h[o] === 65535) heightNoKind++; }
  console.log(`heights: ${lo.toFixed(3)} .. ${hi.toFixed(3)} m world, ${((none / nn) * 100).toFixed(1)}% without ground; kinds: ${[...hist].sort((a, b) => a[0] - b[0]).map(([a, m]) => `${KIND[a] ?? a} ${((m / nn) * 100).toFixed(1)}%`).join(', ')}; ${noneKindWithHeight} samples of kind none with a (grown) height, ${heightNoKind} of a kind without one`);
  // the steepest step between neighbours, as a guard against a broken predictor
  let steep = 0, where = '';
  for (let r = 0; r < n; r++) for (let c = 1; c < n; c++) { const a = W.y(c - 1, r), b = W.y(c, r); if (a === a && b === b && Math.abs(a - b) > steep) { steep = Math.abs(a - b); where = `${(head.x0 + c * 0.5).toFixed(1)}, ${(head.z0 + r * 0.5).toFixed(1)}`; } }
  console.log(`steepest step between neighbouring samples: ${steep.toFixed(3)} m at scene ${where}`);

  // the collision map
  if (solid) {
    const nc = solid.circles.length / 5, nb = solid.boxes.length / 8, np = solid.polys.length / 4, nv = solid.corners.length / 2;
    let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity, out = 0;
    const take = (x, z) => { x0 = Math.min(x0, x); x1 = Math.max(x1, x); z0 = Math.min(z0, z); z1 = Math.max(z1, z); if (Math.max(Math.abs(x - 256 * ti), Math.abs(z - 256 * tj)) > 128) out++; };
    for (let q = 0; q < nc; q++) take(solid.circles[q * 5], solid.circles[q * 5 + 1]);
    for (let q = 0; q < nb; q++) take(solid.boxes[q * 8], solid.boxes[q * 8 + 1]);
    let badH = 0;
    for (let q = 0; q < nc; q++) if (!(solid.circles[q * 5 + 4] > solid.circles[q * 5 + 3])) badH++;
    for (let q = 0; q < nb; q++) if (!(solid.boxes[q * 8 + 7] > solid.boxes[q * 8 + 6])) badH++;
    let listed = 0; for (let c = 0; c < solid.nx * solid.nz; c++) listed += solid.start[c + 1] - solid.start[c];
    console.log(`solid: ${nc} circles (${nc - solid.heavyCircles} light), ${nb} boxes (${nb - solid.heavyBoxes} light), ${np} outlines of ${nv} corners, step ${solid.step?.toFixed(3)} m, cells ${solid.nx} x ${solid.nz} of ${solid.cell} m from ${solid.x0}, ${solid.z0} (${listed} entries)${nc + nb ? `; middles of circles and boxes ${x0.toFixed(1)}..${x1.toFixed(1)}, ${z0.toFixed(1)}..${z1.toFixed(1)} (${out} beyond the tile)` : ''}; ${badH} with a top not above their foot`);
  } else console.log('solid: none');

  // spot heights against groundAt
  const wx0 = head.x0 + ORIGIN[0], wz0 = head.z0 + ORIGIN[2], ground = groundAt([wx0 - 1, wz0 - 1, wx0 + 257, wz0 + 257]), kind = kindsAt(), rnd = random(ti * 7919 + tj * 104729 + 17);
  const spots = [];
  for (let s = 0; s < 4000; s++) spots.push([Math.floor(rnd() * n), Math.floor(rnd() * n)]);
  for (let s = 0; s < n; s += 8) spots.push([s, 0], [s, n - 1], [0, s], [n - 1, s]);
  let compared = 0, worst = 0, over = 0, grown = 0, otherKind = 0, nothing = 0, worstAt = '';
  for (const [c, r] of spots) {
    const x = wx0 + c * 0.5, z = wz0 + r * 0.5, g = ground(x, z), y = W.y(c, r), kd = kind(x, z);
    if (g === null) { if (y === y) grown++; else nothing++; continue; }
    if (kd === undefined || kd !== k[r * n + c]) { otherKind++; continue; }
    if (y !== y) { over++; worstAt += ` none@${c},${r}`; continue; }
    compared++;
    const e = Math.abs(g - y);
    if (e > worst) worst = e;
    if (e > 0.0011 * (head.scale / 0.001)) { over++; if (over < 6) worstAt += ` ${c},${r}:${(e * 1000).toFixed(1)}mm`; }
  }
  {
    // the same spots against the tile's own ground part (fine or plain, ground.bin or ground.pak), read here: also where groundAt knows no tile
    const own = ownGround();
    let n2 = 0, worst2 = 0, over2 = 0, kindsDiffer = 0, round = 0;
    for (const [c, r] of spots) {
      const x = wx0 + c * 0.5, z = wz0 + r * 0.5, g = own(x, z), y = W.y(c, r);
      if (!g) { round++; continue; }
      if (g[1] !== k[r * n + c]) { kindsDiffer++; continue; }
      if (g[0] !== g[0]) continue;
      n2++;
      if (y !== y) { over2++; continue; }
      worst2 = Math.max(worst2, Math.abs(g[0] - y));
      if (Math.abs(g[0] - y) > 0.0011 * (head.scale / 0.001)) over2++;
    }
    console.log(`spot heights against the tiles' own ground parts (read here): ${n2} compared, worst ${(worst2 * 1000).toFixed(2)} mm, ${over2} beyond ${head.scale * 1000 * 1.1} mm; ${kindsDiffer} of another kind, ${round} where the tile has no ground part`);
  }
  console.log(`spot heights against props_ground's groundAt (fine ground.bin only): ${compared} samples compared, worst ${(worst * 1000).toFixed(2)} mm, ${over} beyond ${head.scale * 1000 * 1.1} mm${worstAt}; ${grown} grown where groundAt has none, ${nothing} none in both, ${otherKind} where the kinds differ or groundAt has no tile's cells (round heights)`);

  // the shared borders with the neighbours whose files lie beside this one
  const root = dirname(dirname(file));
  for (const [di, dj, side] of [[1, 0, 'east'], [-1, 0, 'west'], [0, 1, 'north'], [0, -1, 'south'], [1, 1, 'north-east'], [-1, -1, 'south-west'], [1, -1, 'south-east'], [-1, 1, 'north-west']]) {
    const f = join(root, `walk@${ti + di}_${tj + dj}`, basename(file));
    if (!existsSync(f)) continue;
    const V = readWalk(f), pairs = [];
    for (let s = 0; s < n; s++) {
      const a = [di === 1 ? n - 1 : di === -1 ? 0 : s, dj === 1 ? n - 1 : dj === -1 ? 0 : s], b = [di === 1 ? 0 : di === -1 ? n - 1 : s, dj === 1 ? 0 : dj === -1 ? n - 1 : s];
      pairs.push([a, b]);
      if (di && dj) break;
    }
    let same = 0, sameKind = 0, diff = 0, worstMm = 0;
    for (const [[ac, ar], [bc, br]] of pairs) {
      const p = W.mm(ac, ar), q = V.mm(bc, br);
      if (p === q) same++; else { diff++; if (p !== null && q !== null) worstMm = Math.max(worstMm, Math.abs(p - q)); }
      if (k[ar * n + ac] === V.k[br * n + bc]) sameKind++;
    }
    console.log(`border ${side} with walk@${ti + di}_${tj + dj}: ${same} of ${pairs.length} samples the same to the mm, kinds the same in ${sameKind}${diff ? `; ${diff} differ, by ${worstMm} mm at most (other units or another source)` : ''}`);
  }

  // against another collision map (today's)
  const today = arg('today');
  if (today && solid) {
    const T = decode(readFileSync(today));
    const inTile = (x, z) => Math.floor((x + 128) / 256) === ti && Math.floor((z + 128) / 256) === tj;
    const index = (L, m, w) => { const g = new Map(); for (let q = 0; q < m; q++) { const key = `${Math.round(L[q * w] * 10)},${Math.round(L[q * w + 1] * 10)}`; (g.get(key) ?? g.set(key, []).get(key)).push(q); } return g; };
    const mine = { c: index(solid.circles, solid.circles.length / 5, 5), b: index(solid.boxes, solid.boxes.length / 8, 8) };
    const find = (kind, x, z) => {
      const L = kind === 'c' ? solid.circles : solid.boxes, w = kind === 'c' ? 5 : 8;
      for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (const q of mine[kind].get(`${Math.round(x * 10) + a},${Math.round(z * 10) + b}`) ?? []) if (Math.hypot(L[q * w] - x, L[q * w + 1] - z) <= 0.05) return q;
      return -1;
    };
    const res = {};
    for (const [kind, L, w, heavy] of [['c', T.circles, 5, T.heavyCircles], ['b', T.boxes, 8, T.heavyBoxes]]) {
      let all = 0, found = 0, light = 0, lightFound = 0;
      for (let q = 0; q < L.length / w; q++) {
        if (!inTile(L[q * w], L[q * w + 1])) continue;
        all++; if (q >= heavy) light++;
        if (find(kind, L[q * w], L[q * w + 1]) >= 0) { found++; if (q >= heavy) lightFound++; }
      }
      res[kind] = { all, found, light, lightFound };
    }
    let polysIn = 0;
    for (let q = 0; q < T.polys.length / 4; q++) { let sx = 0, sz = 0; const f = T.polys[q * 4], m = T.polys[q * 4 + 1]; for (let v = f; v < f + m; v++) { sx += T.corners[v * 2]; sz += T.corners[v * 2 + 1]; } if (inTile(sx / m, sz / m)) polysIn++; }
    console.log(`against ${today}: circles in the tile ${res.c.all} (${res.c.light} light), ${res.c.found} here too (${res.c.lightFound} light); boxes ${res.b.all} (${res.b.light} light), ${res.b.found} here too (${res.b.lightFound} light); outlines with their middle in the tile ${polysIn}, here ${solid.polys.length / 4}`);
  }
}
