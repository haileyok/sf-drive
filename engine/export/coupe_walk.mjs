#!/usr/bin/env node
/**
 * Her walk (engine/src/her.ts) through the collision map that engine/export/coupe_solid.mjs makes: what it adds may not stand before a door, nor close off
 * ground that she can reach with the map she has now.
 *   - the ground: the nine tiles' heights for whoever walks (parts ground@i_j, ground.bin: 25 cm cells and their kinds, world), 3072 x 3072 cells
 *   - a cell is shut where a shape comes within BODY of its middle and stands between 0.1 and 1.6 m above the ground there (her.ts asks that band)
 *   - doors: shops' doors (houses' rooms_for_items@i_j.json: the doorway and DOOR m before it) and the door mats, entry floors and gates of part houses@i_j
 *     (each patch of them and 0.2 m round it); what new stands there goes, but for the street's own furniture (poles, hydrants, meters, trees, parked cars),
 *     which stands where the street has it
 *   - a flood from where one starts (src/start.ts) over open cells, with the map of now and with the new one; ground that the new map cuts off (bits of at
 *     least LEAST square metres, or any bit before a door) is opened again by taking out what new stands between it and the rest: light things first, then
 *     the smallest
 * Scene coordinates in and out (world minus ORIGIN), as the map has them.
 *   node engine/export/coupe_walk.mjs --today <solid.bin> --new <solid.bin>     checks a map against another and says what it cuts off
 */
import { readFileSync, existsSync, openSync, readSync, closeSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { PARTS, ORIGIN } from './part.mjs';
import { decode } from './solid_file.mjs';

/** her radius (her.ts RADIUS), the smallest bit of cut-off ground that counts (m2), how far from a door's place nothing new may stand (m) */
export const BODY = 0.25, LEAST = 1, DOOR = 0.6;
/** where one starts (src/start.ts), world */
export const START = { x: 823.5, z: 2155.2 };
const HOUSES = process.env.SF_HOUSES_WORK ?? join(homedir(), 'scratch-ref/sf-drive/work/houses');

/** The map's shapes from its bytes (SOL1 or SOL2, engine/src/solid.ts): circles [x, z, r, lo, hi, light], boxes [x, z, hl, hw, c, s, lo, hi, light], polys, corners. */
export function readSolid(bytes) {
  const m = decode(bytes), nc = m.circles.length / 5, nb = m.boxes.length / 8, np = m.polys.length / 4;
  return {
    circles: Array.from({ length: nc }, (_, n) => [...m.circles.subarray(n * 5, n * 5 + 5), n >= m.heavyCircles ? 1 : 0]),
    boxes: Array.from({ length: nb }, (_, n) => [...m.boxes.subarray(n * 8, n * 8 + 8), n >= m.heavyBoxes ? 1 : 0]),
    polys: Array.from({ length: np }, (_, n) => [m.polys[n * 4], m.polys[n * 4 + 1], m.polyH[n * 4 + 2], m.polyH[n * 4 + 3]]),
    corners: Array.from(m.corners),
  };
}

/** The nine tiles' ground for whoever walks: world x0, z0 of the whole, cells of `step`, n x n; h world y (NaN: none), k kind (0 other, 1 road, 2 kerb top, 3 walk, 255 none). */
export function walkGround() {
  const tiles = [];
  for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
    const d = join(PARTS, `ground@${i}_${j}`), g = existsSync(join(d, 'part.json')) ? JSON.parse(readFileSync(join(d, 'part.json'), 'utf8')).ground : null;
    if (!g) throw new Error(`no ground heights in ${d}`);
    tiles.push({ i, j, g, b: readFileSync(join(d, g.file)) });
  }
  const t0 = tiles[0].g, step = t0.step, m = t0.n, n = m * 3, x0 = Math.min(...tiles.map((t) => t.g.x0)), z0 = Math.min(...tiles.map((t) => t.g.z0));
  const h = new Float32Array(n * n).fill(NaN), k = new Uint8Array(n * n).fill(255);
  for (const { g, b } of tiles) {
    const ab = b.buffer.slice(b.byteOffset, b.byteOffset + b.length), H = new Float32Array(ab, 0, m * m), K = new Uint8Array(ab, m * m * 4, m * m);
    const oi = Math.round((g.x0 - x0) / step), ok = Math.round((g.z0 - z0) / step);
    for (let r = 0; r < m; r++) { h.set(H.subarray(r * m, r * m + m), (ok + r) * n + oi); k.set(K.subarray(r * m, r * m + m), (ok + r) * n + oi); }
  }
  return { x0, z0, step, n, h, k };
}

/**
 * Marks the cells a shape shuts: add(cell) for each. Shapes in scene coordinates: ['c', x, z, r, lo, hi], ['b', x, z, hl, hw, c, s, lo, hi],
 * ['p', first, count, lo, hi] with corners.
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
/** the cell under a scene point */
function cellAt(G, px, pz) {
  const i = Math.floor((px + ORIGIN[0] - G.x0) / G.step), k = Math.floor((pz + ORIGIN[2] - G.z0) / G.step);
  return i < 0 || k < 0 || i >= G.n || k >= G.n ? -1 : k * G.n + i;
}

/** The cells one reaches from the start over open ones (4 ways), as 1s; open(c) says whether a cell is open. */
function flood(G, open) {
  const { n } = G, seen = new Uint8Array(n * n), q = new Int32Array(n * n);
  let s = cellAt(G, START.x - ORIGIN[0], START.z - ORIGIN[2]);
  // the start itself may lie in a shape's reach: the nearest open cell
  if (!open(s)) { let best = -1, bd = Infinity; const si = s % n, sk = (s / n) | 0; for (let dk = -8; dk <= 8; dk++) for (let di = -8; di <= 8; di++) { const c = (sk + dk) * n + si + di; if (open(c) && di * di + dk * dk < bd) { bd = di * di + dk * dk; best = c; } } s = best; }
  if (s < 0) return seen;
  let head = 0, tail = 0; q[tail++] = s; seen[s] = 1;
  while (head < tail) {
    const c = q[head++], i = c % n;
    if (i > 0 && !seen[c - 1] && open(c - 1)) { seen[c - 1] = 1; q[tail++] = c - 1; }
    if (i < n - 1 && !seen[c + 1] && open(c + 1)) { seen[c + 1] = 1; q[tail++] = c + 1; }
    if (c >= n && !seen[c - n] && open(c - n)) { seen[c - n] = 1; q[tail++] = c - n; }
    if (c < n * (n - 1) && !seen[c + n] && open(c + n)) { seen[c + n] = 1; q[tail++] = c + n; }
  }
  return seen;
}

/** For tests (a walk of her along the pavements): the ground, which cells are open with a map (readSolid; light things shut cells as heavy ones do), and those
 *  one reaches from the start. */
export function openCells(map) {
  const G = walkGround(), N = G.n * G.n, shut = new Uint8Array(N);
  for (const [kind, L] of [['c', map.circles], ['b', map.boxes]]) for (const e of L) cellsOf(G, kind === 'c' ? ['c', ...e.slice(0, 5)] : ['b', ...e.slice(0, 8)], null, (c) => { shut[c] = 1; });
  for (const p of map.polys) cellsOf(G, ['p', ...p], map.corners, (c) => { shut[c] = 1; });
  const open = (c) => c >= 0 && G.k[c] !== 255 && G.h[c] === G.h[c] && !shut[c];
  return { G, shut, reach: flood(G, open), start: cellAt(G, START.x - ORIGIN[0], START.z - ORIGIN[2]) };
}

/** Doors as places to keep free: [x0, z0, x1, z1, x2, z2, x3, z3] corners of a rectangle each (scene), and where each came from. */
export function doors() {
  const out = [], from = { shop: 0, mat: 0 };
  // shops' doors: from .. to on the door's line, `recess` behind the shop's front; normal outwards
  for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
    const f = join(HOUSES, `rooms_for_items@${i}_${j}.json`);
    if (!existsSync(f)) continue;
    for (const s of JSON.parse(readFileSync(f, 'utf8')).shops ?? []) {
      const d = s.door;
      if (!d) continue;
      const [nx, nz] = s.normal, ax = d.to[0] - d.from[0], az = d.to[1] - d.from[1], l = Math.hypot(ax, az) || 1, ux = ax / l, uz = az / l, w = 0, back = (d.recess ?? 0) + 0.2, ahead = DOOR;
      const p = (t, o) => [d.from[0] + ux * t + nx * o, d.from[1] + uz * t + nz * o];
      out.push([...p(-w, -back), ...p(l + w, -back), ...p(l + w, ahead), ...p(-w, ahead)]); from.shop++;
    }
  }
  // part houses' door mats, entry floors and gates: each patch of their triangles, 0.2 m round it
  for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
    const d = join(PARTS, `houses@${i}_${j}`);
    if (!existsSync(join(d, 'part.json'))) continue;
    const J = JSON.parse(readFileSync(join(d, 'part.json'), 'utf8')), want = new Set(J.materials.map((m, k) => (/^(door mat|entry |gate paint)/.test(m.name) ? k : -1)).filter((k) => k >= 0));
    if (!want.size) continue;
    const fd = openSync(join(d, J.bin ?? 'part.bin'), 'r');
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
  }
  return { rects: out, from };
}

/** whether a shape (['c', ...] or ['b', ...], scene) and a rectangle (4 corners) overlap: separating axes */
function meets(s, R) {
  const pts = s[0] === 'c' ? null : (() => { const [, x, z, hl, hw, c, sn] = s; return [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([f, r]) => [x + sn * f * hl + c * r * hw, z + c * f * hl - sn * r * hw]); })();
  const rp = [[R[0], R[1]], [R[2], R[3]], [R[4], R[5]], [R[6], R[7]]];
  if (!pts) {
    // a circle: the rectangle's sides and the axis from its nearest corner
    const [, x, z, r] = s;
    let inside = true, d2 = Infinity;
    for (let a = 0; a < 4; a++) {
      const [ax, az] = rp[a], [bx, bz] = rp[(a + 1) % 4], ex = bx - ax, ez = bz - az, l2 = ex * ex + ez * ez;
      if (ex * (z - az) - ez * (x - ax) < 0) inside = false;
      let t = l2 > 0 ? ((x - ax) * ex + (z - az) * ez) / l2 : 0; t = t < 0 ? 0 : t > 1 ? 1 : t;
      d2 = Math.min(d2, (ax + ex * t - x) ** 2 + (az + ez * t - z) ** 2);
    }
    // the rectangle's corners go round either way: inside means on one side of all four sides
    let outside = true;
    for (let a = 0; a < 4; a++) { const [ax, az] = rp[a], [bx, bz] = rp[(a + 1) % 4]; if ((bx - ax) * (z - az) - (bz - az) * (x - ax) > 0) outside = false; }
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

/**
 * Which of the new map's shapes have to go. today: the map she has now (readSolid). map: { circles, boxes, polys, corners } of the new one (scene, as coupe_solid
 * makes them); what(kind, n) for shape n (kind 'c' or 'b'): 0 it was there before (it stays), 1 new street furniture (only to open her way), 2 another new heavy
 * thing, 3 a light one (those go before doors too; to open her way the light ones go first). Returns { drop: Set of 'c<n>' and 'b<n>', report }.
 */
export function check(today, map, what, log = console.log, name = (kind, n) => kind + n) {
  const fresh = (kind, n) => what(kind, n) > 0;
  const t0 = Date.now(), G = walkGround(), N = G.n * G.n, walk = (c) => G.k[c] !== 255 && G.h[c] === G.h[c];
  const shape = (kind, e) => (kind === 'c' ? ['c', e[0], e[1], e[2], e[3], e[4]] : ['b', ...e.slice(0, 8)]);
  const drop = new Set(), report = {};
  // doors first
  const D = doors();
  const near = (s) => {
    const [x, z] = [s[1], s[2]], r = s[0] === 'c' ? s[3] : Math.hypot(s[3], s[4]);
    return D.rects.some((R) => { const cx = (R[0] + R[4]) / 2, cz = (R[1] + R[5]) / 2, rr = Math.hypot(R[4] - R[0], R[5] - R[1]) / 2 + Math.hypot(R[2] - R[0], R[3] - R[1]); return (x - cx) ** 2 + (z - cz) ** 2 < (r + rr) ** 2 && meets(s, R); });
  };
  // a coarse index of the door rectangles, so that each shape looks at few
  const idx = new Map(), C = 8;
  D.rects.forEach((R) => { const xs = [R[0], R[2], R[4], R[6]], zs = [R[1], R[3], R[5], R[7]]; for (let gx = Math.floor(Math.min(...xs) / C); gx <= Math.floor(Math.max(...xs) / C); gx++) for (let gz = Math.floor(Math.min(...zs) / C); gz <= Math.floor(Math.max(...zs) / C); gz++) { const k = `${gx},${gz}`; (idx.get(k) ?? idx.set(k, []).get(k)).push(R); } });
  let byDoor = 0;
  for (const [kind, L] of [['c', map.circles], ['b', map.boxes]]) L.forEach((e, n) => {
    if (what(kind, n) < 2) return;
    const s = shape(kind, e), rs = idx.get(`${Math.floor(s[1] / C)},${Math.floor(s[2] / C)}`);
    if (!rs) return;
    const r = s[0] === 'c' ? s[3] : Math.hypot(s[3], s[4]);
    const hit = rs.find((R) => meets(s, R)) ?? (r > 1 && near(s) ? D.rects.find((R) => meets(s, R)) : undefined);
    if (hit) { drop.add(kind + n); byDoor++; if (process.env.WALK_DEBUG) log(`door: ${name(kind, n)} at world ${(s[1] + ORIGIN[0]).toFixed(1)}, ${(s[2] + ORIGIN[2]).toFixed(1)} r ${r.toFixed(2)} meets ${D.rects.indexOf(hit) < D.from.shop ? 'shop door' : 'mat'} ${hit.map((v, i) => (v + ORIGIN[i % 2 ? 2 : 0]).toFixed(1)).join(',')}`); }
  });
  report.doors = `${D.from.shop} shop doors and ${D.from.mat} door mats, entries and gates; ${byDoor} new shapes before them taken out`;
  // the cells before doors: whatever of them one reaches now stays reachable, however small the bit
  const atDoor = new Uint8Array(N);
  for (const R of D.rects) {
    const xs = [R[0], R[2], R[4], R[6]], zs = [R[1], R[3], R[5], R[7]];
    cellsOf(G, ['b', (R[0] + R[4]) / 2, (R[1] + R[5]) / 2, Math.hypot(R[6] - R[0], R[7] - R[1]) / 2 - BODY, Math.hypot(R[2] - R[0], R[3] - R[1]) / 2 - BODY, (R[7] - R[1]) / (Math.hypot(R[6] - R[0], R[7] - R[1]) || 1), (R[6] - R[0]) / (Math.hypot(R[6] - R[0], R[7] - R[1]) || 1), -1e9, 1e9], null, (c) => { atDoor[c] = 1; });
    void xs; void zs;
  }
  // now: the map she has
  const shutNow = new Uint8Array(N);
  for (const [kind, L] of [['c', today.circles], ['b', today.boxes]]) for (const e of L) if (!e[kind === 'c' ? 5 : 8]) cellsOf(G, shape(kind, e), null, (c) => { shutNow[c] = 1; });
  for (const p of today.polys) cellsOf(G, ['p', ...p], today.corners, (c) => { shutNow[c] = 1; });
  const before = flood(G, (c) => c >= 0 && walk(c) && !shutNow[c]);
  // the new map: what stays for sure, and how many new shapes shut each cell
  const fixed = new Uint8Array(N), count = new Uint8Array(N), cellsOfShape = new Map();
  for (const p of map.polys) cellsOf(G, ['p', ...p], map.corners, (c) => { fixed[c] = 1; });
  for (const [kind, L] of [['c', map.circles], ['b', map.boxes]]) L.forEach((e, n) => {
    if (drop.has(kind + n)) return;
    const s = shape(kind, e);
    if (!fresh(kind, n)) { cellsOf(G, s, null, (c) => { fixed[c] = 1; }); return; }
    const mine = [];
    cellsOf(G, s, null, (c) => { if (count[c] < 255) count[c]++; mine.push(c); });
    if (mine.length) cellsOfShape.set(kind + n, { cells: Int32Array.from(mine), level: what(kind, n) });
  });
  let rounds = 0, cut = 0, lostArea = 0, small = 0, doorBits = 0;
  for (; rounds < 30; rounds++) {
    const after = flood(G, (c) => c >= 0 && walk(c) && !fixed[c] && !count[c]);
    // cut off: reached before, open now, not reached
    const comp = new Int32Array(N).fill(-1), sizes = [], doorish = [];
    const q = new Int32Array(N);
    for (let c0 = 0; c0 < N; c0++) {
      if (comp[c0] >= 0 || !before[c0] || after[c0] || fixed[c0] || count[c0] || !walk(c0)) continue;
      const id = sizes.length;
      let head = 0, tail = 0, door = 0, edge = false; q[tail++] = c0; comp[c0] = id;
      while (head < tail) {
        const c = q[head++], i = c % G.n;
        door |= atDoor[c];
        if (i === 0 || i === G.n - 1 || c < G.n || c >= N - G.n) edge = true;
        for (const d of [i > 0 ? c - 1 : -1, i < G.n - 1 ? c + 1 : -1, c - G.n, c + G.n]) {
          if (d < 0 || d >= N || comp[d] >= 0 || !before[d] || after[d] || fixed[d] || count[d] || !walk(d)) continue;
          comp[d] = id; q[tail++] = d;
        }
      }
      // a bit at the edge of the tiles may well be reached from beyond them
      sizes.push(edge ? 0 : tail); doorish.push(edge ? 0 : door);
    }
    const least = LEAST / (G.step * G.step), big = sizes.map((s, k) => s >= least || doorish[k] === 1);
    small = sizes.filter((s, k) => !big[k]).reduce((a, s) => a + s, 0) * G.step * G.step;
    if (rounds === 0) { lostArea = sizes.filter((s, k) => big[k]).reduce((a, s) => a + s, 0) * G.step * G.step; doorBits = doorish.filter((d, k) => d && sizes[k] < least).length; }
    if (!big.some(Boolean)) break;
    // for each bit cut off: the new shapes beside it, and of those the ones that also touch what she reaches; the smallest goes
    const best = new Map();
    for (const [key, { cells, level }] of cellsOfShape) {
      if (drop.has(key)) continue;
      let touches = -1, reaches = false;
      for (const c of cells) {
        const i = c % G.n;
        for (const d of [i > 0 ? c - 1 : -1, i < G.n - 1 ? c + 1 : -1, c - G.n, c + G.n]) {
          if (d < 0 || d >= N) continue;
          if (comp[d] >= 0 && big[comp[d]]) touches = comp[d];
          if (after[d]) reaches = true;
        }
      }
      if (touches < 0) continue;
      const score = (reaches ? 0 : 1e9) + (3 - level) * 1e6 + cells.length, b = best.get(touches);
      if (!b || score < b[1]) best.set(touches, [key, score]);
    }
    if (!best.size) { log(`walk: ${big.filter(Boolean).length} bits cut off that no new shape touches`); break; }
    for (const [comp, [key]] of best) {
      drop.add(key); cut++; for (const c of cellsOfShape.get(key).cells) count[c]--;
      if (process.env.WALK_DEBUG) { const e = key[0] === 'c' ? map.circles[+key.slice(1)] : map.boxes[+key.slice(1)]; log(`flood: ${name(key[0], +key.slice(1))} at world ${(e[0] + ORIGIN[0]).toFixed(1)}, ${(e[1] + ORIGIN[2]).toFixed(1)} opens ${(sizes[comp] * G.step * G.step).toFixed(1)} m2${doorish[comp] ? ' before a door' : ''}`); }
    }
  }
  let reachNow = 0, walkNow = 0; for (let c = 0; c < N; c++) if (before[c]) { reachNow++; if (G.k[c] === 3) walkNow++; }
  report.flood = `${(reachNow * G.step * G.step / 1e3).toFixed(1)} thousand m2 reached now (${(walkNow * G.step * G.step / 1e3).toFixed(1)} of it pavement); the new shapes first cut off ${lostArea.toFixed(1)} m2 in bits of ${LEAST} m2 or more or before a door (${doorBits} small ones before doors), ${cut} of them taken out in ${rounds} rounds; ${small.toFixed(1)} m2 left in smaller pockets; ${((Date.now() - t0) / 1000).toFixed(0)} s`;
  return { drop, report };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
  const today = readSolid(readFileSync(arg('today'))), next = readSolid(readFileSync(arg('new')));
  // there before: a shape of the same kind within 3 cm (the files round their places differently); the street's own new things (lamps, trees) count as any heavy one here
  const key = (x, z) => `${Math.round(x * 20)},${Math.round(z * 20)}`, had = { c: new Map(), b: new Map() };
  for (const [kind, L] of [['c', today.circles], ['b', today.boxes]]) for (const e of L) { const k = key(e[0], e[1]); had[kind].set(k, [...(had[kind].get(k) ?? []), e]); }
  const before = (kind, e) => { for (const dx of [-1, 0, 1]) for (const dz of [-1, 0, 1]) for (const o of had[kind].get(key(e[0] + dx * 0.05, e[1] + dz * 0.05)) ?? []) if (Math.hypot(o[0] - e[0], o[1] - e[1]) < 0.03) return true; return false; };
  const what = (kind, n) => { const e = kind === 'c' ? next.circles[n] : next.boxes[n]; return before(kind, e) ? 0 : e[kind === 'c' ? 5 : 8] ? 3 : 2; };
  const { drop, report } = check(today, next, what);
  console.log(report.doors); console.log(report.flood); console.log(`would take out ${drop.size}: ${[...drop].slice(0, 30).join(' ')}`);
}
