/**
 * Trees near the camera (part props, ring A): the big leaf cards of a tree ('side' and 'mass' cells of its leaf sheet, up to a metre and a half
 * of leaves on one flat card) give way to small sprigs ('fan' cells, 15 to 30 cm) on fine twigs, laid out by props_leaves.py over the leafy part
 * of the card's picture and spread out of its plane, each sprig tilted and turned its own way, a little lighter or darker than the next.
 * The tree's own small sprigs, bark and bits stay as they are.
 */
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { PYTHON, CACHE } from './glb.mjs';

const SIZE = 0.9; // the sprigs against their sheet's size
const VERSION = 2;
const sheets = new Map();
function sheetFor(albedo) {
  if (!sheets.has(albedo)) {
    const sheet = albedo.replace(/_albedo\.png$/, '_sheet.json');
    if (!existsSync(sheet) || !existsSync(albedo)) sheets.set(albedo, null);
    else {
      const out = join(CACHE, 'leaves', `${albedo.replace(/^.*\/(work\w*)\/.*\/([^/]+)_albedo\.png$/, '$1_$2')}.${SIZE}.v${VERSION}.json`);
      const got = JSON.parse(execFileSync(PYTHON, ['-I', join(import.meta.dirname, 'props_leaves.py')], { input: JSON.stringify({ albedo, sheet, out, size: SIZE, layouts: 4 }), maxBuffer: 1 << 26 }).toString());
      got.fans = got.cells.filter((c) => c.type === 'fan' && c.tag !== 'dead' && c.x1 > c.x0);
      sheets.set(albedo, got);
    }
  }
  return sheets.get(albedo);
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], len = (a) => Math.sqrt(dot(a, a));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
/** a turned by angle t about the unit axis k */
const turn = (a, k, t) => { const c = Math.cos(t), s = Math.sin(t); return add(add(mul(a, c), mul(cross(k, a), s)), mul(k, dot(k, a) * (1 - c))); };

function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}

/** Least-squares affine map uv -> position over a card's vertices: [Au, Av, O] with P = O + u Au + v Av. */
function affine(verts, pos, uv) {
  let s = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], r = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (const v of verts) {
    const x = [uv[v * 2], uv[v * 2 + 1], 1];
    for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) s[i][j] += x[i] * x[j]; for (let j = 0; j < 3; j++) r[i][j] += x[i] * pos[v * 3 + j]; }
  }
  const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const d = det(s);
  if (Math.abs(d) < 1e-14) return null;
  const out = [];
  for (let i = 0; i < 3; i++) { // Cramer, column i of s replaced by r[.][j]
    const row = [0, 0, 0];
    for (let j = 0; j < 3; j++) { const m = s.map((q, a) => q.map((w, b) => (b === i ? r[a][j] : w))); row[j] = det(m) / d; }
    out.push(row);
  }
  return out;
}

/**
 * The reshape hook for addGlb: geo {pos, nrm, uv, col, idx, m16} of one node -> the same with the big leaf cards replaced.
 * `mats` is the part's material list. Returns geo unchanged where the tree has no leaf sheet.
 */
export function fineLeaves(name, geo, mats, stats = {}) {
  const { pos, nrm, uv, idx, m16 } = geo;
  if (!uv) return geo;
  const nv = pos.length / 3, nt = idx.length / 3;
  const count = new Map();
  for (let t = 0; t < nt; t++) count.set(m16[t], (count.get(m16[t]) ?? 0) + 1);
  const leafMats = new Map();
  for (const k of count.keys()) {
    const m = mats[k];
    if (m?.flags?.includes('thin') && m.from?.color) { const s = sheetFor(m.from.color); if (s) leafMats.set(k, s); }
  }
  if (!leafMats.size) return geo;
  // the bark: the most used material that is neither leaf nor cut out
  let bark = -1, most = 0;
  for (const [k, c] of count) if (!mats[k]?.flags?.length && c > most) [bark, most] = [k, c];
  if (bark < 0) return geo;

  // cards: triangles of a leaf material joined by shared corners
  const parent = new Int32Array(nv).map((_, i) => i);
  const find = (a) => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
  for (let t = 0; t < nt; t++) if (leafMats.has(m16[t])) { const a = find(idx[t * 3]); parent[find(idx[t * 3 + 1])] = a; parent[find(idx[t * 3 + 2])] = a; }
  const cards = new Map();
  for (let t = 0; t < nt; t++) if (leafMats.has(m16[t])) { const r = find(idx[t * 3]); (cards.get(r) ?? cards.set(r, []).get(r)).push(t); }

  const drop = new Uint8Array(nt);
  const P = [], N = [], U = [], C = [], I = [], M = [];
  const vert = (p, n, u, v, c) => { P.push(p[0], p[1], p[2]); N.push(n[0], n[1], n[2]); U.push(u, v); C.push(c[0], c[1], c[2], 255); return nv + P.length / 3 - 1; };
  const white = [255, 255, 255];
  /** a twig: a three-sided tapering prism from a to b */
  function twig(a, b, r0, r1, rnd) {
    const ax = sub(b, a), l = len(ax);
    if (l < 0.01) return;
    const d = mul(ax, 1 / l);
    let e = norm(cross(d, Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
    e = turn(e, d, rnd() * 6.283);
    const f = cross(d, e), base = nv + P.length / 3;
    for (let k = 0; k < 3; k++) {
      const t = (k / 3) * 6.283, n = add(mul(e, Math.cos(t)), mul(f, Math.sin(t)));
      vert(add(a, mul(n, r0)), n, k / 3, 0, white);
      vert(add(b, mul(n, r1)), n, k / 3, l / 0.3, white);
    }
    for (let k = 0; k < 3; k++) {
      const a0 = base + k * 2, a1 = base + ((k + 1) % 3) * 2;
      I.push(a0, a1, a0 + 1, a1, a1 + 1, a0 + 1); M.push(bark, bark);
      stats.twigTris = (stats.twigTris ?? 0) + 2;
    }
  }

  let seed = 0;
  for (const c of name) seed = Math.imul(seed ^ c.charCodeAt(0), 16777619) >>> 0;
  for (const [root, tris] of cards) {
    const mat = m16[tris[0]], sheet = leafMats.get(mat);
    const t0 = tris[0];
    let cu = 0, cvv = 0;
    for (let k = 0; k < 3; k++) { cu += uv[idx[t0 * 3 + k] * 2] / 3; cvv += uv[idx[t0 * 3 + k] * 2 + 1] / 3; }
    const cell = sheet.cells.find((q) => q.layouts && cu >= q.r[0] - 1e-3 && cu <= q.r[2] + 1e-3 && cvv >= q.r[1] - 1e-3 && cvv <= q.r[3] + 1e-3);
    if (!cell) continue;
    const verts = [...new Set(tris.flatMap((t) => [idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]]))];
    const A = affine(verts, pos, uv);
    if (!A) continue;
    const rnd = rng(seed ^ Math.imul(root + 1, 2654435761));
    const [r0, r1, r2, r3] = cell.r, kx = (r2 - r0) / (cell.x1 - cell.x0), ky = (r3 - r1) / (cell.y1 - cell.y0);
    const X = mul(A[0], kx), Y = mul(A[1], -ky), s = (len(X) + len(Y)) / 2;
    if (!(s > 0.05 && s < 5)) continue;
    const Nc = norm(cross(X, Y));
    const at = (x, y) => add(A[2], add(mul(A[0], r0 + (x - cell.x0) * kx), mul(A[1], r3 - (y - cell.y0) * ky)));
    for (const t of tris) drop[t] = 1;
    stats.cards = (stats.cards ?? 0) + 1;
    const lay = cell.layouts[Math.floor(rnd() * cell.layouts.length)];
    const foot = at(0, 0);
    // twig ends, lifted out of the card's plane the further they are from its foot
    const ends = lay.ends.map(([x, y, p]) => ({ x, y, p, q: at(x, y), n: 0 }));
    for (const e of ends) { const d = Math.hypot(e.x, e.y) * s; e.q = add(e.q, mul(Nc, (rnd() - 0.5) * 0.9 * d)); }
    for (const f of lay.fans) for (let e = f[2]; e >= 0; e = ends[e].p) ends[e].n++;
    const radius = (n) => s * (0.0018 + 0.0013 * Math.sqrt(n));
    for (const e of ends) twig(e.p < 0 ? foot : ends[e.p].q, e.q, radius(e.n) * 1.1, radius(e.n) * 0.8, rnd);
    for (const [fx, fy, ei] of lay.fans) {
      const E = ends[ei], fc = sheet.fans[Math.floor(rnd() * sheet.fans.length)];
      const fs = s * SIZE * (0.85 + 0.25 * rnd());
      let Q = at(fx, fy);
      Q = add(Q, mul(Nc, dot(sub(E.q, at(E.x, E.y)), Nc) + (rnd() - 0.5) * 0.08 * s));
      let a = sub(Q, E.q);
      if (len(a) < 1e-3) a = sub(E.q, E.p < 0 ? foot : ends[E.p].q);
      a = norm(a);
      const side0 = norm(cross(a, Nc));
      a = norm(add(turn(a, side0, (rnd() - 0.5) * 1.2), [0, -0.12, 0])); // tilted out of the card, hanging a little
      let b = norm(cross(a, Nc));
      if (!isFinite(b[0])) b = norm(cross(a, [0, 1, 0]));
      b = turn(b, a, (rnd() - 0.5) * 2.0); // turned about its own stalk
      const n = norm(cross(b, a));
      const h = fc.y1 * fs;
      let B = E.q;
      if (len(sub(Q, E.q)) > 1.3 * h) { B = sub(Q, mul(a, 0.45 * h)); twig(E.q, B, s * 0.0019, s * 0.0014, rnd); }
      // a little lighter or darker, a little yellower or bluer, as leaves are
      const v = 0.86 + 0.14 * rnd(), w = (rnd() - 0.5) * 0.08;
      const col = [Math.round(255 * Math.min(1, v * (1 + w))), Math.round(255 * v), Math.round(255 * Math.min(1, v * (1 - w * 1.5)))];
      const [q0, q1, q2, q3] = fc.r;
      const corner = (x, y) => add(B, add(mul(b, x * fs), mul(a, y * fs)));
      const i0 = vert(corner(fc.x0, fc.y0), n, q0, q3, col), i1 = vert(corner(fc.x1, fc.y0), n, q2, q3, col);
      const i2 = vert(corner(fc.x1, fc.y1), n, q2, q1, col), i3 = vert(corner(fc.x0, fc.y1), n, q0, q1, col);
      I.push(i0, i1, i2, i0, i2, i3); M.push(mat, mat);
      stats.sprigs = (stats.sprigs ?? 0) + 1;
    }
  }
  if (!I.length) return geo;
  const keep = []; for (let t = 0; t < nt; t++) if (!drop[t]) keep.push(t);
  const nv2 = nv + P.length / 3, nt2 = keep.length + I.length / 3;
  const pos2 = new Float32Array(nv2 * 3), nrm2 = new Float32Array(nv2 * 3), uv2 = new Float32Array(nv2 * 2), col2 = new Uint8Array(nv2 * 4).fill(255);
  pos2.set(pos); pos2.set(P, nv * 3); nrm2.set(nrm); nrm2.set(N, nv * 3); uv2.set(uv); uv2.set(U, nv * 2);
  if (geo.col) col2.set(geo.col); col2.set(C, nv * 4);
  const idx2 = new Uint32Array(nt2 * 3), m2 = new Uint16Array(nt2);
  keep.forEach((t, i) => { idx2.set(idx.subarray(t * 3, t * 3 + 3), i * 3); m2[i] = m16[t]; });
  idx2.set(I, keep.length * 3); m2.set(M, keep.length);
  stats.before = (stats.before ?? 0) + nt; stats.after = (stats.after ?? 0) + nt2;
  // vertices no triangle uses any more (the dropped cards') are left: few, and the part writer keeps what it is given
  return { pos: pos2, nrm: nrm2, uv: uv2, col: col2, idx: idx2, m16: m2 };
}
