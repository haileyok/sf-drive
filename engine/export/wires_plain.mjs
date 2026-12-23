/**
 * Part `wires` in the plain finish (CONTRACT.md, "The whole map") for any of the city's tiles: what hangs over the streets, good from 6 m on.
 *   SF_FINISH=plain SF_TILES="i,j i,j ..." node engine/export/wires.mjs      (or SF_TILE=i,j)  ->  parts_plain/wires@i_j
 *  - The trolleybus's overhead as round7 has it (data/wires, pipeline/wires.py): the contact wires, the span wires that hold them and the bars between a
 *    pair, with their clamps and insulators as the thicker pieces of each line. Hangers, frogs and crossing frames are fine's.
 *  - Power lines on the wooden utility poles (wires_poles.mjs: round7's rows of kind utility_pole, linked as the map's power ways run, else along the
 *    street): three conductors on the crossarm's insulators of the pole's own model, the neutral on its spool, on most lines a secondary on the spool below,
 *    one to three telephone and cable bundles in clamps on the pole, each sagging as such a line does. No drops to the houses. round7's own power lines,
 *    which hang from the map's way nodes and not from the poles, are left out.
 * A wire is a tube of 3 sides (contact wires 4, for the bright strip the shoes leave underneath) with pieces of up to 5 m along its sag: the engine draws
 * every triangle of a material named contact, span, power or cable at least a pixel wide (src/stream.ts, wgsl/draw.wgsl).
 * Each line belongs to the tile its middle lies in (a span: the middle between its poles) and may hang over the border; what is on a pole (jumpers, cable
 * clamps) belongs to the pole's tile. The wires are one mesh in scene coordinates; the cable clamp is one mesh, the same in every tile, placed as instances.
 * A tile with nothing gets no part. Heights: a pole stands on the drawn ground (props_ground.mjs), else on its row's height (wires_poles.mjs poleFoot).
 */
import { existsSync, renameSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { Part, ORIGIN, PARTS, tilesOf, tileBox } from './part.mjs';
import { groundAt } from './props_ground.mjs';
import { utilityPoles, poleFittings, poleFoot, onPole, linesOf, hash } from './wires_poles.mjs';

const TILES = tilesOf();
if (!TILES.length) throw new Error('wires (plain): SF_TILE=i,j or SF_TILES="i,j i,j ..."');
const R7TILE = 256, STEP = 5, LONGEST = 15, TOLERANCE = 0.015, REACH = 50;

const start = Date.now();
const { poles, spans } = utilityPoles();
const fits = new Map();
for (const key of [...new Set(poles.map((p) => p.key))].sort()) fits.set(key, await poleFittings(key));
const tileOf = (x, z) => `${Math.floor((x - ORIGIN[0] + 128) / 256)},${Math.floor((z - ORIGIN[2] + 128) / 256)}`;

// a run of spans that goes straight on through its poles (two lines at a pole, turning by 30 degrees or less) keeps what a street's line keeps from pole
// to pole: how many telephone and cable bundles, whether a secondary; at a corner or where lines meet another run may begin
const at = poles.map(() => []);
spans.forEach(([a, b], s) => { at[a].push(s); at[b].push(s); });
const run = spans.map((_, s) => s);
const root = (s) => { while (run[s] !== s) s = run[s] = run[run[s]]; return s; };
poles.forEach((p, n) => { if (at[n].length === 2 && p.turn <= 30) { const ra = root(at[n][0]), rb = root(at[n][1]); if (ra !== rb) run[Math.max(ra, rb)] = Math.min(ra, rb); } });
const runOf = spans.map((_, s) => {
  const [a, b] = spans[root(s)], A = poles[a], B = poles[b], h = hash('bundles', A.x, A.z, B.x, B.z);
  return { bundles: h < 0.4 ? 1 : h < 0.8 ? 2 : 3, secondary: hash('secondary', A.x, A.z, B.x, B.z) < 0.6 };
});
/** the cable clamps a pole needs: as many as the most bundles of its runs */
const bundlesAt = (n) => Math.max(0, ...at[n].map((s) => runOf[s].bundles));
const fwd = (p) => [Math.sin(p.heading), Math.cos(p.heading)];
/** the side of its model (local z) a line from pole p towards (x, z) leaves on */
const sideOf = (p, x, z) => { const f = fwd(p); return (x - p.x) * f[0] + (z - p.z) * f[1] < 0 ? -1 : 1; };
const spansIn = new Map(), polesIn = new Map();
spans.forEach(([a, b], s) => { const A = poles[a], B = poles[b], k = tileOf((A.x + B.x) / 2, (A.z + B.z) / 2); (spansIn.get(k) ?? spansIn.set(k, []).get(k)).push(s); });
poles.forEach((p, n) => { const k = tileOf(p.x, p.z); (polesIn.get(k) ?? polesIn.set(k, []).get(k)).push(n); });
console.log(`wires (plain): ${poles.length} poles, ${spans.length} spans, ${fits.size} models read in ${((Date.now() - start) / 1000).toFixed(1)} s`);

// ---------------------------------------------------------------- shapes (the normals decide the front, CONTRACT.md)

const unit = (v) => { const l = Math.hypot(...v) || 1; return v.map((c) => c / l); };
const newGeo = () => ({ pos: [], nrm: [], col: [], idx: [], mats: [] });

/** A tube along the points, `sides` corners round, its frame carried along so that it does not twist; pieces where the line is much thicker than `thin`
 *  (a clamp, an insulator) take the material `ends`. A contact wire is bright underneath, where the shoes run. `rad`: one radius, or one per point. */
function tube(pts, rad, sides, thin, worn, mat, ends, o) {
  const n = pts.length, v0 = o.pos.length / 3;
  let N = null;
  for (let k = 0; k < n; k++) {
    const a = pts[Math.max(0, k - 1)], b = pts[Math.min(n - 1, k + 1)];
    let tx = b[0] - a[0], ty = b[1] - a[1], tz = b[2] - a[2];
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl; ty /= tl; tz /= tl;
    if (!N) N = Math.abs(ty) < 0.9 ? [tz, 0, -tx] : [0, -tz, ty];        // across, level where it can be
    const d = N[0] * tx + N[1] * ty + N[2] * tz;
    N = [N[0] - tx * d, N[1] - ty * d, N[2] - tz * d];
    const nl = Math.hypot(...N) || 1;
    N = [N[0] / nl, N[1] / nl, N[2] / nl];
    const B = [ty * N[2] - tz * N[1], tz * N[0] - tx * N[2], tx * N[1] - ty * N[0]], r = typeof rad === 'number' ? rad : rad[k], p = pts[k];
    for (let s = 0; s < sides; s++) {
      const th = ((s + 0.5) / sides) * 2 * Math.PI, c = Math.cos(th), sn = Math.sin(th);
      const nx = N[0] * c + B[0] * sn, ny = N[1] * c + B[1] * sn, nz = N[2] * c + B[2] * sn;
      o.pos.push(p[0] + nx * r - ORIGIN[0], p[1] + ny * r - ORIGIN[1], p[2] + nz * r - ORIGIN[2]);
      o.nrm.push(nx, ny, nz);
      const t = worn ? (ny < -0.55 ? 255 : 72) : 255;
      o.col.push(t, t, t, 255);
    }
  }
  for (let k = 0; k + 1 < n; k++) {
    const m = typeof rad !== 'number' && (rad[k] > thin * 2.5 || rad[k + 1] > thin * 2.5) ? ends : mat;
    for (let s = 0; s < sides; s++) {
      const a = v0 + k * sides + s, b = v0 + k * sides + ((s + 1) % sides), c = a + sides, d = b + sides;
      o.idx.push(a, c, b, b, c, d);
      o.mats.push(m, m);
    }
  }
  return (n - 1) * sides * 2;
}

/** A box about c (model metres) with half sizes along x, y, z: corners, normals and triangles for a mesh of its own. */
function box(c, h, mat, o) {
  for (const [ax, e1, e2] of [[0, 1, 2], [1, 2, 0], [2, 0, 1]]) for (const s of [1, -1]) {
    const base = o.pos.length / 3;
    for (const [p, q] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      const v = [0, 0, 0], n = [0, 0, 0];
      v[ax] = c[ax] + s * h[ax]; v[e1] = c[e1] + p * h[e1]; v[e2] = c[e2] + q * h[e2]; n[ax] = s;
      o.pos.push(...v); o.nrm.push(...n); o.col.push(255, 255, 255, 255);
    }
    o.idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    o.mats.push(mat, mat);
  }
}

/** A line hung from a to b, sagging by `sag` of its length in the middle: a parabola below the chord, lowest nearer the lower end as a catenary is. */
function hang(a, b, sag) {
  const L = Math.hypot(b[0] - a[0], b[2] - a[2]), n = Math.max(4, Math.ceil(L / STEP)), s = sag * L, out = [];
  for (let k = 0; k <= n; k++) { const t = k / n; out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t - 4 * s * t * (1 - t), a[2] + (b[2] - a[2]) * t]); }
  return out;
}

/** round7's points are 1.3 to 3.6 m apart: fewer, where the line runs straight to within 15 mm, never more than 15 m apart; the ends of every thicker piece stay. */
function simplify(pts, rad) {
  const n = pts.length, keep = new Uint8Array(n);
  keep[0] = keep[n - 1] = 1;
  for (let k = 1; k < n - 1; k++) if (rad[k] !== rad[k - 1] || rad[k] !== rad[k + 1]) keep[k] = 1;
  const todo = [];
  for (let a = 0, b = 1; b < n; b++) if (keep[b]) { todo.push([a, b]); a = b; }
  while (todo.length) {
    const [a, b] = todo.pop();
    if (b - a < 2) continue;
    const A = pts[a], B = pts[b], d = [B[0] - A[0], B[1] - A[1], B[2] - A[2]], L2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] || 1;
    // a piece too long is split at its farthest point whatever that is
    let far = -1, most = Math.sqrt(L2) > LONGEST ? -1 : TOLERANCE;
    for (let k = a + 1; k < b; k++) {
      const P = pts[k], t = ((P[0] - A[0]) * d[0] + (P[1] - A[1]) * d[1] + (P[2] - A[2]) * d[2]) / L2;
      const e = Math.hypot(A[0] + d[0] * t - P[0], A[1] + d[1] * t - P[1], A[2] + d[2] * t - P[2]);
      if (e > most) { most = e; far = k; }
    }
    if (far < 0) continue;
    keep[far] = 1;
    todo.push([a, far], [far, b]);
  }
  const P = [], R = [];
  for (let k = 0; k < n; k++) if (keep[k]) { P.push(pts[k]); R.push(rad[k]); }
  return [P, R];
}

const lengthOf = (pts) => { let L = 0; for (let k = 1; k < pts.length; k++) L += Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1], pts[k][2] - pts[k - 1][2]); return L; };

// round7's wires tiles, a few at a time (a run of many tiles reads each up to four times)
const round7 = new Map();
function round7Lines(i, j) {
  const k = `${i}_${j}`;
  if (round7.has(k)) { const v = round7.get(k); round7.delete(k); round7.set(k, v); return v; }
  const v = linesOf(i, j);
  round7.set(k, v);
  if (round7.size > 12) round7.delete(round7.keys().next().value);
  return v;
}

/** groundAt, or where it cannot read the ground tiles under the box, nothing (the poles then stand on their rows' heights), said once */
let groundFailed = false;
function safeGround(box) {
  try { return groundAt(box); } catch (e) {
    if (!groundFailed) console.warn(`wires (plain): no drawn ground (${e.message.split('\n')[0]}); the poles stand on their rows' heights`);
    groundFailed = true;
    return () => null;
  }
}

// ---------------------------------------------------------------- one tile

const MATERIALS = [
  // hard-drawn copper, dark brown above; underneath the trolley poles' shoes keep a strip of it bright (vertex tint)
  ['contact', { name: 'contact wire', base: [0.85, 0.57, 0.45], rough: 0.4, metal: 1 }],
  ['span', { name: 'span wire', base: [0.34, 0.34, 0.33], rough: 0.6, metal: 1 }],
  ['power', { name: 'power conductor', base: [0.52, 0.53, 0.54], rough: 0.62, metal: 1 }],
  ['jacket', { name: 'cable jacket', base: [0.035, 0.035, 0.034], rough: 0.5, metal: 0 }],
  ['bar', { name: 'spreader bar', base: [0.09, 0.09, 0.09], rough: 0.5, metal: 0 }],
  ['strain', { name: 'strain insulator', base: [0.11, 0.08, 0.06], rough: 0.4, metal: 0 }],
  ['zinc', { name: 'galvanised steel', base: [0.55, 0.56, 0.56], rough: 0.5, metal: 1 }],
];
const TROLLEY = [
  // by the thinnest place of a line (wires.py): what it is, its material, the material of its thicker pieces, sides
  { what: 'contact wire', is: (r) => Math.abs(r - 0.0075) < 4e-4, mat: 'contact', ends: 'strain', sides: 4, worn: true },
  { what: 'span wire', is: (r) => Math.abs(r - 0.006) < 2e-4, mat: 'span', ends: 'strain', sides: 3 },
  { what: 'spreader bar', is: (r, len) => Math.abs(r - 0.018) < 5e-4 && len < 1.2, mat: 'bar', ends: 'bar', sides: 4 },
];

function makeTile(ti, tj) {
  const t0 = Date.now(), name = `wires@${ti}_${tj}`, key = `${ti},${tj}`, B = tileBox(ti, tj);
  const inTile = (x, z) => x >= B[0] && x < B[2] && z >= B[1] && z < B[3];
  const o = newGeo(), km = new Map(), count = new Map();
  const add = (k, v) => km.set(k, (km.get(k) ?? 0) + v), bump = (k, v = 1) => count.set(k, (count.get(k) ?? 0) + v);
  const M = Object.fromEntries(MATERIALS.map(([k], n) => [k, n]));

  // the trolleybus's overhead: round7's lines whose middle lies here, from the round7 tiles under this one (a line lies in the tile of its middle)
  for (let i = Math.floor(B[0] / R7TILE); i <= Math.floor((B[2] - 1e-6) / R7TILE); i++) for (let j = Math.floor(B[1] / R7TILE); j <= Math.floor((B[3] - 1e-6) / R7TILE); j++)
    for (const l of round7Lines(i, j)) {
      const mid = l.pts[l.pts.length >> 1];
      if (!inTile(mid[0], mid[2])) continue;
      const c = TROLLEY.find((q) => q.is(l.thin, l.len));
      if (!c) { bump('round7 power, telephone and drops left out'); continue; }
      const [pts, rad] = simplify(l.pts, l.rad);
      tube(pts, rad, c.sides, l.thin, !!c.worn, M[c.mat], M[c.ends], o);
      add(c.what, l.len);
    }

  // power lines on the utility poles
  const ground = safeGround([B[0] - REACH, B[1] - REACH, B[2] + REACH, B[3] + REACH]), feet = new Map();
  const foot = (n) => { if (!feet.has(n)) feet.set(n, poleFoot(ground, poles[n])); return feet.get(n); };
  const line = (pts, r, mat, what) => { tube(pts, r, 3, r, false, mat, mat, o); add(what, lengthOf(pts)); };
  const sides = poles.map(() => null);
  const sidesOf = (n) => { if (!sides[n]) { const p = poles[n]; sides[n] = new Set(p.links.map((m) => sideOf(p, poles[m].x, poles[m].z))); } return sides[n]; };
  for (const s of spansIn.get(key) ?? []) {
    const [a, b, how] = spans[s];
    const A = poles[a], Bp = poles[b], fa = fits.get(A.key), fb = fits.get(Bp.key), ya = foot(a), yb = foot(b);
    const sa = sideOf(A, Bp.x, Bp.z), sb = sideOf(Bp, A.x, A.z), d = unit([Bp.x - A.x, Bp.z - A.z]), right = [d[1], -d[0]];
    const h = hash('span', A.x, A.z, Bp.x, Bp.z), L = Math.hypot(Bp.x - A.x, Bp.z - A.z), { bundles, secondary } = runOf[s];
    // conductors paired by their place across the span (two poles turned the other way round swap the outer ones, and the middle one crosses over)
    const ends = (P, y, f, s) => f.conductors.map((c) => onPole(P, y, c.x, c.y, c.z[s])).sort((u, v) => (u[0] - P.x) * right[0] + (u[2] - P.z) * right[1] - ((v[0] - P.x) * right[0] + (v[2] - P.z) * right[1]));
    const ca = ends(A, ya, fa, sa), cb = ends(Bp, yb, fb, sb);
    for (let k = 0; k < 3; k++) line(hang(ca[k], cb[k], 0.011 + 0.004 * h), 0.0065, M.power, 'conductor');
    line(hang(onPole(A, ya, 0, fa.neutral.y, fa.neutral.z[sa]), onPole(Bp, yb, 0, fb.neutral.y, fb.neutral.z[sb]), 0.015 + 0.004 * h), 0.0075, M.power, 'neutral');
    if (secondary) line(hang(onPole(A, ya, 0, fa.secondary.y, fa.secondary.z[sa]), onPole(Bp, yb, 0, fb.secondary.y, fb.secondary.z[sb]), 0.02 + 0.006 * h), 0.012, M.jacket, 'secondary');
    for (let k = 0; k < bundles; k++) {
      const r = [0.016, 0.022, 0.012][k] * (0.85 + 0.3 * hash('fat', A.x, A.z, k));
      line(hang(onPole(A, ya, fa.cables.x, fa.cables.y[k], 0), onPole(Bp, yb, fb.cables.x, fb.cables.y[k], 0), 0.022 + 0.008 * hash('cable sag', A.x, A.z, k)), r, M.jacket, 'telephone and cable');
    }
    bump(`spans (${how})`);
    if (L > 60) bump('spans over 60 m');
  }

  // on the poles of this tile: the neutral and the conductors of a double arm go on from one side to the other; clamps for the cable bundles
  const clamps = [];
  for (const n of polesIn.get(key) ?? []) {
    const p = poles[n], f = fits.get(p.key), y = foot(n);
    bump(p.links.length ? 'poles with lines' : 'poles alone');
    if (!p.links.length) continue;
    if (sidesOf(n).size === 2) {
      const N = f.neutral;
      line([onPole(p, y, 0, N.y, N.z[-1]), onPole(p, y, 0.1, N.y - 0.05, -0.15), onPole(p, y, 0.16, N.y - 0.07, 0), onPole(p, y, 0.1, N.y - 0.05, 0.15), onPole(p, y, 0, N.y, N.z[1])], 0.0075, M.power, 'neutral');
      if (!f.strain) for (const c of f.conductors) if (Math.abs(c.z[1] - c.z[-1]) > 0.05) line([onPole(p, y, c.x, c.y, c.z[-1]), onPole(p, y, c.x, c.y, c.z[1])], 0.0065, M.power, 'conductor');
    }
    for (let k = 0; k < bundlesAt(n); k++) clamps.push(onPole(p, y, f.cables.x - 0.012, f.cables.y[k] + 0.006, 0).concat(p.heading));
  }

  const tris = o.idx.length / 3;
  if (!tris && !clamps.length) {
    // nothing here: no part (and none left over from an earlier run)
    const to = join(PARTS, name);
    if (existsSync(to)) { rmSync(`${to}.old`, { recursive: true, force: true }); renameSync(to, `${to}.old`); console.log(`${name}: nothing; the earlier part moved to ${name}.old`); }
    console.log(`${name}: nothing (${((Date.now() - t0) / 1000).toFixed(1)} s)`);
    return { name, tris: 0 };
  }
  const part = new Part(name);
  for (const [, m] of MATERIALS) part.material(m);
  if (tris) part.instance(part.mesh({ name: `wires ${ti}_${tj}`, pos: Float32Array.from(o.pos), nrm: Float32Array.from(o.nrm), col: Uint8Array.from(o.col), idx: Uint32Array.from(o.idx), mats: Uint16Array.from(o.mats) }));
  if (clamps.length) {
    // a bolted clamp, 4 cm across, 5 cm high, 7 cm along the line, against the pole; the cable runs through its outer half
    const c = newGeo();
    box([0, 0, 0], [0.02, 0.025, 0.035], M.zinc, c);
    const mesh = part.mesh({ name: 'wires cable clamp', pos: Float32Array.from(c.pos), nrm: Float32Array.from(c.nrm), idx: Uint32Array.from(c.idx), mat: M.zinc });
    for (const [x, y, z, hd] of clamps) { const cs = Math.cos(hd), sn = Math.sin(hd); part.instance(mesh, [cs, 0, sn, x - ORIGIN[0], 0, 1, 0, y - ORIGIN[1], -sn, 0, cs, z - ORIGIN[2]]); }
  }
  part.done();
  const wire = [...km.values()].reduce((s, v) => s + v, 0);
  const s = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(`${name}: ${s} s, ${tris} triangles, ${clamps.length} clamps, ${(wire / 1000).toFixed(2)} km of wire, ${(tris / Math.max(1, wire)).toFixed(2)} triangles a metre; ` +
    [...km].sort().map(([k, v]) => `${k} ${(v / 1000).toFixed(2)} km`).join(', ') + '; ' + [...count].sort().map(([k, v]) => `${v} ${k}`).join(', '));
  return { name, tris };
}

for (const [i, j] of TILES) makeTile(i, j);
console.log(`wires (plain): ${TILES.length} tiles in ${((Date.now() - start) / 1000).toFixed(1)} s`);
