#!/usr/bin/env node
/**
 * Part `wires`: what hangs over the streets round the block, as round7's data/wires has it (pipeline/wires.py): the trolleybus's two contact wires per
 * direction with the bars between them and the span wires that hold them, power lines on their crossarms, the neutral below, telephone and cable bundles,
 * and the drops to the houses. There each wire is a ribbon that the game's shader turns to the eye; here it is what it is, a tube a few millimetres thick,
 * with its clamps and insulators thicker at the ends.
 *   node engine/export/wires.mjs [--part wires]
 * Ring A 8 sides, B 6, C 4; nothing beyond C (400 m from the block), where a wire is a tenth of a pixel.
 *
 * The city's tiles (CONTRACT.md "Tiles of the city"): SF_TILE=i,j makes `wires@i_j`, SF_TILE=far `wires@far` (what hangs within 250 m round the nine
 * tiles, outside them); every line, frame and clamp goes to the tile its middle lies in.
 *  - The trolleybus overhead as round7 has it (contact wires, spreader bars, span wires), and what it left out: the hangers from the span wire down
 *    to each contact wire (rod, insulator, ear), frogs where a line splits, and crossing frames where two lines cross.
 *  - On the wooden utility poles of wires_plan.mjs (part props stands them up): three conductors on the crossarm's insulators at 11.35 m, the neutral
 *    on its spools at 9.4 m, a secondary at 8.9 m on most spans, two to four telephone and cable bundles on the clamps at 7.40 to 6.56 m, each sagging
 *    as such a line does (conductors little, cable bundles more, drops most); the drops to the houses with their wall brackets, drip loops and
 *    weatherheads, and telephone drops; in Chinatown the cables from wall to wall across the alleys.
 *   SF_TILE=0,-1 node engine/export/wires.mjs
 * Tubes of 8 sides in the tiles, 4 in far (and there no brackets and masts).
 *
 * The plain finish for any tile of the whole map (SF_FINISH=plain, SF_TILE=i,j or SF_TILES="i,j ..."): wires_plain.mjs.
 */
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { Part, ORIGIN, FINISH } from './part.mjs';
import { groundAt } from './props_ground.mjs';

const PLAIN = FINISH === 'plain';
if (PLAIN) await import('./wires_plain.mjs');
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
const PLAN = process.env.SF_WIRES_PLAN ?? join(homedir(), 'scratch-ref/sf-drive/work/props/wires/plan.json');
const MODE = process.env.SF_TILE, FAR = MODE === 'far', CELL = MODE && !FAR ? MODE.split(',').map(Number) : null;
if (!PLAIN && MODE && !FAR && (CELL.length !== 2 || !CELL.every(Number.isInteger))) throw new Error(`SF_TILE=${MODE}: i,j or far`);
const BASE = arg('part', 'wires'), NAME = !MODE ? BASE : FAR ? `${BASE}@far` : `${BASE}@${CELL[0]}_${CELL[1]}`;
const TILE = 256, BLOCK = [700, 2010, 960, 2260], REACH = [25, 120, 400], SIDES = [8, 6, 4];
const away = (x, z) => Math.hypot(Math.max(BLOCK[0] - x, 0, x - BLOCK[2]), Math.max(BLOCK[1] - z, 0, z - BLOCK[3]));
const ringOf = (x, z) => { const d = away(x, z); return d <= REACH[0] ? 0 : d <= REACH[1] ? 1 : d <= REACH[2] ? 2 : 3; };
const ORG = [830, 2135], SIDE = 256, NINE = [ORG[0] - 1.5 * SIDE, ORG[1] - 1.5 * SIDE, ORG[0] + 1.5 * SIDE, ORG[1] + 1.5 * SIDE], AROUND = 250;
const AREA = [NINE[0] - AROUND, NINE[1] - AROUND, NINE[2] + AROUND, NINE[3] + AROUND];
const inBox = (b, x, z) => x >= b[0] && x < b[2] && z >= b[1] && z < b[3];
const TILE_BOX = CELL && [ORG[0] + SIDE * CELL[0] - SIDE / 2, ORG[1] + SIDE * CELL[1] - SIDE / 2, ORG[0] + SIDE * CELL[0] + SIDE / 2, ORG[1] + SIDE * CELL[1] + SIDE / 2];
const mine = FAR ? (x, z) => inBox(AREA, x, z) && !inBox(NINE, x, z) : (x, z) => inBox(TILE_BOX, x, z);

/** SFM1 (pipeline/sfm.py): [{name, material, verts, attrs: {name: {data, size}}, index}] */
function readSfm(file) {
  const raw = readFileSync(file);
  if (raw.toString('latin1', 0, 4) !== 'SFM1') throw new Error(`${file}: not SFM1`);
  const n = raw.readUInt32LE(4), js = JSON.parse(raw.toString('utf8', 8, 8 + n)), base = 8 + n, ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength), out = [];
  for (const m of js.meshes) {
    if (m.blocks || m.index?.type !== 'u32') continue;
    const attrs = {};
    for (const [k, a] of Object.entries(m.attributes)) attrs[k] = { data: new ({ f32: Float32Array, i8n: Int8Array, u8n: Uint8Array }[a.type])(ab, base + a.offset, m.vertices * a.size), size: a.size };
    out.push({ name: m.name, material: m.material, verts: m.vertices, attrs, index: new Uint32Array(ab, base + m.index.offset, m.indices) });
  }
  return out;
}
/** The lines of one round7 wires tile, world metres: [{pts, rad, len}] (wires.py: every point twice, sides -1 and 1; triangles (a, a+1, a+3), (a, a+3, a+2) join point a/2 to the next). */
function linesOf(i, j) {
  const f = join(R7, 'data/wires', `${i}_${j}.sfm`), out = [];
  if (!existsSync(f)) return out;
  for (const m of readSfm(f)) {
    if (m.material !== 'wire') continue;
    const P = m.attrs.position.data, UV = m.attrs.uv.data, I = m.index, pairs = m.verts / 2;
    const next = new Int32Array(pairs).fill(-1), prev = new Int32Array(pairs).fill(-1);
    for (let t = 0; t < I.length; t += 3) { const a = I[t]; if (!(a & 1) && I[t + 1] === a + 1 && I[t + 2] === a + 3) { next[a >> 1] = (a >> 1) + 1; prev[(a >> 1) + 1] = a >> 1; } }
    for (let s = 0; s < pairs; s++) {
      if (prev[s] >= 0 || next[s] < 0) continue;
      const pts = [], rad = [];
      for (let k = s; k >= 0; k = next[k]) { pts.push([P[k * 6] + i * TILE, P[k * 6 + 1], P[k * 6 + 2] + j * TILE]); rad.push(UV[k * 4 + 1]); }
      let len = 0;
      for (let k = 1; k < pts.length; k++) len += Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1], pts[k][2] - pts[k - 1][2]);
      out.push({ pts, rad, len });
    }
  }
  return out;
}

// ---------------------------------------------------------------- what each wire is, from how thick wires.py made it

const part = PLAIN ? null : new Part(NAME);
const M = PLAIN ? {} : {
  // hard-drawn copper, dark brown above; underneath the trolley poles' shoes keep a strip of it bright (vertex tint)
  contact: part.material({ name: 'contact wire', base: [0.85, 0.57, 0.45], rough: 0.4, metal: 1 }),
  span: part.material({ name: 'span wire', base: [0.34, 0.34, 0.33], rough: 0.6, metal: 1 }),
  power: part.material({ name: 'power conductor', base: [0.52, 0.53, 0.54], rough: 0.62, metal: 1 }),
  jacket: part.material({ name: 'cable jacket', base: [0.035, 0.035, 0.034], rough: 0.5, metal: 0 }),
  bar: part.material({ name: 'spreader bar', base: [0.09, 0.09, 0.09], rough: 0.5, metal: 0 }),
  porcelain: part.material({ name: 'insulator', base: [0.56, 0.55, 0.52], rough: 0.3, metal: 0 }),
  strain: part.material({ name: 'strain insulator', base: [0.11, 0.08, 0.06], rough: 0.4, metal: 0 }),
};
if (MODE && !PLAIN) Object.assign(M, {
  zinc: part.material({ name: 'galvanised steel', base: [0.55, 0.56, 0.56], rough: 0.5, metal: 1 }),
  bronze: part.material({ name: 'bronze fitting', base: [0.5, 0.36, 0.24], rough: 0.55, metal: 1 }),
  conduit: part.material({ name: 'painted conduit', base: [0.46, 0.45, 0.42], rough: 0.65, metal: 0 }),
  phone: part.material({ name: 'telephone drop', base: [0.06, 0.06, 0.058], rough: 0.55, metal: 0 }),
});
/** By the thinnest place of a wire (wires.py): its material, the material of its thick ends, and its name. */
function classOf(r, len) {
  if (Math.abs(r - 0.0075) < 4e-4) return ['contact wire', M.contact, M.strain];
  if (Math.abs(r - 0.006) < 2e-4) return ['span wire', M.span, M.strain];
  if (Math.abs(r - 0.0065) < 2e-4) return ['power conductor', M.power, M.porcelain];
  if (Math.abs(r - 0.018) < 5e-4 && len < 1.2) return ['spreader bar', M.bar, M.bar];
  if (Math.abs(r - 0.016) < 5e-4) return ['neutral', M.power, M.porcelain];
  if (Math.abs(r - 0.009) < 5e-4) return ['service drop', M.jacket, M.jacket];
  return ['telephone and cable', M.jacket, M.strain];
}

// ---------------------------------------------------------------- shapes: tubes along lines, turned pieces, rods, boxes (the normals decide the front, CONTRACT.md)

const newGeo = () => ({ pos: [], nrm: [], col: [], idx: [], mats: [] });
const unit = (v) => { const l = Math.hypot(...v) || 1; return v.map((c) => c / l); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
/** two unit vectors square to `t` and to each other, the first level where it can be */
const across = (t) => { const N = unit(Math.abs(t[1]) < 0.9 ? [t[2], 0, -t[0]] : [0, -t[2], t[1]]); return [N, cross(t, N)]; };

/**
 * A tube along the points, `sides` corners round, its frame carried along so that it does not twist. Where a point is much thicker than the wire (a clamp,
 * an insulator) its pieces take the material of the ends. A contact wire is bright underneath, where the shoes run. `rad`: a radius, or one per point.
 * Returns the triangles added.
 */
function tube(pts, rad, sides, thin, worn, mat, ends, o) {
  const n = pts.length, v0 = o.pos.length / 3;
  let N = null;
  for (let k = 0; k < n; k++) {
    const a = pts[Math.max(0, k - 1)], b = pts[Math.min(n - 1, k + 1)];
    let tx = b[0] - a[0], ty = b[1] - a[1], tz = b[2] - a[2];
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl; ty /= tl; tz /= tl;
    if (!N) { N = Math.abs(ty) < 0.9 ? [tz, 0, -tx] : [0, -tz, ty]; }          // across, level where it can be
    const d = N[0] * tx + N[1] * ty + N[2] * tz;
    N = [N[0] - tx * d, N[1] - ty * d, N[2] - tz * d];
    const nl = Math.hypot(...N) || 1;
    N = [N[0] / nl, N[1] / nl, N[2] / nl];
    const B = [ty * N[2] - tz * N[1], tz * N[0] - tx * N[2], tx * N[1] - ty * N[0]], r = typeof rad === 'number' ? rad : rad[k], p = pts[k];
    for (let s = 0; s < sides; s++) {
      const th = ((s + 0.5) / sides) * 2 * Math.PI, c = Math.cos(th), sn = Math.sin(th);
      const nx = N[0] * c + B[0] * sn, ny = N[1] * c + B[1] * sn, nz = N[2] * c + B[2] * sn;
      o.pos.push(p[0] + nx * r - ORIGIN[0], p[1] + ny * r, p[2] + nz * r - ORIGIN[2]);
      o.nrm.push(nx, ny, nz);
      const t = worn ? (ny < -0.55 ? 255 : 72) : 255;
      o.col.push(t, t, t, 255);
    }
  }
  let added = 0;
  for (let k = 0; k + 1 < n; k++) {
    const m = typeof rad !== 'number' && (rad[k] > thin * 2.5 || rad[k + 1] > thin * 2.5) ? ends : mat;
    for (let s = 0; s < sides; s++) {
      const a = v0 + k * sides + s, b = v0 + k * sides + ((s + 1) % sides), c = a + sides, d = b + sides;
      o.idx.push(a, c, b, b, c, d);
      o.mats.push(m, m);
      added += 2;
    }
  }
  return added;
}

/** A piece turned about the axis from `base` (unit `axis`): profile [[radius, distance along], ...], closed where the radius is 0. */
function lathe(base, axis, prof, segs, mat, o) {
  const [N, B] = across(axis), v0 = o.pos.length / 3, n = prof.length;
  for (let k = 0; k < n; k++) {
    const [r0, t0] = prof[Math.max(0, k - 1)], [r1, t1] = prof[Math.min(n - 1, k + 1)], r = prof[k][0], t = prof[k][1];
    const dr = r1 - r0, dt = t1 - t0, l = Math.hypot(dr, dt) || 1, nr = dt / l, na = -dr / l;   // the profile's outward normal: out by nr, along by na
    for (let s = 0; s < segs; s++) {
      const th = (s / segs) * 2 * Math.PI, c = Math.cos(th), sn = Math.sin(th), w = [N[0] * c + B[0] * sn, N[1] * c + B[1] * sn, N[2] * c + B[2] * sn];
      o.pos.push(base[0] + axis[0] * t + w[0] * r - ORIGIN[0], base[1] + axis[1] * t + w[1] * r, base[2] + axis[2] * t + w[2] * r - ORIGIN[2]);
      o.nrm.push(...unit([w[0] * nr + axis[0] * na, w[1] * nr + axis[1] * na, w[2] * nr + axis[2] * na]));
      o.col.push(255, 255, 255, 255);
    }
  }
  for (let k = 0; k + 1 < n; k++) for (let s = 0; s < segs; s++) {
    const a = v0 + k * segs + s, b = v0 + k * segs + ((s + 1) % segs), c = a + segs, d = b + segs;
    o.idx.push(a, b, c, b, d, c);
    o.mats.push(mat, mat);
  }
  return (n - 1) * segs * 2;
}

/** A straight rod from a to b, closed at both ends. */
function rod(a, b, r, segs, mat, o) {
  const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], L = Math.hypot(...d);
  if (L < 1e-4) return 0;
  return lathe(a, d.map((c) => c / L), [[0, 0], [r, 0], [r, 0], [r, L], [r, L], [0, L]], segs, mat, o);
}

/** A box about c with unit axes u, v, w and half sizes. */
function box(c, u, v, w, hu, hv, hw, mat, o) {
  for (const [ax, h, e1, h1, e2, h2] of [[u, hu, v, hv, w, hw], [v, hv, w, hw, u, hu], [w, hw, u, hu, v, hv]]) for (const s of [1, -1]) {
    const base = o.pos.length / 3;
    for (const [p, q] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      o.pos.push(c[0] + ax[0] * s * h + e1[0] * p * h1 + e2[0] * q * h2 - ORIGIN[0], c[1] + ax[1] * s * h + e1[1] * p * h1 + e2[1] * q * h2, c[2] + ax[2] * s * h + e1[2] * p * h1 + e2[2] * q * h2 - ORIGIN[2]);
      o.nrm.push(ax[0] * s, ax[1] * s, ax[2] * s);
      o.col.push(255, 255, 255, 255);
    }
    o.idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    o.mats.push(mat, mat);
  }
  return 12;
}

/** A line hung from a to b, sagging by `sag` of its length in the middle: a parabola, lowest nearer the lower end as a catenary is. */
function hang(a, b, sag, step) {
  const L = Math.hypot(b[0] - a[0], b[2] - a[2]), n = Math.max(4, Math.ceil(L / step)), s = sag * L, out = [];
  for (let k = 0; k <= n; k++) { const t = k / n; out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t - 4 * s * t * (1 - t), a[2] + (b[2] - a[2]) * t]); }
  return out;
}

/** A number from 0 to 1 that stays the same for the same things (as wires_plan.mjs's). */
function hash(...a) {
  let h = 2166136261;
  for (const v of a) { const s = typeof v === 'number' ? v.toFixed(2) : String(v); for (let k = 0; k < s.length; k++) h = Math.imul(h ^ s.charCodeAt(k), 16777619); }
  h = Math.imul(h ^ (h >>> 15), 2246822519); h = Math.imul(h ^ (h >>> 13), 3266489917);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

const km = new Map(), bump = (k, v = 1) => km.set(k, (km.get(k) ?? 0) + v);

if (!PLAIN) { if (!MODE) block(); else tiles(); }

/** Round the block: the wires of the round's tiles there, as lines with a radius at each point. */
function block() {
  const T = [Math.floor((BLOCK[0] - REACH[2]) / TILE), Math.floor((BLOCK[1] - REACH[2]) / TILE), Math.floor((BLOCK[2] + REACH[2]) / TILE), Math.floor((BLOCK[3] + REACH[2]) / TILE)];
  const tris = [0, 0, 0];
  let meshes = 0, kept = 0, far = 0;
  for (let j = T[1]; j <= T[3]; j++) for (let i = T[0]; i <= T[2]; i++) {
    const o = newGeo();
    for (const { pts, rad, len } of linesOf(i, j)) {
      const mid = pts[pts.length >> 1], ring = ringOf(mid[0], mid[2]);
      if (ring > 2) { far++; continue; }
      const thin = Math.min(...rad), [what, mat, ends] = classOf(thin, len);
      bump(`${what} ${'ABC'[ring]}`, len / 1000);
      tris[ring] += tube(pts, rad, SIDES[ring], thin, what === 'contact wire', mat, ends, o);
      kept++;
    }
    if (!o.idx.length) continue;
    const mesh = part.mesh({ name: `wires ${i}_${j}`, pos: Float32Array.from(o.pos), nrm: Float32Array.from(o.nrm), col: Uint8Array.from(o.col), idx: Uint32Array.from(o.idx), mats: Uint16Array.from(o.mats) });
    part.instance(mesh);
    meshes++;
  }
  part.done();
  console.log(`wires: ${kept} kept in ${meshes} tiles (${far} beyond ring C left out); triangles A ${tris[0]}, B ${tris[1]}, C ${tris[2]}`);
  console.log([...km].sort().map(([k, v]) => `${k} ${v.toFixed(2)} km`).join(', '));
}

/** One of the city's tiles, or far. */
function tiles() {
  const o = newGeo(), sides = FAR ? 4 : 8, segs = FAR ? 5 : 10, step = FAR ? 3 : 1.25;
  const T = AREA.map((v) => Math.floor(v / TILE));

  // ---------------------------------------------------------------- the trolleybus's overhead from round7
  const contact = [], spans = [], bars = [];
  for (let j = T[1]; j <= T[3]; j++) for (let i = T[0]; i <= T[2]; i++)
    for (const l of linesOf(i, j)) {
      const mid = l.pts[l.pts.length >> 1];
      if (!inBox(AREA, mid[0], mid[2])) continue;
      const thin = Math.min(...l.rad), [what, mat, ends] = classOf(thin, l.len);
      if (what === 'contact wire') contact.push(l); else if (what === 'span wire') spans.push(l); else if (what === 'spreader bar') bars.push(l);
      else { if (mine(mid[0], mid[2])) bump(`round7 ${what}: left out (wires_plan's lines instead)`); continue; }
      if (!mine(mid[0], mid[2])) continue;
      tube(l.pts, l.rad, sides, thin, what === 'contact wire', mat, ends, o);
      bump(`${what} km`, l.len / 1000);
    }

  // segments of the span wires and the contact wires, by 8 m cells, to find what lies over or across what
  const cellsOf = (lines) => {
    const g = new Map();
    lines.forEach((l, li) => {
      for (let k = 1; k < l.pts.length; k++) {
        const a = l.pts[k - 1], b = l.pts[k];
        for (let gx = Math.floor(Math.min(a[0], b[0]) / 8); gx <= Math.floor(Math.max(a[0], b[0]) / 8); gx++)
          for (let gz = Math.floor(Math.min(a[2], b[2]) / 8); gz <= Math.floor(Math.max(a[2], b[2]) / 8); gz++) { const key = `${gx},${gz}`; (g.get(key) ?? g.set(key, []).get(key)).push([li, k, a, b]); }
      }
    });
    return g;
  };
  /** the nearest point (plan) of those lines to (x, z): {d, p: [x, y, z], li, a, b} */
  const nearest = (g, x, z) => {
    let best = { d: Infinity };
    for (let gx = Math.floor(x / 8) - 1; gx <= Math.floor(x / 8) + 1; gx++) for (let gz = Math.floor(z / 8) - 1; gz <= Math.floor(z / 8) + 1; gz++)
      for (const [li, , a, b] of g.get(`${gx},${gz}`) ?? []) {
        const ex = b[0] - a[0], ez = b[2] - a[2], t = Math.max(0, Math.min(1, ((x - a[0]) * ex + (z - a[2]) * ez) / (ex * ex + ez * ez || 1)));
        const p = [a[0] + ex * t, a[1] + (b[1] - a[1]) * t, a[2] + ez * t], d = Math.hypot(p[0] - x, p[2] - z);
        if (d < best.d) best = { d, p, li, a, b };
      }
    return best;
  };
  const spanCells = cellsOf(spans), wireCells = cellsOf(contact);

  // hangers: from the span wire above each contact wire at a spreader bar, a rod with an insulator down to an ear that grips the wire
  for (const b of bars) {
    const p0 = b.pts[0], p1 = b.pts[b.pts.length - 1], L = Math.hypot(p1[0] - p0[0], p1[2] - p0[2]);
    if (!mine((p0[0] + p1[0]) / 2, (p0[2] + p1[2]) / 2) || L < 0.3) continue;
    const ux = (p1[0] - p0[0]) / L, uz = (p1[2] - p0[2]) / L;
    for (const [e, s] of [[p0, 1], [p1, -1]]) {
      const w = nearest(wireCells, e[0] + ux * s * 0.12, e[2] + uz * s * 0.12);
      if (w.d > 0.2) { bump('hanger: no contact wire at the bar end'); continue; }
      const ear = w.p, up = nearest(spanCells, ear[0], ear[2]), drop = up.d < 0.8 ? up.p[1] - ear[1] : NaN;
      if (!(drop > 0.15 && drop < 2.4)) { bump('hanger: no span wire over the bar (a pull-off on a curve)'); continue; }
      const top = [up.p[0], up.p[1] - 0.012, up.p[2]], foot = [ear[0], ear[1] + 0.03, ear[2]];
      rod(top, foot, 0.0055, Math.min(segs, 6), M.zinc, o);
      // the insulator a little under the span wire, with three sheds
      const dl = Math.hypot(foot[0] - top[0], foot[1] - top[1], foot[2] - top[2]), ax = [(foot[0] - top[0]) / dl, (foot[1] - top[1]) / dl, (foot[2] - top[2]) / dl], at = Math.min(0.12, dl * 0.2);
      lathe([top[0] + ax[0] * at, top[1] + ax[1] * at, top[2] + ax[2] * at], ax, [[0, 0], [0.012, 0], [0.024, 0.02], [0.016, 0.04], [0.024, 0.06], [0.016, 0.08], [0.024, 0.1], [0.012, 0.12], [0, 0.12]], segs, M.strain, o);
      // the ear: a bronze clamp along the wire
      const t = unit([w.b[0] - w.a[0], 0, w.b[2] - w.a[2]]);
      box([ear[0], ear[1] + 0.012, ear[2]], t, [0, 1, 0], [t[2], 0, -t[0]], 0.11, 0.016, 0.014, M.bronze, o);
      bump('hangers');
    }
  }

  // crossings: where two contact wires cross at a wide angle, insulating runners on the wires under a frame
  const hits = [];
  {
    const seen = new Set();
    for (const cell of wireCells.values()) for (let a = 0; a < cell.length; a++) for (let c = a + 1; c < cell.length; c++) {
      const [la, ka, a0, a1] = cell[a], [lc, kc, c0, c1] = cell[c];
      if (la === lc) continue;
      const key = la < lc ? `${la}:${ka}:${lc}:${kc}` : `${lc}:${kc}:${la}:${ka}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const d1 = [a1[0] - a0[0], a1[2] - a0[2]], d2 = [c1[0] - c0[0], c1[2] - c0[2]], den = d1[0] * d2[1] - d1[1] * d2[0];
      if (Math.abs(den) < 1e-9) continue;
      const u = ((c0[0] - a0[0]) * d2[1] - (c0[2] - a0[2]) * d2[0]) / den, v = ((c0[0] - a0[0]) * d1[1] - (c0[2] - a0[2]) * d1[0]) / den;
      if (u < 0 || u > 1 || v < 0 || v > 1) continue;
      const cos = Math.abs(d1[0] * d2[0] + d1[1] * d2[1]) / Math.hypot(...d1) / Math.hypot(...d2), ya = a0[1] + (a1[1] - a0[1]) * u, yc = c0[1] + (c1[1] - c0[1]) * v;
      if (cos > 0.8 || Math.abs(ya - yc) > 0.3) continue;
      hits.push({ x: a0[0] + d1[0] * u, y: (ya + yc) / 2, z: a0[2] + d1[1] * u, d1: unit([d1[0], 0, d1[1]]), d2: unit([d2[0], 0, d2[1]]) });
    }
  }
  const groups = [];
  for (const h of hits) { const g = groups.find((q) => q.some((p) => Math.hypot(p.x - h.x, p.z - h.z) < 1.6)); if (g) g.push(h); else groups.push([h]); }
  for (const g of groups) {
    const cx = g.reduce((s, h) => s + h.x, 0) / g.length, cz = g.reduce((s, h) => s + h.z, 0) / g.length, cy = g.reduce((s, h) => s + h.y, 0) / g.length;
    if (!mine(cx, cz)) continue;
    const { d1, d2 } = g[0];
    let e1 = 0, e2 = 0;
    for (const h of g) { e1 = Math.max(e1, Math.abs((h.x - cx) * d1[0] + (h.z - cz) * d1[2])); e2 = Math.max(e2, Math.abs((h.x - cx) * d2[0] + (h.z - cz) * d2[2])); }
    e1 += 0.3; e2 += 0.3;
    const y = cy + 0.07, P = (s1, s2) => [cx + d1[0] * s1 + d2[0] * s2, y, cz + d1[2] * s1 + d2[2] * s2];
    for (const [p, q] of [[P(-e1, -e2), P(e1, -e2)], [P(e1, -e2), P(e1, e2)], [P(e1, e2), P(-e1, e2)], [P(-e1, e2), P(-e1, -e2)]]) rod(p, q, 0.016, Math.min(segs, 6), M.bar, o);
    for (const h of g) {
      for (const d of [h.d1, h.d2]) box([h.x, h.y + 0.02, h.z], d, [0, 1, 0], [d[2], 0, -d[0]], 0.28, 0.018, 0.016, M.strain, o);
      rod([h.x, h.y + 0.035, h.z], [h.x, y, h.z], 0.008, 6, M.zinc, o);
    }
    bump('crossings');
    bump('crossing points', g.length);
  }

  // frogs: where a line splits in two (three ends together, or an end on another line), a cast wedge on the wires
  const ends = [];
  contact.forEach((l, li) => {
    for (const [p, q] of [[l.pts[0], l.pts[Math.min(2, l.pts.length - 1)]], [l.pts[l.pts.length - 1], l.pts[Math.max(0, l.pts.length - 3)]]]) ends.push({ li, p, d: unit([q[0] - p[0], 0, q[2] - p[2]]) });
  });
  const endCells = new Map();
  for (const e of ends) { const key = `${Math.floor(e.p[0] / 2)},${Math.floor(e.p[2] / 2)}`; (endCells.get(key) ?? endCells.set(key, []).get(key)).push(e); }
  const frogs = [];
  for (const e of ends) {
    const together = [];
    for (let gx = Math.floor(e.p[0] / 2) - 1; gx <= Math.floor(e.p[0] / 2) + 1; gx++) for (let gz = Math.floor(e.p[2] / 2) - 1; gz <= Math.floor(e.p[2] / 2) + 1; gz++)
      for (const f of endCells.get(`${gx},${gz}`) ?? []) if (f !== e && Math.hypot(f.p[0] - e.p[0], f.p[2] - e.p[2]) < 0.15) together.push(f);
    if (together.length >= 2) { frogs.push({ p: e.p, ways: [e, ...together].map((f) => f.d) }); continue; }
    if (together.length) continue;   // one line goes on as the next
    const w = nearest(wireCells, e.p[0], e.p[2]);
    if (w.d > 0.15 || w.li === e.li) continue;
    const other = contact[w.li], atEnd = Math.min(...[other.pts[0], other.pts[other.pts.length - 1]].map((q) => Math.hypot(q[0] - e.p[0], q[2] - e.p[2])));
    if (atEnd < 0.6) continue;
    const t = unit([w.b[0] - w.a[0], 0, w.b[2] - w.a[2]]);
    if (Math.abs(t[0] * e.d[0] + t[2] * e.d[2]) > 0.9995) continue;
    frogs.push({ p: [e.p[0], w.p[1], e.p[2]], ways: [e.d, t, [-t[0], 0, -t[2]]] });
  }
  const placed = [];
  for (const f of frogs) {
    if (placed.some((q) => Math.hypot(q[0] - f.p[0], q[2] - f.p[2]) < 0.3)) continue;
    placed.push(f.p);
    if (!mine(f.p[0], f.p[2])) continue;
    // the two ways nearest one another are the branches; the frog lies along their middle, its point at the split
    let best = null;
    for (let a = 0; a < f.ways.length; a++) for (let b = a + 1; b < f.ways.length; b++) {
      const c = f.ways[a][0] * f.ways[b][0] + f.ways[a][2] * f.ways[b][2];
      if (!best || c > best.c) best = { c, m: unit([f.ways[a][0] + f.ways[b][0], 0, f.ways[a][2] + f.ways[b][2]]) };
    }
    const m = best.m, s = [m[2], 0, -m[0]];
    box([f.p[0] + m[0] * 0.32, f.p[1] + 0.018, f.p[2] + m[2] * 0.32], m, [0, 1, 0], s, 0.34, 0.022, 0.035, M.bronze, o);
    box([f.p[0] + m[0] * 0.5, f.p[1] + 0.05, f.p[2] + m[2] * 0.5], m, [0, 1, 0], s, 0.12, 0.012, 0.05, M.strain, o);
    bump('frogs');
  }

  // ---------------------------------------------------------------- wires_plan's utility poles and what hangs on them
  if (!existsSync(PLAN)) throw new Error(`${PLAN}: run engine/export/wires_plan.mjs first`);
  const plan = JSON.parse(readFileSync(PLAN, 'utf8'));
  const ground = groundAt([AREA[0] - 10, AREA[1] - 10, AREA[2] + 10, AREA[3] + 10]);
  // as props.mjs stands them: on the drawn ground if it is within 30 cm of the plan's
  const onGround = (x, y, z) => { const g = ground(x, z, y); return g !== null && g !== undefined && Math.abs(g - y) < 0.3 ? g : y; };
  const poles = plan.poles.map((p) => ({ ...p, y: onGround(p.x, p.y, p.z), R: [Math.cos(p.heading), -Math.sin(p.heading)], F: [Math.sin(p.heading), Math.cos(p.heading)], sides: new Set() }));
  // the pole's own places (blender/props/poles/pole.py, in the game's frame, its x mirrored): local x across the line, z along it
  const WIRE = 11.35, ARM = [-1.05, 0.3, 1.05], NEUTRAL = 9.4, RACK = 8.9, SPOOL = 0.22, TELX = 0.17, TEL = [7.4, 7.12, 6.84, 6.56];
  /** wires_plan's model with a double arm and strain insulators, and how far along the line from the pole's axis those end */
  const STRAIN = 'utility_pole.v0.v4', STRAIN_END = 0.545;
  const at = (p, lx, ly, lz) => [p.x + lx * p.R[0] + lz * p.F[0], p.y + ly, p.z + lx * p.R[1] + lz * p.F[1]];
  /** telephone and cable bundles on a street: two to four, the same all along it, each a little thicker or thinner */
  const telCount = (street) => 2 + Math.floor(hash('bundles', street) * 3);
  const telR = (street, k) => [0.016, 0.022, 0.012, 0.019][k] * (0.85 + 0.3 * hash('fat', street, k));
  const line = (pts, r, mat, what) => {
    tube(pts, r, sides, r, false, mat, mat, o);
    let L = 0;
    for (let k = 1; k < pts.length; k++) L += Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1], pts[k][2] - pts[k - 1][2]);
    bump(`${what} km`, L / 1000);
  };

  // which way along each pole (its local z) each span leaves it
  const leaves = plan.spans.map(([ia, ib]) => {
    const A = poles[ia], B = poles[ib], L = Math.hypot(B.x - A.x, B.z - A.z), dx = (B.x - A.x) / L, dz = (B.z - A.z) / L;
    const sA = Math.sign(A.F[0] * dx + A.F[1] * dz) || 1, sB = Math.sign(-(B.F[0] * dx + B.F[1] * dz)) || 1;
    A.sides.add(sA); B.sides.add(sB);
    return { A, B, dx, dz, sA, sB };
  });
  plan.spans.forEach(([ia, ib], n) => {
    const { A, B, dx, dz, sA, sB } = leaves[n];
    if (!mine((A.x + B.x) / 2, (A.z + B.z) / 2)) return;
    // conductors paired by their side of the span (two poles turned the other way round swap the outer ones; the middle one then crosses over); at a
    // pole that ends the line they go on 30 cm past it, over the insulators whichever side of the pole the crossarm is (each look has its own)
    const lat = (p, lx) => lx * (p.R[0] * dz - p.R[1] * dx);
    const ca = [...ARM].sort((u, v) => lat(A, u) - lat(A, v)), cb = [...ARM].sort((u, v) => lat(B, u) - lat(B, v)), h = hash('span', ia, ib);
    // on the model with strain insulators (v0.v4) they end at the insulators' outer ends, its own jumpers join them over the arms
    const end = (p, lx, s) => (p.key === STRAIN ? at(p, lx, WIRE - 0.012, s * STRAIN_END) : at(p, lx, WIRE, 0));
    for (let k = 0; k < 3; k++) {
      const pts = hang(end(A, ca[k], sA), end(B, cb[k], sB), 0.011 + 0.004 * h, step);
      if (A.sides.size < 2 && A.key !== STRAIN) pts.unshift(at(A, ca[k], WIRE, -sA * 0.3));
      if (B.sides.size < 2 && B.key !== STRAIN) pts.push(at(B, cb[k], WIRE, -sB * 0.3));
      line(pts, 0.0065, M.power, 'conductor');
    }
    line(hang(at(A, 0, NEUTRAL, sA * SPOOL), at(B, 0, NEUTRAL, sB * SPOOL), 0.015 + 0.004 * h, step), 0.0075, M.power, 'neutral');
    if (hash('secondary', ia, ib) < 0.7) line(hang(at(A, 0, RACK, sA * SPOOL), at(B, 0, RACK, sB * SPOOL), 0.02 + 0.006 * h, step), 0.012, M.jacket, 'secondary');
    const nT = telCount(A.street);
    for (let k = 0; k < nT; k++) line(hang(at(A, TELX, TEL[k], 0), at(B, TELX, TEL[k], 0), 0.022 + 0.008 * hash('tsag', ia, ib, k), step), telR(A.street, k), M.jacket, 'telephone and cable');
    bump('spans');
  });
  // where the neutral comes in from both sides of a pole, a jumper round the pole between its two spools
  for (const p of poles) {
    if (p.sides.size < 2 || !mine(p.x, p.z)) continue;
    line([at(p, 0, NEUTRAL, -SPOOL), at(p, 0.1, NEUTRAL - 0.05, -0.15), at(p, 0.16, NEUTRAL - 0.07, 0), at(p, 0.1, NEUTRAL - 0.05, 0.15), at(p, 0, NEUTRAL, SPOOL)], 0.0075, M.power, 'neutral');
  }

  // drops: power from the rack's spool on the house's side to a bracket on the wall, a drip loop and the weatherhead of the service mast; telephone
  // from the lowest bundle to a clamp on the wall
  for (const d of plan.drops) {
    const P = poles[d.pole], to = d.to, w = [d.wall[0], 0, d.wall[1]];
    if (!mine((P.x + to[0]) / 2, (P.z + to[2]) / 2)) continue;
    const toward = Math.sign((to[0] - P.x) * P.F[0] + (to[2] - P.z) * P.F[1]) || 1, sag = 0.028 + 0.016 * hash('dsag', to[0], to[2]), along = unit([-w[2], 0, w[0]]);
    if (d.kind === 'power') {
      const hook = [to[0] + w[0] * 0.17, to[1], to[2] + w[2] * 0.17];
      line(hang(at(P, 0, RACK, toward * SPOOL), hook, sag, step), 0.0085, M.jacket, 'service drop');
      if (!FAR) {
        rod([to[0], to[1] - 0.03, to[2]], [hook[0], hook[1] - 0.03, hook[2]], 0.007, 6, M.zinc, o);
        lathe([hook[0], hook[1] - 0.06, hook[2]], [0, 1, 0], [[0, 0], [0.024, 0], [0.032, 0.012], [0.022, 0.03], [0.032, 0.048], [0.024, 0.06], [0, 0.06]], segs, M.porcelain, o);
        // the drip loop, down and up into the weatherhead on its mast
        const head = [to[0] + w[0] * 0.07 + along[0] * 0.18, to[1] - 0.22, to[2] + w[2] * 0.07 + along[2] * 0.18];
        line([hook, [hook[0] + along[0] * 0.03 - w[0] * 0.02, hook[1] - 0.2, hook[2] + along[2] * 0.03 - w[2] * 0.02], [hook[0] + along[0] * 0.09 - w[0] * 0.05, hook[1] - 0.36, hook[2] + along[2] * 0.09 - w[2] * 0.05],
          [head[0] - along[0] * 0.03, head[1] - 0.2, head[2] - along[2] * 0.03], [head[0], head[1] - 0.06, head[2]]], 0.0085, M.jacket, 'service drop');
        lathe([head[0], head[1] - 0.05, head[2]], [0, 1, 0], [[0, 0], [0.036, 0], [0.04, 0.05], [0.03, 0.08], [0, 0.09]], segs, M.conduit, o);
        const mast = d.mast ?? 1.7;
        rod([head[0], head[1] - 0.04, head[2]], [head[0], head[1] - 0.04 - mast, head[2]], 0.017, segs, M.conduit, o);
        for (const y of [-0.5, -1.3]) if (-y < mast) box([head[0] - w[0] * 0.04, head[1] + y, head[2] - w[2] * 0.04], along, [0, 1, 0], w, 0.03, 0.012, 0.03, M.zinc, o);
      }
      bump('power drops');
    } else {
      const nT = telCount(P.street), end = [to[0] + w[0] * 0.04, to[1], to[2] + w[2] * 0.04];
      line(hang(at(P, TELX + 0.03, TEL[nT - 1] - 0.05, toward * 0.12), end, sag + 0.008, step), 0.0035, M.phone, 'telephone drop');
      if (!FAR) {
        box([to[0] + w[0] * 0.02, to[1], to[2] + w[2] * 0.02], along, [0, 1, 0], w, 0.025, 0.018, 0.02, M.zinc, o);
        line([end, [end[0] - along[0] * 0.05, end[1] - 0.25, end[2] - along[2] * 0.05], [end[0] - along[0] * 0.06, end[1] - 1.2, end[2] - along[2] * 0.06]], 0.0035, M.phone, 'telephone drop');
      }
      bump('telephone drops');
    }
  }

  // Chinatown: cables across the alleys, slack, on hooks in the walls
  for (const { a, b, r } of plan.alleys) {
    if (!mine((a[0] + b[0]) / 2, (a[2] + b[2]) / 2)) continue;
    line(hang(a, b, 0.03 + 0.045 * hash('slack', a[0], b[0]), step), r, M.jacket, 'alley cable');
    if (!FAR) for (const [p, q] of [[a, b], [b, a]]) { const u = unit([p[0] - q[0], 0, p[2] - q[2]]); rod([p[0] + u[0] * 0.22, p[1], p[2] + u[2] * 0.22], p, 0.005, 5, M.zinc, o); }
    bump('alley cables');
  }

  if (o.idx.length) {
    const mesh = part.mesh({ name: `wires ${FAR ? 'far' : `${CELL[0]}_${CELL[1]}`}`, pos: Float32Array.from(o.pos), nrm: Float32Array.from(o.nrm), col: Uint8Array.from(o.col), idx: Uint32Array.from(o.idx), mats: Uint16Array.from(o.mats) });
    part.instance(mesh);
  }
  part.done();
  console.log([...km].sort().map(([k, v]) => `${k.endsWith(' km') ? v.toFixed(2) : v} ${k}`).join(', '));
}
