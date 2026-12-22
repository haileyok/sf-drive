#!/usr/bin/env node
/**
 * Where the wooden utility poles stand over the nine tiles and 250 m round them, and what hangs on them: plan.json, which props.mjs reads for the poles
 * (rows of kind utility_pole) and wires.mjs for the lines, the drops to the houses and the cables across Chinatown's alleys.
 *   node engine/export/wires_plan.mjs [--out file]
 * The map has no power lines here (round7's wires.py hung only the trolleybus's), so they follow how the city does it: wooden poles 35 to 45 m apart on one
 * side of the residential streets and alleys north of Broadway (downtown and the main streets have theirs underground), power on the crossarm, the
 * neutral, telephone and cable lower down, a drop from the pole to every house that faces it; in Chinatown's alleys cables run from wall to wall.
 * World metres. A pole stands on the walk 0.55 m behind the kerb (0.3 m in an alley without one), clear of what stands there and of the trees.
 */
import { readFileSync, writeFileSync, existsSync, readdirSync, mkdirSync, renameSync, openSync, readSync, closeSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { homedir } from 'node:os';
import { groundAt } from './props_ground.mjs';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
const OUT = arg('out', join(homedir(), 'scratch-ref/sf-drive/work/props/wires/plan.json'));
const NORTH = join(homedir(), 'scratch-ref/sf-drive/work/houses/ringc/out/buildings');
const ITEMS = join(homedir(), 'scratch-ref/sf-drive/work/items/trees/stage');
const TILE = 256, NINE = [446, 1751, 1214, 2519], FAR = 250;
const AREA = [NINE[0] - FAR, NINE[1] - FAR, NINE[2] + FAR, NINE[3] + FAR];
const inBox = (b, x, z) => x >= b[0] && x < b[2] && z >= b[1] && z < b[3];
/** Downtown east of Kearny and south of Broadway: everything underground. Chinatown's alleys: cables from wall to wall, no poles. */
const DOWNTOWN = (x, z) => x > 958 && z < 2190;
const CHINATOWN = [700, 1820, 962, 2192];
/** Streets whose lines are underground (the main ones, and those the cable cars run on). */
const UNDER = new Set(['Columbus Avenue', 'Broadway', 'Stockton Street', 'Powell Street', 'Mason Street', 'Hyde Street', 'California Street', 'Embarcadero', 'The Embarcadero', 'Bay Street', 'Van Ness Avenue']);
const POLE_CLASSES = new Set(['residential', 'service', 'unclassified', 'tertiary', 'living_street']);
const SPACE = 40, CLEAR = 1.1, TREE_CLEAR = 1.4, POLES_APART = 9;

/** A number from 0 to 1 that stays the same for the same place and word. */
function hash(...a) {
  let h = 2166136261;
  for (const v of a) { const s = typeof v === 'number' ? v.toFixed(2) : String(v); for (let k = 0; k < s.length; k++) h = Math.imul(h ^ s.charCodeAt(k), 16777619); }
  h = Math.imul(h ^ (h >>> 15), 2246822519); h = Math.imul(h ^ (h >>> 13), 3266489917);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
const tally = new Map(), bump = (k, n = 1) => tally.set(k, (tally.get(k) ?? 0) + n);

// ---------------------------------------------------------------- streets

const graph = JSON.parse(readFileSync(join(R7, 'data/roadgraph.json'), 'utf8'));
const edges = [];
for (const e of graph.edges) {
  if (!e.points.some(([x, z]) => inBox(AREA, x, z)) || (e.level ?? 0) !== 0) continue;
  const cum = [0];
  for (let k = 1; k < e.points.length; k++) cum.push(cum[k - 1] + Math.hypot(e.points[k][0] - e.points[k - 1][0], e.points[k][1] - e.points[k - 1][1]));
  edges.push({ ...e, cum, len: cum[cum.length - 1] });
}
/** The point s metres along an edge, `off` to the right of its line, and the unit way along it there. */
function at(e, s, off = 0) {
  const P = e.points, C = e.cum;
  s = Math.max(0, Math.min(e.len, s));
  let k = 1;
  while (k < C.length - 1 && C[k] < s) k++;
  const u = (s - C[k - 1]) / Math.max(1e-6, C[k] - C[k - 1]), x = P[k - 1][0] + (P[k][0] - P[k - 1][0]) * u, z = P[k - 1][1] + (P[k][1] - P[k - 1][1]) * u;
  const a = Math.max(0, s - 1.5), b = Math.min(e.len, s + 1.5);
  const pa = a === s ? [x, z] : at0(e, a), pb = b === s ? [x, z] : at0(e, b);
  let tx = pb[0] - pa[0], tz = pb[1] - pa[1];
  const l = Math.hypot(tx, tz) || 1; tx /= l; tz /= l;
  return { x: x + tz * off, z: z - tx * off, tx, tz };   // right of (tx, tz) is (tz, -tx)
}
function at0(e, s) {
  const P = e.points, C = e.cum;
  let k = 1;
  while (k < C.length - 1 && C[k] < s) k++;
  const u = (s - C[k - 1]) / Math.max(1e-6, C[k] - C[k - 1]);
  return [P[k - 1][0] + (P[k][0] - P[k - 1][0]) * u, P[k - 1][1] + (P[k][1] - P[k - 1][1]) * u];
}

// ---------------------------------------------------------------- houses: outlines, and the walls that face a street

const parts = [], grid = new Map(), CELL = 16;
const key = (i, k) => `${i},${k}`;
for (let j = Math.floor(AREA[1] / TILE); j <= Math.floor(AREA[3] / TILE); j++)
  for (let i = Math.floor(AREA[0] / TILE); i <= Math.floor(AREA[2] / TILE); i++) {
    const f = [join(R7, 'data/buildings', `${i}_${j}.json`), join(NORTH, `${i}_${j}.json`)].find(existsSync);
    if (!f) continue;
    for (const b of JSON.parse(readFileSync(f, 'utf8')).buildings ?? []) {
      for (const p of b.parts ?? []) {
        const r = p.ring;
        if (!r || r.length < 6) continue;
        const ring = [];
        for (let k = 0; k < r.length; k += 2) ring.push([r[k] + i * TILE, r[k + 1] + j * TILE]);
        let lo = [1e9, 1e9], hi = [-1e9, -1e9];
        for (const [x, z] of ring) { lo = [Math.min(lo[0], x), Math.min(lo[1], z)]; hi = [Math.max(hi[0], x), Math.max(hi[1], z)]; }
        if (hi[0] < AREA[0] || lo[0] > AREA[2] || hi[1] < AREA[1] || lo[1] > AREA[3]) continue;
        // which way round: the outside of an edge is to its right if the ring turns anticlockwise (seen from above, x east, z north)
        let area = 0;
        for (let k = 0; k < ring.length; k++) { const [x0, z0] = ring[k], [x1, z1] = ring[(k + 1) % ring.length]; area += x0 * z1 - x1 * z0; }
        const q = { id: `${b.id}`, ring, y0: p.y0, y1: p.y1, stories: b.stories ?? 2, landmark: !!b.landmark, edges: p.edges ?? [], ccw: area > 0, lo, hi };
        const n = parts.push(q) - 1;
        for (let gi = Math.floor(lo[0] / CELL); gi <= Math.floor(hi[0] / CELL); gi++) for (let gk = Math.floor(lo[1] / CELL); gk <= Math.floor(hi[1] / CELL); gk++) {
          const c = key(gi, gk); if (!grid.has(c)) grid.set(c, []); grid.get(c).push(n);
        }
      }
    }
  }
function inside(ring, x, z) {
  let c = false;
  for (let k = 0, m = ring.length - 1; k < ring.length; m = k++) {
    const [xi, zi] = ring[k], [xj, zj] = ring[m];
    if (zi > z !== zj > z && x < ((xj - xi) * (z - zi)) / (zj - zi) + xi) c = !c;
  }
  return c;
}
/** The house part that (x, z) lies in, or -1 (but not `but`). */
function houseAt(x, z, but = -1) {
  for (const n of grid.get(key(Math.floor(x / CELL), Math.floor(z / CELL))) ?? []) if (n !== but && inside(parts[n].ring, x, z)) return n;
  return -1;
}
/** Whether the straight way from a to b (plan) goes through a house, leaving out the first and last `spare` metres and the house `but`. */
function through(a, b, spare = 0.6, but = -1) {
  const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
  for (let s = spare; s <= L - spare; s += 1) { const u = s / L; if (houseAt(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, but) >= 0) return true; }
  return false;
}

// ---------------------------------------------------------------- what already stands on the walks: props and trees

const things = new Map();
const addThing = (x, z, r) => { const c = key(Math.floor(x / 4), Math.floor(z / 4)); if (!things.has(c)) things.set(c, []); things.get(c).push([x, z, r]); };
for (let j = Math.floor(AREA[1] / TILE); j <= Math.floor(AREA[3] / TILE); j++)
  for (let i = Math.floor(AREA[0] / TILE); i <= Math.floor(AREA[2] / TILE); i++) {
    const f = join(R7, 'data/props', `${i}_${j}.json`);
    if (!existsSync(f)) continue;
    for (const [kind, list] of Object.entries(JSON.parse(readFileSync(f, 'utf8')))) {
      const r = /pole|post|mast|lamp|hydrant|meter|box|bench|rack|shelter|kiosk/.test(kind) ? CLEAR : /tree|palm/.test(kind) ? TREE_CLEAR : /parked_car|bus/.test(kind) ? 0 : 0.8;
      if (r > 0) for (const n of list) addThing(n[0] + i * TILE, n[2] + j * TILE, kind === 'utility_pole' || kind === 'muni_pole' ? POLES_APART : r);
    }
  }
if (existsSync(ITEMS)) for (const d of readdirSync(ITEMS)) {
  const f = join(ITEMS, d, 'rows.json');
  if (/^trees@/.test(d) && existsSync(f)) for (const t of JSON.parse(readFileSync(f, 'utf8'))) addThing(t.x, t.z, TREE_CLEAR + (t.trunk ?? 0.3) / 2);
}
const crowded = (x, z) => {
  for (let i = Math.floor(x / 4) - 3; i <= Math.floor(x / 4) + 3; i++) for (let k = Math.floor(z / 4) - 3; k <= Math.floor(z / 4) + 3; k++)
    for (const [tx, tz, r] of things.get(key(i, k)) ?? []) if ((tx - x) ** 2 + (tz - z) ** 2 < r * r) return true;
  return false;
};

// ---------------------------------------------------------------- poles along the streets

const ground = groundAt([AREA[0] - 10, AREA[1] - 10, AREA[2] + 10, AREA[3] + 10]);
const poles = [], byEdge = new Map();
for (const e of edges) {
  const mid = at(e, e.len / 2);
  if (!POLE_CLASSES.has(e.cls) || UNDER.has(e.name) || DOWNTOWN(mid.x, mid.z) || inBox(CHINATOWN, mid.x, mid.z) || mid.z < 2185) continue;
  const t0 = Math.max(e.trim?.[0] ?? 0, 0) + 6, t1 = e.len - Math.max(e.trim?.[1] ?? 0, 0) - 6;
  if (t1 - t0 < 8) { bump('streets too short for a pole'); continue; }
  // one side for the whole street, whichever way its edges run: the side towards the north-north-east
  const side = mid.tz * 0.38 - mid.tx * 0.92 > 0 ? 1 : -1, alley = e.cls === 'service' || e.width < 7;
  const off = (e.shift ?? 0) + side * (e.width / 2 + (alley ? 0.3 : 0.55));
  const n = Math.max(1, Math.round((t1 - t0) / SPACE)), step = (t1 - t0) / n, mine = [];
  for (let k = 0; k <= n; k++) {
    if (n === 1 && k === 1 && t1 - t0 < 22) break;
    let s = t0 + step * k, got = null;
    for (const d of [0, 1.5, -1.5, 3, -3, 4.5, -4.5]) {
      const p = at(e, s + d, off);
      if (houseAt(p.x, p.z) >= 0 || houseAt(p.x + p.tz * side * 0.35, p.z - p.tx * side * 0.35) >= 0) { bump('pole place in a house: moved on'); continue; }
      if (crowded(p.x, p.z)) { bump('pole place taken: moved on'); continue; }
      const y = ground(p.x, p.z);
      if (y === null || y === undefined) continue;
      got = { x: p.x, y, z: p.z, tx: p.tx, tz: p.tz }; s += d; break;
    }
    if (!got) { bump('pole left out: no room'); continue; }
    const pole = { ...got, edge: e.id, name: e.name, s, links: [] };
    pole.i = poles.push(pole) - 1;
    addThing(got.x, got.z, POLES_APART);
    mine.push(pole);
  }
  byEdge.set(e.id, mine);
}

// ---------------------------------------------------------------- lines between them: along an edge, and on along the same street past a crossing

const spans = [];
const link = (a, b) => {
  const L = Math.hypot(b.x - a.x, b.z - a.z);
  if (L < 6 || L > 62) { bump('span too short or long: none'); return; }
  if (through([a.x, a.z], [b.x, b.z])) { bump('span through a house: none'); return; }
  spans.push([a.i, b.i]); a.links.push(b.i); b.links.push(a.i);
};
for (const list of byEdge.values()) for (let k = 1; k < list.length; k++) link(list[k - 1], list[k]);
const ends = new Map();   // node -> [{edge, pole nearest it, way into the edge from it}]
for (const e of edges) {
  const list = byEdge.get(e.id);
  if (!list?.length) continue;
  for (const [node, pole, s] of [[e.a, list[0], 0], [e.b, list[list.length - 1], e.len]]) {
    const p = at(e, s), d = s === 0 ? [p.tx, p.tz] : [-p.tx, -p.tz];
    if (!ends.has(node)) ends.set(node, []);
    ends.get(node).push({ e, pole, d });
  }
}
for (const list of ends.values())
  for (let a = 0; a < list.length; a++) for (let b = a + 1; b < list.length; b++) {
    const A = list[a], B = list[b];
    if (A.e.name !== B.e.name || A.d[0] * B.d[0] + A.d[1] * B.d[1] > -0.82 || A.pole === B.pole) continue;
    link(A.pole, B.pole);
  }
for (const p of poles) {
  // turned along its lines (their mean way), or along the street; one in five carries a transformer
  let hx = 0, hz = 0;
  for (const q of p.links) { let dx = poles[q].x - p.x, dz = poles[q].z - p.z; const l = Math.hypot(dx, dz) || 1; dx /= l; dz /= l; if (dx * p.tx + dz * p.tz < 0) { dx = -dx; dz = -dz; } hx += dx; hz += dz; }
  if (!p.links.length) { hx = p.tx; hz = p.tz; }
  // all one way round (front towards the north-east half), so that along a street the telephone side and the conductors keep their places
  if (hx + hz < 0) { hx = -hx; hz = -hz; }
  p.heading = Math.atan2(hx, hz);
  p.look = p.links.length && hash('transformer', p.x, p.z) < 0.2 ? 1 : 0;
  if (!p.links.length) bump('poles without a line (they hold drops only)');
}
// Which of the pole models (blender/props/poles/pole.py LOOKS) stands where, so that wires.mjs knows where its lines end: v0.v4, the double arm with
// strain insulators, where a line ends or turns by more than 25 degrees (most of them); otherwise one of the others, not the same as a neighbour on
// the line; with a transformer one of v1.v0 to v1.v2.
const PLAIN = ['v0.v0', 'v0.v1', 'v0.v2', 'v0.v3', 'v0.v5', 'v0.v6'], TRANSFORMER = ['v1.v0', 'v1.v1', 'v1.v2'], STRAIN = 'v0.v4';
for (const p of poles) {
  let turn = 0;
  if (p.links.length === 2) {
    const [a, b] = p.links.map((q) => [poles[q].x - p.x, poles[q].z - p.z]);
    turn = 180 - (Math.acos(Math.max(-1, Math.min(1, (a[0] * b[0] + a[1] * b[1]) / Math.hypot(...a) / Math.hypot(...b)))) * 180) / Math.PI;
  }
  const end = p.links.length === 1 || p.links.length > 2 || turn > 25;
  if (p.look === 0 && end && hash('strain', p.x, p.z) < 0.7) { p.key = STRAIN; bump('strain poles (a line ends or turns)'); continue; }
  const pool = p.look ? TRANSFORMER : PLAIN, taken = new Set(p.links.map((q) => poles[q].key).filter(Boolean));
  let k = Math.floor(hash('model', p.x, p.z) * pool.length);
  for (let t = 0; t < pool.length && taken.has(pool[k]); t++) k = (k + 1) % pool.length;
  p.key = pool[k];
}

// ---------------------------------------------------------------- the houses as BUILDINGS draws them (parts houses@i_j), for where a drop meets a wall

const PARTS = process.env.SF_PARTS ?? join(homedir(), 'scratch-ref/sf-drive/engine/parts'), ORIGIN = [830, 0, 2135];
const houseMeshes = new Map();   // building id -> [{ dir, mesh, m }]
for (const d of existsSync(PARTS) ? readdirSync(PARTS) : []) {
  if (!/^houses@(-?\d+_-?\d+|far)$/.test(d) || !existsSync(join(PARTS, d, 'part.json'))) continue;
  const j = JSON.parse(readFileSync(join(PARTS, d, 'part.json'), 'utf8'));
  for (const ins of j.instances) {
    const me = j.meshes[ins.mesh], id = /^house (\S+)$/.exec(me.name)?.[1];
    if (id) (houseMeshes.get(id) ?? houseMeshes.set(id, []).get(id)).push({ dir: join(PARTS, d), mesh: me, m: ins.m });
  }
}
const readArray = (fd, off, n, C) => { const b = Buffer.alloc(n * C.BYTES_PER_ELEMENT); readSync(fd, b, 0, b.length, off); return new C(b.buffer, b.byteOffset, n); };
/** A drawn house's triangles within r metres (plan) of a wall: 9 world numbers each; empty if the house is not drawn. */
function wallTris(id, w, r) {
  const out = [];
  for (const { dir, mesh, m } of houseMeshes.get(id) ?? []) {
    const fd = openSync(join(dir, 'part.bin'), 'r'), P = readArray(fd, mesh.pos, mesh.verts * 3, Float32Array), I = readArray(fd, mesh.idx, mesh.tris * 3, Uint32Array);
    closeSync(fd);
    const V = new Float64Array(mesh.verts * 3);
    for (let v = 0; v < mesh.verts; v++) {
      const x = P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2];
      V[v * 3] = m[0] * x + m[1] * y + m[2] * z + m[3] + ORIGIN[0]; V[v * 3 + 1] = m[4] * x + m[5] * y + m[6] * z + m[7]; V[v * 3 + 2] = m[8] * x + m[9] * y + m[10] * z + m[11] + ORIGIN[2];
    }
    const ex = w.x1 - w.x0, ez = w.z1 - w.z0, l2 = ex * ex + ez * ez;
    for (let t = 0; t < I.length; t += 3) {
      const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3, cx = (V[a] + V[b] + V[c]) / 3, cz = (V[a + 2] + V[b + 2] + V[c + 2]) / 3;
      const u = Math.max(0, Math.min(1, ((cx - w.x0) * ex + (cz - w.z0) * ez) / l2));
      if (Math.hypot(cx - w.x0 - ex * u, cz - w.z0 - ez * u) > r) continue;
      out.push(V[a], V[a + 1], V[a + 2], V[b], V[b + 1], V[b + 2], V[c], V[c + 1], V[c + 2]);
    }
  }
  return out;
}
/** The nearest hit of the ray o + t d (d unit) on those triangles for 0 < t < tmax: {t, n} or null. */
function hit(T, o, d, tmax) {
  let best = tmax, n = null;
  for (let k = 0; k < T.length; k += 9) {
    const e1 = [T[k + 3] - T[k], T[k + 4] - T[k + 1], T[k + 5] - T[k + 2]], e2 = [T[k + 6] - T[k], T[k + 7] - T[k + 1], T[k + 8] - T[k + 2]];
    const p = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]], det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if (Math.abs(det) < 1e-12) continue;
    const s = [o[0] - T[k], o[1] - T[k + 1], o[2] - T[k + 2]], u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) / det;
    if (u < 0 || u > 1) continue;
    const q = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]], v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) / det;
    if (v < 0 || u + v > 1) continue;
    const t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) / det;
    if (t > 1e-4 && t < best) { best = t; const c = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]], l = Math.hypot(...c) || 1; n = c.map((x) => x / l); }
  }
  return n ? { t: best, n } : null;
}

// ---------------------------------------------------------------- drops: from a pole to every house that faces it within 32 m, one each

const DROP = 32, drops = [];
const served = new Set();
// the walls that face a street, longest first, so that a house is served at its front
const walls = [];
for (let n = 0; n < parts.length; n++) {
  const q = parts[n];
  if (q.landmark) continue;
  for (let k = 0; k < q.ring.length; k++) {
    const kind = q.edges[k]?.k;
    if (kind !== 'street') continue;
    const [x0, z0] = q.ring[k], [x1, z1] = q.ring[(k + 1) % q.ring.length], L = Math.hypot(x1 - x0, z1 - z0);
    if (L < 2.5) continue;
    let nx = (z1 - z0) / L, nz = -(x1 - x0) / L;          // right of the edge
    if (!q.ccw) { nx = -nx; nz = -nz; }                   // the outside: to the right when the ring turns anticlockwise
    walls.push({ n, x0, z0, x1, z1, L, nx, nz });
  }
}
walls.sort((a, b) => b.L - a.L);
const poleGrid = new Map();
for (const p of poles) { const c = key(Math.floor(p.x / DROP), Math.floor(p.z / DROP)); if (!poleGrid.has(c)) poleGrid.set(c, []); poleGrid.get(c).push(p); }
for (const w of walls) {
  const q = parts[w.n];
  if (served.has(q.id)) continue;
  const mx = (w.x0 + w.x1) / 2, mz = (w.z0 + w.z1) / 2;
  let best = null, bestD = DROP;
  for (let i = Math.floor(mx / DROP) - 1; i <= Math.floor(mx / DROP) + 1; i++) for (let k = Math.floor(mz / DROP) - 1; k <= Math.floor(mz / DROP) + 1; k++)
    for (const p of poleGrid.get(key(i, k)) ?? []) {
      const dx = p.x - mx, dz = p.z - mz, d = Math.hypot(dx, dz);
      if (d < bestD && dx * w.nx + dz * w.nz > 0.55 * d) { best = p; bestD = d; }
    }
  if (!best) continue;
  // on the wall: nearest the pole, kept off its ends, a little to one side or the other
  const ex = (w.x1 - w.x0) / w.L, ez = (w.z1 - w.z0) / w.L;
  let u = ((best.x - w.x0) * ex + (best.z - w.z0) * ez) / w.L;
  u = Math.max(0.15, Math.min(0.85, u + (hash('along', mx, mz) - 0.5) * 0.25));
  const fx = w.x0 + ex * u * w.L + w.nx * 0.06, fz = w.z0 + ez * u * w.L + w.nz * 0.06;
  if (houseAt(fx - w.nx * 0.3, fz - w.nz * 0.3) !== w.n) { bump('drop: wall not outward (a mistake)'); continue; }
  if (through([best.x, best.z], [fx, fz], 0.6, w.n)) { bump('drop through another house: none'); continue; }
  const top = q.y1 - 0.7, y0 = Math.max(q.y0 + 3.9, Math.min(top, q.y0 + Math.min(q.stories, 4) * 3.05 - 1.4 + (hash('high', fx, fz) - 0.5) * 1.2));
  // high enough on the wall that the drop does not fall more steeply than about 27 degrees from the pole's rack (8.9 m), as far as the wall goes up
  const steep = best.y + 8.9 - 0.5 * bestD, y = Math.min(top, Math.max(y0, steep));
  if (y > best.y + 10.5 || y < best.y + 3 || y < best.y + 8.9 - bestD) { bump('drop too steep: none'); continue; }
  // on the house as BUILDINGS draws it: a spot of flat wall near there, not on a bay or under a cornice, that the drop reaches without touching the house
  const T = wallTris(q.id, w, 3.5), rack = [best.x, best.y + 8.9, best.z];
  let got = null, gotN = [w.nx, w.nz];
  const snap = (uu, yy, from) => {
    if (!T.length) return [w.x0 + ex * uu * w.L + w.nx * 0.06, yy, w.z0 + ez * uu * w.L + w.nz * 0.06];
    const O = [w.x0 + ex * uu * w.L + w.nx * 2.5, yy, w.z0 + ez * uu * w.L + w.nz * 2.5], h = hit(T, O, [-w.nx, 0, -w.nz], 3.2);
    if (!h || h.t < 2.2 || h.t > 2.85 || Math.abs(h.n[0] * w.nx + h.n[2] * w.nz) < 0.85) return null;
    const H = [O[0] - w.nx * h.t, yy, O[2] - w.nz * h.t], end = [H[0] + w.nx * 0.17, yy, H[2] + w.nz * 0.17], d = [end[0] - from[0], end[1] - from[1], end[2] - from[2]], L = Math.hypot(...d);
    if (hit(T, from, d.map((c) => c / L), L - 0.12)) return null;
    return [H[0] + w.nx * 0.01, yy, H[2] + w.nz * 0.01];
  };
  const tries = [];
  for (const dy of [0, -0.45, 0.45, -0.9, 0.9, -1.35]) for (const du of [0, -0.5, 0.5, -1, 1, -1.5, 1.5, -2, 2]) tries.push([du, dy]);
  tries.sort((a, b) => Math.abs(a[0]) + 1.3 * Math.abs(a[1]) - Math.abs(b[0]) - 1.3 * Math.abs(b[1]));
  let uu = u, yy = y;
  for (const [du, dy] of tries) {
    uu = u + du / w.L; yy = y + dy;
    if (uu < 0.06 || uu > 0.94 || yy > top || yy < q.y0 + 3.4 || yy > best.y + 10.5 || yy < best.y + 8.9 - bestD) continue;
    got = snap(uu, yy, rack);
    if (got) break;
  }
  if (!got) { bump('drop: no flat wall clear of bays and cornices: none'); continue; }
  bump(`drops ${inBox(NINE, got[0], got[2]) ? 'in' : 'round'} the nine tiles on ${T.length ? 'the drawn wall' : 'the outline (house not drawn)'}`);
  // the service mast below the weatherhead (wires.mjs draws it 8 cm off the wall, 18 cm along it) goes down to the first ledge or 1.7 m
  const head = [got[0] + w.nx * 0.07 - w.nz * 0.18, got[1] - 0.27, got[2] + w.nz * 0.07 + w.nx * 0.18], ledge = T.length ? hit(T, head, [0, -1, 0], 1.75) : null;
  drops.push({ pole: best.i, kind: 'power', to: got.map((v) => +v.toFixed(3)), wall: gotN.map((v) => +v.toFixed(4)), mast: +(ledge ? Math.max(0.2, ledge.t - 0.03) : 1.7).toFixed(2) });
  served.add(q.id);
  if (hash('phone', got[0], got[2]) < 0.6) {
    const tel = [best.x, best.y + 6.5, best.z], side = hash('pside', got[0]) < 0.5 ? -1 : 1;
    for (const [du, dy] of [[0.9, -0.6], [0.6, -0.9], [1.3, -0.6], [-0.9, -0.6], [-0.6, -0.9], [-1.3, -0.6]]) {
      const v = uu + (side * du) / w.L, g = v > 0.04 && v < 0.96 && yy + dy > q.y0 + 3 ? snap(v, yy + dy - hash('plow', got[0]) * 0.4, tel) : null;
      if (g) { drops.push({ pole: best.i, kind: 'phone', to: g.map((c) => +c.toFixed(3)), wall: gotN.map((c) => +c.toFixed(4)) }); break; }
    }
  }
}

// ---------------------------------------------------------------- Chinatown: cables from wall to wall across the alleys

const alleys = [];
for (const e of edges) {
  const mid = at(e, e.len / 2);
  if (!inBox(CHINATOWN, mid.x, mid.z) || !(e.cls === 'service' || e.width < 8.5)) continue;
  /** the first wall from the alley's middle out to one side, or null */
  const wall = (p, side) => {
    for (let d = 0.5; d < e.width / 2 + 4; d += 0.25) {
      const x = p.x + p.tz * side * d, z = p.z - p.tx * side * d, n = houseAt(x, z);
      if (n >= 0) return { x: x - p.tz * side * 0.2, z: z + p.tx * side * 0.2, n };
    }
    return null;
  };
  for (let s = 4 + hash('first', e.id) * 4; s < e.len - 3; s += 5 + hash('gap', e.id, s) * 7) {
    const p = at(e, s, e.shift ?? 0), L = wall(p, -1), R = wall(p, 1);
    if (!L || !R) { bump('alley place without two walls'); continue; }
    const cables = 1 + Math.floor(hash('cables', e.id, s) * 3);
    for (let c = 0; c < cables; c++) {
      const yl = parts[L.n].y0 + 4.4 + hash('yl', s, c) * 3.4, yr = parts[R.n].y0 + 4.4 + hash('yr', s, c) * 3.4, slant = (hash('slant', s, c) - 0.5) * 2.4;
      const a = [L.x - p.tx * slant * 0.5, Math.min(yl, parts[L.n].y1 - 0.5), L.z - p.tz * slant * 0.5], b = [R.x + p.tx * slant * 0.5, Math.min(yr, parts[R.n].y1 - 0.5), R.z + p.tz * slant * 0.5];
      if (a[1] < parts[L.n].y0 + 3.6 || b[1] < parts[R.n].y0 + 3.6) continue;
      alleys.push({ a: a.map((v) => +v.toFixed(3)), b: b.map((v) => +v.toFixed(3)), r: +(0.005 + hash('fat', s, c) * 0.008).toFixed(4) });
    }
  }
}

// ---------------------------------------------------------------- out

const r3 = (v) => +v.toFixed(3);
const plan = {
  why: 'engine/export/wires_plan.mjs: utility poles (props.mjs draws them), their lines, drops and the alley cables (wires.mjs hangs them); world metres',
  poles: poles.map((p) => ({ x: r3(p.x), y: r3(p.y), z: r3(p.z), heading: +p.heading.toFixed(4), look: p.look, key: `utility_pole.${p.key}`, street: p.name })),
  spans, drops, alleys,
};
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(`${OUT}.new`, JSON.stringify(plan));
renameSync(`${OUT}.new`, OUT);
const nine = poles.filter((p) => inBox(NINE, p.x, p.z)).length;
console.log(`plan: ${poles.length} poles (${nine} in the nine tiles), ${spans.length} spans, ${drops.filter((d) => d.kind === 'power').length} drops and ${drops.filter((d) => d.kind === 'phone').length} telephone drops, ${alleys.length} cables across alleys; ${parts.length} house parts, ${edges.length} street pieces`);
console.log([...tally].map(([k, v]) => `${v} ${k}`).join(', '));
