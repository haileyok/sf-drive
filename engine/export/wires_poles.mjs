/**
 * The wooden utility poles of the whole map and the power lines between them: part wires hangs the lines, part props stands the poles, and both take
 * them from here, so that they agree on where each pole stands, which way it is turned and which model it is.
 *   import { utilityPoles, poleFoot, poleFittings } from './wires_poles.mjs';
 *   const { poles, spans } = utilityPoles();   // the same in every run, whatever tiles it makes
 *   const y = poleFoot(groundAt(box), poles[n]);   // where its foot stands
 *   const fit = await poleFittings(poles[n].key);  // where on its model the wires end
 *
 * Poles: round7's props rows of kind utility_pole (data/props/<i>_<j>.json on round7's grid of 256 m squares from world (0, 0); a row is
 * [x - 256 i, y, z - 256 j, heading, scale, look], look 0 plain, 1 with transformers), every one of them, in the order of their tiles (i, then j) and rows.
 * Lines, in this order:
 *  1. the city's own, as the map has them: the power ways (OpenStreetMap's minor lines) that round7's wires.py hung its neutral along, from way node to way
 *     node (a line of radius 16 mm that has its conductors 1.95 m above it); a node within 6 m of a pole is that pole (round7 moved the poles onto the walk;
 *     nearest pairs first, each once); nodes without a pole between two poles are passed over where the way runs on nearly straight.
 *  2. where a pole is still free on a side (no line leaves it within 60 degrees of its axis that way): the nearest pole straight along the street, 15 to
 *     60 m off, with both poles' axes within 13 degrees of the line between them and the line within 20 degrees of the nearest street's (round7's road
 *     graph, within 30 m of either pole: so never across the street), if that pole is the nearest such for it too.
 *  Never through a house that reaches higher than 6 m over the lower pole's foot, and 6 to 75 m long.
 * Heading, as props.mjs's matrix (Babylon's yaw): local z = (sin h, cos h) runs along the line, local x = (cos h, -sin h) along the crossarm. Along its
 * line; through the middle of the two where a line goes on round a corner; along the straightest pair where more meet; the row's own where it has no
 * line; of the two ways along a line the one nearer the row's heading.
 * Model: utility_pole.v1.v<k> with transformers (k by a hash of the place); v0.v4, the double arm with strain insulators, where a line ends, turns by
 * more than 30 degrees or three meet; else one of v0.v0, v0.v1, v0.v2, v0.v3, v0.v5, v0.v6 by a hash of the place.
 */
import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { openGlb, flatten, readManifest, finest } from './glb.mjs';

export const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
const TILE = 256;

/** A number from 0 to 1 that stays the same for the same things (numbers count to the centimetre; as wires_plan.mjs's). */
export function hash(...a) {
  let h = 2166136261;
  for (const v of a) { const s = typeof v === 'number' ? v.toFixed(2) : String(v); for (let k = 0; k < s.length; k++) h = Math.imul(h ^ s.charCodeAt(k), 16777619); }
  h = Math.imul(h ^ (h >>> 15), 2246822519); h = Math.imul(h ^ (h >>> 13), 3266489917);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

// ---------------------------------------------------------------- round7's wires (SFM1, pipeline/sfm.py)

/** [{name, material, verts, attrs: {name: {data, size}}, index}] */
export function readSfm(file) {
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
/** The lines of one round7 wires tile, world metres: [{pts, rad, len, thin}] (wires.py: every point twice, sides -1 and 1; triangles (a, a+1, a+3),
 *  (a, a+3, a+2) join point a/2 to the next). A line lies in the tile its middle point lies in. */
export function linesOf(i, j) {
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
      out.push({ pts, rad, len, thin: Math.min(...rad) });
    }
  }
  return out;
}
const tilesIn = (dir, ext) => readdirSync(dir).map((f) => new RegExp(`^(-?\\d+)_(-?\\d+)\\.${ext}$`).exec(f)).filter(Boolean).map((m) => [+m[1], +m[2]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);

// ---------------------------------------------------------------- a grid of points

class Grid {
  constructor(cell) { this.cell = cell; this.map = new Map(); }
  key(x, z) { return Math.floor(x / this.cell) * 65536 + Math.floor(z / this.cell); }
  add(x, z, v) { const k = this.key(x, z); (this.map.get(k) ?? this.map.set(k, []).get(k)).push(v); }
  /** every value in the cells within r of (x, z) */
  *near(x, z, r) {
    const c = this.cell;
    for (let gx = Math.floor((x - r) / c); gx <= Math.floor((x + r) / c); gx++) for (let gz = Math.floor((z - r) / c); gz <= Math.floor((z + r) / c); gz++) yield* this.map.get(gx * 65536 + gz) ?? [];
  }
}

// ---------------------------------------------------------------- the poles, their lines, headings and models

const LINK_MIN = 6, LINK_MAX = 75, NODE_REACH = 6, ALONG_MIN = 15, ALONG_MAX = 60, ALONG_COS = Math.cos((13 * Math.PI) / 180), HOUSE_OVER = 6;
const STREET_REACH = 30, STREET_COS = Math.cos((20 * Math.PI) / 180);
const PLAIN = ['v0.v0', 'v0.v1', 'v0.v2', 'v0.v3', 'v0.v5', 'v0.v6'], TRANSFORMER = ['v1.v0', 'v1.v1', 'v1.v2'], STRAIN = 'v0.v4';

let memo = null;
/**
 * { poles: [{ i, j, row, x, y, z, look, heading, key, links: [pole numbers], turn }], spans: [[a, b, how]], stats }, world metres; i, j, row: round7's
 * tile and the row's place in its utility_pole list; y: the row's (see poleFoot); how: 'map' (the city's power way) or 'street' (along the street).
 */
export function utilityPoles() {
  if (memo) return memo;
  const stats = {};
  const bump = (k, n = 1) => { stats[k] = (stats[k] ?? 0) + n; };
  const poles = [];
  for (const [i, j] of tilesIn(join(R7, 'data/props'), 'json')) {
    const rows = JSON.parse(readFileSync(join(R7, 'data/props', `${i}_${j}.json`), 'utf8')).utility_pole ?? [];
    rows.forEach((n, row) => poles.push({ i, j, row, x: n[0] + i * TILE, y: n[1], z: n[2] + j * TILE, rowHeading: n[3], look: n[5] ?? 0, links: [] }));
  }
  const grid = new Grid(16);
  poles.forEach((p, n) => grid.add(p.x, p.z, n));

  // houses round the poles (round7's data/buildings, the same grid), for the lines that must not pass through them
  const houses = [], hgrid = new Grid(16);
  const near = new Set();
  for (const p of poles) for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) near.add(`${Math.floor(p.x / TILE) + a}_${Math.floor(p.z / TILE) + b}`);
  for (const t of [...near].sort()) {
    const f = join(R7, 'data/buildings', `${t}.json`);
    if (!existsSync(f)) continue;
    const [i, j] = t.split('_').map(Number);
    for (const b of JSON.parse(readFileSync(f, 'utf8')).buildings ?? []) for (const q of b.parts ?? []) {
      const r = q.ring;
      if (!r || r.length < 6) continue;
      const ring = new Float64Array(r.length);
      let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
      for (let k = 0; k < r.length; k += 2) { ring[k] = r[k] + i * TILE; ring[k + 1] = r[k + 1] + j * TILE; x0 = Math.min(x0, ring[k]); x1 = Math.max(x1, ring[k]); z0 = Math.min(z0, ring[k + 1]); z1 = Math.max(z1, ring[k + 1]); }
      const n = houses.push({ ring, top: Math.max(q.y1 ?? 0, q.roof?.ridge ?? 0), box: [x0, z0, x1, z1] }) - 1;
      for (let gx = Math.floor(x0 / 16); gx <= Math.floor(x1 / 16); gx++) for (let gz = Math.floor(z0 / 16); gz <= Math.floor(z1 / 16); gz++) { const k = gx * 65536 + gz; (hgrid.map.get(k) ?? hgrid.map.set(k, []).get(k)).push(n); }
    }
  }
  const inside = (ring, x, z) => {
    let c = false;
    for (let k = 0, m = ring.length - 2; k < ring.length; m = k, k += 2) {
      const xi = ring[k], zi = ring[k + 1], xj = ring[m], zj = ring[m + 1];
      if (zi > z !== zj > z && x < ((xj - xi) * (z - zi)) / (zj - zi) + xi) c = !c;
    }
    return c;
  };
  /** whether the line from pole a to pole b passes through a house higher than 6 m over the lower foot (the first and last metre left out) */
  const blocked = (A, B) => {
    const L = Math.hypot(B.x - A.x, B.z - A.z), low = Math.min(A.y, B.y) + HOUSE_OVER;
    for (let s = 1; s <= L - 1; s += 0.75) {
      const u = s / L, x = A.x + (B.x - A.x) * u, z = A.z + (B.z - A.z) * u;
      for (const n of hgrid.map.get(hgrid.key(x, z)) ?? []) {
        const h = houses[n];
        if (h.top > low && x >= h.box[0] && x <= h.box[2] && z >= h.box[1] && z <= h.box[3] && inside(h.ring, x, z)) return true;
      }
    }
    return false;
  };
  const spans = [], have = new Set();
  const link = (a, b, how) => {
    if (a === b) return false;
    const key = a < b ? `${a}:${b}` : `${b}:${a}`;
    if (have.has(key)) return false;
    const A = poles[a], B = poles[b], L = Math.hypot(B.x - A.x, B.z - A.z);
    if (L < LINK_MIN || L > LINK_MAX) { bump(`${how}: too short or long`); return false; }
    if (blocked(A, B)) { bump(`${how}: through a house`); return false; }
    have.add(key);
    spans.push([Math.min(a, b), Math.max(a, b), how]);
    A.links.push(b); B.links.push(a);
    return true;
  };

  // 1. the power ways: round7's neutral (radius 16 mm, every point but its clamps) runs from way node to way node; a telephone bundle may be as thick, but
  //    only the neutral has the conductors 1.95 m above its ends
  const neutral = [], tops = new Grid(4);
  for (const [i, j] of tilesIn(join(R7, 'data/wires'), 'sfm')) for (const l of linesOf(i, j)) {
    if (Math.abs(l.thin - 0.0065) < 2e-4) for (const p of [l.pts[0], l.pts[l.pts.length - 1]]) tops.add(p[0], p[2], p);
    else if (Math.abs(l.thin - 0.016) < 5e-5) neutral.push(l);
  }
  const nodes = [], ngrid = new Grid(2);
  const nodeAt = (x, z) => {
    for (const n of ngrid.near(x, z, 0.25)) if (Math.hypot(nodes[n].x - x, nodes[n].z - z) < 0.25) return n;
    const n = nodes.push({ x, z, to: [], pole: -1 }) - 1;
    ngrid.add(x, z, n);
    return n;
  };
  for (const l of neutral) {
    const a = l.pts[0], b = l.pts[l.pts.length - 1];
    const over = (p) => { for (const q of tops.near(p[0], p[2], 1.3)) if (Math.hypot(q[0] - p[0], q[2] - p[2]) < 1.3 && Math.abs(q[1] - p[1] - 1.95) < 0.1) return true; return false; };
    if (!over(a) || !over(b)) { bump('round7 bundles as thick as a neutral (passed over)'); continue; }
    const u = nodeAt(a[0], a[2]), v = nodeAt(b[0], b[2]);
    if (u === v) continue;
    if (!nodes[u].to.includes(v)) { nodes[u].to.push(v); nodes[v].to.push(u); }
  }
  bump('power way pieces', neutral.length - (stats['round7 bundles as thick as a neutral (passed over)'] ?? 0));
  // nodes to poles: nearest pairs first, each once
  const pairs = [];
  nodes.forEach((q, n) => { for (const m of grid.near(q.x, q.z, NODE_REACH)) { const d = Math.hypot(poles[m].x - q.x, poles[m].z - q.z); if (d < NODE_REACH) pairs.push([d, n, m]); } });
  pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  const taken = new Set();
  for (const [, n, m] of pairs) if (nodes[n].pole < 0 && !taken.has(m)) { nodes[n].pole = m; taken.add(m); }
  bump('power way nodes', nodes.length);
  bump('power way nodes on a pole', taken.size);
  // from every node on a pole along each of its ways to the next node on a pole, over nodes without one where the way runs on nearly straight
  nodes.forEach((q, n) => {
    if (q.pole < 0) return;
    for (const first of q.to) {
      let prev = n, at = first, path = Math.hypot(nodes[at].x - q.x, nodes[at].z - q.z);
      while (nodes[at].pole < 0 && nodes[at].to.length === 2 && path < LINK_MAX * 1.2) {
        const next = nodes[at].to[0] === prev ? nodes[at].to[1] : nodes[at].to[0];
        path += Math.hypot(nodes[next].x - nodes[at].x, nodes[next].z - nodes[at].z);
        prev = at; at = next;
      }
      const end = nodes[at];
      if (end.pole < 0 || at < n) continue;   // each way once, from its lower node
      if (path > Math.hypot(end.x - q.x, end.z - q.z) * 1.12) { bump('map: way bends between poles'); continue; }
      link(q.pole, end.pole, 'map');
    }
  });

  // 2. along the street, for the sides that are still free (the rows' headings run along the street or the line, but some face the street: so the
  //    line must also run within 20 degrees of the nearest street's line, round7's road graph at ground level within 30 m, and never across it)
  const roads = new Grid(16);
  for (const e of JSON.parse(readFileSync(join(R7, 'data/roadgraph.json'), 'utf8')).edges) {
    if ((e.level ?? 0) !== 0) continue;
    for (let k = 1; k < e.points.length; k++) {
      const [ax, az] = e.points[k - 1], [bx, bz] = e.points[k];
      for (let gx = Math.floor(Math.min(ax, bx) / 16); gx <= Math.floor(Math.max(ax, bx) / 16); gx++) for (let gz = Math.floor(Math.min(az, bz) / 16); gz <= Math.floor(Math.max(az, bz) / 16); gz++) {
        const key = gx * 65536 + gz; (roads.map.get(key) ?? roads.map.set(key, []).get(key)).push([ax, az, bx, bz]);
      }
    }
  }
  const street = poles.map((p) => {
    let best = null, bd = STREET_REACH;
    for (const [ax, az, bx, bz] of roads.near(p.x, p.z, STREET_REACH)) {
      const ex = bx - ax, ez = bz - az, L2 = ex * ex + ez * ez;
      if (L2 < 1e-6) continue;
      const t = Math.max(0, Math.min(1, ((p.x - ax) * ex + (p.z - az) * ez) / L2)), d = Math.hypot(ax + ex * t - p.x, az + ez * t - p.z);
      if (d < bd) { bd = d; best = [ex / Math.sqrt(L2), ez / Math.sqrt(L2)]; }
    }
    return best;
  });
  const F = (p) => [Math.sin(p.rowHeading), Math.cos(p.rowHeading)];
  const used = poles.map((p) => {
    const s = new Set(), f = F(p);
    for (const q of p.links) { const d = [poles[q].x - p.x, poles[q].z - p.z], l = Math.hypot(...d), c = (d[0] * f[0] + d[1] * f[1]) / l; if (c > 0.5) s.add(1); if (c < -0.5) s.add(-1); }
    return s;
  });
  const best = poles.map((p, n) => {
    const out = { 1: -1, '-1': -1 }, dist = { 1: Infinity, '-1': Infinity }, f = F(p);
    for (const m of grid.near(p.x, p.z, ALONG_MAX)) {
      if (m === n) continue;
      const q = poles[m], d = [q.x - p.x, q.z - p.z], L = Math.hypot(...d);
      if (L < ALONG_MIN || L > ALONG_MAX) continue;
      const c = (d[0] * f[0] + d[1] * f[1]) / L, g = F(q), cq = -(d[0] * g[0] + d[1] * g[1]) / L;
      if (Math.abs(c) < ALONG_COS || Math.abs(cq) < ALONG_COS) continue;
      if ([street[n], street[m]].some((r) => r && Math.abs(d[0] * r[0] + d[1] * r[1]) / L < STREET_COS)) continue;
      const s = Math.sign(c), sq = Math.sign(cq);
      if (used[n].has(s) || used[m].has(sq)) continue;
      if (L < dist[s] || (L === dist[s] && m < out[s])) { dist[s] = L; out[s] = m; }
    }
    return out;
  });
  poles.forEach((p, n) => {
    for (const s of [1, -1]) {
      const m = best[n][s];
      if (m <= n) continue;   // each pair once
      const q = poles[m], d = [p.x - q.x, p.z - q.z], g = F(q), sq = Math.sign(d[0] * g[0] + d[1] * g[1]);
      if (best[m][sq] === n) link(n, m, 'street');
    }
  });

  // headings and models
  const unit = (v) => { const l = Math.hypot(...v) || 1; return v.map((c) => c / l); };
  for (const p of poles) {
    const f0 = F(p), dirs = p.links.map((q) => unit([poles[q].x - p.x, poles[q].z - p.z]));
    let f = f0, turn = 0;
    if (dirs.length === 1) f = dirs[0];
    else if (dirs.length >= 2) {
      let a = 0, b = 1, least = Infinity;
      for (let u = 0; u < dirs.length; u++) for (let v = u + 1; v < dirs.length; v++) { const c = dirs[u][0] * dirs[v][0] + dirs[u][1] * dirs[v][1]; if (c < least) { least = c; a = u; b = v; } }
      const t = [dirs[a][0] - dirs[b][0], dirs[a][1] - dirs[b][1]];
      f = Math.hypot(...t) > 0.2 ? unit(t) : dirs[a];
      turn = 180 - (Math.acos(Math.max(-1, Math.min(1, least))) * 180) / Math.PI;
    }
    if (f[0] * f0[0] + f[1] * f0[1] < 0) f = [-f[0], -f[1]];
    p.heading = +Math.atan2(f[0], f[1]).toFixed(5);
    p.turn = +turn.toFixed(1);
    const h = hash('pole model', p.x, p.z);
    p.key = `utility_pole.${p.look === 1 ? TRANSFORMER[Math.floor(h * TRANSFORMER.length)] : p.links.length === 1 || p.links.length > 2 || turn > 30 ? STRAIN : PLAIN[Math.floor(h * PLAIN.length)]}`;
    bump(`poles with ${Math.min(p.links.length, 3)}${p.links.length > 2 ? '+' : ''} lines`);
  }
  for (const s of spans) bump(`lines ${s[2]}`);
  memo = { poles, spans, stats };
  return memo;
}

/** The height a pole's foot stands at: the drawn ground's (props_ground.mjs groundAt) where it has an answer, else the row's. */
export function poleFoot(ground, p) {
  const g = ground(p.x, p.z, p.y);
  return typeof g === 'number' && Number.isFinite(g) ? g : p.y;
}

/** A place on a pole's model (metres from its foot, the model's own frame: x along the crossarm, z along the line) -> world metres. */
export const onPole = (p, foot, lx, ly, lz) => {
  const c = Math.cos(p.heading), s = Math.sin(p.heading);
  return [p.x + lx * c + lz * s, foot + ly, p.z - lx * s + lz * c];
};

// ---------------------------------------------------------------- where the wires end on each model

/** pipeline/wires.py and blender/props/poles/pole.py: conductors over the crossarm at x = -1.05, 0.30, 1.05 (the game's frame, pole.py's x mirrored), the
 *  neutral on its spools at 9.4 m, the secondary at 8.9 m, telephone and cable bundles at 7.40, 7.12, 6.84, 6.56 m on the +x side. */
const SPOTS = [-1.05, 0.3, 1.05], NEUTRAL = 9.4, SECONDARY = 8.9, CABLES = [7.4, 7.12, 6.84, 6.56];
const fitted = new Map();
/**
 * Where the wires end on a model, read from its finest form (round7's assets/props): { conductors: [{ x, y, z: {'-1': z, '1': z} }] (in the order of
 * SPOTS), neutral: { y, z }, secondary: { y, z }, cables: { x, y: [...] }, strain }. z by the side the wire leaves to (local z < 0 or > 0): on a single arm
 * both sides end on the same insulator, on a double arm each on its own, on strain insulators at their outer ends.
 */
export async function poleFittings(key) {
  if (fitted.has(key)) return fitted.get(key);
  const man = readManifest(join(R7, 'assets/props'), { trees: false });
  const { file, node } = finest(man, key);
  const glb = await openGlb(file), names = glb.json.materials.map((m) => m.name);
  const bits = [], wood = [];
  for (const n of flatten(glb, (x) => x === node)) for (const p of n.prims) {
    const to = names[p.material] === 'pole_wood' ? wood : names[p.material] === 'pole_bits' ? bits : null;
    if (to) for (let v = 0; v < p.pos.length; v += 3) to.push([p.pos[v], p.pos[v + 1], p.pos[v + 2]]);
  }
  if (!bits.length || !wood.length) throw new Error(`${key}: no pole_bits or pole_wood in ${file}`);
  const span = (V, c) => [Math.min(...V.map((v) => v[c])), Math.max(...V.map((v) => v[c]))];
  let strain = false;
  const conductors = SPOTS.map((x0) => {
    const V = bits.filter((v) => Math.abs(v[0] - x0) < 0.12 && v[1] > 11 && v[1] < 11.5 && Math.abs(v[2]) < 0.7);
    if (V.length < 20) throw new Error(`${key}: no insulator at x = ${x0}`);
    const [z0, z1] = span(V, 2), mid = (S, c) => { const [a, b] = span(S, c); return (a + b) / 2; };
    if (Math.max(-z0, z1) > 0.4) {
      // strain insulators lying along the line: the conductor is clamped at their outer ends (the jumpers beside them are left out by taking the ends only)
      strain = true;
      const end = (s) => { const E = V.filter((v) => s * v[2] > Math.max(-z0, z1) - 0.03); return { x: mid(E, 0), y: E.reduce((t, v) => t + v[1], 0) / E.length, z: s > 0 ? z1 : z0 }; };
      const a = end(-1), b = end(1);
      return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: { '-1': a.z, 1: b.z } };
    }
    // pin or post insulators on one arm or two: the conductor lies on top, in the tie wire (whose top is 9 mm over the conductor's middle); the top 25 mm
    // of each, so that fuses and brackets beside it don't count
    const side = (s) => {
      const S = V.filter((v) => s * v[2] > 0.02);
      if (S.length < 10) return null;
      const top = Math.max(...S.map((v) => v[1])), T = S.filter((v) => v[1] > top - 0.025);
      return { x: mid(T, 0), z: mid(T, 2), y: top - 0.009 };
    };
    const a = side(-1), b = side(1), y = Math.max(a?.y ?? -Infinity, b?.y ?? -Infinity);
    return { x: a && b ? (a.x + b.x) / 2 : (a ?? b).x, y, z: { '-1': (a ?? b).z, 1: (b ?? a).z } };
  });
  // the spools of the neutral and of the secondary: their flanges (radius 34 mm, 18 to 30 mm over and under the middle) beside the pole, one each way
  const spools = (y0) => {
    const V = bits.filter((v) => Math.abs(v[0]) < 0.04 && Math.abs(Math.abs(v[1] - y0) - 0.024) < 0.007 && Math.abs(v[2]) < 0.35);
    const side = (s) => { const S = V.filter((v) => s * v[2] > 0.05); if (S.length < 4) throw new Error(`${key}: no spool at ${y0} m`); return (Math.min(...S.map((v) => v[2])) + Math.max(...S.map((v) => v[2]))) / 2; };
    // the wire lies in the spool's waist (radius 22 mm) on its outer side
    return { y: y0, z: { '-1': side(-1) - 0.022, 1: side(1) + 0.022 } };
  };
  // telephone and cable bundles: in clamps 3 cm out from the pole on its +x side
  const trunk = wood.filter((v) => Math.abs(v[1] - CABLES[0]) < 0.12 && Math.abs(v[2]) < 0.05 && v[0] > 0);
  if (!trunk.length) throw new Error(`${key}: no trunk at ${CABLES[0]} m`);
  const out = { conductors, neutral: spools(NEUTRAL), secondary: spools(SECONDARY), cables: { x: Math.max(...trunk.map((v) => v[0])) + 0.03, y: CABLES }, strain };
  fitted.set(key, out);
  return out;
}
