#!/usr/bin/env node
/**
 * The cars of the whole city by night for whoever sees it from afar (Twin Peaks, a tower): the lanes of its busier streets as streams that points of light
 * move along on the card alone (engine/src/streams.ts, wgsl/streams.wgsl), beyond the 350 m in which part traffic has real cars.
 *
 *   node engine/export/streams.mjs [out]       after ground of all tiles; writes <parts>/traffic_tiles/moves.streams.bin (or `out`), which part traffic
 *                                              takes in as moves_traffic.streams.bin (traffic.mjs, its part run or --gather)
 *
 * Which lanes: freeways and their ramps, trunk, primary and secondary streets, those that Muni's lines run on, some tertiary ones and a few small ones (whole
 * streets, by a hash of their names), not in tunnels. Round7's road graph, each way of an edge lane by lane, joined over the nodes where the same street
 * (a freeway with its next piece, a ramp with its next) goes on within 40 degrees, the lane counted from the kerb, as long as the next piece has so many lanes.
 * Only within the map's tiles: points every 9 m or so at the drawn ground's height (of the tiles' ground.pak and the 2 m grid, or on decks deck.pak and
 * deck2.pak, what keeps the lane smoothest; where none, between the known ones), metres, how fast and how many cars an hour by its kind (an evening at half
 * past nine; the page has them fewer or more by the hour), and whether signals hold them (then they come in groups: a share of each cycle, from the plan of
 * the first signal along it).
 *
 * The file, little-endian: 'SFS1', lanes, points, 0 (u32 each) | each lane, 28 bytes: x, z, y of its first point (f32; scene x, z, world y), metres from
 * one point to the next (f32), points (u16), speed (u8, 1/4 m/s), share of a cycle that its cars come in (u8 of 255; 255: no signals), cars an hour (u16),
 * cycle (u8, s), when its green begins (u8, 1/256 of the cycle), kind (u8: 0 freeway, 1 ramp, 2 trunk, 3 primary, 4 secondary, 5 tertiary, 6 small),
 * 0 (u8), 0 (u16) | each lane's points after the first, 3 i8 each: x, z in 1/8 m and y in 1/20 m from the one before.
 */
import { readFileSync, writeFileSync, renameSync, existsSync, mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { gunzipSync, gzipSync } from 'node:zlib';
import { ORIGIN, FINE_PARTS, PLAIN_PARTS } from './part.mjs';
import { loadNetwork, transitLines, R7 } from './traffic_net.mjs';
import { readGroundPak } from '../src/groundpak.ts';

const OUT = process.argv[2] ?? join(process.env.SF_TRAFFIC_TILES ?? join(FINE_PARTS, 'traffic_tiles'), 'moves.streams.bin');
const STEP = 9, MPH = 0.447;
/** kind of each class, cars an hour in a lane at half past nine in the evening, share of the speed limit that they keep on average */
const KIND = { motorway: 0, motorway_link: 1, trunk_link: 1, trunk: 2, primary: 3, primary_link: 3, secondary: 4, secondary_link: 4, tertiary: 5, tertiary_link: 5, residential: 6, unclassified: 6, living_street: 6 };
const FLOW = [1100, 420, 520, 380, 260, 130, 45], PACE = [0.95, 0.8, 0.85, 0.75, 0.75, 0.72, 0.7];
const hash = (s) => { let h = 2166136261; for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619); return ((h ^ (h >>> 13)) >>> 0) / 4294967296; };

const t0 = performance.now();
const G = JSON.parse(readFileSync(join(R7, 'data/roadgraph.json'), 'utf8'));
const N = loadNetwork(), lines = transitLines(N), onLine = new Set();
for (const r of lines) for (let i = 0; i < r.pairs.length; i += 2) onLine.add(r.pairs[i]);
const approach = new Map(N.plans.flatMap((p) => (p.approaches ?? []).map((a) => [`${a.edge}:${a.end}`, a.group])));
/** a signal group's share of its cycle in which cars go (green and yellow), and when in the cycle that begins (s) */
const greenOf = (group) => {
  const g = group && N.groupPlan.get(String(group));
  if (!g) return null;
  const P = g.plan, cycle = P.cycle ?? 90, at = [];
  let t = P.offset ?? 0;
  for (const ph of P.phases) { at.push(t); t += (ph.green ?? 0) + (ph.yellow ?? 0) + (ph.allred ?? 0); }
  const go = g.phases.reduce((a, i) => a + (P.phases[i].green ?? 0) + (P.phases[i].yellow ?? 0), 0);
  return { cycle, share: Math.min(1, Math.max(0.1, go / cycle)), start: at[g.phases[0]] % cycle };
};
const laneEdge = new Map(N.net.lanes.map((p) => [p.id, p.lane.edge.id])), lineEdges = new Set([...onLine].map((id) => laneEdge.get(id)).filter((e) => e !== undefined));

// ---- which edges
const chosen = G.edges.filter((e) => {
  const k = KIND[e.cls];
  if (k === undefined || e.level < 0 || !e.lanes.some((l) => l.kind === 'drive')) return false;
  if (k <= 4 || lineEdges.has(e.id)) return true;
  return k === 5 ? hash(`t ${e.name}`) < 0.6 : !!e.name && hash(`r ${e.name}`) < 0.06;
});
/** each way of an edge that has lanes: its lanes from the kerb in, its points in driving order */
const ways = [];
for (const e of chosen) for (const d of [1, -1]) {
  const lanes = e.lanes.filter((l) => l.kind === 'drive' && l.dir === d).sort((a, b) => d * b.offset - d * a.offset);
  if (!lanes.length) continue;
  const pts = d > 0 ? e.points : [...e.points].reverse();
  ways.push({ e, d, lanes, from: d > 0 ? e.a : e.b, to: d > 0 ? e.b : e.a, pts, kind: KIND[e.cls], line: lineEdges.has(e.id), signal: e.ctl[d > 0 ? 1 : 0]?.type === 'signal' ? greenOf(e.ctl[d > 0 ? 1 : 0].group ?? approach.get(`${e.id}:${d > 0 ? 1 : 0}`)) : null, next: null, prev: null });
}
const head = (pts, end) => { const n = pts.length, [a, b] = end ? [pts[n - 2], pts[n - 1]] : [pts[0], pts[1]], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [(b[0] - a[0]) / l, (b[1] - a[1]) / l]; };
// ---- joined over the nodes: the same street going on (a freeway's next piece, a ramp's), the straightest; one way into each
const byFrom = new Map();
for (const w of ways) (byFrom.get(w.from) ?? byFrom.set(w.from, []).get(w.from)).push(w);
const offers = [];
for (const w of ways) {
  const [ax, az] = head(w.pts, true);
  for (const v of byFrom.get(w.to) ?? []) {
    if (v.e === w.e) continue;
    if (w.kind <= 1 || v.kind <= 1 ? w.kind !== v.kind : !(w.e.name && w.e.name === v.e.name)) continue;
    const [bx, bz] = head(v.pts, false), c = ax * bx + az * bz;
    if (c > Math.cos((40 * Math.PI) / 180)) offers.push([c, w, v]);
  }
}
offers.sort((a, b) => b[0] - a[0]);
for (const [, w, v] of offers) if (!w.next && !v.prev) { w.next = v; v.prev = w; }

// ---- lanes: along the joined ways, the n-th from the kerb as long as each piece has it
/** the line of a lane: the edge's middle line moved aside (src/world/traffic/network.ts strip()), all of it */
const aside = (pts, off) => {
  const n = pts.length, seg = [], out = [];
  for (let i = 0; i < n - 1; i++) { const dx = pts[i + 1][0] - pts[i][0], dz = pts[i + 1][1] - pts[i][1], l = Math.hypot(dx, dz) || 1; seg.push([dz / l, -dx / l]); }
  for (let i = 0; i < n; i++) { const a = seg[Math.max(0, i - 1)], b = seg[Math.min(n - 2, i)], k = 1 / Math.max(0.5, 1 + a[0] * b[0] + a[1] * b[1]); out.push([pts[i][0] + (a[0] + b[0]) * k * off, pts[i][1] + (a[1] + b[1]) * k * off]); }
  return out;
};
const runs = [], seen = new Set();
const starts = [...ways.filter((w) => !w.prev), ...ways];             // then what is left: rings
for (const s of starts) {
  if (seen.has(s)) continue;
  const chain = [];
  for (let w = s; w && !seen.has(w); w = w.next) { seen.add(w); chain.push(w); }
  const most = Math.max(...chain.map((w) => w.lanes.length));
  for (let j = 0; j < most; j++) {
    let run = null;
    const end = () => { if (run && run.pts.length >= 2) runs.push(run); run = null; };
    for (const w of chain) {
      if (w.lanes.length <= j) { end(); continue; }
      // the lane's offset is to the right of the edge's own direction
      const off = w.d * w.lanes[j].offset, line = aside(w.pts, off);
      if (!run) run = { pts: [], level: [], kinds: [], speed: 0, len: 0, signal: null, line: false, name: w.e.name, seed: runs.length };
      for (const p of line) { const q = run.pts[run.pts.length - 1]; if (q && Math.hypot(p[0] - q[0], p[1] - q[1]) < 0.5) continue; run.pts.push(p); run.level.push(w.e.level); }
      let L = 0; for (let i = 1; i < line.length; i++) L += Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]);
      run.len += L; run.speed += L * w.e.speed * MPH * PACE[w.kind]; run.kinds.push([w.kind, L]); run.line ||= w.line; if (w.kind > 1) run.signal ??= w.signal;
    }
    end();
  }
}

// ---- every 9 m or so
const lanes = [];
for (const r of runs) {
  const cum = [0];
  for (let i = 1; i < r.pts.length; i++) cum.push(cum[i - 1] + Math.hypot(r.pts[i][0] - r.pts[i - 1][0], r.pts[i][1] - r.pts[i - 1][1]));
  const len = cum[cum.length - 1];
  if (len < 40) continue;
  const n = Math.max(1, Math.round(len / STEP)), step = len / n, pts = [];
  for (let k = 0, i = 0; k <= n; k++) {
    const s = Math.min(len, k * step);
    while (i < cum.length - 2 && cum[i + 1] < s) i++;
    const f = cum[i + 1] > cum[i] ? (s - cum[i]) / (cum[i + 1] - cum[i]) : 0;
    pts.push({ x: r.pts[i][0] + (r.pts[i + 1][0] - r.pts[i][0]) * f - ORIGIN[0], z: r.pts[i][1] + (r.pts[i + 1][1] - r.pts[i][1]) * f - ORIGIN[2], level: f < 0.5 ? r.level[i] : r.level[i + 1], y: NaN });
  }
  const weight = new Map(); for (const [k, l] of r.kinds) weight.set(k, (weight.get(k) ?? 0) + l);
  const kind = [...weight].sort((a, b) => b[1] - a[1])[0][0];
  const g = r.signal;
  lanes.push({ pts, step, len, kind, speed: r.speed / len, flow: kind === 6 && r.line ? 70 : FLOW[kind], signal: !!g, share: g?.share ?? 1, cycle: g?.cycle ?? 90, phase: g?.start ?? 0, seed: r.seed });
}

// ---- heights: the tiles' ground and decks, tile by tile
const tileOf = (x) => Math.floor((x + 128) / 256);
const byTile = new Map();
for (const l of lanes) for (const p of l.pts) { const key = `${tileOf(p.x)}_${tileOf(p.z)}`; (byTile.get(key) ?? byTile.set(key, []).get(key)).push(p); }
const pakOf = (key, what) => {
  for (const dir of [FINE_PARTS, PLAIN_PARTS]) {
    const pj = join(dir, `ground@${key}`, 'part.json');
    if (!existsSync(pj)) continue;
    const j = JSON.parse(readFileSync(pj, 'utf8'))[what];
    if (!j) return null;
    const f = join(dir, `ground@${key}`, j.file);
    return existsSync(f) ? readGroundPak(new Uint8Array(gunzipSync(readFileSync(f)))) : null;
  }
  return null;
};
/** the height of the cell under (x, z), or of the nearest one of a kind that `ok` likes within `R` cells */
const sample = (g, x, z, ok, R = 4) => {
  const u = Math.floor((x - g.x0) / g.cell), v = Math.floor((z - g.z0) / g.cell);
  for (let r = 0; r <= R; r++) for (let b = -r; b <= r; b++) for (let a = -r; a <= r; a++) {
    if (Math.max(Math.abs(a), Math.abs(b)) !== r) continue;
    const uu = u + a, vv = v + b; if (uu < 0 || vv < 0 || uu >= g.n || vv >= g.n) continue;
    const o = vv * g.n + uu, h = g.h[o]; if (ok(g.k[o]) && h === h) return h;
  }
  return NaN;
};
/** the heights within `R` cells of (x, z) of a kind that `ok` likes: the nearest one, the lowest and the highest where they differ by more than a metre */
const heights = (g, x, z, ok, R) => {
  const u = Math.floor((x - g.x0) / g.cell), v = Math.floor((z - g.z0) / g.cell);
  let near = Infinity, h0 = NaN, lo = Infinity, hi = -Infinity;
  for (let b = Math.max(0, v - R); b <= Math.min(g.n - 1, v + R); b++) for (let a = Math.max(0, u - R); a <= Math.min(g.n - 1, u + R); a++) {
    const o = b * g.n + a, h = g.h[o];
    if (!ok(g.k[o]) || h !== h) continue;
    const d = (a - u) * (a - u) + (b - v) * (b - v);
    if (d < near) { near = d; h0 = h; }
    lo = Math.min(lo, h); hi = Math.max(hi, h);
  }
  if (h0 !== h0) return [];
  const out = [[h0, 0]];
  for (const h of [lo, hi]) if (out.every(([k]) => Math.abs(k - h) > 1)) out.push([h, 0.3]);
  return out;
};
const grid = JSON.parse(readFileSync(join(R7, 'data/height.json'), 'utf8')), gridBin = readFileSync(join(R7, 'data/height.bin'));
const coarse = (x, z) => {
  const { x0, z0, step, nx, nz, base, scale } = grid, i = Math.max(0, Math.min(nx - 1, Math.round((x + ORIGIN[0] - x0) / step))), k = Math.max(0, Math.min(nz - 1, Math.round((z + ORIGIN[2] - z0) / step)));
  return base + gridBin.readUInt16LE((k * nx + i) * 2) * scale;
};
// each point's candidates [height, what it costs to take it]: on a deck the upper and the lower deck (where two cross, deck.pak has the upper one),
// within 3 m (the drawn deck can be narrower than the lanes), else the ground; on the ground what is drawn there and the 2 m grid (under a bridge the drawn
// ground can be the bridge)
const ROAD = (k) => k === 1 || k === 0, ANY = (k) => k !== 255, map = new Set();
for (const [key, list] of byTile) {
  const ground = pakOf(key, 'ground'), up = list.some((p) => p.level > 0), deck = up ? pakOf(key, 'deck') : null, deck2 = up ? pakOf(key, 'deck2') : null;
  if (!ground) continue;
  map.add(key);
  for (const p of list) {
    const c = (p.c = []), put = (h, cost, what) => { if (h === h) c.push([h, cost, what]); };
    if (p.level > 0) for (const [g, what] of [[deck, 2], [deck2, 3]]) if (g) for (const [h, cost] of heights(g, p.x, p.z, ANY, 12)) put(h, cost, what);
    const up = c.length > 0;
    put(sample(ground, p.x, p.z, ROAD), up ? 2 : 0, 0); put(coarse(p.x, p.z), up ? 2.5 : 0.5, 1);
  }
}
// along each lane the candidates that keep it smoothest (steps steeper than 1 in 8 cost what they climb beyond that)
let picked = [0, 0, 0, 0], between = 0, fromGrid = 0;
for (const l of lanes) {
  const P = l.pts, idx = P.map((p, i) => (p.c?.length ? i : -1)).filter((i) => i >= 0);
  if (!idx.length) { for (const p of P) { p.y = coarse(p.x, p.z); fromGrid++; } continue; }
  let cost = P[idx[0]].c.map(([, c]) => c), back = [];
  for (let n = 1; n < idx.length; n++) {
    const A = P[idx[n - 1]].c, B = P[idx[n]].c, free = 0.125 * l.step * (idx[n] - idx[n - 1]), next = [], from = [];
    for (const [h, c] of B) {
      let best = Infinity, k = 0;
      for (let j = 0; j < A.length; j++) { const t = cost[j] + Math.max(0, Math.abs(h - A[j][0]) - free); if (t < best) { best = t; k = j; } }
      next.push(best + c); from.push(k);
    }
    cost = next; back.push(from);
  }
  let k = cost.indexOf(Math.min(...cost));
  for (let n = idx.length - 1; n >= 0; n--) { const p = P[idx[n]]; p.y = p.c[k][0]; picked[p.c[k][2]]++; if (n) k = back[n - 1][k]; }
  // between the known ones; the ends as the nearest known
  for (let i = 0; i < P.length; i++) {
    if (P[i].y === P[i].y) continue;
    let a = -1, b = -1; for (const k of idx) { if (k < i) a = k; else { b = k; break; } }
    P[i].y = a >= 0 && b >= 0 ? P[a].y + ((P[b].y - P[a].y) * (i - a)) / (b - a) : P[a >= 0 ? a : b].y; between++;
  }
  // a cell under a sign or a car's roof isn't the road: no point higher or lower than both its neighbours by more than a metre
  for (let i = 1; i < P.length - 1; i++) { const lo = Math.min(P[i - 1].y, P[i + 1].y), hi = Math.max(P[i - 1].y, P[i + 1].y); if (P[i].y > hi + 1 || P[i].y < lo - 1) P[i].y = (P[i - 1].y + P[i + 1].y) / 2; }
}
// only within the map: lanes cut where they leave its tiles
const inMap = (p) => map.has(`${tileOf(p.x)}_${tileOf(p.z)}`);
for (let i = lanes.length - 1; i >= 0; i--) {
  const l = lanes[i];
  if (l.pts.every(inMap)) continue;
  const parts = [];
  let run = [];
  for (const p of [...l.pts, null]) { if (p && inMap(p)) run.push(p); else { if (run.length >= 5) parts.push(run); run = []; } }
  lanes.splice(i, 1, ...parts.map((pts) => ({ ...l, pts, len: (pts.length - 1) * l.step })));
}
// ---- the file
let points = 0; for (const l of lanes) points += l.pts.length;
const buf = Buffer.alloc(16 + lanes.length * 28 + (points - lanes.length) * 3);
buf.write('SFS1', 0, 'latin1'); buf.writeUInt32LE(lanes.length, 4); buf.writeUInt32LE(points, 8);
let o = 16, q = 16 + lanes.length * 28, bad = 0, cars = 0;
for (const l of lanes) {
  const P = l.pts, f = P[0];
  buf.writeFloatLE(f.x, o); buf.writeFloatLE(f.z, o + 4); buf.writeFloatLE(f.y, o + 8); buf.writeFloatLE(l.step, o + 12); buf.writeUInt16LE(P.length, o + 16);
  buf.writeUInt8(Math.min(255, Math.round(l.speed * 4)), o + 18); buf.writeUInt8(l.signal ? Math.min(254, Math.round(l.share * 255)) : 255, o + 19); buf.writeUInt16LE(l.flow, o + 20);
  buf.writeUInt8(Math.min(255, Math.round(l.cycle)), o + 22); buf.writeUInt8(Math.floor(((l.phase / l.cycle) % 1) * 256) & 255, o + 23); buf.writeUInt8(l.kind, o + 24);
  o += 28;
  // from the one before as the file rounds it, so that nothing adds up
  let qx = 0, qz = 0, qy = 0;
  for (let i = 1; i < P.length; i++) {
    const nx = Math.round((P[i].x - f.x) * 8), nz = Math.round((P[i].z - f.z) * 8), ny = Math.round((P[i].y - f.y) * 20);
    const dx = nx - qx, dz = nz - qz, dy = Math.max(-127, Math.min(127, ny - qy));
    if (Math.abs(dx) > 127 || Math.abs(dz) > 127 || dy !== ny - qy) bad++;
    buf.writeInt8(Math.max(-127, Math.min(127, dx)), q); buf.writeInt8(Math.max(-127, Math.min(127, dz)), q + 1); buf.writeInt8(dy, q + 2); q += 3;
    qx += Math.max(-127, Math.min(127, dx)); qz += Math.max(-127, Math.min(127, dz)); qy += dy;
  }
  cars += (l.len * l.flow) / (3600 * Math.max(1, l.speed));
}
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(`${OUT}.new`, buf); renameSync(`${OUT}.new`, OUT);
const packed = gzipSync(buf, { level: 9 }).length, km = new Array(7).fill(0);
for (const l of lanes) km[l.kind] += l.len / 1000;
console.log(`streams: ${lanes.length} lanes, ${points} points, ${km.reduce((a, b) => a + b, 0).toFixed(0)} lane-km (${['freeway', 'ramp', 'trunk', 'primary', 'secondary', 'tertiary', 'small'].map((n, k) => `${n} ${km[k].toFixed(0)}`).join(', ')}), ` +
  `${lanes.filter((l) => l.signal).length} with signals; heights: ${picked.join(' / ')} ground / grid / deck / lower deck, ${between} between, ${fromGrid} grid alone, ${map.size} tiles; ${bad} steps too long; ` +
  `about ${Math.round(cars)} cars at a time; ${(buf.length / 1e3).toFixed(0)} kB, ${(packed / 1e3).toFixed(0)} kB packed; ${((performance.now() - t0) / 1000).toFixed(1)} s -> ${OUT}`);
