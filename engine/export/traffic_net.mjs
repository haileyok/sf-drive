/**
 * The lanes and turns of the whole map, for part traffic (engine/export/traffic.mjs): the game's network (src/world/traffic/network.ts) built once over
 * round7's roadgraph, the same in every run, so that a path has the same number whichever tile asks. Each path belongs to the tile of its junction (a lane
 * to the one it runs into, a turn to the one it crosses): all that meets at a junction comes in one file.
 */
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { Network, at } from '../../src/world/traffic/network.ts';

export const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
/** The tile of a point, world metres (CONTRACT.md "The whole map"). */
export const tileOf = (x, z) => [Math.floor((x - 830 + 128) / 256), Math.floor((z - 2135 + 128) / 256)];
export const tileKey = (i, j) => `${i}_${j}`;

/** WGS84 to UTM zone 10 north (Krueger's series, millimetres), then the frame of pipeline/common.py ll_to_xz: world x east, z north. */
export function lonLatToWorld(lon, lat) {
  const a = 6378137, f = 1 / 298.257223563, n = f / (2 - f), k0 = 0.9996, e = (2 * Math.sqrt(n)) / (1 + n);
  const A = (a / (1 + n)) * (1 + (n * n) / 4 + (n ** 4) / 64), al = [n / 2 - (2 * n * n) / 3 + (5 * n ** 3) / 16, (13 * n * n) / 48 - (3 * n ** 3) / 5, (61 * n ** 3) / 240];
  const phi = (lat * Math.PI) / 180, dl = ((lon + 123) * Math.PI) / 180, s = Math.sin(phi);
  const t = Math.sinh(Math.atanh(s) - e * Math.atanh(e * s)), xi = Math.atan2(t, Math.cos(dl)), eta = Math.atanh(Math.sin(dl) / Math.sqrt(1 + t * t));
  let E = eta, N = xi;
  for (let j = 1; j <= 3; j++) { E += al[j - 1] * Math.cos(2 * j * xi) * Math.sinh(2 * j * eta); N += al[j - 1] * Math.sin(2 * j * xi) * Math.cosh(2 * j * eta); }
  return [500000 + k0 * A * E - 551424.0, k0 * A * N - 4181376.0];
}

/**
 * The streets in the tunnels run where the tunnels were built (tunnels.py, tunnels.json: from front to front), not where the map's line has them, and their lanes keep clear of the walls:
 * edge -> [which bore (all: the middle between them), whether it goes the other way, its lanes' offsets to the right]. Broadway is one street in the map and two bores in the city: its lanes
 * part before the fronts, for which the street's own lanes end APART metres earlier.
 */
const LAID = { 5760: ['stockton', 0, false, [-2.6, 1.6, 4.5]], 1481: ['geary', 0, false, [-1.45, 1.45]], 1482: ['geary', 1, true, [-1.45, 1.45]], 1227: ['broadway', 'all', true, [-5.3, 5.3]] };
const APART = { 1763: [18, 0], 3228: [0, 18] };
function layTunnels(graph) {
  const ways = JSON.parse(readFileSync(new URL('./tunnels.json', import.meta.url), 'utf8'));
  for (const e of graph.edges) {
    if (APART[e.id]) e.trim = e.trim.map((t, k) => Math.max(t, APART[e.id][k]));
    const l = LAID[e.id]; if (!l) continue;
    const bores = ways.filter((w) => w.name === l[0]).map((w) => w.line.map(([x, z]) => [x, z]));
    const line = l[1] === 'all' ? [0, 1].map((k) => { const E = bores.map((b) => b[k ? b.length - 1 : 0]); return [(E[0][0] + E[1][0]) / 2, (E[0][1] + E[1][1]) / 2]; }) : bores[l[1]]; if (l[2]) line.reverse();
    if (e.lanes.length !== l[3].length) throw new Error(`${e.name}: ${e.lanes.length} lanes in the graph`);
    e.points = line; e.lanes.forEach((q, k) => { q.offset = l[3][k]; });
  }
}

/** Everything a run needs: the network, signal plans by group, bus stops, and where each path lives. */
export function loadNetwork() {
  const graph = JSON.parse(readFileSync(join(R7, 'data/roadgraph.json'), 'utf8')); layTunnels(graph);
  const sig = JSON.parse(readFileSync(join(R7, 'data/signals.json'), 'utf8'));
  const laid = existsSync(join(R7, 'data/turns.json')) ? JSON.parse(readFileSync(join(R7, 'data/turns.json'), 'utf8')) : {};
  const halts = existsSync(join(R7, 'data/halts.json')) ? JSON.parse(readFileSync(join(R7, 'data/halts.json'), 'utf8')) : {};
  const plans = sig.intersections ?? sig.plans ?? [];
  const net = new Network(graph, plans.flatMap((p) => p.approaches ?? []), laid, false, { freeways: true });
  /** group -> its plan and the phases in which it has green */
  const groupPlan = new Map();
  for (const p of plans) p.phases.forEach((ph, i) => { for (const a of ph.approaches) { const id = String(a); (groupPlan.get(id) ?? groupPlan.set(id, { plan: p, phases: [] }).get(id)).phases.push(i); } });
  // where each junction is: the mean of the ends of the lanes that run into it (of the turns across it where none does)
  const sum = new Map();
  const put = (j, x, z) => { const s = sum.get(j) ?? sum.set(j, [0, 0, 0]).get(j); s[0] += x; s[1] += z; s[2]++; };
  for (const p of net.lanes) { const n = p.pts.length; put(p.junction, p.pts[n - 2], p.pts[n - 1]); }
  for (const p of net.paths) if (p.turn && !sum.has(p.junction)) { const k = (p.pts.length >> 2) << 1; put(p.junction, p.pts[k], p.pts[k + 1]); }
  const home = new Map();
  for (const [j, s] of sum) home.set(j, tileKey(...tileOf(s[0] / s[2], s[1] / s[2])));
  /** tile key -> its paths, in the order of their numbers */
  const byTile = new Map();
  for (const p of net.paths) { const k = home.get(p.junction); (byTile.get(k) ?? byTile.set(k, []).get(k)).push(p); }
  return { graph, net, plans, groupPlan, halts, home, byTile, at };
}

/**
 * The city as people on bicycles ride it (as the game had it, src/world/traffic/riders.ts bikeways): every street on the ground, with their own lane where one
 * is painted (moved in from a kerb or parked cars that reach into it), else a strip along the right edge between those who drive and those who park, out of
 * reach of the parked cars' doors. Painted lanes count as busy streets (riders come there seven times as often), the strips as quiet ones.
 */
export function bikeways(g) {
  const edges = [], OFF = new Set(['busway', 'service', 'motorway', 'motorway_link', 'trunk_link']);
  for (const e of g.edges) {
    if (e.level !== 0) continue;
    const lanes = [];
    let own = false;
    for (const dir of [1, -1]) {
      const last = (kind) => e.lanes.filter((l) => l.dir === dir && l.kind === kind).sort((a, b) => dir * (b.offset - a.offset))[0];
      const bike = last('bike'), drive = last('drive'), room = e.clear?.[dir > 0 ? 0 : 1] ?? 99;
      if (bike) {
        const at = bike.offset * dir, over = at - (room - 0.6);
        lanes.push({ ...bike, offset: over > 0 && over < 1.3 ? dir * (room - 0.6) : bike.offset, kind: 'drive' }); own = true;
      } else if (drive) {
        const mid = drive.offset * dir, out = mid + (last('parking') ? Math.max(1.45, drive.width / 2 - 0.1) : drive.width / 2 - 0.6);
        lanes.push({ dir, offset: dir * Math.max(mid, Math.min(out, room - 0.6)), width: 1.2, kind: 'drive' });
      }
    }
    if (lanes.length) edges.push({ ...e, lanes, speed: 13, cls: OFF.has(e.cls) ? e.cls : own ? 'trunk' : 'living_street' });
  }
  return edges;
}

/**
 * Their network, as loadNetwork's for the cars (paths numbered by themselves, each in the tile of its junction): the same signals and stop signs. A left turn
 * across the cars only where the street ends (no way straight on), and no turning back where there is another way.
 */
export function riderNetwork(N) {
  const edges = bikeways(N.graph);
  const net = new Network({ nodes: N.graph.nodes, edges }, N.plans.flatMap((p) => p.approaches ?? []), {}, false);
  for (const p of net.lanes) {
    const l = p.lane, on = l.turns.some((t) => t.turn.way === 'straight');
    const free = l.turns.filter((t) => (t.turn.way !== 'left' || !on) && t.turn.way !== 'back');
    if (free.length) l.turns = free;
  }
  const sum = new Map();
  const put = (j, x, z) => { const s = sum.get(j) ?? sum.set(j, [0, 0, 0]).get(j); s[0] += x; s[1] += z; s[2]++; };
  for (const p of net.lanes) { const n = p.pts.length; put(p.junction, p.pts[n - 2], p.pts[n - 1]); }
  for (const p of net.paths) if (p.turn && !sum.has(p.junction)) { const k = (p.pts.length >> 2) << 1; put(p.junction, p.pts[k], p.pts[k + 1]); }
  const home = new Map();
  for (const [j, s] of sum) home.set(j, tileKey(...tileOf(s[0] / s[2], s[1] / s[2])));
  const byTile = new Map();
  for (const p of net.paths) { const k = home.get(p.junction); (byTile.get(k) ?? byTile.set(k, []).get(k)).push(p); }
  return { graph: N.graph, net, plans: N.plans, groupPlan: N.groupPlan, halts: {}, home, byTile, at };
}
/** For junctionFix: every turn of the riders' network swept by a bicycle, not a car. */
export const bikeLine = (R) => ({ kind: 'bike', pairs: R.net.paths.filter((p) => p.turn).flatMap((p) => [0, p.id]) });

/** Muni's routes (raw/sfgov/muni_routes.geojson), each way of each line, as the turns its vehicles take; the light rail runs underground or on its own
 *  rails off the streets here and is left out. */
export function transitLines(N, raw = join(homedir(), 'scratch-ref/sf-drive/raw/sfgov')) {
  const routes = [], g = JSON.parse(readFileSync(join(raw, 'muni_routes.geojson'), 'utf8')), skip = /^(J|K|L|M|N|T|S)$/;
  for (const f of g.features) {
    const name = String(f.properties.route_name), way = f.properties.direction ?? '';
    if (skip.test(name)) continue;
    const kind = name === 'F' ? 'streetcar' : /^(C|PH|PM)$/.test(name) ? 'cable' : 'bus';
    const line = f.geometry.coordinates.flat().flatMap(([lo, la]) => lonLatToWorld(lo, la));
    const m = routeTurns(N, line, kind !== 'bus');
    if (!m.pairs.length) continue;
    routes.push({ name: `${name} ${way}`.trim(), kind, pairs: m.pairs, spawn: m.spawn });
  }
  return routes;
}

/** Classes of road that no transit line here drives on (the freeways and their ramps). */
const OFF_LINES = new Set(['motorway', 'motorway_link', 'trunk_link']);
/** The levels a path runs on: a lane its road's, a turn those of the lanes it joins. Paths of different levels never meet (a freeway's deck over a street). */
export const levels = (p) => (p.lane ? [p.lane.edge.level] : [p.turn.from.lane.edge.level, p.turn.to.lane.edge.level]);
const sameLevel = (a, b) => { const A = levels(a), B = levels(b); return A.some((l) => B.includes(l)); };

/** Half its length, half its width (without the mirrors, which pass over each other), half the distance of its axles: a car, and the long ones of the transit lines. */
const SIZE = { car: [2.45, 0.95, 1.4], van: [3, 1.05, 1.85], bus: [6.2, 1.28, 3.5], streetcar: [7.3, 1.36, 4.6], cable: [4.7, 1.27, 2.6], bike: [0.9, 0.35, 0.55] };

/**
 * Where cars of the network would touch although its junctions say nothing, and what to do about it; the same whichever tile asks (all from the geometry).
 * A car on a turn is drawn along more than the turn: moved aside over the end of the lane before it and the start of the one after (`lead`, `trail`); round
 * a corner its body swings out beyond that line (more so a bus's or a streetcar's, on their lines); and a lane that runs through a junction of its own
 * (Market with its side streets) is crossed by turns that aren't of its junction. So, by what a car sweeps:
 * - `stop(lane)`: the stop line, pulled back to before the first place in the end of the lane where a car waiting there (moved aside as it will be)
 *   would touch a car on a turn from elsewhere;
 * - `box(lane)`: the metres at its start where such a turn sweeps (nobody may stand there; a car comes in only with room behind them);
 * - `clear(turn)`: the metres after its end until a car of it is back in its lane and out of the box (until then the turn stays taken);
 * - `conflicts(turn)`: the turns whose cars would touch its cars, whatever junction they belong to, each with the metres along that turn past which a car
 *   on it is out of the way (`[turn, meet, ...]`): what one car takes is the end of its lane from the stop line, its turn as drawn, its body round the
 *   corner, and the box beyond. Two turns from one lane touch only where they cross or come together again.
 * `lines`: the transit lines (transitLines), whose turns are swept by their long vehicles. `DEBUG(lane, s, turn, 'line' | 'body', moved)`, for tests: called
 * for each place where a turn crosses a lane (`moved`: where a car waits moved aside before its own turn).
 */
export function junctionFix(N, lines = [], DEBUG = null) {
  const { net } = N, R = 2.2, R2 = 2.3, END = 30, START = 20, CELL = 16, CLEAR = SIZE.car[1] + 0.15, q = { x: 0, z: 0, dx: 0, dz: 0 };
  const W = new Map(), BB = new Map(), grid = new Map(), key = (a, b) => a * 100003 + b;
  const bbox = (w, pad) => { let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9; for (let i = 0; i < w.length; i += 2) { if (w[i] < x0) x0 = w[i]; if (w[i] > x1) x1 = w[i]; if (w[i + 1] < z0) z0 = w[i + 1]; if (w[i + 1] > z1) z1 = w[i + 1]; } return [x0 - pad, z0 - pad, x1 + pad, z1 + pad]; };
  const grow = (b, c) => { b[0] = Math.min(b[0], c[0]); b[1] = Math.min(b[1], c[1]); b[2] = Math.max(b[2], c[2]); b[3] = Math.max(b[3], c[3]); return b; };
  const byId = new Map(net.paths.map((p) => [p.id, p])), size = new Map();
  for (const l of lines) { const z = SIZE[l.kind] ?? SIZE.car; for (let i = 1; i < l.pairs.length; i += 2) { const t = byId.get(l.pairs[i]), o = size.get(t); if (t && (!o || o[0] < z[0])) size.set(t, z); } }
  // the line each turn's cars sweep, with what part of the turn each point is: -1 before it, its metres along it, or its length after it
  const along = new Map();
  for (const t of net.paths) if (t.turn) {
    const { from, to, lead, trail, skip } = t.turn, all = [], s = [];
    if (lead) for (let k = lead.length - 1; k > 0; k--) { at(from, Math.max(0, from.len - k), q); all.push(q.x + q.dz * lead[k], q.z - q.dx * lead[k]); s.push(-1); }
    let c = 0;
    for (let i = 0; i < t.pts.length; i += 2) { if (i) c += Math.hypot(t.pts[i] - t.pts[i - 2], t.pts[i + 1] - t.pts[i - 1]); all.push(t.pts[i], t.pts[i + 1]); s.push(c); }
    if (trail) for (let k = Math.floor(skip) + 1; k < trail.length; k++) { at(to, Math.min(to.len, k), q); all.push(q.x + q.dz * trail[k], q.z - q.dx * trail[k]); s.push(t.len); }
    const w = Float64Array.from(all);
    W.set(t, w); BB.set(t, bbox(w, 0)); along.set(t, s);
  }
  // Round a corner a car's body swings out beyond the line its middle follows: there, the bodies themselves (its axles on the way), as [x, z, hx, hz, s]
  // every half metre (s: what it is along the turn, as above), for the turns along which a car turns by more than 30 degrees (the transit lines' by 14)
  const bodies = new Map();
  for (const t of net.paths) if (t.turn) {
    const { from, to } = t.turn, w = W.get(t), sw = along.get(t), line = [], ls = [], [HL, , HA] = size.get(t) ?? SIZE.car, X = Math.ceil(HL + HA) + 1;
    const lead = t.turn.lead ? t.turn.lead.length - 1 : 0, trail = t.turn.trail ? t.turn.trail.length - 1 : t.turn.skip;   // where the line of the turn begins and ends on its lanes
    for (let k = X; k > 0; k -= 1) { at(from, Math.max(0, from.len - lead - k), q); line.push(q.x, q.z); ls.push(-1); }
    for (let i = 0; i < w.length; i += 2) { line.push(w[i], w[i + 1]); ls.push(sw[i >> 1]); }
    for (let k = 1; k <= X; k++) { at(to, Math.min(to.len, trail + k), q); line.push(q.x, q.z); ls.push(t.len); }
    const c = [0];
    for (let i = 2; i < line.length; i += 2) c.push(c[c.length - 1] + Math.hypot(line[i] - line[i - 2], line[i + 1] - line[i - 1]));
    let i = 0;
    const pos = (u, out) => { u = Math.max(0, Math.min(c[c.length - 1], u)); i = 0; while (i < c.length - 2 && c[i + 1] < u) i++; const f = c[i + 1] > c[i] ? (u - c[i]) / (c[i + 1] - c[i]) : 0; out[0] = line[i * 2] + (line[i * 2 + 2] - line[i * 2]) * f; out[1] = line[i * 2 + 1] + (line[i * 2 + 3] - line[i * 2 + 1]) * f; };
    const f0 = [0, 0], r0 = [0, 0], list = [], first = c[X], last = c[c.length - 1 - X];
    for (let u = first - HL; u <= last + HL; u += 0.5) {
      pos(u, f0);
      const mark = ls[Math.min(i + (c[i + 1] - u < u - c[i] ? 1 : 0), ls.length - 1)];
      pos(u + HA, f0); pos(u - HA, r0);
      const hx = f0[0] - r0[0], hz = f0[1] - r0[1], l = Math.hypot(hx, hz);
      if (l < 0.3) continue;
      list.push((f0[0] + r0[0]) / 2, (f0[1] + r0[1]) / 2, hx / l, hz / l, mark);
    }
    if (!list.length) continue;
    let turned = 1;   // the least cosine between two of its headings, the first or the last and any
    for (let k = 0; k < list.length; k += 5) turned = Math.min(turned, list[k + 2] * list[2] + list[k + 3] * list[3], list[k + 2] * list[list.length - 3] + list[k + 3] * list[list.length - 2]);
    if (turned > (size.has(t) ? 0.97 : 0.87)) continue;
    bodies.set(t, list);
    const b = BB.get(t);
    for (let k = 0; k < list.length; k += 5) grow(b, [list[k] - HL, list[k + 1] - HL, list[k] + HL, list[k + 1] + HL]);
  }
  // filed by all that its cars may take up (the end of the lane before it, the start of the one after, the bodies), so that either of two turns that touch
  // finds the other
  for (const t of net.paths) if (t.turn) {
    const { from, to } = t.turn, more = [];
    for (let k = Math.max(0, from.len - END); k <= from.len; k += 2) { at(from, k, q); more.push(q.x, q.z); }
    for (let k = 0; k <= Math.min(START, to.len); k += 2) { at(to, k, q); more.push(q.x, q.z); }
    const b = grow([...BB.get(t)], bbox(more, 0));
    for (let a = Math.floor((b[0] - R2) / CELL); a <= Math.floor((b[2] + R2) / CELL); a++) for (let k = Math.floor((b[1] - R2) / CELL); k <= Math.floor((b[3] + R2) / CELL); k++) { const g = grid.get(key(a, k)); if (g) g.push(t); else grid.set(key(a, k), [t]); }
  }
  /** how near a point comes to one of the bodies of turn t: the s of the first within r, or null */
  const inBodies = (x, z, t, r) => {
    const list = bodies.get(t);
    if (!list) return null;
    const [HL, HW] = size.get(t) ?? SIZE.car;
    for (let i = 0; i < list.length; i += 5) {
      const ex = x - list[i], ez = z - list[i + 1], a = Math.abs(ex * list[i + 2] + ez * list[i + 3]) - HL, b = Math.abs(ex * list[i + 3] - ez * list[i + 2]) - HW;
      if ((a > 0 ? a * a : 0) + (b > 0 ? b * b : 0) < r * r) return list[i + 4];
    }
    return null;
  };
  const around = (b) => {
    const out = new Set();
    for (let a = Math.floor(b[0] / CELL); a <= Math.floor(b[2] / CELL); a++) for (let k = Math.floor(b[1] / CELL); k <= Math.floor(b[3] / CELL); k++) for (const t of grid.get(key(a, k)) ?? []) out.add(t);
    return [...out].sort((u, v) => u.id - v.id);
  };
  /** squared distance of a point to a line */
  const d2 = (x, z, P) => {
    if (P.length === 2) return (x - P[0]) ** 2 + (z - P[1]) ** 2;
    let best = 1e18;
    for (let i = 0; i + 3 < P.length; i += 2) {
      const ax = P[i], az = P[i + 1], ex = P[i + 2] - ax, ez = P[i + 3] - az, l = ex * ex + ez * ez, u = l > 0 ? Math.max(0, Math.min(1, ((x - ax) * ex + (z - az) * ez) / l)) : 0;
      const dx = x - ax - ex * u, dz = z - az - ez * u, d = dx * dx + dz * dz;
      if (d < best) best = d;
    }
    return best;
  };
  const inBox = (x, z, b, r) => x > b[0] - r && x < b[2] + r && z > b[1] - r && z < b[3] + r;
  const sweeps = (x, z, t, r) => inBox(x, z, BB.get(t), r) && (d2(x, z, W.get(t)) < r * r || inBodies(x, z, t, r - CLEAR) !== null);
  const others = (L, t) => t.turn.from !== L && t.turn.to !== L;

  const lanes = new Map();
  /** stop line, box, and how many places further up a turn crosses it (left alone) */
  const laneX = (L) => {
    let r = lanes.get(L);
    if (r) return r;
    // where a car on it is: its middle line every half metre, and before each of its turns, moved aside as it will be there
    const len = L.len, pts = [];
    for (let s = 0; s <= len + 0.01; s += 0.5) { at(L, Math.min(s, len), q); pts.push(s, q.x, q.z); }
    for (const t of L.lane.turns) { const lead = t.turn.lead; if (lead) for (let k = 1; k < lead.length; k++) { at(L, Math.max(0, len - k), q); pts.push(len - k, q.x + q.dz * lead[k], q.z - q.dx * lead[k]); } }
    const lb = bbox(pts.filter((_, i) => i % 3), R);
    const cand = around(lb).filter((t) => others(L, t) && sameLevel(L, t));
    // the places where turns cross, as stretches: those in the end of the lane pull its stop line back, those at its start make its box
    const hits = new Set();
    for (let i = 0; i < pts.length; i += 3) {
      const s = pts[i], x = pts[i + 1], z = pts[i + 2], k = Math.round(s * 2);
      if (hits.has(k) && !DEBUG) continue;
      for (const t of cand) if (sweeps(x, z, t, R)) { hits.add(k); if (DEBUG) DEBUG(L, s, t, d2(x, z, W.get(t)) < R * R ? 'line' : 'body', i >= (Math.floor(len / 0.5 + 0.01) + 1) * 3); break; }
    }
    const runs = [];
    for (const k of [...hits].sort((a, b) => a - b)) { const s = k / 2, r = runs[runs.length - 1]; if (r && s - r[1] <= 1.01) r[1] = s; else runs.push([s, s]); }
    let first = Infinity, last = -1, middle = 0;
    for (const [a, b] of runs) {
      const mid = (a + b) / 2;
      if (mid >= Math.max(len / 2, len - END)) first = Math.min(first, a);
      else if (mid < Math.min(len / 2, START)) last = Math.max(last, b);
      else middle++;
    }
    const data = L.lane.stop;
    const stop = first < Infinity ? Math.max(Math.min(data, first - 0.5), Math.min(data, 3)) : data;
    r = { stop, box: last >= 0 ? last + 0.5 : 0, middle, pulled: data - stop };
    lanes.set(L, r);
    return r;
  };
  /** the lines a car of the turn takes up: the end of its lane from the stop line, the turn as drawn, the box beyond; with what each point is along the turn */
  const regions = new Map();
  const region = (t) => {
    let r = regions.get(t);
    if (r) return r;
    const { from, to } = t.turn, lines = [W.get(t)], ss = [along.get(t)];
    const a = laneX(from).stop, b = laneX(to).box, seg = (L, s0, s1, mark) => { const w = [], m = []; for (let s = s0; ; s = Math.min(s1, s + 1)) { at(L, s, q); w.push(q.x, q.z); m.push(mark); if (s >= s1) break; } lines.push(Float64Array.from(w)); ss.push(m); };
    if (a < from.len - 0.05) seg(from, a, from.len, -1);
    if (b > 0) seg(to, 0, Math.min(b, to.len), t.len);
    r = { t, lines, ss, box: grow(bbox(lines.flatMap((l) => Array.from(l)), 0), BB.get(t)) };
    regions.set(t, r);
    return r;
  };
  /** the cars of two turns touch: a line of one near a line of the other, or a body of the other */
  const touch = (A, B) => {
    if (A.box[0] > B.box[2] + R2 || B.box[0] > A.box[2] + R2 || A.box[1] > B.box[3] + R2 || B.box[1] > A.box[3] + R2) return false;
    for (const [X, Y] of [[A, B], [B, A]]) for (const P of X.lines) for (let i = 0; i < P.length; i += 2) {
      if (!inBox(P[i], P[i + 1], Y.box, R2)) continue;
      for (const Q of Y.lines) if (d2(P[i], P[i + 1], Q) < R2 * R2) return true;
      if (inBodies(P[i], P[i + 1], Y.t, CLEAR) !== null) return true;
    }
    return false;
  };
  /** the signed distance of each point of A from the line B, where B is near; two turns from one lane cross if A is on both sides of B */
  const crosses = (A, B) => {
    let left = 0, right = 0;
    for (let i = 4; i < A.length; i += 2) {
      let best = 9, side = 0;
      for (let k = 0; k + 3 < B.length; k += 2) {
        const ax = B[k], az = B[k + 1], ex = B[k + 2] - ax, ez = B[k + 3] - az, l = ex * ex + ez * ez;
        if (l <= 0) continue;
        const u = ((A[i] - ax) * ex + (A[i + 1] - az) * ez) / l;
        if (u < 0 || u > 1) continue;
        const d = ((A[i] - ax) * ez - (A[i + 1] - az) * ex) / Math.sqrt(l);
        if (Math.abs(d) < best) { best = Math.abs(d); side = d; }
      }
      if (side > 0.3) left++; else if (side < -0.3) right++;
    }
    return left > 0 && right > 0;
  };
  /** two turns from one lane: apart (clearly) somewhere, then together again */
  const again = (A, B) => {
    let apart = false;
    for (let i = 0; i < A.length; i += 2) { const d = d2(A[i], A[i + 1], B); if (!apart) { if (d > (R2 + 0.7) ** 2) apart = true; } else if (d < R2 * R2) return true; }
    return false;
  };
  /** metres along `o` past which a car on it is out of the way of a car on `t` */
  const meet = (o, t) => {
    const A = region(o), B = region(t), ob = bodies.get(o);
    let m = 0;
    A.lines.forEach((P, k) => {
      const s = A.ss[k];
      for (let i = 0; i < P.length; i += 2) {
        if (s[i >> 1] <= m || !inBox(P[i], P[i + 1], B.box, R2)) continue;
        if (B.lines.some((Q) => d2(P[i], P[i + 1], Q) < R2 * R2) || inBodies(P[i], P[i + 1], t, CLEAR) !== null) m = s[i >> 1];
      }
    });
    // and where a body of `o` reaches the lines of `t`
    if (ob) {
      const [HL, HW] = size.get(o) ?? SIZE.car;
      for (let i = 0; i < ob.length; i += 5) {
        if (ob[i + 4] <= m) continue;
        const near = B.lines.some((Q) => { for (let k = 0; k < Q.length; k += 2) { const ex = Q[k] - ob[i], ez = Q[k + 1] - ob[i + 1], a = Math.abs(ex * ob[i + 2] + ez * ob[i + 3]) - HL, b = Math.abs(ex * ob[i + 3] - ez * ob[i + 2]) - HW; if ((a > 0 ? a * a : 0) + (b > 0 ? b * b : 0) < CLEAR * CLEAR) return true; } return false; });
        if (near) m = ob[i + 4];
      }
    }
    return Math.max(0, Math.min(o.len, m));
  };
  const conf = new Map();
  const conflicts = (t) => {
    let r = conf.get(t);
    if (r) return r;
    const A = region(t), own = new Set(net.conflicts(t)), out = [];
    for (const o of around([A.box[0] - R2, A.box[1] - R2, A.box[2] + R2, A.box[3] + R2])) {
      if (o === t || (!own.has(o) && !sameLevel(t, o))) continue;
      const a = t.turn, b = o.turn;
      let hit = own.has(o) || a.to === b.to;
      if (!hit && a.from === b.from) hit = again(t.pts, o.pts) || again(o.pts, t.pts) || crosses(t.pts, o.pts) || crosses(o.pts, t.pts);
      else if (!hit && a.to !== b.from && b.to !== a.from) hit = touch(A, region(o));
      if (hit) out.push(o);
    }
    for (const o of own) if (!out.includes(o)) out.push(o);
    out.sort((u, v) => u.id - v.id);
    r = out.map((o) => [o, meet(o, t)]);
    conf.set(t, r);
    return r;
  };
  const clear = (t) => {
    const { trail, skip, to } = t.turn;
    let k = 0;
    if (trail) for (let i = trail.length - 1; i >= 0; i--) if (Math.abs(trail[i]) >= 0.5) { k = i + 1; break; }
    return Math.max(0, laneX(to).box - skip, k - skip);
  };
  return { stop: (L) => laneX(L).stop, box: (L) => laneX(L).box, lane: laneX, clear, conflicts };
}

/**
 * The way a transit line goes through the network: for each lane that lies on its route (world x, z; within 14 m of it, the same way along it), the turn
 * to take at its end, into the next such lane that keeps closest to the route. A vehicle of the line on one of these lanes follows them; elsewhere (where
 * the route leaves the network: busways, the subway, beyond the map) it drives on as anybody until it finds one again.
 * `rail`: the line keeps to the lane nearest the middle of the street (cable cars and streetcars on their tracks), else to the one nearest the kerb (buses).
 * Returns pairs [lane, turn, lane, turn, ...] by number, the lanes where such a vehicle may come in (the kept lane of each stretch), and how many metres of the
 * route its lanes cover.
 */
export function routeTurns(N, line, rail) {
  const { net } = N, P = line, cum = [0], CELL = 32, grid = new Map();
  for (let i = 2; i < P.length; i += 2) cum.push(cum[cum.length - 1] + Math.hypot(P[i] - P[i - 2], P[i + 1] - P[i - 1]));
  for (let i = 0; i + 3 < P.length; i += 2) {
    const x0 = Math.min(P[i], P[i + 2]) - 16, x1 = Math.max(P[i], P[i + 2]) + 16, z0 = Math.min(P[i + 1], P[i + 3]) - 16, z1 = Math.max(P[i + 1], P[i + 3]) + 16;
    for (let a = Math.floor(x0 / CELL); a <= Math.floor(x1 / CELL); a++) for (let b = Math.floor(z0 / CELL); b <= Math.floor(z1 / CELL); b++) { const k = a * 100003 + b; (grid.get(k) ?? grid.set(k, []).get(k)).push(i); }
  }
  /** nearest point of the route within 14 m: [distance, metres along, metres to the right of it] or null */
  const nearest = (x, z, dx, dz) => {
    let best = 14, s = 0, dir = 0, side = 0;
    for (const i of grid.get(Math.floor(x / CELL) * 100003 + Math.floor(z / CELL)) ?? []) {
      const ax = P[i], az = P[i + 1], ex = P[i + 2] - ax, ez = P[i + 3] - az, l2 = ex * ex + ez * ez, u = l2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * ex + (z - az) * ez) / l2)) : 0;
      const d = Math.hypot(x - ax - ex * u, z - az - ez * u), c = l2 > 0 ? (ex * dx + ez * dz) / Math.sqrt(l2) : 0;
      if (c > 0.5 && d < best) { best = d; s = cum[i / 2] + u * Math.sqrt(l2); dir = c; side = ((x - ax) * ez - (z - az) * ex) / Math.sqrt(l2); }
    }
    return dir ? [best, s, side] : null;
  };
  /** lane -> [how far it keeps from the kept side (the left for rails, the right for buses), metres along the route where it begins, where it ends] for the lanes on the route */
  const on = new Map();
  for (const p of net.lanes) {
    if (p.lane.edge.level !== 0 || OFF_LINES.has(p.lane.edge.cls)) continue;          // the lines keep to the streets
    let d = 0, n = 0, miss = 0, s0 = -1, s1 = -1;
    for (let i = 0; i + 3 < p.pts.length; i += 2) {
      const x = (p.pts[i] + p.pts[i + 2]) / 2, z = (p.pts[i + 1] + p.pts[i + 3]) / 2, dx = p.pts[i + 2] - p.pts[i], dz = p.pts[i + 3] - p.pts[i + 1], l = Math.hypot(dx, dz) || 1;
      const got = nearest(x, z, dx / l, dz / l);
      n++;
      if (!got) { miss++; if (miss > 1 && miss > n * 0.25) break; continue; }
      d += rail ? got[2] : -got[2];
      if (s0 < 0) s0 = got[1];
      s1 = got[1];
    }
    const total = Math.ceil((p.pts.length - 2) / 2);
    if (n === total && miss <= Math.max(1, total * 0.25) && s1 > s0 - 1 && n > miss) on.set(p, [d / (n - miss), s0, s1]);
  }
  const out = [], spawn = [], groups = new Map();
  let covered = 0;
  // the kept lane of each stretch (an edge one way)
  for (const [p, q] of on) { const k = `${p.lane.edge.id}:${p.lane.dir}`, g = groups.get(k); if (!g || q[0] < on.get(g)[0]) groups.set(k, p); }
  for (const p of groups.values()) spawn.push(p.id);
  const way = new Map();
  for (const [p, [, , s1]] of on) {
    let best = null, fit = 1e9;
    for (const t of p.lane.turns) {
      const q = on.get(t.turn.to);
      if (q && q[1] > s1 - 30 && q[1] < s1 + 60 && q[0] < fit) { fit = q[0]; best = t; }
    }
    if (best) { out.push(p.id, best.id); way.set(p, best); }
    covered += p.len;
  }
  // lanes the line's turns lead onto that it has no way on from (its shape strays from the lanes there, as on Stockton at Vallejo): the turn back onto the
  // line (straight on if there are two), or straight on and back onto it one lane later; else the vehicles choose there as cars do
  const back = (p) => { let best = null; for (const t of p.lane.turns) if (t.turn.to && way.has(t.turn.to) && (!best || t.turn.way === 'straight')) best = t; return best; };
  for (const t of [...way.values()]) {
    const p = t.turn.to;
    if (!p?.lane || way.has(p) || p.lane.turns.length < 2) continue;
    const b = back(p);
    if (b) { out.push(p.id, b.id); way.set(p, b); continue; }
    const s = p.lane.turns.find((u) => u.turn.way === 'straight'), q = s?.turn.to;
    if (!q?.lane) continue;
    if (way.has(q)) { out.push(p.id, s.id); way.set(p, s); continue; }
    const b2 = back(q);
    if (b2) { out.push(p.id, s.id, q.id, b2.id); way.set(p, s); way.set(q, b2); }
  }
  return { pairs: out, spawn: spawn.sort((a, b) => a - b), lanes: on.size, covered, total: cum[cum.length - 1] };
}

/**
 * Where two cars meeting on the two ways of one street would touch: in a tight bend (Beaver Street's hairpin) the body of a car cuts the corner into the
 * other lane. For each lane, such stretches as [from, to, the other lane, its from, its to]: the metres along each where the middle of a car may be when it
 * would come nearer one of the other way than `gap` metres (both as long and wide as a van, without the mirrors: SIZE.van; a shorter car fits in that, a
 * longer one counts as being there for so much more of its length); only where one of the two bends by more than `bend` radians over
 * its axles (on a straight two-way street the lanes are as far apart as the street gives, and cars pass there, even where the data has them a little close), or where
 * they would be more than `-deep` metres in each other anyway (two lanes pinched together where they meet a junction, as Glenview Drive's). Cars go through such a
 * stretch one way at a time (moves/traffic.ts).
 */
export function narrows(N, gap = 0.3, bend = 0.12, MARGIN = 3, deep = -0.5) {
  const { net } = N, [HL, HW, HA] = SIZE.van, q = { x: 0, z: 0, dx: 0, dz: 0 }, r = { x: 0, z: 0, dx: 0, dz: 0 }, out = new Map();
  // the poses of a car along a lane every half metre: middle, heading, how much it turns over its axles
  const poses = (p) => {
    const list = [];
    for (let s = HL; s <= p.len - HL + 1e-6; s += 0.5) {
      at(p, Math.min(p.len, s + HA), q); at(p, Math.max(0, s - HA), r);
      const hx = q.x - r.x, hz = q.z - r.z, l = Math.hypot(hx, hz) || 1, turn = Math.abs(Math.atan2(q.dx * r.dz - q.dz * r.dx, q.dx * r.dx + q.dz * r.dz));
      list.push({ s, x: (q.x + r.x) / 2, z: (q.z + r.z) / 2, fx: hx / l, fz: hz / l, turn });
    }
    return list;
  };
  // two boxes nearer each other than g (separating axes; g < 0: so far in each other)
  const touch = (a, b, g) => {
    const dx = b.x - a.x, dz = b.z - a.z;
    if (dx * dx + dz * dz > (2 * HL + g) ** 2) return false;
    for (const [nx, nz] of [[a.fx, a.fz], [a.fz, -a.fx], [b.fx, b.fz], [b.fz, -b.fx]]) {
      const ra = HL * Math.abs(a.fx * nx + a.fz * nz) + HW * Math.abs(a.fz * nx - a.fx * nz), rb = HL * Math.abs(b.fx * nx + b.fz * nz) + HW * Math.abs(b.fz * nx - b.fx * nz);
      if (Math.abs(dx * nx + dz * nz) > ra + rb + g) return false;
    }
    return true;
  };
  const byEdge = new Map();
  for (const p of net.lanes) { const e = p.lane.edge.id; (byEdge.get(e) ?? byEdge.set(e, []).get(e)).push(p); }
  for (const list of byEdge.values()) {
    for (const L of list) for (const O of list) {
      if (L.lane.dir <= 0 || O.lane.dir >= 0 || L.len < 2 * HL || O.len < 2 * HL) continue;
      const A = poses(L), B = poses(O);
      let a0 = 1e9, a1 = -1e9, b0 = 1e9, b1 = -1e9;
      const C = 2 * HL + gap, cells = new Map(), key = (x, z) => Math.floor(x / C) * 100003 + Math.floor(z / C);
      for (const b of B) { const k = key(b.x, b.z); (cells.get(k) ?? cells.set(k, []).get(k)).push(b); }
      for (const a of A) for (let u = -1; u <= 1; u++) for (let w = -1; w <= 1; w++) for (const b of cells.get(key(a.x + u * C, a.z + w * C)) ?? []) if (((a.turn > bend || b.turn > bend) && touch(a, b, gap)) || touch(a, b, deep)) { a0 = Math.min(a0, a.s); a1 = Math.max(a1, a.s); b0 = Math.min(b0, b.s); b1 = Math.max(b1, b.s); }
      if (a0 > a1) continue;
      // and a little before and after: cars keep to their lanes only so well (moves/traffic.ts c.side), and their mirrors stand out
      const sa = [Math.max(0, a0 - MARGIN), Math.min(L.len, a1 + MARGIN)], sb = [Math.max(0, b0 - MARGIN), Math.min(O.len, b1 + MARGIN)];
      (out.get(L.id) ?? out.set(L.id, []).get(L.id)).push([+sa[0].toFixed(1), +sa[1].toFixed(1), O.id, +sb[0].toFixed(1), +sb[1].toFixed(1)]);
      (out.get(O.id) ?? out.set(O.id, []).get(O.id)).push([+sb[0].toFixed(1), +sb[1].toFixed(1), L.id, +sa[0].toFixed(1), +sa[1].toFixed(1)]);
    }
  }
  return out;
}
