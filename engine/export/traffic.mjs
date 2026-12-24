#!/usr/bin/env node
/**
 * Part `traffic` (engine/CONTRACT.md, "Things that move" and "The whole map"): the cars, buses, streetcars and cable cars that drive over the whole map,
 * and the lit lenses of its signals. Two kinds of run:
 *
 *   SF_TILES="i,j ..." node engine/export/traffic.mjs     the lanes of tiles: one file each, <parts>/traffic_tiles/moves.<i>_<j>.json
 *   SF_TILES="i,j ..." node engine/export/traffic.mjs --bikes   the same for the riders' lanes (traffic_net.mjs riderNetwork): moves.bikes.<i>_<j>.json
 *   node engine/export/traffic.mjs [--part traffic]        the part: bodies, drivers, lenses, transit lines; takes in the tile files there are
 *   node engine/export/traffic.mjs --gather                only takes in the tile files made since (seconds)
 *   node engine/export/streams.mjs                         the cars from afar by night: moves.streams.bin beside the tile files, taken in with them
 *
 * A tile's file: the lanes and turns of the junctions in it (src/world/traffic/network.ts over round7's roadgraph, built whole in every run so that a
 * path has the same number whichever tile asks), the ground under them every metre (fine ground tiles where there are, else plain ones, else round7's
 * 2 m grid), stop lines, bus stops, the signal plans of their groups, and the signal heads that part props@i_j draws there (its heads.json), whose lenses
 * this part lights. Who must wait for whom comes from what cars sweep (traffic_net.mjs junctionFix): stop lines pulled back before turns that cross the end
 * of a lane, a lane's `box` at its start where nobody may stand, a turn's `clear` (metres after it until its car is out of the way), and each turn's
 * conflicts as [turn, metres along that turn past which its car is out of the way, ...], whatever junction they belong to; and a lane's `narrow`, the bends it
 * shares with the lane the other way where cars would touch (traffic_net.mjs narrows: one way at a time). The page (engine/src/moves/traffic.ts) loads the tiles near the eye and forgets the far ones. Run the tiles after ground and props.
 * Freeways and their ramps are in it too (lanes `fast`): a way on a deck takes its heights from the decks of the ground parts (deck.pak, deck2.pak: decks.mjs,
 * the smoothest line through them and the ways before and after); a lane that runs into a tunnel or off the map has `portal` 1, one that comes out of one 2
 * (`onto`: metres until it is on the map); a turn into a lane two tiles away or more names that tile (`home`). Path numbers change with the network: run
 * all tiles and the part together.
 * Meshes that stand nowhere by themselves (`moving`): for each body one mesh with all its materials (paint as car_paint, lamps as car_lamp, whose
 * instance word says which burn), one wheel, the rear wheels, the whole car for far away; for each signal head of the library its lenses lit, one mesh
 * per colour, in its own coordinates.
 */
import { readFileSync, writeFileSync, existsSync, mkdirSync, renameSync, readdirSync, linkSync, copyFileSync, rmSync } from 'node:fs';
import { join, relative } from 'node:path';
import { homedir } from 'node:os';
import { MeshoptSimplifier } from 'meshoptimizer';
import { Part, ORIGIN, FINE_PARTS, PLAIN_PARTS, tilesOf, tileBox } from './part.mjs';
import { addGlb, readManifest, openGlb } from './glb.mjs';
import { groundAt } from './props_ground.mjs';
import { carShape, driverSeat } from './props_cars.mjs';
import { at } from '../../src/world/traffic/network.ts';
import { loadNetwork, junctionFix, transitLines, narrows, tileKey, R7, levels, riderNetwork, bikeLine } from './traffic_net.mjs';
import { candidates, smoothest, onMap, keyAt } from './decks.mjs';
import { LIT, CARD, START, CLEAR, lensesOf } from './signal_lenses.mjs';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
/** The cars as built again (blender/props/cars, export.py): where a kind is there it takes the place of round7's. */
const CARS = process.env.SF_CARS ?? join(homedir(), 'scratch-ref/sf-drive/work/props/cars/out8');
const RAW = process.env.SF_RAW ?? join(homedir(), 'scratch-ref/sf-drive/raw/sfgov');
const NAME = arg('part', 'traffic');
/** One traffic for both finishes: the part lies with the fine parts, the tile files beside it. */
const TILES_DIR = process.env.SF_TRAFFIC_TILES ?? join(FINE_PARTS, 'traffic_tiles');
const TILES = tilesOf();
const scene = ([x, z]) => [+(x - ORIGIN[0]).toFixed(2), +(z - ORIGIN[2]).toFixed(2)];
const r2 = (v) => Math.round(v * 100) / 100;
/** Seconds of the green in which the hand flashes (src/world/signals.ts). */
const PED = 'signal_head_ped';
/** Metres of the ways before and after a path on a deck whose heights count in its own (onDeck). */
const CONTEXT = 80;
/** The kinds of road that are freeways or their ramps. */
const FREEWAY = { motorway: 1, motorway_link: 1, trunk_link: 1 };
/** The road's height in a tunnel that goes through, or under a bridge (tunnels.json): at world (x, z) for one who knows to be in there, else null. */
const WAYS = JSON.parse(readFileSync(new URL('./tunnels.json', import.meta.url), 'utf8'));
const below = (x, z) => {
  for (const w of WAYS) for (let s = 0; s < w.line.length - 1; s++) {
    const [ax, az, ay] = w.line[s], [bx, bz, by] = w.line[s + 1], l = Math.hypot(bx - ax, bz - az), t = ((x - ax) * (bx - ax) + (z - az) * (bz - az)) / l, o = ((x - ax) * (bz - az) - (z - az) * (bx - ax)) / l;
    if (t >= -1 && t <= l + 1 && Math.abs(o) < Math.max(w.half[s], w.half[s + 1]) + 1) return ay + ((by - ay) * Math.max(0, Math.min(l, t))) / l;
  }
  return null;
};

// ---------------------------------------------------------------- the lanes of tiles

if (TILES.length) {
  let t0 = performance.now();
  /** the riders' lanes instead of the cars': no signal heads of their own (the cars' files light them), no transit, no bends one way at a time; how fast they
   *  ride each lane from how steep it is (slowly uphill, faster down, as the game had it) */
  const BIKES = process.argv.includes('--bikes'), cars = loadNetwork(), N = BIKES ? riderNetwork(cars) : cars;
  const F = junctionFix(N, BIKES ? [bikeLine(N)] : transitLines(N, RAW)), NW = BIKES ? new Map() : narrows(N), PREFIX = BIKES ? 'moves.bikes' : 'moves';
  console.log(`network: ${N.net.paths.length} paths over ${N.byTile.size} tiles, ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  /** the lanes that something runs into from the map (from a lane of a tile with ground); the turns into each lane */
  const fed = new Set(), feeds = new Map();
  for (const q of N.net.paths) if (q.turn) (feeds.get(q.turn.to) ?? feeds.set(q.turn.to, []).get(q.turn.to)).push(q);
  for (const q of N.net.paths) if (q.turn && onMap(N.home.get(q.turn.from.junction))) fed.add(q.turn.to);
  const grid = JSON.parse(readFileSync(join(R7, 'data/height.json'), 'utf8')), gridBin = readFileSync(join(R7, 'data/height.bin'));
  /** The 2 m grid of the round where no ground tile has anything. */
  const coarse = (x, z) => {
    const { x0, z0, step, nx, nz, base, scale } = grid;
    const i = Math.max(0, Math.min(nx - 1, Math.round((x - x0) / step))), k = Math.max(0, Math.min(nz - 1, Math.round((z - z0) / step)));
    return base + gridBin.readUInt16LE((k * nx + i) * 2) * scale;
  };
  const spot = { x: 0, z: 0, dx: 0, dz: 0 };
  /** heights as the file carries them (`yc`): cm, each the difference from the one a metre before on the same side (the first three as they are) */
  const yc = (y) => y.map((v, i) => Math.round(v * 100) - (i < 3 ? 0 : Math.round(y[i - 3] * 100)));
  mkdirSync(TILES_DIR, { recursive: true });
  const rows = [];
  for (const [i, j] of TILES) {
    t0 = performance.now();
    const key = tileKey(i, j), paths = N.byTile.get(key) ?? [];
    let heads = [], from = 'none';
    if (!BIKES) for (const dir of [FINE_PARTS, PLAIN_PARTS]) { const f = join(dir, `props@${i}_${j}`, 'heads.json'); if (existsSync(f)) { heads = JSON.parse(readFileSync(f, 'utf8')).heads; from = dir === FINE_PARTS ? 'fine' : 'plain'; break; } }
    heads = heads.filter((h) => N.groupPlan.has(String(h.group)));
    if (!paths.length && !heads.length) { console.log(`${key}: no lanes, no signals: no file`); continue; }
    if (!onMap(key)) { console.log(`${key}: off the map (no ground part): no file`); continue; }
    // the ground under them: the box of all their points
    const box = tileBox(i, j);
    const pad = (p) => (levels(p).some((l) => l > 0) ? CONTEXT + 10 : 3);   // a path on a deck looks at the ways before and after it too (onDeck)
    for (const p of paths) for (let k = 0, e = pad(p); k < p.pts.length; k += 2) { box[0] = Math.min(box[0], p.pts[k] - e); box[1] = Math.min(box[1], p.pts[k + 1] - e); box[2] = Math.max(box[2], p.pts[k] + e); box[3] = Math.max(box[3], p.pts[k + 1] + e); }
    const ground = groundAt(box);
    let fromGrid = 0, samples = 0;
    const yAt = (x, z, near) => { samples++; const g = ground(x, z, near); if (g !== null) return g; fromGrid++; return coarse(x, z); };
    const pointAt = (p, s) => { at(p, Math.min(p.len, s), spot); return [spot.x, spot.z]; };
    /** What a path runs on: 2 on a deck (a lane of level 1, or a turn to or from one), 1 a freeway or ramp on the ground (which may be up on a deck where it
     *  comes from one or goes onto one), 0 a street. */
    const kind = (q) => (levels(q).some((l) => l > 0) ? 2 : (q.lane ?? q.turn.from.lane).edge.cls in FREEWAY ? 1 : 0);
    /** Candidates [height, cost] at world (x, z) on a path of that kind: the decks (decks.mjs: cost 0 on a deck, 0.3 for a freeway on the ground), the drawn
     *  ground (2 where a deck is there for one on a deck, else 0; 1 where it is bare for one on a deck), and round7's 2 m grid, which knows no bridges (0.5;
     *  where the drawn ground has a bridge in it, a street under it keeps to the grid). */
    const cand = (k, x, z, near, R = 12) => {
      if (k && !onMap(keyAt(x, z))) return [];                              // off the map nothing is known: a bridge keeps its height
      const g = yAt(x, z, near), c = k ? candidates(x, z, g, R, k === 2 ? 2 : 0, k === 2 ? 1 : 0, k === 2 ? 0 : 0.3) : [[g, 0]];
      if (k < 2 || c.length === 1) c.push([coarse(x, z), k === 2 ? 1.5 : 0.5]);
      return c;
    };
    /** The candidates of CONTEXT metres of the ways before `p` (back, nearest first) or after it: the one of the same level where they part or meet. */
    const around = (p, back) => {
      const out = [];
      for (let cur = p, n = 0; out.length < CONTEXT && n < 8; n++) {
        const lv = levels(cur), lvl = back ? lv[0] : lv[lv.length - 1], list = back ? (cur.lane ? feeds.get(cur) ?? [] : [cur.turn.from]) : cur.lane ? cur.lane.turns : [cur.turn.to];
        const next = list.find((q) => levels(q).every((l) => l === lvl)) ?? list[0];
        if (!next) break;
        const k = kind(next);
        for (let m = 1; out.length < CONTEXT && m <= next.len; m++) { const [x, z] = pointAt(next, back ? next.len - m : m); out.push(cand(k, x, z)); }
        cur = next;
      }
      return out;
    };
    let decked = 0, gridded = 0;
    /** The same for a lane in a tunnel and the turns into it and out of it: the tunnel's floor where they are in it, else the ground before its mouth. */
    const through = (p) => {
      const n = Math.max(1, Math.ceil(p.len)), out = [];
      for (let m = 0; m <= n; m++) {
        at(p, Math.min(p.len, m), spot);
        const h = below(spot.x, spot.z) ?? yAt(spot.x, spot.z);
        for (const o of [-0.78, 0, 0.78]) out.push(r2(o ? below(spot.x + spot.dz * o, spot.z - spot.dx * o) ?? h : h));
      }
      return out;
    };
    /** The ground under a path every metre: [left, middle, right] 0.78 m to either side, world y. The middle where it keeps the path smoothest among the
     *  candidates (decks.mjs smoothest; for one on a deck or a freeway, together with the ways before and after it), either side the candidate nearest to that
     *  (or the middle where none is within 60 cm: the drawn deck can be narrower than the lanes). */
    const under = (p) => {
      if (levels(p).some((l) => l < 0)) return through(p);
      const k = kind(p), n = Math.max(1, Math.ceil(p.len)), mids = [], sides = [], grounds = [];
      let last;
      for (let m = 0; m <= n; m++) {
        at(p, Math.min(p.len, m), spot);
        const rx = spot.dz, rz = -spot.dx, x = spot.x, z = spot.z, c = cand(k, x, z, last);
        const g = yAt(x, z, last);
        last = g; grounds.push(g); mids.push(c);
        sides.push([-0.78, 0.78].map((o) => cand(k, x + rx * o, z + rz * o, last, 3)));
      }
      const before = k ? around(p, true).reverse() : [], after = k ? around(p, false) : [];
      const y = smoothest([...before, ...mids, ...after]).slice(before.length, before.length + mids.length), out = [];
      for (let m = 0; m <= n; m++) {
        const h = y[m] === y[m] ? y[m] : grounds[m];
        if (k === 2 && Math.abs(h - grounds[m]) > 1.5) decked++;
        if (k < 2 && Math.abs(h - grounds[m]) > 1.5) gridded++;
        const [l, r] = sides[m].map((c) => c.reduce((b, [v]) => (b !== b || Math.abs(v - h) < Math.abs(b - h) ? v : b), NaN));
        out.push(r2(!(Math.abs(l - h) <= 0.6) ? h : l), r2(h), r2(!(Math.abs(r - h) <= 0.6) ? h : r));
      }
      return out;
    };
    const used = new Set();
    for (const p of paths) if (p.lane) { if (p.lane.group) used.add(String(p.lane.group)); if (p.lane.left) used.add(String(p.lane.left)); }
    for (const h of heads) used.add(String(h.group));
    const plans = [...new Set([...used].map((g) => N.groupPlan.get(g)?.plan).filter(Boolean))].sort((a, b) => String(a.id).localeCompare(String(b.id)))
      .map((p) => ({ id: String(p.id), cycle: p.cycle, offset: p.offset, phases: p.phases.map((ph) => ({ green: ph.green, yellow: ph.yellow, allred: ph.allred, approaches: ph.approaches.map(String) })) }));
    let pulled = 0;
    const out = paths.map((p) => {
      const pts = [];
      for (let k = 0; k < p.pts.length; k += 2) pts.push(...scene([p.pts[k], p.pts[k + 1]]));
      const y = under(p), o = { id: p.id, pts, speed: r2(p.speed), yc: yc(y) };
      if (BIKES && p.lane && p.len > 8) { const g = (y[y.length - 2] - y[1]) / p.len; o.speed = r2(g > 0 ? Math.max(1.9, 5.8 - 42 * g) : Math.min(8.8, 5.8 - 30 * g)); }
      if (p.bends) o.bends = Array.from(p.bends, r2);
      if (p.lane) {
        const l = p.lane, stop = F.stop(p), box = F.box(p);
        if (stop < l.stop) pulled++;
        o.lane = { name: l.name, street: l.edge.name ?? '', ctl: l.ctl, group: l.group === null ? null : String(l.group), left: l.left === null ? null : String(l.left), stop: r2(stop), busy: l.busy, turns: l.turns.map((t) => t.id), halts: N.halts[l.name] ?? null };
        if (box > 0) o.lane.box = r2(box);
        if (l.edge.cls in FREEWAY) o.lane.fast = 1;
        // a car is gone at its end where it runs into a tunnel or all its ways lead off the map; one may come in at its start in sight where it comes out
        // of a tunnel or from off the map (`onto`: metres from its start where it comes onto the map)
        const gone = (l.portal ?? 0) & 1 || (l.turns.length > 0 && l.turns.every((t) => !onMap(N.home.get(t.turn.to.junction)))) ? 1 : 0;
        let on = 0;
        if (!fed.has(p)) { for (; on < p.len && !onMap(keyAt(...pointAt(p, on))); on += 2); }
        const comes = (l.portal ?? 0) & 2 || on > 0 || (!fed.has(p) && !onMap(keyAt(...pointAt(p, 0)))) ? 2 : 0;
        if (gone | comes) o.lane.portal = gone | comes;
        if (on > 0) o.lane.onto = Math.min(r2(on), r2(p.len));
        if (NW.has(p.id)) o.lane.narrow = NW.get(p.id).flat();
      } else {
        const t = p.turn, clear = F.clear(p);
        o.turn = { from: t.from.id, to: t.to.id, way: t.way, skip: r2(t.skip), lead: t.lead ? Array.from(t.lead, r2) : null, trail: t.trail ? Array.from(t.trail, r2) : null, conflicts: F.conflicts(p).flatMap(([c, m]) => [c.id, r2(m)]) };
        if (clear > 0) o.turn.clear = r2(clear);
        // the lane it runs into lies two tiles or more away (a long freeway lane lies in the tile of its end): the page asks for that tile too while this one is near
        const home = N.home.get(t.to.junction);
        if (home !== key && onMap(home)) { const [a, b] = home.split('_').map(Number); if (Math.max(Math.abs(a - i), Math.abs(b - j)) >= 2) o.turn.home = home; }
      }
      return o;
    });
    const data = { tile: [i, j], plans, paths: out, heads: heads.map((h) => [h.node, String(h.group), h.kind === PED ? 1 : 0, ...h.m.map((v) => +v.toFixed(5))]) };
    const text = JSON.stringify(data), file = join(TILES_DIR, `${PREFIX}.${key}.json`);
    writeFileSync(`${file}.new`, text);
    renameSync(`${file}.new`, file);
    const lanes = paths.filter((p) => p.lane).length, row = { tile: key, s: +((performance.now() - t0) / 1000).toFixed(2), kB: Math.round(text.length / 1000), lanes, turns: paths.length - lanes, heads: heads.length, headsFrom: from, plans: plans.length, pulled, decked, gridded, grid: samples ? +(fromGrid / samples).toFixed(3) : 0 };
    rows.push(row);
    console.log(JSON.stringify(row));
  }
  console.log(`${rows.length} tile files in ${TILES_DIR}; then: node engine/export/traffic.mjs --gather (or the whole part)`);
  process.exit(0);
}

// ---------------------------------------------------------------- the tile files into the part

/** Links the tile files into the part's folder, and the streams of the cars from afar (streams.mjs) if there are; returns their names. */
function gather(dir) {
  const names = existsSync(TILES_DIR) ? readdirSync(TILES_DIR).filter((f) => /^moves\.(bikes\.)?-?\d+_-?\d+\.json$/.test(f)).sort() : [];
  if (existsSync(join(TILES_DIR, 'moves.streams.bin'))) names.push('moves.streams.bin');
  for (const f of names) { const to = join(dir, f); rmSync(to, { force: true }); try { linkSync(join(TILES_DIR, f), to); } catch { copyFileSync(join(TILES_DIR, f), to); } }
  return names;
}
const tileList = (names) => names.filter((f) => /^moves\.-?\d+_-?\d+\.json$/.test(f)).map((f) => f.slice(6, -5));
const bikeList = (names) => names.filter((f) => /^moves\.bikes\.-?\d+_-?\d+\.json$/.test(f)).map((f) => f.slice(12, -5));
if (process.argv.includes('--gather')) {
  const dir = join(FINE_PARTS, NAME), pj = join(dir, 'part.json'), json = JSON.parse(readFileSync(pj, 'utf8')), data = JSON.parse(readFileSync(join(dir, json.data), 'utf8'));
  const names = gather(dir);
  json.files = names; data.tiles = tileList(names);
  if (data.bikes) data.bikes.tiles = bikeList(names);
  writeFileSync(join(dir, `${json.data}.new`), JSON.stringify(data)); renameSync(join(dir, `${json.data}.new`), join(dir, json.data));
  writeFileSync(`${pj}.new`, JSON.stringify(json)); renameSync(`${pj}.new`, pj);
  console.log(`${NAME}: ${data.tiles.length} tile files, ${data.bikes?.tiles.length ?? 0} of the riders${names.includes('moves.streams.bin') ? ', the streams of the cars from afar' : ''}`);
  process.exit(0);
}

// ---------------------------------------------------------------- the part

/** Bodies: 9 cars, a cab, a van; the transit vehicles (a bus, cable cars, a streetcar of our own) only on their lines. How often each ordinary one is seen. */
const BODIES = [
  ['car.v0', 'car'], ['car.v1', 'car'], ['car.v2', 'car'], ['car.v3', 'car'], ['car.v4', 'car'], ['car.v5', 'car'], ['car.v8', 'car'], ['car.v9', 'car'], ['car.v10', 'car'],
  ['car.v12', 'taxi'], ['car.v16', 'van'], ['car.v19', 'bus'],
];
const CABLE = ['cable_car.v0', 'cable_car.v1', 'cable_car.v2', 'cable_car.v3'];
const KEEP = { car: 1e9, taxi: 1e9, van: 1e9, bus: 1e9 }, SHARE = { car: 1, taxi: 0.45, van: 0.3, bus: 0 };
/** Beyond 100 m (traffic.ts NEAR_WHEELS) a car is one mesh with its four wheels standing in it, thinned to so many triangles. */
const WHOLE = { car: 16000, taxi: 16000, van: 18000, bus: 22000 };
/** Lamps: role for car_lamp.wgsl and how bright they burn, cd/m2 by channel (as part props' standing traffic). */
const LAMPS = {
  head: [0, [24000, 23500, 22000]], tail: [1, [380, 20, 8]], brake: [2, [2600, 140, 50]], blink_l: [3, [3200, 1250, 90]], blink_r: [4, [3200, 1250, 90]],
  reverse: [5, [1800, 1800, 1700]], cab_light: [6, [900, 720, 330]], sign_led: [7, [520, 300, 40]],
};
/** the cable cars call their lamps so */
const ALIAS = { head_light: 'head', tail_light: 'tail' };
/** Lit lenses of the signal heads (signal_lenses.mjs LIT) in the order of a form's `lens` list (traffic.ts), the flashing hand with the count last but one. */
const LENS_ORDER = [['lens_red'], ['lens_yellow'], ['lens_green'], ['ped_walk'], ['ped_hand'], ['ped_hand', 'ped_count'], ['ped_count']];

const man = readManifest(join(R7, 'assets/props'));
if (existsSync(join(CARS, 'manifest.json'))) {
  const c = readManifest(CARS, { trees: false }), rel = (f) => f && relative(man.dir, join(CARS, f));
  for (const [k, e] of Object.entries(c.kinds)) if (/^car\.v\d+/.test(k)) man.kinds[k] = { ...e, glb: rel(e.glb), near: rel(e.near), mid: rel(e.mid) };
  Object.assign(man.materials, c.materials);
}
const N = loadNetwork();
const part = new Part(NAME, FINE_PARTS);

// ---------------------------------------------------------------- bodies

await MeshoptSimplifier.ready;
/** A reshape hook for addGlb: each material's triangles thinned on their own to share * target, borders kept, attributes weighed. */
const simplify = (target, stats) => (name, geo) => {
  const nt = geo.idx.length / 3;
  if (nt <= target) return geo;
  const nv = geo.pos.length / 3, attr = new Float32Array(nv * 5);
  for (let i = 0; i < nv; i++) { attr[i * 5] = geo.nrm[i * 3]; attr[i * 5 + 1] = geo.nrm[i * 3 + 1]; attr[i * 5 + 2] = geo.nrm[i * 3 + 2]; if (geo.uv) { attr[i * 5 + 3] = geo.uv[i * 2]; attr[i * 5 + 4] = geo.uv[i * 2 + 1]; } }
  const groups = new Map();
  for (let t = 0; t < nt; t++) (groups.get(geo.m16[t]) ?? groups.set(geo.m16[t], []).get(geo.m16[t])).push(t);
  const ratio = target / nt, outI = [], outM = [];
  for (const [mat, ts] of groups) {
    const idx = new Uint32Array(ts.length * 3);
    ts.forEach((t, i) => { idx[i * 3] = geo.idx[t * 3]; idx[i * 3 + 1] = geo.idx[t * 3 + 1]; idx[i * 3 + 2] = geo.idx[t * 3 + 2]; });
    let got = idx;
    if (ts.length > 300) [got] = MeshoptSimplifier.simplifyWithAttributes(idx, geo.pos, 3, attr, 5, [0.25, 0.25, 0.25, 0.5, 0.5], null, Math.max(3, Math.floor(ts.length * ratio) * 3), 0.004, ['LockBorder']);
    for (const v of got) outI.push(v);
    for (let k = 0; k < got.length / 3; k++) outM.push(mat);
  }
  // only the vertices still in use
  const map = new Int32Array(nv).fill(-1), order = [];
  for (const v of outI) if (map[v] < 0) { map[v] = order.length; order.push(v); }
  const P = new Float32Array(order.length * 3), N = new Float32Array(order.length * 3), U = geo.uv && new Float32Array(order.length * 2), C = geo.col && new Uint8Array(order.length * 4);
  order.forEach((v, i) => { P.set(geo.pos.subarray(v * 3, v * 3 + 3), i * 3); N.set(geo.nrm.subarray(v * 3, v * 3 + 3), i * 3); if (U) U.set(geo.uv.subarray(v * 2, v * 2 + 2), i * 2); if (C) C.set(geo.col.subarray(v * 4, v * 4 + 4), i * 4); });
  stats.push(`${name} ${nt} -> ${outI.length / 3}`);
  return { pos: P, nrm: N, uv: U, col: C, idx: Uint32Array.from(outI, (v) => map[v]), m16: Uint16Array.from(outM) };
};
/** Paint as a coat over flakes coloured by the instance (unless the body has its own, a cab's yellow); lamps that the instance word lights. */
function override(slot, m) {
  if (slot === 'paint' || slot.startsWith('paint_'))
    return { ...m, family: 'car_paint', rough: 1, metal: 1, p: [0, 1, 0.55, 0.38, slot === 'paint' ? 0 : 1, 0, 0, 0, 0, 0, 0, 0] };
  const l = LAMPS[slot] ?? LAMPS[ALIAS[slot]];
  if (!l) return m;
  const { when, ...rest } = m; void when;
  const flags = (m.flags ?? []).filter((f) => f !== 'lit');
  if (slot === 'head') flags.push('lit');                                  // the head lamps are lights of their own (lights()): their lenses don't shade them
  return { ...rest, family: 'car_lamp', flags, emit: l[1], p: [l[0], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}
function formOf(key, l = 0) {
  const e = man.kinds[key], node = e.lods[Math.min(l, e.lods.length - 1)].node;
  for (const f of [e.near, e.mid, e.glb].filter(Boolean)) {
    const file = join(man.dir, f);
    if (existsSync(file) && openGlbSync(file).has(node)) return [file, node];
  }
  throw new Error(`${key}: ${node} not found`);
}
const nodeSets = new Map();
function openGlbSync(file) { return nodeSets.get(file); }
for (const [key] of BODIES) for (const k of [key, `${key}.wheel`]) {
  const e = man.kinds[k];
  if (!e) continue;
  for (const f of [e.near, e.mid, e.glb].filter(Boolean)) { const file = join(man.dir, f); if (existsSync(file) && !nodeSets.has(file)) nodeSets.set(file, new Set((await openGlb(file)).json.nodes.map((n) => n.name))); }
}

/** The body with its four wheels standing in it, at the hubs (those on the left turned half round, as traffic.ts puts them). */
function whole(body, wheel, hubs) {
  const parts = [[body, null], ...hubs.map((h) => [wheel, h])];
  const nv = parts.reduce((s, [g]) => s + g.pos.length / 3, 0), nt = parts.reduce((s, [g]) => s + g.idx.length / 3, 0);
  const pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3), uv = new Float32Array(nv * 2), col = new Uint8Array(nv * 4).fill(255), idx = new Uint32Array(nt * 3), m16 = new Uint16Array(nt);
  let v0 = 0, t0 = 0;
  for (const [g, h] of parts) {
    const n = g.pos.length / 3, fl = h && h[0] < 0 ? -1 : 1, o = h ?? [0, 0, 0];
    for (let i = 0; i < n; i++) {
      pos[(v0 + i) * 3] = fl * g.pos[i * 3] + o[0]; pos[(v0 + i) * 3 + 1] = g.pos[i * 3 + 1] + o[1]; pos[(v0 + i) * 3 + 2] = fl * g.pos[i * 3 + 2] + o[2];
      nrm[(v0 + i) * 3] = fl * g.nrm[i * 3]; nrm[(v0 + i) * 3 + 1] = g.nrm[i * 3 + 1]; nrm[(v0 + i) * 3 + 2] = fl * g.nrm[i * 3 + 2];
      if (g.uv) { uv[(v0 + i) * 2] = g.uv[i * 2]; uv[(v0 + i) * 2 + 1] = g.uv[i * 2 + 1]; }
      if (g.col) col.set(g.col.subarray(i * 4, i * 4 + 4), (v0 + i) * 4);
    }
    const k = g.idx.length / 3;
    for (let t = 0; t < k * 3; t++) idx[t0 * 3 + t] = g.idx[t] + v0;
    for (let t = 0; t < k; t++) m16[t0 + t] = g.m16 ? g.m16[t] : g.mat ?? 0;
    v0 += n; t0 += k;
  }
  return { pos, nrm, uv: body.uv || wheel.uv ? uv : undefined, col: body.col || wheel.col ? col : undefined, idx, m16 };
}
/** Two wheels from one: at x = l (turned half round, its outside to the left) and at x = r. */
function axle(g, l, r) {
  const nv = g.pos.length / 3, nt = g.idx.length / 3, pos = new Float32Array(nv * 6), nrm = new Float32Array(nv * 6), idx = new Uint32Array(nt * 6), mats = new Uint16Array(nt * 2);
  const uv = g.uv && new Float32Array(nv * 4), col = g.col && new Uint8Array(nv * 8);
  for (let i = 0; i < nv; i++) {
    const x = g.pos[i * 3], y = g.pos[i * 3 + 1], z = g.pos[i * 3 + 2], a = g.nrm[i * 3], b = g.nrm[i * 3 + 1], c = g.nrm[i * 3 + 2];
    pos.set([-x + l, y, -z], i * 3); nrm.set([-a, b, -c], i * 3);
    pos.set([x + r, y, z], (nv + i) * 3); nrm.set([a, b, c], (nv + i) * 3);
    if (uv) { uv.set(g.uv.subarray(i * 2, i * 2 + 2), i * 2); uv.set(g.uv.subarray(i * 2, i * 2 + 2), (nv + i) * 2); }
    if (col) { col.set(g.col.subarray(i * 4, i * 4 + 4), i * 4); col.set(g.col.subarray(i * 4, i * 4 + 4), (nv + i) * 4); }
  }
  for (let t = 0; t < nt * 3; t++) { idx[t] = g.idx[t]; idx[nt * 3 + t] = g.idx[t] + nv; }
  mats.set(g.m16, 0); mats.set(g.m16, nt);
  const one = mats.every((m) => m === mats[0]);
  return { pos, nrm, uv, col, idx, ...(one ? { mat: mats[0] } : { mats }) };
}
const bodies = [], moving = [], thinned = [];
// somebody at the wheel: the driver modelled for car.v11, moved in every body so that the hands lie where its steering wheel is (driverSeat finds it the same way in each)
for (const k of ['car.v11', 'car.v11.driver']) { const e = man.kinds[k]; for (const f of [e.near, e.mid, e.glb].filter(Boolean)) { const file = join(man.dir, f); if (existsSync(file) && !nodeSets.has(file)) nodeSets.set(file, new Set((await openGlb(file)).json.nodes.map((n) => n.name))); } }
const [df, dn] = formOf('car.v11.driver'), [sf, sn] = formOf('car.v11'), sat = driverSeat(await carShape(sf, sn)).wheel;
let person = null;
const dr = await addGlb(part, df, { nodes: [dn], materials: man.materials, override, reshape: (n, geo) => (person = geo) });
part.json.meshes[dr.meshes.get(dn)].name = 'driver';
moving.push('driver');
// more people from the same one: other skin, hair, shirt and trousers, as vertex colours (stored values of the model's own: skin, hair, shirt, trousers)
const BASE = { skin: [132, 98, 75], hair: [79, 61, 46], shirt: [69, 79, 101], trousers: [64, 73, 93] };
const PEOPLE = [
  { skin: [92, 64, 47], hair: [30, 27, 25], shirt: [196, 196, 192], trousers: [34, 34, 38] },
  { skin: [160, 122, 98], hair: [150, 118, 74], shirt: [128, 32, 34], trousers: [88, 78, 62] },
  { skin: [58, 39, 29], hair: [24, 22, 21], shirt: [44, 74, 52], trousers: [46, 56, 84] },
  { skin: [146, 110, 84], hair: [122, 120, 117], shirt: [158, 142, 116], trousers: [28, 28, 31] },
  { skin: [118, 84, 60], hair: [92, 48, 28], shirt: [24, 24, 27], trousers: [70, 70, 73] },
];
const near1 = (c, b, d) => Math.abs(c[0] - b[0]) + Math.abs(c[1] - b[1]) + Math.abs(c[2] - b[2]) <= d;
function kindOf(r, g, b, y) {
  const c = [r, g, b];
  if (near1(c, BASE.shirt, 8)) return 'shirt';
  if (near1(c, BASE.trousers, 6)) return 'trousers';
  if (r > 180 || (y > 0.98 && r < 50 && Math.abs(r - b) < 8 && y < 1.03)) return null;  // the whites and the pupils of the eyes, teeth
  if (y > 0.92 && r < 92) return 'hair';
  if (r >= 92 && r - b > 25) return 'skin';
  return null;
}
const drivers = ['driver'];
if (person?.col) {
  const nv = person.pos.length / 3, kinds = Array.from({ length: nv }, (_, i) => kindOf(person.col[i * 4], person.col[i * 4 + 1], person.col[i * 4 + 2], person.pos[i * 3 + 1]));
  PEOPLE.forEach((look, j) => {
    const col = Uint8Array.from(person.col);
    for (let i = 0; i < nv; i++) {
      const k = kinds[i];
      if (!k) continue;
      for (let ch = 0; ch < 3; ch++) col[i * 4 + ch] = Math.max(0, Math.min(255, Math.round(person.col[i * 4 + ch] * look[k][ch] / BASE[k][ch])));
    }
    const one = person.m16.every((m) => m === person.m16[0]);
    part.mesh({ name: `driver ${j + 1}`, pos: person.pos, nrm: person.nrm, uv: person.uv, col, idx: person.idx, ...(one ? { mat: person.m16[0] } : { mats: person.m16 }) });
    moving.push(`driver ${j + 1}`);
    drivers.push(`driver ${j + 1}`);
  });
  const tally = {};
  for (const k of kinds) tally[k ?? 'kept'] = (tally[k ?? 'kept'] ?? 0) + 1;
  console.log(`drivers: ${drivers.length} looks from one; vertices by kind ${JSON.stringify(tally)}`);
}
for (const [key, kind] of BODIES) {
  const e = man.kinds[key], [file, node] = formOf(key);
  let near = null;
  const r = await addGlb(part, file, { nodes: [node], materials: man.materials, override, reshape: (n, geo) => (near = simplify(KEEP[kind], thinned)(n, geo)) });
  const body = r.meshes.get(node);
  part.json.meshes[body].name = `${key} body`;
  let got = null;
  const [wf, wn] = formOf(`${key}.wheel`), w = await addGlb(part, wf, { nodes: [wn], materials: man.materials, override, reshape: (n, geo) => { got = geo; return geo; } });
  const wheel = w.meshes.get(wn);
  part.json.meshes[wheel].name = `${key} wheel`;
  const hubs = e.wheels, seat = driverSeat(await carShape(file, node));
  // the rear wheels as one mesh, the two of them about the middle of their axle: they turn together and never steer (one place fewer for each car)
  part.mesh({ name: `${key} rear`, ...axle(got, hubs[2][0], hubs[3][0]) });
  const far = simplify(WHOLE[kind], thinned)(`${key} whole`, whole(near, got, hubs)), one = far.m16.every((m) => m === far.m16[0]);
  const wholeMesh = part.mesh({ name: `${key} whole`, pos: far.pos, nrm: far.nrm, uv: far.uv, col: far.col, idx: far.idx, ...(one ? { mat: far.m16[0] } : { mats: far.m16 }) });
  moving.push(`${key} body`, `${key} wheel`, `${key} rear`, `${key} whole`);
  bodies.push({
    key, kind, body: `${key} body`, wheel: `${key} wheel`, rear: `${key} rear`, whole: `${key} whole`, length: r2(e.size[2]), width: r2(e.size[0]), height: r2(e.size[1]), base: r2(Math.abs(hubs[0][2] - hubs[2][2])), front: r2(e.max[2]), back: r2(-e.min[2]),
    hubs, radius: e.radius ?? 0.33, share: SHARE[kind], own: e.lods[0].slots.some((s) => s.startsWith('paint_')), seat, lamp: [0, r2(e.size[1] * 0.42), r2(e.max[2] - 0.15)],
    driver: seat ? seat.wheel.map((v, i) => r2(v - sat[i])) : null, kerb: kind === 'bus',
    tris: part.json.meshes[body].tris, wheelTris: part.json.meshes[wheel].tris, wholeTris: part.json.meshes[wholeMesh].tris,
  });
}
// cable cars: one mesh each (their wheels are in it and hardly seen), the near form of the library; slow, on their slots in the middle of the street
for (const key of CABLE) {
  const e = man.kinds[key];
  if (!e) continue;
  for (const f of [e.near, e.mid, e.glb].filter(Boolean)) { const file = join(man.dir, f); if (existsSync(file) && !nodeSets.has(file)) nodeSets.set(file, new Set((await openGlb(file)).json.nodes.map((n) => n.name))); }
  const [file, node] = formOf(key, 1), r = await addGlb(part, file, { nodes: [node], materials: man.materials, override });
  const m = r.meshes.get(node);
  part.json.meshes[m].name = `${key} body`;
  moving.push(`${key} body`);
  const max = e.max ?? [e.size[0] / 2, e.size[1], e.size[2] / 2];
  bodies.push({ key, kind: 'cable', body: `${key} body`, wheel: null, rear: null, whole: null, length: r2(e.size[2]), width: r2(e.size[0]), height: r2(e.size[1]), base: r2(e.size[2] * 0.55), front: r2(max[2]), back: r2(e.size[2] - max[2]),
    hubs: null, radius: 0.33, share: 0, own: true, seat: null, lamp: [0, 1.2, r2(max[2] - 0.1)], driver: null, vmax: 4.2, kerb: false, tris: part.json.meshes[m].tris });
}

/**
 * A streetcar of our own for the F line, plain: a body with rounded ends in the paint of the instance (car_paint) under a cream belt, a band of windows,
 * a grey roof, two trucks, lamps, and the trolley pole trailing up to the wire (5.5 m). Metres; x to the right, y up, z forward, the middle at the origin.
 */
/** the streetcar's trolley pole: z of its base, z and height of its shoe on the wire (traffic.ts sparks there) */
const POLE = [-3.4, -7.4, 5.47];
function streetcar() {
  const L = 14.6, H = L / 2, mats = {
    paint: part.material({ name: 'streetcar paint', family: 'car_paint', base: [1, 1, 1], rough: 1, metal: 1, p: [0, 1, 0.55, 0.38, 0, 0, 0, 0, 0, 0, 0, 0] }),
    cream: part.material({ name: 'streetcar cream', base: [0.74, 0.69, 0.55], rough: 0.42, metal: 0 }),
    glass: part.material({ name: 'streetcar glass', base: [0.025, 0.03, 0.035], rough: 0.06, metal: 0 }),
    roof: part.material({ name: 'streetcar roof', base: [0.32, 0.32, 0.31], rough: 0.7, metal: 0 }),
    dark: part.material({ name: 'streetcar dark', base: [0.035, 0.035, 0.035], rough: 0.6, metal: 0.3 }),
    head: part.material({ name: 'streetcar head lamp', family: 'car_lamp', flags: ['lit'], base: [0.9, 0.9, 0.9], rough: 0.2, metal: 0, emit: LAMPS.head[1], p: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
    tail: part.material({ name: 'streetcar tail lamp', family: 'car_lamp', base: [0.5, 0.05, 0.03], rough: 0.2, metal: 0, emit: LAMPS.tail[1], p: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
    brake: part.material({ name: 'streetcar brake lamp', family: 'car_lamp', base: [0.5, 0.05, 0.03], rough: 0.2, metal: 0, emit: LAMPS.brake[1], p: [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  };
  const pos = [], nrm = [], idx = [], mat = [];
  const quad = (a, b, c, d, m) => {
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = d[0] - a[0], vy = d[1] - a[1], vz = d[2] - a[2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    const o = pos.length / 3;
    for (const p of [a, b, c, d]) { pos.push(...p); nrm.push(nx, ny, nz); }
    idx.push(o, o + 1, o + 2, o, o + 2, o + 3); mat.push(m, m);
  };
  const box = (x0, y0, z0, x1, y1, z1, m) => {
    quad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], m); quad([x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [x0, y0, z0], m);
    quad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], m); quad([x0, y0, z1], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], m);
    quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], m); quad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], m);
  };
  // the section (right half, from the skirt up to the middle of the roof) and the material above each point
  const sec = [[1.27, 0.5, 'dark'], [1.35, 0.66, 'paint'], [1.35, 1.78, 'cream'], [1.35, 1.92, 'glass'], [1.31, 2.62, 'cream'], [1.27, 2.86, 'roof'], [1.02, 3.04, 'roof'], [0.55, 3.13, 'roof'], [0, 3.16, null]];
  // stations along it: z, how wide the section is there (the ends round off), how low the roof comes down
  const st = [[-H, 0.5], [-H + 0.35, 0.72], [-H + 0.9, 0.88], [-H + 1.7, 0.97], [-H + 2.6, 1], [H - 2.6, 1], [H - 1.7, 0.97], [H - 0.9, 0.88], [H - 0.35, 0.72], [H, 0.5]];
  const P = (k, s, side) => [side * sec[k][0] * st[s][1], sec[k][1], st[s][0]];
  for (let s = 0; s + 1 < st.length; s++) for (let k = 0; k + 1 < sec.length; k++) {
    const m = mats[sec[k][2]];
    quad(P(k, s, 1), P(k + 1, s, 1), P(k + 1, s + 1, 1), P(k, s + 1, 1), m);                 // the right side, outwards
    quad(P(k, s + 1, -1), P(k + 1, s + 1, -1), P(k + 1, s, -1), P(k, s, -1), m);             // the left
  }
  // the ends: each band closed flat across
  for (const [s, f] of [[0, -1], [st.length - 1, 1]]) for (let k = 0; k + 1 < sec.length; k++) {
    const a = P(k, s, -1), b = P(k, s, 1), c = P(k + 1, s, 1), d = P(k + 1, s, -1), m = mats[sec[k][2]];
    if (f > 0) quad(a, b, c, d, m); else quad(b, a, d, c, m);
  }
  quad(P(0, 0, -1), P(0, 0, 1), P(0, st.length - 1, 1), P(0, st.length - 1, -1), mats.dark);   // the floor
  for (const z of [-4.6, 4.6]) { box(-1.15, 0.12, z - 1.1, 1.15, 0.52, z + 1.1, mats.dark); for (const x of [-1.0, 1.0]) for (const dz of [-0.8, 0.8]) box(x - 0.08, 0, z + dz - 0.34, x + 0.08, 0.68, z + dz + 0.34, mats.dark); }
  box(-0.17, 1.12, H - 0.02, 0.17, 1.4, H + 0.04, mats.head);                                                   // the head lamp, in the middle of the dash
  for (const x of [-0.85, 0.85]) { box(x - 0.11, 1.0, -H - 0.04, x + 0.11, 1.18, -H + 0.02, mats.tail); box(x - 0.11, 1.2, -H - 0.04, x + 0.11, 1.34, -H + 0.02, mats.brake); }
  box(-1.36, 0.58, -H + 1.0, 1.36, 0.66, H - 1.0, mats.cream);                                                  // the bumper line along the skirt
  // the trolley pole: from its base behind the middle of the roof back and up to the wire, trailing as a pole does (the shoe a little behind the car's end);
  // built from the shoe down so that its faces look outwards
  box(-0.25, 3.16, POLE[0] - 0.4, 0.25, 3.32, POLE[0] + 0.4, mats.dark);
  const p0 = [0, POLE[2] - 0.02, POLE[1]], p1 = [0, 3.3, POLE[0]], seg = 6;
  for (let k = 0; k < seg; k++) {
    const a = k / seg, b = (k + 1) / seg, A = p0.map((v, i) => v + (p1[i] - v) * a), B = p0.map((v, i) => v + (p1[i] - v) * b), r = 0.035;
    quad([A[0] + r, A[1], A[2]], [A[0] + r, A[1] + 2 * r, A[2]], [B[0] + r, B[1] + 2 * r, B[2]], [B[0] + r, B[1], B[2]], mats.dark);
    quad([B[0] - r, B[1], B[2]], [B[0] - r, B[1] + 2 * r, B[2]], [A[0] - r, A[1] + 2 * r, A[2]], [A[0] - r, A[1], A[2]], mats.dark);
    quad([A[0] - r, A[1] + 2 * r, A[2]], [B[0] - r, B[1] + 2 * r, B[2]], [B[0] + r, B[1] + 2 * r, B[2]], [A[0] + r, A[1] + 2 * r, A[2]], mats.dark);
    quad([A[0] + r, A[1], A[2]], [B[0] + r, B[1], B[2]], [B[0] - r, B[1], B[2]], [A[0] - r, A[1], A[2]], mats.dark);   // underneath, seen from the street
  }
  box(-0.06, POLE[2] - 0.05, POLE[1] - 0.12, 0.06, POLE[2] + 0.05, POLE[1] + 0.13, mats.dark);                 // its shoe
  return { pos: Float32Array.from(pos), nrm: Float32Array.from(nrm), idx: Uint32Array.from(idx), mats: Uint16Array.from(mat), L };
}
{
  const s = streetcar(), m = part.mesh({ name: 'streetcar body', pos: s.pos, nrm: s.nrm, idx: s.idx, mats: s.mats });
  moving.push('streetcar body');
  bodies.push({ key: 'streetcar', kind: 'streetcar', body: 'streetcar body', wheel: null, rear: null, whole: null, length: s.L, width: 2.72, height: 3.16, base: 9.2, front: s.L / 2, back: s.L / 2,
    hubs: null, radius: 0.34, share: 0, own: false, seat: null, lamp: [0, 1.26, s.L / 2], driver: null, vmax: 12, kerb: false, tris: part.json.meshes[m].tris, pole: [0, POLE[2], POLE[1]],
    // the F line's cars in the colours of the cities they came from (invented here): greens, orange, cream, maroon, blue
    paints: [[0x2f6b3f, 3], [0x4f7f3a, 2], [0xc8642a, 2], [0xd8b65a, 2], [0x7a2328, 2], [0x2c4f7c, 2], [0x8a8f3c, 1]] });
}

/**
 * The blue-white flash where the pole's shoe leaves the wire for a moment (at crossings and switches of the overhead, and now and then on the plain wire):
 * a small bright core and spikes thrown out and down, each two crossed blades lit from both sides. Lit, casts nothing; traffic.ts puts it at the shoe.
 */
function sparkMesh() {
  const mat = part.material({ name: 'trolley spark', base: [0.6, 0.7, 0.9], rough: 0.3, metal: 0, flags: ['lit', 'nocast'], emit: [80000, 95000, 130000] });
  const pos = [], nrm = [], idx = [];
  const tri = (a, b, c) => {                                                 // both sides
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    for (const [p, q, r, f] of [[a, b, c, 1], [a, c, b, -1]]) { const o = pos.length / 3; for (const v of [p, q, r]) { pos.push(...v); nrm.push(nx * f, ny * f, nz * f); } idx.push(o, o + 1, o + 2); }
  };
  const C = 0.05, O = [[C, 0, 0], [-C, 0, 0], [0, C, 0], [0, -C, 0], [0, 0, C], [0, 0, -C]];
  for (const x of [0, 1]) for (const y of [2, 3]) for (const z of [4, 5]) tri(O[x], O[y], O[z]);      // the core
  let seed = 11;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  for (let k = 0; k < 14; k++) {
    // a direction, more often down and out than up; a length; two blades across it
    const up = rnd() < 0.25, y = up ? 0.15 + rnd() * 0.6 : -(0.1 + rnd() * 0.9), a = rnd() * Math.PI * 2, h = Math.sqrt(Math.max(0, 1 - y * y));
    const d = [Math.cos(a) * h, y, Math.sin(a) * h], len = 0.14 + rnd() * rnd() * 0.5, w = 0.012 + rnd() * 0.012;
    const s1 = Math.abs(d[1]) < 0.9 ? [d[2], 0, -d[0]] : [1, 0, 0], l1 = Math.hypot(...s1); s1[0] /= l1; s1[1] /= l1; s1[2] /= l1;
    const s2 = [d[1] * s1[2] - d[2] * s1[1], d[2] * s1[0] - d[0] * s1[2], d[0] * s1[1] - d[1] * s1[0]];
    const tip = d.map((v) => v * len);
    for (const s of [s1, s2]) tri(s.map((v) => v * w), tip, s.map((v) => -v * w));
  }
  const m = part.mesh({ name: 'trolley spark', pos: Float32Array.from(pos), nrm: Float32Array.from(nrm), idx: Uint32Array.from(idx), mat });
  moving.push('trolley spark');
  return { name: 'trolley spark', tris: part.json.meshes[m].tris };
}
const spark = sparkMesh();

// ---------------------------------------------------------------- riders: bicycles of our own, for the crowd's riders

/**
 * The bicycle the crowd's ride clips are made for (export/walkers_ride.py BIKE, moves_walkers.json `bike`), at size 1: metres, x to the right, y up, z
 * forward, the ground under the wheels, z = 0 midway between the axles. Wheels (outside of the tyre), the axles' z, the cranks' axle (y, z), the crank,
 * the pedals' middles out from the middle and their tops over the spindle, the saddle's top under the sitting bones (y, z; its nose 0.18 ahead and 1 cm
 * lower), a grip's middle (x either side, y, z; a flat bar along x), metres a turn of the cranks. traffic.ts places the rider (road.riders) and turns the
 * cranks and pedals by these.
 */
const BIKE = { wheel_r: 0.34, axles: [-0.53, 0.53], bb: [0.28, -0.09], crank: 0.17, pedal_x: 0.125, pedal_top: 0.012, sit: [0.894, -0.34], grip: [0.27, 1.02, 0.27], metres: 5.2 };
/** Frames of the bicycles: their own paint per rider (car_paint, the instance's word), town colours. */
const BIKE_PAINTS = [[0x16171a, 6], [0xe8e6df, 3], [0x1f2f4f, 3], [0x8f1f22, 2], [0x9fc9b8, 2], [0x4d5a3a, 2], [0xd9cfb4, 2], [0x6d7378, 3], [0xc8582a, 1], [0x7fa6c8, 2], [0x2f5d47, 1], [0xb8b9b4, 2], [0xd4a62a, 1]];
const bikeMats = {
  paint: part.material({ name: 'bicycle paint', family: 'car_paint', base: [1, 1, 1], rough: 1, metal: 1, p: [0, 1, 0.55, 0.38, 0, 0, 0, 0, 0, 0, 0, 0] }),
  rubber: part.material({ name: 'bicycle rubber', base: [0.022, 0.022, 0.022], rough: 0.86, metal: 0 }),
  alloy: part.material({ name: 'bicycle alloy', base: [0.72, 0.73, 0.75], rough: 0.28, metal: 1 }),
  steel: part.material({ name: 'bicycle steel', base: [0.16, 0.16, 0.16], rough: 0.42, metal: 1 }),
  black: part.material({ name: 'bicycle black', base: [0.03, 0.03, 0.032], rough: 0.5, metal: 0 }),
  saddle: part.material({ name: 'bicycle saddle', base: [0.035, 0.03, 0.026], rough: 0.58, metal: 0 }),
  front: part.material({ name: 'bicycle lamp', family: 'car_lamp', base: [0.85, 0.85, 0.85], rough: 0.2, metal: 0, emit: [9000, 9000, 8400], p: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  // the rear lamp burns when the program sets the left blinker's bit: steady, or flashing, as the rider has it
  back: part.material({ name: 'bicycle rear lamp', family: 'car_lamp', base: [0.45, 0.04, 0.03], rough: 0.2, metal: 0, emit: [1500, 60, 25], p: [3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
};

/** A mesh under construction: positions, normals, triangles and each one's material; flat pieces (shared corners only within a piece). */
function geom() {
  const g = { pos: [], nrm: [], idx: [], mat: [] };
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  /** a vertex with its normal; returns its number */
  g.v = (p, n) => { g.pos.push(p[0], p[1], p[2]); n = unit(n); g.nrm.push(n[0], n[1], n[2]); return g.pos.length / 3 - 1; };
  g.tri = (a, b, c, m) => { g.idx.push(a, b, c); g.mat.push(m); };
  /** a flat quad a b c d (counter-clockwise seen from outside) */
  g.quad = (a, b, c, d, m, two = false) => {
    const n = unit(cross(sub(b, a), sub(d, a))), o = [g.v(a, n), g.v(b, n), g.v(c, n), g.v(d, n)];
    g.tri(o[0], o[1], o[2], m); g.tri(o[0], o[2], o[3], m);
    if (two) { const k = n.map((x) => -x), p = [g.v(a, k), g.v(b, k), g.v(c, k), g.v(d, k)]; g.tri(p[0], p[2], p[1], m); g.tri(p[0], p[3], p[2], m); }
  };
  /** a round tube along the points of `line` (radius r, or r[i] at each), `sides` round, smooth; ends closed when `caps` */
  g.tube = (line, r, m, sides = 8, caps = true) => {
    const rad = (i) => (Array.isArray(r) ? r[i] : r), rings = [];
    for (let i = 0; i < line.length; i++) {
      const a = line[Math.max(0, i - 1)], b = line[Math.min(line.length - 1, i + 1)], t = unit(sub(b, a));
      const ref = Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], u = unit(cross(t, ref)), w = cross(t, u), ring = [];
      for (let k = 0; k < sides; k++) { const an = (k / sides) * Math.PI * 2, c = Math.cos(an), s = Math.sin(an), n = [u[0] * c + w[0] * s, u[1] * c + w[1] * s, u[2] * c + w[2] * s]; ring.push(g.v([line[i][0] + n[0] * rad(i), line[i][1] + n[1] * rad(i), line[i][2] + n[2] * rad(i)], n)); }
      rings.push(ring);
    }
    for (let i = 0; i + 1 < rings.length; i++) for (let k = 0; k < sides; k++) { const k2 = (k + 1) % sides, a = rings[i][k], b = rings[i][k2], c = rings[i + 1][k2], d = rings[i + 1][k]; g.tri(a, d, c, m); g.tri(a, c, b, m); }
    if (caps) for (const [i, f] of [[0, -1], [line.length - 1, 1]]) {
      const a = line[Math.max(0, i - 1)], b = line[Math.min(line.length - 1, i + 1)], t = unit(sub(b, a)).map((x) => x * f), c = g.v(line[i], t), ring = rings[i].map((v) => g.v(g.pos.slice(v * 3, v * 3 + 3), t));
      for (let k = 0; k < sides; k++) { const k2 = (k + 1) % sides; if (f > 0) g.tri(c, ring[k2], ring[k], m); else g.tri(c, ring[k], ring[k2], m); }
    }
  };
  /** a box between corners */
  g.box = (x0, y0, z0, x1, y1, z1, m) => {
    g.quad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], m); g.quad([x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [x0, y0, z0], m);
    g.quad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], m); g.quad([x0, y0, z1], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], m);
    g.quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], m); g.quad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], m);
  };
  /** a ring about the x axis through (y, z): radius R, its section a circle of radius r (a torus), `n` round and `k` across; at x */
  g.torus = (x, cy, cz, R, r, m, n = 32, k = 8) => {
    const id = [];
    for (let i = 0; i <= n; i++) { const a = (i / n) * Math.PI * 2, row = []; for (let j = 0; j < k; j++) { const b = (j / k) * Math.PI * 2, d = R + r * Math.cos(b); row.push(g.v([x + r * Math.sin(b), cy + d * Math.cos(a), cz + d * Math.sin(a)], [Math.sin(b), Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a)])); } id.push(row); }
    for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) { const j2 = (j + 1) % k; g.tri(id[i][j], id[i + 1][j], id[i + 1][j2], m); g.tri(id[i][j], id[i + 1][j2], id[i][j2], m); }
  };
  /** a flat ring (annulus) across x at x, both sides: radii r0 < r1 about (y, z) */
  g.disc = (x, cy, cz, r0, r1, m, n = 32) => {
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2, b = ((i + 1) / n) * Math.PI * 2, P = (r, t) => [x, cy + r * Math.cos(t), cz + r * Math.sin(t)];
      g.quad(P(r0, a), P(r0, b), P(r1, b), P(r1, a), m, true);
    }
  };
  g.out = () => ({ pos: Float32Array.from(g.pos), nrm: Float32Array.from(g.nrm), idx: Uint32Array.from(g.idx), m16: Uint16Array.from(g.mat) });
  return g;
}
const lerp3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const arcYZ = (x, cy, cz, R, a0, a1, n) => Array.from({ length: n + 1 }, (_, i) => { const a = a0 + ((a1 - a0) * i) / n; return [x, cy + R * Math.cos(a), cz + R * Math.sin(a)]; });

/**
 * A town bicycle at size 1 (BIKE's frame), in three styles: 0 a diamond frame with black mudguards, a rack and a chain guard; 1 a step-through frame with
 * mudguards in its paint; 2 a diamond frame, bare. Returns its pieces: the frame with all that doesn't turn (fork, bar, saddle, mudguards, chain, lamps),
 * the wheel (both; it spins about its axle), the cranks with the chainring about their axle (the right one straight up), a pedal about its spindle (its
 * top 0.012 over it, the toes toward +z).
 */
function bicycle(style) {
  const M = bikeMats, R = BIKE.wheel_r, [ar, af] = BIKE.axles, [bby, bbz] = BIKE.bb, [sy, sz] = BIKE.sit, [gx, gy, gz] = BIKE.grip;
  const F = geom();
  const BB = [0, bby, bbz], RA = [0, R, ar], FA = [0, R, af];
  // the head: the steering axis at 70 degrees, through the front axle 4.5 cm behind it; the head tube between 0.70 and 0.88 up
  const head = (y) => { const t = (y - R) / Math.tan((70 * Math.PI) / 180); return [0, y, af - 0.048 - t]; };
  const H0 = head(0.70), H1 = head(0.88), seatTop = [0, 0.75, bbz + (0.75 - bby) * -0.33], post = [0, sy - 0.035, bbz + (sy - 0.035 - bby) * -0.33];
  F.tube([H0, H1], 0.019, M.paint, 10);                                                     // head tube
  F.tube([BB, seatTop], 0.016, M.paint, 10);                                                // seat tube
  if (style === 1) F.tube([lerp3(H0, H1, 0.3), [0, 0.52, 0.18], [0, 0.40, 0.02], lerp3(BB, seatTop, 0.25)], 0.022, M.paint, 10);   // the low tube of a step-through
  else F.tube([seatTop, lerp3(H0, H1, 0.82)], 0.015, M.paint, 10);                         // top tube
  F.tube([BB, lerp3(H0, H1, 0.12)], 0.02, M.paint, 10);                                     // down tube
  for (const x of [-1, 1]) {
    F.tube([[x * 0.012, bby, bbz], [x * 0.062, R, ar + 0.01]], 0.0095, M.paint, 8);        // chain stays
    F.tube([[x * 0.012, seatTop[1] - 0.02, seatTop[2] - 0.01], [x * 0.062, R + 0.012, ar + 0.012]], 0.008, M.paint, 8);   // seat stays
    F.tube([[x * 0.04, H0[1] - 0.03, H0[2] + 0.01], [x * 0.052, R + 0.12, af - 0.03], [x * 0.052, R, af]], 0.011, M.paint, 8);   // fork legs
  }
  F.box(-0.05, H0[1] - 0.045, H0[2] - 0.02, 0.05, H0[1] - 0.015, H0[2] + 0.03, M.paint);   // fork crown
  F.tube([[0, bby, bbz], [0.0, bby, bbz]].map((p, i) => [i ? 0.045 : -0.045, p[1], p[2]]), 0.021, M.paint, 10);   // bottom bracket shell
  // seat post and saddle: the broad back 0.07 behind the sitting point, the nose 0.18 ahead of it and a centimetre lower
  F.tube([lerp3(BB, seatTop, 0.9), post], 0.0135, M.alloy, 8);
  {
    const st = [[sz - 0.075, 0.085, -0.002], [sz - 0.05, 0.09, 0], [sz, 0.08, 0], [sz + 0.05, 0.055, 0.003], [sz + 0.11, 0.032, 0.006], [sz + 0.18, 0.02, 0.01]];
    const ring = (z, w, dy) => Array.from({ length: 10 }, (_, k) => { const a = (k / 10) * Math.PI * 2, c = Math.cos(a), s = Math.sin(a); return [w * c, sy - dy - 0.022 + 0.022 * (s > 0 ? s ** 0.4 : -((-s) ** 1.2)), z]; });
    const rings = st.map(([z, w, dy]) => ring(z, w, dy));
    for (let i = 0; i + 1 < rings.length; i++) for (let k = 0; k < 10; k++) { const k2 = (k + 1) % 10; F.quad(rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k], M.saddle); }
    const back = rings[0], cb = [0, sy - 0.022, st[0][0]];
    for (let k = 0; k < 10; k++) { const k2 = (k + 1) % 10, n = [0, 0, -1], a = F.v(cb, n), b = F.v(back[k2], n), c = F.v(back[k], n); F.tri(a, b, c, M.saddle); }
    const tip = rings.at(-1), ct = [0, sy - 0.03, st.at(-1)[0] + 0.01];
    for (let k = 0; k < 10; k++) { const k2 = (k + 1) % 10, n = [0, 0, 1], a = F.v(ct, n), b = F.v(tip[k], n), c = F.v(tip[k2], n); F.tri(a, b, c, M.saddle); }
    F.tube([[-0.03, sy - 0.045, sz - 0.06], [-0.012, sy - 0.05, sz + 0.12]], 0.004, M.steel, 6); F.tube([[0.03, sy - 0.045, sz - 0.06], [0.012, sy - 0.05, sz + 0.12]], 0.004, M.steel, 6);   // rails
  }
  // stem up the steering axis and back to the bar; a flat bar along x with grips round their middles at x +-0.27, brake levers ahead of them
  const quill = head(0.97);
  F.tube([H1, quill, [0, gy, gz + 0.02]], 0.0125, M.alloy, 8);
  F.tube([[-0.33, gy, gz], [0.33, gy, gz]], 0.011, M.alloy, 10);
  for (const x of [-1, 1]) {
    F.tube([[x * (gx - 0.065), gy, gz], [x * (gx + 0.065), gy, gz]], 0.0165, M.black, 10);
    F.tube([[x * (gx - 0.09), gy + 0.005, gz + 0.01], [x * (gx - 0.02), gy - 0.012, gz + 0.075]], 0.006, M.steel, 6);
  }
  // mudguards (styles 0 and 1) a little outside the tyres, a rack over the back one (0), the chain on the right, and a guard over it (0, 1)
  if (style !== 2) {
    const m = style === 1 ? M.paint : M.black;
    for (const [cz, a0, a1] of [[ar, 0.3, -2.2], [af, -2.0, 0.6]]) {             // (z = the axle's + R sin a: the back one over the top and down behind)
      const arc = arcYZ(0, R, cz, R + 0.035, a0, a1, 18);
      for (let i = 0; i + 1 < arc.length; i++) { const a = arc[i], b = arc[i + 1]; F.quad([-0.03, a[1], a[2]], [0.03, a[1], a[2]], [0.03, b[1], b[2]], [-0.03, b[1], b[2]], m, true); }
    }
  }
  if (style === 0) {
    const y = 0.74;
    for (const x of [-0.07, 0.07]) { F.tube([[x, y, ar - 0.2], [x, y, ar + 0.2]], 0.006, M.black, 6); F.tube([[x, y, ar - 0.17], [x * 0.9, R + 0.01, ar - 0.01]], 0.005, M.black, 6); }
    for (const z of [ar - 0.18, ar - 0.05, ar + 0.08, ar + 0.19]) F.tube([[-0.07, y, z], [0.07, y, z]], 0.005, M.black, 6);
    F.tube([[-0.07, y, ar + 0.19], [0, seatTop[1] - 0.06, seatTop[2] - 0.02], [0.07, y, ar + 0.19]], 0.005, M.black, 6);
  }
  {
    const cx = 0.05, top = [cx, bby + 0.09, bbz], bot = [cx, bby - 0.09, bbz], cTop = [cx, R + 0.035, ar], cBot = [cx, R - 0.035, ar];
    F.tube([top, cTop], 0.0035, M.steel, 5, false); F.tube([bot, cBot], 0.0035, M.steel, 5, false);
    F.tube(arcYZ(cx, R, ar, 0.035, 0, -Math.PI, 6), 0.0035, M.steel, 5, false);           // round the back of the sprocket
    F.disc(cx, R, ar, 0.012, 0.038, M.steel, 16);                                           // the sprocket
    if (style !== 2) {                                                                       // the guard: over the top run, and round the front of the chainring
      const run = [[cx, bby + 0.115, bbz - 0.02], [cx, R + 0.065, ar + 0.13]], arc = arcYZ(cx, bby, bbz, 0.115, -0.15, 1.3, 8), band = (a, b) => F.quad([a[0] - 0.02, a[1], a[2]], [a[0] + 0.03, a[1], a[2]], [b[0] + 0.03, b[1], b[2]], [b[0] - 0.02, b[1], b[2]], M.black, true);
      band(run[1], run[0]); for (let i = 0; i + 1 < arc.length; i++) band(arc[i], arc[i + 1]);
    }
  }
  // brakes: callipers at the crown and the bridge; the lamps: one on the fork crown, a red one on the back mudguard (or the seat post)
  F.box(-0.045, H0[1] - 0.075, H0[2] + 0.02, 0.045, H0[1] - 0.05, H0[2] + 0.05, M.steel);
  F.box(-0.045, R + R - 0.02, ar + 0.04, 0.045, R + R + 0.005, ar + 0.07, M.steel);
  // (the front one ahead of the stem under the bar; the back one under the rack's end, on the mudguard's tail, or on the seat post)
  const fl = [0, gy - 0.035, gz + 0.06], rl = style === 0 ? [0, 0.705, ar - 0.215] : style === 1 ? [0, 0.483, ar - 0.37] : [0, 0.62, bbz + (0.62 - bby) * -0.33 - 0.035];
  F.box(-0.024, fl[1] - 0.02, fl[2] - 0.025, 0.024, fl[1] + 0.02, fl[2] + 0.005, M.black); F.box(-0.019, fl[1] - 0.015, fl[2] + 0.004, 0.019, fl[1] + 0.015, fl[2] + 0.009, M.front);
  F.box(-0.022, rl[1] - 0.016, rl[2] - 0.002, 0.022, rl[1] + 0.016, rl[2] + 0.02, M.black); F.box(-0.017, rl[1] - 0.012, rl[2] - 0.008, 0.017, rl[1] + 0.012, rl[2] - 0.001, M.back);

  // the wheel about its axle: tyre, rim, hub, 32 spokes crossing
  const W = geom();
  W.torus(0, 0, 0, R - 0.019, 0.019, M.rubber, 40, 8);
  W.torus(0, 0, 0, R - 0.042, 0.009, M.alloy, 40, 6);
  W.tube([[-0.05, 0, 0], [0.05, 0, 0]], 0.012, M.steel, 10);
  for (const x of [-1, 1]) W.disc(x * 0.03, 0, 0, 0.012, 0.024, M.alloy, 12);
  for (let k = 0; k < 32; k++) {
    const side = k & 1 ? 1 : -1, a = (k / 32) * Math.PI * 2, b = a + side * 0.42, hub = [side * 0.03, 0.022 * Math.cos(b), 0.022 * Math.sin(b)], rim = [side * 0.004, (R - 0.05) * Math.cos(a), (R - 0.05) * Math.sin(a)];
    W.tube([hub, rim], 0.0011, M.alloy, 3, false);
  }
  // the cranks about their axle: the right arm straight up, the left straight down, the chainring on the right
  const C = geom();
  C.tube([[-0.08, 0, 0], [0.08, 0, 0]], 0.009, M.steel, 8);
  for (const s of [-1, 1]) C.tube([[s * 0.078, 0, 0], [s * 0.08, s * BIKE.crank, 0]], [0.014, 0.010], M.alloy, 8);
  C.disc(0.055, 0, 0, 0.078, 0.094, M.steel, 36);
  for (let k = 0; k < 5; k++) { const a = (k / 5) * Math.PI * 2 + 0.3; C.tube([[0.06, 0.012 * Math.cos(a), 0.012 * Math.sin(a)], [0.057, 0.08 * Math.cos(a), 0.08 * Math.sin(a)]], 0.005, M.alloy, 5, false); }
  // a pedal about its spindle (both the same): a platform 9 by 10 cm, its top 0.012 over the spindle
  const P = geom();
  P.tube([[-0.05, 0, 0], [0.05, 0, 0]], 0.006, M.steel, 6);
  P.box(-0.045, BIKE.pedal_top - 0.02, -0.05, 0.045, BIKE.pedal_top, 0.05, M.black);
  for (const z of [-0.05, 0.05]) P.box(-0.047, BIKE.pedal_top - 0.022, z - 0.004, 0.047, BIKE.pedal_top + 0.002, z + 0.004, M.steel);
  return { frame: F.out(), wheel: W.out(), cranks: C.out(), pedal: P.out(), lamps: { front: fl, back: rl } };
}
/** geometry {pos, nrm, idx, m16} moved by m (rows of 3x4, rigid) and put together with others */
function merge(list) {
  const nv = list.reduce((s, [g]) => s + g.pos.length / 3, 0), nt = list.reduce((s, [g]) => s + g.idx.length / 3, 0);
  const pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3), idx = new Uint32Array(nt * 3), m16 = new Uint16Array(nt);
  let v0 = 0, t0 = 0;
  for (const [g, m] of list) {
    const n = g.pos.length / 3;
    for (let i = 0; i < n; i++) for (let r = 0; r < 3; r++) {
      const x = g.pos[i * 3], y = g.pos[i * 3 + 1], z = g.pos[i * 3 + 2], a = g.nrm[i * 3], b = g.nrm[i * 3 + 1], c = g.nrm[i * 3 + 2];
      pos[(v0 + i) * 3 + r] = m[r * 4] * x + m[r * 4 + 1] * y + m[r * 4 + 2] * z + m[r * 4 + 3]; nrm[(v0 + i) * 3 + r] = m[r * 4] * a + m[r * 4 + 1] * b + m[r * 4 + 2] * c;
    }
    for (let t = 0; t < g.idx.length; t++) idx[t0 * 3 + t] = g.idx[t] + v0;
    m16.set(g.m16, t0);
    v0 += n; t0 += g.idx.length / 3;
  }
  return { pos, nrm, idx, m16 };
}
const riders = [];
for (const style of [0, 1, 2]) {
  const key = `bicycle.v${style}`, b = bicycle(style), mesh = (name, g) => { const one = g.m16.every((m) => m === g.m16[0]); return part.mesh({ name, pos: g.pos, nrm: g.nrm, idx: g.idx, ...(one ? { mat: g.m16[0] } : { mats: g.m16 }) }); };
  const R = BIKE.wheel_r, T = (x, y, z) => [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z];
  const parts = { body: mesh(`${key} body`, b.frame), wheel: mesh(`${key} wheel`, b.wheel), cranks: mesh(`${key} cranks`, b.cranks), pedal: mesh(`${key} pedal`, b.pedal) };
  // far away: all of it as it stands with the right crank up, thinned
  const all = merge([[b.frame, T(0, 0, 0)], [b.wheel, T(0, R, BIKE.axles[0])], [b.wheel, T(0, R, BIKE.axles[1])], [b.cranks, T(0, BIKE.bb[0], BIKE.bb[1])],
    [b.pedal, T(BIKE.pedal_x, BIKE.bb[0] + BIKE.crank, BIKE.bb[1])], [b.pedal, T(-BIKE.pedal_x, BIKE.bb[0] - BIKE.crank, BIKE.bb[1])]]);
  const far = simplify(2500, thinned)(`${key} whole`, all), wm = mesh(`${key} whole`, far);
  moving.push(`${key} body`, `${key} wheel`, `${key} cranks`, `${key} pedal`, `${key} whole`);
  const tris = (k) => part.json.meshes[k].tris;
  riders.push({
    key, kind: 'bike', body: `${key} body`, wheel: `${key} wheel`, rear: `${key} wheel`, whole: `${key} whole`, cranks: `${key} cranks`, pedal: `${key} pedal`,
    length: r2(BIKE.axles[1] - BIKE.axles[0] + 2 * R + 0.06), width: 0.66, height: 1.12, base: r2(BIKE.axles[1] - BIKE.axles[0]), front: r2(BIKE.axles[1] + R + 0.03), back: r2(-BIKE.axles[0] + R + 0.03),
    hubs: [[0, R, BIKE.axles[1]], [0, R, BIKE.axles[1]], [0, R, BIKE.axles[0]], [0, R, BIKE.axles[0]]], radius: R, share: style === 0 ? 1.2 : 1, own: false, seat: null, lamp: b.lamps.front, driver: null,
    vmax: 7.5, kerb: false, bike: true, paints: BIKE_PAINTS, tris: tris(parts.body), wheelTris: tris(parts.wheel), crankTris: tris(parts.cranks), pedalTris: tris(parts.pedal), wholeTris: tris(wm),
  });
}

// ---------------------------------------------------------------- the lit lenses of the library's signal heads

const lensMats = new Map();
function lensMaterial(slot) {
  if (!lensMats.has(slot)) {
    const d = man.materials[slot] ?? {}, [nits, c] = LIT[slot];
    lensMats.set(slot, part.material({ name: `lit ${slot}`, base: (d.color && typeof d.color !== 'string') ? d.color : [0.2, 0.2, 0.2], rough: 0.25, metal: 0, flags: ['lit', 'nocast'], emit: c.map((v) => +(v * nits).toFixed(1)) }));
  }
  return lensMats.get(slot);
}
/** form (node name) -> the meshes of LENS_ORDER, or null where it has no such lens; none where the heads of parts props@i_j shine by themselves (unless SF_LENSES=traffic) */
const forms = {};
let lensTris = 0;
for (const [key, e] of Object.entries(man.kinds)) {
  if (CARD) break;
  if (!/^signal_head/.test(key) || !e.lods) continue;
  for (const l of [0, 1]) {
    const node = e.lods[Math.min(l, e.lods.length - 1)]?.node;
    if (!node || forms[node]) continue;
    let file = null;
    for (const f of [e.near, e.mid, e.glb].filter(Boolean)) { const p = join(man.dir, f); if (!existsSync(p)) continue; if (!nodeSets.has(p)) nodeSets.set(p, new Set((await openGlb(p)).json.nodes.map((n) => n.name))); if (nodeSets.get(p).has(node)) { file = p; break; } }
    if (!file) continue;
    const got = await lensesOf(file, node);
    forms[node] = LENS_ORDER.map((slots) => {
      if (!slots.every((s) => got[s])) return null;
      const pos = [], nrm = [], idx = [], mats = [];
      for (const s of slots) { const g = got[s], base = pos.length / 3; pos.push(...g.pos); nrm.push(...g.nrm); for (const v of g.idx) idx.push(base + v); for (let t = 0; t < g.idx.length / 3; t++) mats.push(lensMaterial(s)); }
      const name = `lens ${node} ${slots.join('+')}`;
      part.mesh({ name, pos: Float32Array.from(pos), nrm: Float32Array.from(nrm), idx: Uint32Array.from(idx), ...(new Set(mats).size > 1 ? { mats: Uint16Array.from(mats) } : { mat: mats[0] }) });
      moving.push(name);
      lensTris += idx.length / 3;
      return name;
    });
  }
}

// ---------------------------------------------------------------- transit lines

/** Muni's routes, each way of each line, as the turns its vehicles take (traffic_net.mjs). */
const routes = transitLines(N, RAW);

// ---------------------------------------------------------------- moves.json

const PAINT = [[0xeceae5, 21], [0x17181b, 17], [0x4c5054, 15], [0x9ea2a5, 14], [0x2a2d31, 7], [0x1d2f4d, 7], [0x2f5b8c, 4], [0x6e1416, 5], [0xb3282a, 2],
  [0x35443a, 2], [0x5d6b52, 1], [0x8a7d66, 2], [0xc9c0ad, 2], [0x7f3a1d, 1], [0xd9a520, 0.5], [0x71858f, 2],
  // as many colours as the parked cars (props.mjs COLOURFUL)
  [0x7a1f22, 2], [0x9b2a1f, 2], [0x23466b, 2], [0x3c6e8f, 2], [0x2e4a3a, 2], [0x5f7a52, 1.5], [0xb89b6a, 1.5], [0x8c5a2b, 1], [0xd8c7a0, 1.5], [0x4b2e4f, 1], [0x1f5c5a, 1.5], [0xc46a2a, 1], [0xe2c13a, 0.7], [0x6c8f9e, 2], [0x5a3a22, 1], [0x30507a, 2]];
const names = gather(part.dir);
const data = {
  why: 'part traffic: engine/src/moves/traffic.ts', frame: 'scene: world minus ORIGIN, metres; y world', origin: ORIGIN,
  bodies, drivers, paints: PAINT, clear: CLEAR, forms, routes,
  /** the flash at the streetcar's shoe (bodies[].pole) */
  spark: spark.name,
  /** people on bicycles: their lanes' tiles (moves.bikes.<i>_<j>.json), their bodies, how many ride near the eye by day and from midnight to five */
  ...(riders.length ? { bikes: { tiles: bikeList(names), bodies: riders, cars: 20, night: 4, bike: BIKE } } : {}),
  /** the tiles that have a file moves.<i>_<j>.json (the page asks for no others) */
  tiles: tileList(names),
  /** seconds of the signal plans at time 0 of the program: the moment part props showed (props.mjs DEFAULT_TIME) */
  start: START,
  /** how many cars drive at a time by day, and from midnight to five (each takes 4 places: body, two front wheels, rear wheels; 24 more for drivers) */
  cars: 90, night: 36,
};
writeFileSync(join(part.dir, 'moves.json'), JSON.stringify(data));
part.json.moving = moving;
part.json.data = 'moves.json';
part.json.files = names;
part.done();

console.log(`bodies: ${bodies.map((b) => `${b.key} ${b.kind} ${b.tris}${b.wheelTris ? `+${b.wheelTris}, whole ${b.wholeTris}` : ''}`).join(', ')}`);
console.log(`bicycles: ${riders.map((b) => `${b.key} ${b.tris}, wheel ${b.wheelTris}, cranks ${b.crankTris}, pedal ${b.pedalTris}, whole ${b.wholeTris}`).join('; ')}`);
console.log(`thinned: ${thinned.join('; ')}`);
console.log(`lenses: ${Object.keys(forms).length} forms, ${lensTris} triangles; transit: ${routes.length} ways (${routes.filter((r) => r.kind === 'bus').length} bus, ${routes.filter((r) => r.kind === 'cable').length} cable car, ${routes.filter((r) => r.kind === 'streetcar').length} streetcar); tiles: ${data.tiles.length}${names.includes('moves.streams.bin') ? ', and the streams of the cars from afar' : ''}`);
console.log(`moves.json ${(JSON.stringify(data).length / 1e6).toFixed(2)} MB`);
