/** Lanes and turns of the city as paths that cars can follow, made from public/data/roadgraph.json and signals.json. */
export interface GraphNode { id: number; x: number; z: number; control: string; junction: number }
export interface GraphEdge {
  id: number; a: number; b: number; name: string; cls: string; oneway: boolean; speed: number; level: number; width: number;
  trim: [number, number]; ctl: { type: "none" | "stop" | "signal"; group?: string }[];
  lanes: { dir: number; offset: number; width: number; kind: string }[]; points: [number, number][];
  /** metres from the line to what stands along its right and its left side, where that is little (pipeline/streets_lanes.py) */
  clear?: [number | null, number | null];
}
export interface Approach { group: string; edge: number; end: number; stop: number; left: string | null }
export interface Graph { nodes: GraphNode[]; edges: GraphEdge[] }

export type Way = "straight" | "left" | "right" | "back";

/** A line that cars follow. Lanes lead to turns, a turn leads to one lane. */
export interface Path {
  id: number; pts: Float64Array; cum: Float64Array; len: number;
  /** Speed limit in m/s; for a turn what its curve allows. */
  speed: number;
  junction: number;                                // lanes: the one they run into; turns: the one they cross
  lane: Lane | null; turn: Turn | null;
  /** lanes: places that are taken more slowly than the rest, each with metres from the start and m/s; none in most */
  bends: Float32Array | null;
}
export interface Lane { edge: GraphEdge; dir: number; /** edge:dir:number among its drive lanes */ name: string; turns: Path[]; /** yield: a ramp's lane where it merges into a freeway's (with `freeways`) */ ctl: "none" | "stop" | "signal" | "yield"; group: string | null; left: string | null; stop: number; busy: number; /** metres to the left that a car can use (sim.ts) */ room?: number;
  /** with `freeways`: 1 it runs into a tunnel at its end, nothing on after it (a car is gone there); 2 it comes out of one at its start, nothing into it; 3 both */
  portal?: number }
export interface Turn { from: Path; to: Path; way: Way; conflicts: Path[] | null; /** how far along this turn it meets another one */ meets?: Map<Path, number>;
  /** The lanes on both sides of a junction are seldom in line. A car moves over before, on and after it: metres to the right of the lane's line, one number for each metre before the end
   *  of `from` and after the start of `to`. */
  lead: Float32Array | null; trail: Float32Array | null;
  /** `to` begins that much before the end of `from`: a car skips it */
  skip: number }

const MPH = 0.447, OFF_ROAD = new Set(["busway", "service", "motorway", "motorway_link", "trunk_link"]);
/** With `freeways`: these too, on the ground and on decks (level 1); only busways and service roads are left out, and tunnels. */
const OFF_ROAD_FREEWAYS = new Set(["busway", "service"]), FREEWAY = new Set(["motorway", "motorway_link", "trunk_link"]);
const BUSY: Record<string, number> = { trunk: 3, primary: 2.6, secondary: 2, tertiary: 1.3, residential: 0.55, living_street: 0.15 };
/** With `freeways` (a share of the cars that the eye beside a freeway sees there, not two thirds of them), and the links of the streets. */
const BUSY_FREEWAYS: Record<string, number> = { ...BUSY, motorway: 2.5, motorway_link: 1, trunk_link: 0.8, primary_link: 1.2, secondary_link: 1, tertiary_link: 0.7 };

/** How hard a car goes round a bend and over to another lane, m/s2. */
const BEND = 3, OVER = 2.2;
/** So far from a junction a car begins to move over for it. */
export const EASE = 16;
/** A long curve across a junction may leave a car so many metres beyond the outer lane of its way where it leaves one lane or comes to the next (moveOver()). */
const OFF_LANES = 5;

/** The highest speed for the sharpest place of a line, m/s: bends count over two metres, as a car's two axles take them. */
function pace(pts: ArrayLike<number>, side: number): number {
  let most = 0, j = 0, run = 0, hx = 0, hz = 0;
  const n = pts.length / 2;
  for (let i = 1; i < n; i++) {
    run += Math.hypot(pts[i * 2] - pts[i * 2 - 2], pts[i * 2 + 1] - pts[i * 2 - 1]);
    if (run < 2 && i < n - 1) continue;
    const x = pts[i * 2] - pts[j * 2], z = pts[i * 2 + 1] - pts[j * 2 + 1], l = Math.hypot(x, z);
    if (l < 0.5) continue;
    if (j) most = Math.max(most, Math.abs(Math.atan2(hx * z - hz * x, hx * x + hz * z)) / run);
    hx = x; hz = z; j = i; run = 0;
  }
  return Math.sqrt(side / Math.max(1e-4, most));
}

/** Without the corners that come of moving a line sideways where it has very short pieces: hooks and folds. */
function smooth(flat: number[]): number[] {
  for (let i = 1; i < flat.length / 2 - 1; i++) {
    const x = flat[i * 2], z = flat[i * 2 + 1], ax = x - flat[i * 2 - 2], az = z - flat[i * 2 - 1], bx = flat[i * 2 + 2] - x, bz = flat[i * 2 + 3] - z;
    const turn = Math.abs(Math.atan2(ax * bz - az * bx, ax * bx + az * bz));
    if (turn > 2 || (turn > 0.12 && Math.min(ax * ax + az * az, bx * bx + bz * bz) < 9)) { flat.splice(i * 2, 2); i = Math.max(0, i - 2); }
  }
  return flat;
}

/** Rounds the corners of a line (4 numbers and more) so that a car at `speed` goes round them, as far as its pieces are long enough; what is still sharp comes back as places and speeds. */
function round(flat: number[], speed: number): [number[], number[]] {
  const n = flat.length / 2, out = [flat[0], flat[1]], slow: number[] = [];
  let run = 0;
  const to = (x: number, z: number) => { const k = out.length; run += Math.hypot(x - out[k - 2], z - out[k - 1]); out.push(x, z); };
  for (let i = 1; i < n - 1; i++) {
    const x = flat[i * 2], z = flat[i * 2 + 1], ax = x - flat[i * 2 - 2], az = z - flat[i * 2 - 1], bx = flat[i * 2 + 2] - x, bz = flat[i * 2 + 3] - z, a = Math.hypot(ax, az), b = Math.hypot(bx, bz);
    const half = Math.tan(Math.abs(Math.atan2(ax * bz - az * bx, ax * bx + az * bz)) / 2);
    if (half < 0.012 || a < 1e-3 || b < 1e-3) { to(x, z); continue; }                        // less than 1.4 degrees
    const cut = Math.min(a * 0.48, b * 0.48, (half * speed * speed) / BEND, 1.2 / half, 14);  // no more than 60 cm off the corner
    const m = Math.min(6, Math.ceil(half * 14) + 1), v = Math.sqrt((BEND * cut) / half);
    if (v < speed * 0.97) slow.push(run, 0, v);
    const k = slow.length;
    for (let q = 0; q <= m; q++) { const t = q / m, u = 1 - t, e = -cut / a * u * u, f = cut / b * t * t; to(x + ax * e + bx * f, z + az * e + bz * f); }
    if (v < speed * 0.97) slow[k - 2] = run;                                                   // where it ends
  }
  to(flat[n * 2 - 2], flat[n * 2 - 1]);
  return [out, slow];
}

/** Name of the way from one lane to another, the same after every load. */
export const turnKey = (from: Path, to: Path): string => `${from.lane!.name}>${to.lane!.name}`;

function measure(pts: Float64Array): Float64Array {
  const cum = new Float64Array(pts.length / 2);
  for (let i = 1; i < cum.length; i++) cum[i] = cum[i - 1] + Math.hypot(pts[i * 2] - pts[i * 2 - 2], pts[i * 2 + 1] - pts[i * 2 - 1]);
  return cum;
}

/** A place on a path and the direction there. */
export interface Spot { x: number; z: number; dx: number; dz: number }

/** Metres to the right that a car keeps from its lane `k` metres before (`lead`) or behind (`trail`) a junction. */
export function beside(o: Float32Array | null, k: number): number {
  if (!o || k >= o.length - 1) return 0;
  const i = Math.max(0, Math.floor(k)), t = Math.max(0, k - i);
  return o[i] * (1 - t) + o[i + 1] * t;
}

/** Point and direction at distance s; before the start and past the end the line goes straight on. */
export function at(p: Path, s: number, out: Spot): void {
  const c = p.cum, n = c.length;
  let lo = 0, hi = n - 2;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (c[m] <= s) lo = m; else hi = m - 1; }
  const l = c[lo + 1] - c[lo] || 1e-6, t = (s - c[lo]) / l, x = p.pts[lo * 2], z = p.pts[lo * 2 + 1], ex = p.pts[lo * 2 + 2] - x, ez = p.pts[lo * 2 + 3] - z;
  out.x = x + ex * t; out.z = z + ez * t; out.dx = ex / l; out.dz = ez / l;
}

/** Is a car `by` metres to the right of lane `p` on its road still: no further aside than the drive lanes of its edge that go its way, and OFF_LANES beyond the outer one? */
function onRoad(p: Path, by: number): boolean {
  const e = p.lane!.edge, d = p.lane!.dir, nth = Number(p.lane!.name.split(":")[2]);
  let n = 0, own = 0, lo = 0, hi = 0;
  for (const l of e.lanes) if (l.kind === "drive" && n++ === nth) own = d * l.offset;
  for (const l of e.lanes) if (l.kind === "drive" && l.dir === d) { lo = Math.min(lo, d * l.offset - own); hi = Math.max(hi, d * l.offset - own); }
  return by > lo - OFF_LANES && by < hi + OFF_LANES;
}

/** The part of an edge's line between two distances, moved sideways (positive = to the right of the line's direction). */
function strip(e: GraphEdge, s0: number, s1: number, off: number): number[] {
  const P = e.points, n = P.length, out: number[] = [], right: [number, number][] = [];
  const seg: [number, number][] = [];
  for (let i = 0; i < n - 1; i++) { const dx = P[i + 1][0] - P[i][0], dz = P[i + 1][1] - P[i][1], l = Math.hypot(dx, dz) || 1; seg.push([dz / l, -dx / l]); }
  for (let i = 0; i < n; i++) {
    const a = seg[Math.max(0, i - 1)], b = seg[Math.min(n - 2, i)], k = 1 / Math.max(0.5, 1 + a[0] * b[0] + a[1] * b[1]);
    right.push([(a[0] + b[0]) * k, (a[1] + b[1]) * k]);
  }
  let run = 0;
  const put = (i: number, t: number) => {
    const rx = right[i][0] + (right[i + 1][0] - right[i][0]) * t, rz = right[i][1] + (right[i + 1][1] - right[i][1]) * t;
    out.push(P[i][0] + (P[i + 1][0] - P[i][0]) * t + rx * off, P[i][1] + (P[i + 1][1] - P[i][1]) * t + rz * off);
  };
  for (let i = 0; i < n - 1; i++) {
    const l = Math.hypot(P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1]) || 1e-6;
    if (run <= s0 && s0 < run + l) put(i, (s0 - run) / l);
    if (run + l > s0 && run + l < s1) put(i, 1);
    if (run < s1 && s1 <= run + l + 1e-6) { put(i, Math.min(1, (s1 - run) / l)); break; }
    run += l;
  }
  return out;
}

export class Network {
  readonly paths: Path[] = [];
  readonly lanes: Path[] = [];
  /** all turns of a junction */
  private readonly turns = new Map<number, Path[]>();

  private readonly laid: Record<string, number[] | null>;

  /** What is still to be done of it, in pieces of some microseconds: for whoever asked for it `slowly`. */
  readonly work: Generator<void>;

  /** whether freeways, their ramps and what runs on decks are in it */
  private readonly freeways: boolean;

  /** what the graph has under ground and cars drive through all the same, by its edges: Geary under Masonic and under Fillmore, the Stockton tunnel (engine/export/tunnels.py), 1st and
   *  Fremont Street under the ramps of the bus station. Broadway's tunnel is one way of two lanes in it, but two bores in the city: there cars still go at the front */
  static readonly THROUGH = new Set([1481, 1482, 5760, 5444, 5445, 3738, 6820, 6826, 6830, 6831, 7552]);

  /** `laid`: ways that must not be the plain curve because of a kerb (pipeline/turns.py), null where no car can go. `slowly`: it's empty until `work` has been gone through.
   *  `freeways`: the freeways and their ramps too, and whatever runs on a deck (level 1); where lanes of these part and meet, each goes on into the lane beside it or the
   *  nearest (join()), and a ramp's lane that merges yields. */
  constructor(g: Graph, approaches: Approach[], laid: Record<string, number[] | null> = {}, slowly = false, opts: { freeways?: boolean } = {}) {
    this.laid = laid; this.freeways = !!opts.freeways;
    this.work = this.build(g, approaches);
    if (!slowly) while (!this.work.next().done);
  }

  private *build(g: Graph, approaches: Approach[]): Generator<void> {
    const node = new Map(g.nodes.map((n) => [n.id, n])), stops = new Map(approaches.map((a) => [`${a.edge}:${a.end}`, a]));
    const ins = new Map<number, Path[]>(), outs = new Map<number, Path[]>(), begins = new Map<Path, number>();
    const add = (m: Map<number, Path[]>, k: number, p: Path) => { const l = m.get(k); if (l) l.push(p); else m.set(k, [p]); };
    // junctions with less than two cars' room between them are one: whoever waited there would stand in the last one
    const up = new Map<number, number>(), root = (j: number): number => { let r = j; for (let k = up.get(r); k !== undefined && k !== r; k = up.get(r)) r = k; return r; };
    const total = (e: GraphEdge) => { let l = 0; for (let i = 1; i < e.points.length; i++) l += Math.hypot(e.points[i][0] - e.points[i - 1][0], e.points[i][1] - e.points[i - 1][1]); return l; };
    const drives = this.freeways ? (e: GraphEdge) => (e.level === 0 || e.level === 1 || Network.THROUGH.has(e.id)) && !OFF_ROAD_FREEWAYS.has(e.cls) : (e: GraphEdge) => e.level === 0 && !OFF_ROAD.has(e.cls);
    for (const e of g.edges) {
      const a = node.get(e.a), b = node.get(e.b);
      if (a && b && drives(e) && total(e) - e.trim[0] - e.trim[1] < 10) { const x = root(a.junction), y = root(b.junction); if (x !== y) up.set(y, x); }
    }
    for (const e of g.edges) {
      yield;
      const a = node.get(e.a), b = node.get(e.b);
      if (!a || !b || !drives(e)) continue;
      const ja = root(a.junction), jb = root(b.junction), whole = total(e);
      if (ja === jb && whole < 60) continue;
      let [t0, t1] = e.trim;
      if (whole - t0 - t1 < 2) { const k = Math.max(0, whole - 2) / Math.max(0.01, t0 + t1); t0 *= k; t1 *= k; }
      if (whole < 2.5) continue;
      let nth = 0;
      for (const l of e.lanes) {
        if (l.kind !== "drive") continue;
        const name = `${e.id}:${l.dir}:${nth++}`;
        const flat = strip(e, t0, whole - t1, l.offset);
        if (l.dir < 0) { const r: number[] = []; for (let i = flat.length - 2; i >= 0; i -= 2) r.push(flat[i], flat[i + 1]); flat.splice(0, flat.length, ...r); }
        if (flat.length < 4) continue;
        const [bent, slow] = round(smooth(flat), e.speed * MPH);
        const end = l.dir > 0 ? 1 : 0, c = e.ctl[end], ap = stops.get(`${e.id}:${end}`), pts = Float64Array.from(bent), cum = measure(pts), len = cum[cum.length - 1];
        // the stop line: known for signals, a crosswalk's width before the corner for stop signs
        const line = ap ? (end ? ap.stop - t0 : whole - t1 - ap.stop) : len - 1.2;
        const p = this.path(pts, e.speed * MPH, end ? jb : ja);
        if (slow.length) p.bends = Float32Array.from(slow);
        p.lane = { edge: e, dir: l.dir, name, turns: [], ctl: c?.type ?? "none", group: c?.group ?? ap?.group ?? null, left: ap?.left ?? null, stop: Math.min(len, Math.max(1, line)), busy: (this.freeways ? BUSY_FREEWAYS : BUSY)[e.cls] ?? 0.4 };
        if (p.lane.ctl === "signal" && !p.lane.group) p.lane.ctl = "none";
        this.lanes.push(p);
        add(ins, p.junction, p);
        add(outs, end ? ja : jb, p);
        begins.set(p, end ? ja : jb);
      }
    }
    if (this.freeways) this.apart();
    for (const [j, list] of ins) { yield; this.join(j, list, outs.get(j) ?? []); }
    if (this.freeways) {
      // where a lane runs into a tunnel or comes out of one (tunnels are left out): there a car may go and come in sight
      const tunnel = new Set<number>();
      for (const e of g.edges) { const a = node.get(e.a), b = node.get(e.b); if (a && b && e.level === -1 && !Network.THROUGH.has(e.id) && !OFF_ROAD_FREEWAYS.has(e.cls)) { tunnel.add(root(a.junction)); tunnel.add(root(b.junction)); } }
      const fed = new Set<Path>();
      for (const p of this.paths) if (p.turn) fed.add(p.turn.to);
      for (const p of this.lanes) {
        const k = (!p.lane!.turns.length && tunnel.has(p.junction) ? 1 : 0) | (!fed.has(p) && tunnel.has(begins.get(p)!) ? 2 : 0);
        if (k) p.lane!.portal = k;
      }
    }
  }

  private path(pts: Float64Array, speed: number, junction: number): Path {
    const cum = measure(pts), p: Path = { id: this.paths.length, pts, cum, len: cum[cum.length - 1], speed, junction, lane: null, turn: null, bends: null };
    this.paths.push(p);
    return p;
  }

  /** Every way across a junction: right from the right lane, left from the left one, straight on from all. */
  private join(j: number, ins: Path[], outs: Path[]): void {
    const group = (l: Path[]) => {
      const m = new Map<string, Path[]>();
      for (const p of l) { const k = `${p.lane!.edge.id}:${p.lane!.dir}`, a = m.get(k); if (a) a.push(p); else m.set(k, [p]); }
      // from the left lane to the right one as the driver sees them
      const off = (p: Path) => { const e = p.lane!.edge, i = e.lanes.filter((x) => x.kind === "drive" && x.dir === p.lane!.dir); void i; return p.lane!.dir * this.offset(p); };
      for (const a of m.values()) a.sort((x, y) => off(x) - off(y));
      return [...m.values()];
    };
    const u = { x: 0, z: 0, dx: 0, dz: 0 }, v = { ...u };
    const ways: [Path, Path, Way][] = [], into = new Map<Path, number>(), turn = (from: Path, to: Path, way: Way) => { ways.push([from, to, way]); into.set(to, (into.get(to) ?? 0) + 1); };
    const free = (l: Path[]) => this.freeways && FREEWAY.has(l[0].lane!.edge.cls), fw: [Path[], Path[]][] = [];
    const outGroups = group(outs);                                            // once: freeJoin knows the groups by who they are
    for (const from of group(ins)) {
      const made: [Way, Path[]][] = [];
      for (const to of outGroups) {
        at(from[0], from[0].len, u); at(to[0], 0, v);
        const by = Math.atan2(u.dz * v.dx - u.dx * v.dz, u.dx * v.dx + u.dz * v.dz), deg = (by * 180) / Math.PI;   // clockwise = to the right
        const way: Way = Math.abs(deg) < 38 ? "straight" : Math.abs(deg) > 152 ? "back" : deg > 0 ? "right" : "left";
        if (way === "back") continue;
        made.push([way, to]);
      }
      if (!made.length) {                                                     // the end of a street: turn round if there is a way back
        const e = from[0].lane!.edge, back = outs.filter((p) => p.lane!.edge === e && p.lane!.dir !== from[0].lane!.dir);
        if (back.length) turn(from[0], back[0], "back");
        continue;
      }
      const straight = made.some(([w]) => w === "straight");
      for (const [way, to] of made) {
        const n = from.length, m = to.length;
        if (free(from) && free(to)) { fw.push([from, to]); continue; }
        if (way === "right") turn(from[n - 1], to[m - 1], way);
        else if (way === "left") turn(from[0], to[0], way);
        else for (let i = 0; i < n; i++) turn(from[i], to[n === 1 ? Math.min(m - 1, 0) : Math.min(m - 1, Math.round((i * (m - 1)) / (n - 1)))], way);
        if (!straight && n > 1 && way === "right" && !made.some(([w]) => w === "left")) turn(from[0], to[0], way);
        if (!straight && n > 1 && way === "left" && !made.some(([w]) => w === "right")) turn(from[n - 1], to[m - 1], way);
      }
      if (this.freeways && !straight && from.length > 2) {
        // where the way only goes left and right (a ramp that ends at a street), the lanes between go too: the left half left, the right half right
        const L = made.find(([w, to]) => w === "left" && !(free(from) && free(to))), R = made.find(([w, to]) => w === "right" && !(free(from) && free(to)));
        for (let i = 1; i < from.length - 1; i++) {
          if (ways.some(([f]) => f === from[i])) continue;
          const pick = i < (from.length - 1) / 2 ? L ?? R : R ?? L;
          if (pick) turn(from[i], pick[0] === "left" ? pick[1][0] : pick[1][pick[1].length - 1], pick[0]);
        }
      }
    }
    if (fw.length) this.freeJoin(fw, turn);
    if (this.freeways) {
      // a freeway's lane that begins here and that nothing runs into: from the nearest lane of a freeway that ends here
      for (const to of outs) {
        if (into.has(to) || !FREEWAY.has(to.lane!.edge.cls)) continue;
        at(to, 0, v);
        let best: Path | null = null, most = 12;
        for (const from of ins) {
          if (!FREEWAY.has(from.lane!.edge.cls) || from.lane!.edge === to.lane!.edge) continue;
          at(from, from.len, u);
          const d = Math.hypot(v.x - u.x, v.z - u.z);
          if (d < most && u.dx * v.dx + u.dz * v.dz > 0.8) { most = d; best = from; }
        }
        if (best) turn(best, to, "straight");
      }
      // where a ramp's lane and a freeway's run into the same lane, the ramp's yields
      const feeds = new Map<Path, Path[]>();
      for (const [from, to] of ways) { const f = feeds.get(to); if (f) f.push(from); else feeds.set(to, [from]); }
      for (const f of feeds.values()) if (f.some((p) => p.lane!.edge.cls === "motorway")) for (const p of f) if (p.lane!.edge.cls !== "motorway" && p.lane!.ctl === "none") p.lane!.ctl = "yield";
    }
    for (const [from, to, way] of ways) this.turn(j, from, to, way, into.get(to)! > 1);
  }

  /** The lanes of the freeways that meet at one junction (`pairs` of a way's lanes in and out, each from the left to the right as the driver sees them). Where one
   *  splits, its lanes are shared out from the left and from the right: the ways that leave to the left take its left lanes, those to the right its right lanes,
   *  the main way the lanes between, and one more on each side where there are fewer lanes than the ways take, a lane that may go either way. Where several run
   *  together it is the other way round, and the lane they share is where the smaller one gives way. Where one only goes on, each lane into the one that lies
   *  in line with it. Every lane goes on somewhere and every lane that begins here is fed. */
  private freeJoin(all: [Path[], Path[]][], turn: (from: Path, to: Path, way: Way) => void): void {
    const u = { x: 0, z: 0, dx: 0, dz: 0 }, v = { ...u };
    // not back the other way (the other carriageway that begins at the same junction): that would make it share its lanes out among two
    const pairs = all.filter(([a, b]) => { at(a[0], a[0].len, u); at(b[0], 0, v); return u.dx * v.dx + u.dz * v.dz > -0.1; });
    if (!pairs.length) return;
    const ins = [...new Set(pairs.map(([a]) => a))], outs = [...new Set(pairs.map(([, b]) => b))];
    let mx = 0, mz = 0, hx = 0, hz = 0, c = 0;
    for (const g of ins) for (const p of g) { at(p, p.len, u); mx += u.x; mz += u.z; hx += u.dx; hz += u.dz; c++; }
    mx /= c; mz /= c;
    for (const g of outs) for (const p of g) { at(p, 0, u); hx += u.dx * (c / outs.flat().length); hz += u.dz * (c / outs.flat().length); }
    const hl = Math.hypot(hx, hz) || 1, rx = hz / hl, rz = -hx / hl, lat = (s: Spot) => (s.x - mx) * rx + (s.z - mz) * rz;
    // which lies further right: by where its lanes are some 60 m on, or back
    const key = (g: Path[], back: boolean) => g.reduce((a, p) => { at(p, back ? Math.max(0, p.len - 60) : Math.min(60, p.len), u); return a + lat(u); }, 0) / g.length;
    const main = (gs: Path[][]) => gs.reduce((b, g, i) => { const w = (x: Path[]) => (x[0].lane!.edge.cls === "motorway" ? 100 : 0) + x.length; return w(g) > w(gs[b]) ? i : b; }, 0);
    // two-way proportional: every lane of `a` into one of `b`, and every lane of `b` from one of `a`
    const both = (a: Path[], b: Path[], go: (x: Path, y: Path) => void) => {
      const na = a.length, nb = b.length;
      for (let i = 0; i < na; i++) go(a[i], b[na === 1 ? 0 : Math.round((i * (nb - 1)) / (na - 1))]);
      for (let j = 0; j < nb; j++) go(a[nb === 1 ? 0 : Math.round((j * (na - 1)) / (nb - 1))], b[j]);
    };
    // the lanes of one side shared out among several groups on the other: `one` the side that is single, `many` the groups in their order from the left
    const share = (one: Path[], many: Path[][], go: (x: Path, groupLane: Path) => void) => {
      const n = one.length, M = many.reduce((a, g) => a + g.length, 0), g0 = main(many);
      const L = many.slice(0, g0).reduce((a, g) => a + g.length, 0), R = many.slice(g0 + 1).reduce((a, g) => a + g.length, 0), more = M > n ? 1 : 0;
      let k = 0;
      for (let gi = 0; gi < g0; gi++) for (const p of many[gi]) go(one[Math.min(k++, n - 1)], p);
      k = 0;
      for (let gi = many.length - 1; gi > g0; gi--) for (let i = many[gi].length - 1; i >= 0; i--) go(one[Math.max(0, n - 1 - k++)], many[gi][i]);
      let lo = Math.min(n - 1, Math.max(0, L - (L > 0 ? more : 0))), hi = Math.max(0, Math.min(n - 1, n - 1 - R + (R > 0 ? more : 0)));
      if (hi < lo) hi = lo;
      both(one.slice(lo, hi + 1), many[g0], go);
    };
    if (ins.length === 1 && outs.length === 1) {
      // in line: the shift of lanes that puts them nearest, where each lane begins traced back along it to where the other ends
      const a = ins[0], b = outs[0], n = a.length, m = b.length, f = a.map((p) => { at(p, p.len, u); return lat(u); });
      const al = (s: Spot) => (s.x - mx) * (hx / hl) + (s.z - mz) * (hz / hl);
      const t = b.map((p) => { at(p, 0, u); const d = u.dx * (hx / hl) + u.dz * (hz / hl); return lat(u) - (al(u) * (u.dx * rx + u.dz * rz)) / Math.max(0.3, d); });
      let best = 0, cost = Infinity;
      for (let s = Math.min(0, m - n); s <= Math.max(0, m - n); s++) {
        let e = 0;
        for (let i = 0; i < n; i++) if (i + s >= 0 && i + s < m) e += Math.abs(t[i + s] - f[i]);
        if (e < cost) { cost = e; best = s; }
      }
      for (let i = 0; i < n; i++) turn(a[i], b[Math.max(0, Math.min(m - 1, i + best))], "straight");
      for (let j = 0; j < m; j++) turn(a[Math.max(0, Math.min(n - 1, j - best))], b[j], "straight");
    } else if (ins.length === 1) share(ins[0], outs.sort((x, y) => key(x, false) - key(y, false)), (x, y) => turn(x, y, "straight"));
    else if (outs.length === 1) share(outs[0], ins.sort((x, y) => key(x, true) - key(y, true)), (x, y) => turn(y, x, "straight"));
    else for (const [a, b] of pairs) both(a, b, (x, y) => turn(x, y, "straight"));
  }

  /** A ramp's lane never lies in a freeway's: where the ramp's way runs along the freeway (before it merges, after it parts) its line often lies within the
   *  outer lane, and cars on both would drive through each other. Each point of a ramp's lane nearer than a lane's width to the outer lane of a freeway's
   *  that goes the same way (same level) is moved out to that, on the side where the ramp's lane lies where it is further away. Before the lanes are joined. */
  private apart(): void {
    const W = 3.5, NEAR = 8, u = { x: 0, z: 0, dx: 0, dz: 0 };
    const free = this.lanes.filter((p) => p.lane!.edge.cls === "motorway"), box = free.map((p) => { let a = Infinity, b = Infinity, c = -Infinity, d = -Infinity; for (let i = 0; i < p.pts.length; i += 2) { a = Math.min(a, p.pts[i]); b = Math.min(b, p.pts[i + 1]); c = Math.max(c, p.pts[i]); d = Math.max(d, p.pts[i + 1]); } return [a - NEAR, b - NEAR, c + NEAR, d + NEAR]; });
    const groupOf = new Map<Path, Path[]>();
    for (const p of free) { const k = `${p.lane!.edge.id}:${p.lane!.dir}`; let g = [...groupOf.values()].find((x) => `${x[0].lane!.edge.id}:${x[0].lane!.dir}` === k); if (!g) g = [p]; else g.push(p); groupOf.set(p, g); }
    // the offset of (x, z) to the right of lane q at its nearest place, and the heading there; null if not alongside within NEAR
    const off = (q: Path, x: number, z: number, hx: number, hz: number, reach = NEAR, anyWay = false, beyond = 2): [number, number, number, number, number] | null => {
      let best = Infinity, bs = 0;
      for (let k = 0; k + 1 < q.pts.length / 2; k++) {
        const ax = q.pts[k * 2], az = q.pts[k * 2 + 1], bx = q.pts[k * 2 + 2], bz = q.pts[k * 2 + 3], l2 = (bx - ax) ** 2 + (bz - az) ** 2 || 1e-9;
        const t = Math.max(0, Math.min(1, ((x - ax) * (bx - ax) + (z - az) * (bz - az)) / l2)), e = (x - ax - t * (bx - ax)) ** 2 + (z - az - t * (bz - az)) ** 2;
        if (e < best) { best = e; bs = q.cum[k] + t * Math.sqrt(l2); }
      }
      if (best > reach * reach) return null;
      at(q, bs, u);
      if ((!anyWay && u.dx * hx + u.dz * hz < 0.87) || Math.abs((x - u.x) * u.dx + (z - u.z) * u.dz) > beyond) return null;   // same way, within 30 degrees; not beyond its ends
      const a = (x - u.x) * u.dx + (z - u.z) * u.dz;                      // (beyond an end: the place there on its line)
      return [(x - u.x) * -u.dz + (z - u.z) * u.dx, u.x + u.dx * a, u.z + u.dz * a, u.dx, u.dz];
    };
    let movedLanes = 0;
    // what was moved spreads to the points around it, less and less, one metre aside for every SLANT along: no corners where moved and unmoved points meet
    const SLANT = 6;
    const taper = (p: Path, old: Float64Array) => {
      const n = p.pts.length / 2, dx = new Float64Array(n), dz = new Float64Array(n);
      for (let i = 0; i < n; i++) { dx[i] = p.pts[i * 2] - old[i * 2]; dz[i] = p.pts[i * 2 + 1] - old[i * 2 + 1]; }
      const pass = (i: number, j: number) => {                               // from point j onto point i
        const seg = Math.hypot(old[i * 2] - old[j * 2], old[i * 2 + 1] - old[j * 2 + 1]), m = Math.hypot(dx[j], dz[j]), keep = m - seg / SLANT;
        if (keep > 0 && keep > Math.hypot(dx[i], dz[i])) { dx[i] = (dx[j] * keep) / m; dz[i] = (dz[j] * keep) / m; }
      };
      for (let i = 1; i < n; i++) pass(i, i - 1);
      for (let i = n - 2; i >= 0; i--) pass(i, i + 1);
      for (let i = 0; i < n; i++) { p.pts[i * 2] = old[i * 2] + dx[i]; p.pts[i * 2 + 1] = old[i * 2 + 1] + dz[i]; }
    };
    const remeasure = (p: Path) => {
      const before = p.len, cum = measure(p.pts);
      p.cum = cum; p.len = cum[cum.length - 1];
      p.lane!.stop = Math.max(1, Math.min(p.len, p.lane!.stop + (p.len - before)));
      if (p.bends) { const k = p.len / Math.max(1e-6, before); for (let b = 0; b + 2 < p.bends.length; b += 3) { p.bends[b] *= k; p.bends[b + 1] *= k; } }
    };
    for (const p of this.lanes) {
      const cls = p.lane!.edge.cls;
      if (cls !== "motorway_link" && cls !== "trunk_link") continue;
      const n = p.pts.length / 2, lvl = p.lane!.edge.level;
      // per point: the freeway group alongside and the offsets to each of its lanes
      const near: ({ g: Path[]; o: number[]; at: [number, number, number, number][] } | null)[] = [];
      for (let i = 0; i < n; i++) {
        const x = p.pts[i * 2], z = p.pts[i * 2 + 1];
        at(p, p.cum[i], u);
        const hx = u.dx, hz = u.dz;
        let found: (typeof near)[number] = null, least = Infinity;
        for (let f = 0; f < free.length; f++) {
          const q = free[f], b = box[f];
          if (x < b[0] || x > b[2] || z < b[1] || z > b[3] || q.lane!.edge.level !== lvl) continue;
          const r = off(q, x, z, hx, hz);
          if (!r || Math.abs(r[0]) >= least) continue;
          least = Math.abs(r[0]);
          const g = groupOf.get(q)!, o: number[] = [], spots: [number, number, number, number][] = [];
          for (const k of g) { const s = k === q ? r : off(k, x, z, hx, hz, 30); if (s) { o.push(s[0]); spots.push([s[1], s[2], s[3], s[4]]); } }   // (those of its lanes alongside here)
          found = { g, o, at: spots };
        }
        near.push(found);
      }
      // which side of each group: where it lies beyond all its lanes (all of them alongside there), by how far and for how long on either side; none where it
      // lies beyond the other side much too (it crosses the freeway, on a level of its own that the map doesn't tell)
      const sums = new Map<Path[], [number, number]>();
      for (const e of near) {
        if (!e || e.o.length < e.g.length) continue;
        const lo = Math.min(...e.o), hi = Math.max(...e.o), s2 = sums.get(e.g) ?? [0, 0];
        if (lo > 0) s2[0] += lo; else if (hi < 0) s2[1] -= hi;
        sums.set(e.g, s2);
      }
      const side = new Map<Path[], number>();
      for (const [g, [plus, minus]] of sums) if (Math.max(plus, minus) > 0.5 && Math.min(plus, minus) < 0.35 * Math.max(plus, minus)) side.set(g, plus > minus ? 1 : -1);
      // the ramp's own lanes between this one and the freeway: each a lane's width further out
      const own = this.lanes.filter((q) => q !== p && q.lane!.edge === p.lane!.edge && q.lane!.dir === p.lane!.dir);
      let moved = false;
      const old = Float64Array.from(p.pts);
      for (let i = 0; i < n; i++) {
        const e = near[i], sgn = e ? side.get(e.g) : undefined;
        if (!e || !sgn) continue;
        // the outer lane on that side: the one with the least offset towards it
        let j = -1, bestO = Infinity;
        for (let m = 0; m < e.o.length; m++) { const v = e.o[m] * sgn; if (v < bestO) { bestO = v; j = m; } }
        const [sx, sz, dx, dz] = e.at[j], x = p.pts[i * 2], z = p.pts[i * 2 + 1];
        let inner = 0;
        for (const q of own) { let d = Infinity, qx = 0, qz = 0; for (let k = 0; k < q.pts.length; k += 2) { const e2 = (q.pts[k] - x) ** 2 + (q.pts[k + 1] - z) ** 2; if (e2 < d) { d = e2; qx = q.pts[k]; qz = q.pts[k + 1]; } } if (((qx - x) * -dz + (qz - z) * dx) * sgn < -1) inner++; }
        const want = W * (1 + inner);
        if (j < 0 || bestO >= want || bestO < -want - W * 0.5) continue;     // deep inside the group it is some other way's, not alongside
        p.pts[i * 2] = sx - dz * want * sgn; p.pts[i * 2 + 1] = sz + dx * want * sgn;
        moved = true;
      }
      if (!moved) continue;
      movedLanes++;
      taper(p, old);
      remeasure(p);
    }
    // then ramps beside ramps (two that run side by side into the same freeway, the map's lines one on the other): taken from the one nearest the freeway out,
    // each beside those before it, away from the freeway where they lie on each other
    const ramps = this.lanes.filter((p) => p.lane!.edge.cls === "motorway_link" || p.lane!.edge.cls === "trunk_link");
    const fw = (x: number, z: number, hx: number, hz: number, lvl: number, reach = 18, anyWay = false): number | null => {   // offset to the nearest freeway lane alongside (to its right as off() has it)
      let best: number | null = null;
      for (let f = 0; f < free.length; f++) { const b = box[f]; if (x < b[0] - reach || x > b[2] + reach || z < b[1] - reach || z > b[3] + reach || free[f].lane!.edge.level !== lvl) continue; const r = off(free[f], x, z, hx, hz, reach, anyWay); if (r && (best === null || Math.abs(r[0]) < Math.abs(best))) best = r[0]; }
      return best;
    };
    // how far from the freeway: furthest in its last 60 m alongside, else in its first (as join() orders the groups that meet)
    const dist = new Map<Path, number>();
    for (const p of ramps) {
      const lvl = p.lane!.edge.level, there = (s: number) => { at(p, Math.max(0, Math.min(p.len, s)), u); const r = fw(u.x, u.z, u.dx, u.dz, lvl, 40, true); return r === null ? null : Math.abs(r); };   // (one that comes in at an angle too)
      const most = (a: number, b: number) => { let m: number | null = null; for (let s2 = a; s2 <= b; s2 += 5) { const r = there(s2); if (r !== null) m = Math.max(m ?? 0, r); } return m; };
      dist.set(p, most(p.len - 60, p.len) ?? most(0, 60) ?? Infinity);
    }
    ramps.sort((a, b) => dist.get(a)! - dist.get(b)!);
    const done: Path[] = [];
    for (const p of ramps) {
      const lvl = p.lane!.edge.level, n = p.pts.length / 2;
      const others = done.filter((q) => q.lane!.edge !== p.lane!.edge && q.lane!.edge.level === lvl && !p.lane!.turns.some((t) => t.turn!.to === q) && !q.lane!.turns.some((t) => t.turn!.to === p));
      done.push(p);
      if (!others.length) continue;
      let moved = false;
      const old = Float64Array.from(p.pts);
      for (let i = 0; i < n; i++) {
        const x = p.pts[i * 2], z = p.pts[i * 2 + 1];
        at(p, p.cum[i], u);
        const hx = u.dx, hz = u.dz;
        let r: ReturnType<typeof off> = null;
        for (const q of others) { const t = off(q, x, z, hx, hz, 15, false, 12); if (t && (!r || Math.abs(t[0]) < Math.abs(r[0]))) r = t; }   // (some way beyond the other's end: where they meet one ends a little before)
        if (!r || Math.abs(r[0]) >= W) continue;
        const [o, sx, sz, dx, dz] = r;
        let sgn = Math.abs(o) > 1 ? Math.sign(o) : 0;
        if (!sgn) { const f = fw(sx, sz, dx, dz, lvl); if (f === null) continue; sgn = f > 0 ? 1 : -1; }   // on the other one: further from the freeway than it
        p.pts[i * 2] = sx - dz * W * sgn; p.pts[i * 2 + 1] = sz + dx * W * sgn;
        moved = true;
      }
      if (moved) { movedLanes++; taper(p, old); remeasure(p); }
    }
    this.apartLanes = movedLanes;
  }

  /** ramp lanes moved out of a freeway's (apart()) */
  apartLanes = 0;

  private offset(p: Path): number {
    // distance of the lane to the edge's own line, positive to the right of a -> b
    const e = p.lane!.edge, m = p.pts.length / 2 - 1, i = p.lane!.dir > 0 ? 0 : m, a = e.points[0], b = e.points[1];
    const dx = b[0] - a[0], dz = b[1] - a[1], l = Math.hypot(dx, dz) || 1;
    return ((p.pts[i * 2] - a[0]) * dz - (p.pts[i * 2 + 1] - a[1]) * dx) / l;
  }

  private turn(j: number, from: Path, to: Path, way: Way, shared: boolean): void {
    if (from === to || from.lane!.turns.some((t) => t.turn!.to === to)) return;
    const laid = this.laid[turnKey(from, to)];
    if (laid === null) return;
    const u = { x: 0, z: 0, dx: 0, dz: 0 }, v = { ...u };
    at(from, from.len, u); at(to, 0, v);
    const d = Math.hypot(v.x - u.x, v.z - u.z), n = Math.max(2, Math.ceil(d / 1.2) + 2);
    if (way === "straight" && (v.x - u.x) * (u.dx + v.dx) + (v.z - u.z) * (u.dz + v.dz) < -30) return;   // back past the lane that it comes from, across junctions that count as one
    const over = laid || way !== "straight" ? null : this.moveOver(from, to, u, v, d, shared || from.lane!.ctl !== "none");
    const pts = laid ? Float64Array.from(laid) : over ? over.pts : new Float64Array(n * 2);
    const k = way === "back" ? Math.max(5, d * 1.4) : d * (way === "straight" ? 0.4 : 0.55) * 1.0;
    if (!laid && !over) for (let i = 0; i < n; i++) {
      const t = i / (n - 1), s = 1 - t, a = s * s * s, b = 3 * s * s * t, c = 3 * s * t * t, e = t * t * t;
      pts[i * 2] = a * u.x + b * (u.x + u.dx * k) + c * (v.x - v.dx * k) + e * v.x;
      pts[i * 2 + 1] = a * u.z + b * (u.z + u.dz * k) + c * (v.z - v.dz * k) + e * v.z;
    }
    if (!laid && !over && d < 0.4) { pts.set([u.x, u.z]); for (let i = 1; i < n; i++) { pts[i * 2] = u.x + u.dx * 0.02 * i; pts[i * 2 + 1] = u.z + u.dz * 0.02 * i; } }   // a street that only goes on
    const angle = Math.abs(Math.atan2(u.dx * v.dz - u.dz * v.dx, u.dx * v.dx + u.dz * v.dz)), radius = d / Math.max(0.05, 2 * Math.sin(Math.min(angle, Math.PI) / 2));
    let bend = over?.speed ?? 0;
    if (!over) {                                                                                    // the corner may lie where it meets the lanes
      const all = pts.length > 40 ? [] : [6, 4, 2].flatMap((k) => { at(from, from.len - k, u); return [u.x, u.z]; });
      all.push(...pts);
      if (pts.length <= 40) for (const k of [2, 4, 6]) { at(to, k, v); all.push(v.x, v.z); }
      bend = pace(all, way === "straight" ? BEND : 5);
    }
    const speed = Math.min(from.speed, way === "straight" ? Math.min(to.speed, Math.max(3.2, bend)) : Math.min(Math.max(3.2, Math.sqrt(2.3 * radius)), Math.max(2.4, bend)));
    const p = this.path(pts, speed, j);
    p.turn = { from, to, way, conflicts: null, lead: over?.lead ?? null, trail: over?.trail ?? null, skip: over?.skip ?? 0 };
    from.lane!.turns.push(p);
    const all = this.turns.get(j);
    if (all) all.push(p); else this.turns.set(j, [p]);
  }

  /** One long curve from before the junction to behind it where the short one across it would throw a car to the side. Null: the short one will do. `line`: cars wait before it, and nobody
   *  should do that half in the next lane: most of it comes after the junction. */
  private moveOver(from: Path, to: Path, u: Spot, v: Spot, d: number, line: boolean): { pts: Float64Array; lead: Float32Array | null; trail: Float32Array | null; skip: number; speed: number } | null {
    const speed = Math.min(from.speed, to.speed), l = Math.hypot(u.dx + v.dx, u.dz + v.dz), mx = (u.dx + v.dx) / l, mz = (u.dz + v.dz) / l, ex = v.x - u.x, ez = v.z - u.z;
    const side = Math.abs(ex * mz - ez * mx), along = ex * v.dx + ez * v.dz, angle = Math.abs(Math.atan2(u.dx * v.dz - u.dz * v.dx, u.dx * v.dx + u.dz * v.dz));
    if (along < -12 || along < -0.4 * to.len || d > 60) return null;
    const skip = along < 0.1 ? 0.1 - along : 0;
    const e = (speed * Math.sqrt((5.8 * side) / OVER) + (1.9 * angle * speed * speed) / OVER - d) / 2;
    if (e < 1 && !skip) return null;
    // the longest that keeps the car on its road (Post Street into Market Street went 10.6 m into the oncoming lanes and beyond), else the longest at all
    for (const road of [true, false]) for (const part of [1, 0.6, 0.36, 0.2]) { const way = this.curve(from, to, u, v, e * part, skip, side, mx, mz, line, road); if (way) return way; }
    return null;
  }

  /** The curve that begins `far` metres before the end of `from` and ends as far behind the start of `to`; null if it is of no use (or, with `road`, if it leaves the car off its road at either end, onRoad()). */
  private curve(from: Path, to: Path, u: Spot, v: Spot, far: number, skip: number, side: number, mx: number, mz: number, line: boolean, road: boolean): ReturnType<Network["moveOver"]> {
    const b = Math.min(EASE, (to.len - skip) * 0.4, Math.max(2, far)), room = line ? (b + Math.hypot(v.x - u.x, v.z - u.z)) / 3 : EASE;
    const a = Math.min(room, from.len * 0.4, Math.max(2, far)), A = { ...u }, B = { ...u }, q = { ...u };
    at(from, from.len - a, A); at(to, skip + b, B);
    const L = Math.hypot(B.x - A.x, B.z - A.z), n = Math.max(6, Math.ceil(L / 1.2)), C = new Float64Array(n * 2 + 2);
    for (let i = 0; i <= n; i++) {
      const t = i / n, t3 = t * t * t, h5 = t3 * (10 + t * (6 * t - 15)), h1 = t + t3 * (t * (8 - 3 * t) - 6), h4 = t3 * (t * (7 - 3 * t) - 4);
      C[i * 2] = A.x + (B.x - A.x) * h5 + L * (A.dx * h1 + B.dx * h4);
      C[i * 2 + 1] = A.z + (B.z - A.z) * h5 + L * (A.dz * h1 + B.dz * h4);
    }
    // where the curve passes beside a point of a lane: how far to its right, and where on the curve; `i0`: the piece to begin with
    let piece = 0, x = 0, z = 0;
    const beside = (o: Spot, i0: number): number => {
      let f = 0, g = 0;
      for (piece = i0; piece < n; piece++) { f = (C[piece * 2] - o.x) * o.dx + (C[piece * 2 + 1] - o.z) * o.dz; g = (C[piece * 2 + 2] - o.x) * o.dx + (C[piece * 2 + 3] - o.z) * o.dz; if (g >= 0) break; }
      piece = Math.min(piece, n - 1);
      const t = Math.min(1, Math.max(0, f / (f - g || 1e-6)));
      x = C[piece * 2] + (C[piece * 2 + 2] - C[piece * 2]) * t; z = C[piece * 2 + 1] + (C[piece * 2 + 3] - C[piece * 2 + 1]) * t;
      return (x - o.x) * o.dz - (z - o.z) * o.dx;
    };
    const lead = new Float32Array(Math.ceil(a) + 1), trail = new Float32Array(Math.ceil(skip + b) + 1);
    for (let k = Math.ceil(a) - 1, i = 0; k >= 0; k--) { at(from, from.len - k, q); lead[k] = beside(q, i); i = piece; }
    const from0 = piece, pts = [x, z];
    at(to, skip, q); beside(q, from0);
    const to0 = piece, x1 = x, z1 = z;
    for (let i = from0 + 1; i <= to0; i++) pts.push(C[i * 2], C[i * 2 + 1]);
    if (Math.hypot(x1 - pts[pts.length - 2], z1 - pts[pts.length - 1]) > 0.04 || pts.length < 4) pts.push(x1, z1);
    if (pts.length === 4 && Math.hypot(pts[2] - pts[0], pts[3] - pts[1]) < 0.04) { pts[2] = pts[0] + u.dx * 0.04; pts[3] = pts[1] + u.dz * 0.04; }
    for (let k = Math.floor(skip), i = to0; k < trail.length - 1; k++) { if (k < skip) { at(to, skip, q); } else at(to, k, q); trail[k] = beside(q, i); i = piece; }
    // Where the lanes bend themselves a long curve cuts the corner, or runs backwards beside it: then a shorter one
    const ok = Math.abs(lead[0]) < 0.75 * side + 0.7 && Math.abs(trail[Math.floor(skip)]) < 0.75 * side + 0.7 && (pts[pts.length - 2] - pts[0]) * mx + (pts[pts.length - 1] - pts[1]) * mz > 0
      && (!road || (onRoad(from, lead[0]) && onRoad(to, trail[Math.floor(skip)])));
    if (!ok) return null;
    const all: number[] = [];
    for (let k = Math.ceil(a); k > 0; k--) { at(from, from.len - k, q); all.push(q.x + q.dz * lead[k], q.z - q.dx * lead[k]); }
    all.push(...pts);
    for (let k = Math.floor(skip) + 1; k < trail.length; k++) { at(to, k, q); all.push(q.x + q.dz * trail[k], q.z - q.dx * trail[k]); }
    return { pts: Float64Array.from(pts), lead, trail, skip, speed: pace(all, BEND) };
  }

  /** Turns of the same junction whose cars would touch those of t. */
  conflicts(t: Path): Path[] {
    if (t.turn!.conflicts) return t.turn!.conflicts;
    const out: Path[] = [], a = t.pts;
    for (const o of this.turns.get(t.junction) ?? []) {
      if (o === t || !o.turn || o.turn.from === t.turn!.from) continue;
      let hit = o.turn.to === t.turn!.to;
      for (let i = 0; i < a.length && !hit; i += 2) for (let k = 0; k < o.pts.length; k += 2) if ((a[i] - o.pts[k]) ** 2 + (a[i + 1] - o.pts[k + 1]) ** 2 < 5.3) { hit = true; break; }
      if (hit) out.push(o);
    }
    return (t.turn!.conflicts = out);
  }
}
