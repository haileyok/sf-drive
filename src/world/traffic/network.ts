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
}
export interface Lane { edge: GraphEdge; dir: number; /** edge:dir:number among its drive lanes */ name: string; turns: Path[]; ctl: "none" | "stop" | "signal"; group: string | null; left: string | null; stop: number; busy: number; /** metres to the left that a car can use (sim.ts) */ room?: number }
export interface Turn { from: Path; to: Path; way: Way; conflicts: Path[] | null; /** how far along this turn it meets another one */ meets?: Map<Path, number> }

const MPH = 0.447, OFF_ROAD = new Set(["busway", "service", "motorway", "motorway_link", "trunk_link"]);
const BUSY: Record<string, number> = { trunk: 3, primary: 2.6, secondary: 2, tertiary: 1.3, residential: 0.55, living_street: 0.15 };

/** Name of the way from one lane to another, the same after every load. */
export const turnKey = (from: Path, to: Path): string => `${from.lane!.name}>${to.lane!.name}`;

function measure(pts: Float64Array): Float64Array {
  const cum = new Float64Array(pts.length / 2);
  for (let i = 1; i < cum.length; i++) cum[i] = cum[i - 1] + Math.hypot(pts[i * 2] - pts[i * 2 - 2], pts[i * 2 + 1] - pts[i * 2 - 1]);
  return cum;
}

/** Point and direction at distance s; before the start and past the end the line goes straight on. */
export function at(p: Path, s: number, out: { x: number; z: number; dx: number; dz: number }): void {
  const c = p.cum, n = c.length;
  let lo = 0, hi = n - 2;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (c[m] <= s) lo = m; else hi = m - 1; }
  const l = c[lo + 1] - c[lo] || 1e-6, t = (s - c[lo]) / l, x = p.pts[lo * 2], z = p.pts[lo * 2 + 1], ex = p.pts[lo * 2 + 2] - x, ez = p.pts[lo * 2 + 3] - z;
  out.x = x + ex * t; out.z = z + ez * t; out.dx = ex / l; out.dz = ez / l;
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

  /** `laid`: ways that must not be the plain curve because of a kerb (pipeline/turns.py), null where no car can go. `slowly`: it's empty until `work` has been gone through */
  constructor(g: Graph, approaches: Approach[], laid: Record<string, number[] | null> = {}, slowly = false) {
    this.laid = laid;
    this.work = this.build(g, approaches);
    if (!slowly) while (!this.work.next().done);
  }

  private *build(g: Graph, approaches: Approach[]): Generator<void> {
    const node = new Map(g.nodes.map((n) => [n.id, n])), stops = new Map(approaches.map((a) => [`${a.edge}:${a.end}`, a]));
    const ins = new Map<number, Path[]>(), outs = new Map<number, Path[]>();
    const add = (m: Map<number, Path[]>, k: number, p: Path) => { const l = m.get(k); if (l) l.push(p); else m.set(k, [p]); };
    // junctions with less than two cars' room between them are one: whoever waited there would stand in the last one
    const up = new Map<number, number>(), root = (j: number): number => { let r = j; for (let k = up.get(r); k !== undefined && k !== r; k = up.get(r)) r = k; return r; };
    const total = (e: GraphEdge) => { let l = 0; for (let i = 1; i < e.points.length; i++) l += Math.hypot(e.points[i][0] - e.points[i - 1][0], e.points[i][1] - e.points[i - 1][1]); return l; };
    for (const e of g.edges) {
      const a = node.get(e.a), b = node.get(e.b);
      if (a && b && e.level === 0 && !OFF_ROAD.has(e.cls) && total(e) - e.trim[0] - e.trim[1] < 10) { const x = root(a.junction), y = root(b.junction); if (x !== y) up.set(y, x); }
    }
    for (const e of g.edges) {
      yield;
      const a = node.get(e.a), b = node.get(e.b);
      if (!a || !b || e.level !== 0 || OFF_ROAD.has(e.cls)) continue;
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
        const end = l.dir > 0 ? 1 : 0, c = e.ctl[end], ap = stops.get(`${e.id}:${end}`), pts = Float64Array.from(flat), cum = measure(pts), len = cum[cum.length - 1];
        // the stop line: known for signals, a crosswalk's width before the corner for stop signs
        const line = ap ? (end ? ap.stop - t0 : whole - t1 - ap.stop) : len - 1.2;
        const p = this.path(pts, e.speed * MPH, end ? jb : ja);
        p.lane = { edge: e, dir: l.dir, name, turns: [], ctl: c?.type ?? "none", group: c?.group ?? ap?.group ?? null, left: ap?.left ?? null, stop: Math.min(len, Math.max(1, line)), busy: BUSY[e.cls] ?? 0.4 };
        if (p.lane.ctl === "signal" && !p.lane.group) p.lane.ctl = "none";
        this.lanes.push(p);
        add(ins, p.junction, p);
        add(outs, end ? ja : jb, p);
      }
    }
    for (const [j, list] of ins) { yield; this.join(j, list, outs.get(j) ?? []); }
  }

  private path(pts: Float64Array, speed: number, junction: number): Path {
    const cum = measure(pts), p: Path = { id: this.paths.length, pts, cum, len: cum[cum.length - 1], speed, junction, lane: null, turn: null };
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
    for (const from of group(ins)) {
      const made: [Way, Path[]][] = [];
      for (const to of group(outs)) {
        at(from[0], from[0].len, u); at(to[0], 0, v);
        const turn = Math.atan2(u.dz * v.dx - u.dx * v.dz, u.dx * v.dx + u.dz * v.dz), deg = (turn * 180) / Math.PI;   // clockwise = to the right
        const way: Way = Math.abs(deg) < 38 ? "straight" : Math.abs(deg) > 152 ? "back" : deg > 0 ? "right" : "left";
        if (way === "back") continue;
        made.push([way, to]);
      }
      if (!made.length) {                                                     // the end of a street: turn round if there is a way back
        const e = from[0].lane!.edge, back = outs.filter((p) => p.lane!.edge === e && p.lane!.dir !== from[0].lane!.dir);
        if (back.length) this.turn(j, from[0], back[0], "back");
        continue;
      }
      const straight = made.some(([w]) => w === "straight");
      for (const [way, to] of made) {
        const n = from.length, m = to.length;
        if (way === "right") this.turn(j, from[n - 1], to[m - 1], way);
        else if (way === "left") this.turn(j, from[0], to[0], way);
        else for (let i = 0; i < n; i++) this.turn(j, from[i], to[n === 1 ? Math.min(m - 1, 0) : Math.min(m - 1, Math.round((i * (m - 1)) / (n - 1)))], way);
        if (!straight && n > 1 && way === "right" && !made.some(([w]) => w === "left")) this.turn(j, from[0], to[0], way);
        if (!straight && n > 1 && way === "left" && !made.some(([w]) => w === "right")) this.turn(j, from[n - 1], to[m - 1], way);
      }
    }
  }

  private offset(p: Path): number {
    // distance of the lane to the edge's own line, positive to the right of a -> b
    const e = p.lane!.edge, m = p.pts.length / 2 - 1, i = p.lane!.dir > 0 ? 0 : m, a = e.points[0], b = e.points[1];
    const dx = b[0] - a[0], dz = b[1] - a[1], l = Math.hypot(dx, dz) || 1;
    return ((p.pts[i * 2] - a[0]) * dz - (p.pts[i * 2 + 1] - a[1]) * dx) / l;
  }

  private turn(j: number, from: Path, to: Path, way: Way): void {
    if (from.lane!.turns.some((t) => t.turn!.to === to)) return;
    const laid = this.laid[turnKey(from, to)];
    if (laid === null) return;
    const u = { x: 0, z: 0, dx: 0, dz: 0 }, v = { ...u };
    at(from, from.len, u); at(to, 0, v);
    const d = Math.hypot(v.x - u.x, v.z - u.z), n = Math.max(2, Math.ceil(d / 1.2) + 2), pts = laid ? Float64Array.from(laid) : new Float64Array(n * 2);
    const k = way === "back" ? Math.max(5, d * 1.4) : d * (way === "straight" ? 0.4 : 0.55) * 1.0;
    if (!laid) for (let i = 0; i < n; i++) {
      const t = i / (n - 1), s = 1 - t, a = s * s * s, b = 3 * s * s * t, c = 3 * s * t * t, e = t * t * t;
      pts[i * 2] = a * u.x + b * (u.x + u.dx * k) + c * (v.x - v.dx * k) + e * v.x;
      pts[i * 2 + 1] = a * u.z + b * (u.z + u.dz * k) + c * (v.z - v.dz * k) + e * v.z;
    }
    if (!laid && d < 0.4) { pts.set([u.x, u.z]); for (let i = 1; i < n; i++) { pts[i * 2] = u.x + u.dx * 0.02 * i; pts[i * 2 + 1] = u.z + u.dz * 0.02 * i; } }   // a street that only goes on
    const angle = Math.abs(Math.atan2(u.dx * v.dz - u.dz * v.dx, u.dx * v.dx + u.dz * v.dz)), radius = d / Math.max(0.05, 2 * Math.sin(Math.min(angle, Math.PI) / 2));
    const speed = way === "straight" ? Math.min(from.speed, to.speed) : Math.min(from.speed, Math.max(3.2, Math.sqrt(2.3 * radius)));
    const p = this.path(pts, speed, j);
    p.turn = { from, to, way, conflicts: null };
    from.lane!.turns.push(p);
    const all = this.turns.get(j);
    if (all) all.push(p); else this.turns.set(j, [p]);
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
