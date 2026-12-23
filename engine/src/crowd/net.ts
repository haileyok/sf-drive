/**
 * Where the crowd walks: moves_walkers.walks.bin (engine/export/walkers_net.mjs), the game's walks.bin (pipeline/walks.py, src/world/people/net.ts) cut to the nine tiles, in
 * scene coordinates. Lines along the kerbs and over the crossings, joined at nodes; a place is an edge, a distance along it and a step to the left of its direction. What
 * stands beside the lines comes in the same file (things.ts). Built once; nothing here allocates after that.
 * Over the whole city (Net.city()): the tiles' files (walk@i_j/crowd.bin, export/crowd_tile.mjs) come and go with the eye (add(), hide()); edges, nodes and lights keep the city's
 * numbers, so whoever walks keeps their edge. A tile's lines stay known once read (the whole city is some 20 MB); hidden, they are out of near() and the nodes' lists, so that
 * nobody comes or turns onto them. `version` changes with every change. The tiles bring places to rest too (benches, café chairs, lawns: `rests`) and how much each edge
 * is the joggers' (`jogs`).
 */
export const SIDEWALK = 0, CROSSING = 1, UNPAINTED = 2;
/** what a place to rest is (crowd_tile.mjs): a seat with a back, one without (a stool, a backless bench, a picnic table's), a spot on a lawn */
export const SEAT = 0, STOOL = 1, LAWN = 2;
/**
 * A place to rest: a seat's front edge in the middle of the place at the seat's top, or a spot on a lawn on the ground; the way one sits there (as a yaw: towards
 * sin, cos); its kind; a lawn's people or the places of the seat's look; how the ground rises to x and to z (lawns); whether its tile is shown; how many rest there
 * (the crowd's); a number 0 .. 1 of its own, the same every time (whether somebody is there at an hour).
 */
export interface Rest { x: number; y: number; z: number; heading: number; kind: number; size: number; gx: number; gz: number; on: boolean; by: number; like: number; tile?: string }
export interface Spot { x: number; y: number; z: number; dx: number; dz: number; lo: number; hi: number; tilt: number }
export interface Stop { x: number; y: number; z: number; heading: number; roof: boolean; tile?: string }
type Plan = [number, number, [number, number][]] | [];
interface Head { edges: number; points: number; stops: number; nodes: number; things: number; lights: Plan[]; groups: (string | null)[]; start: number; clear: number }
/** the city's counts (crowd/index.json, and in every tile's file) */
export interface City { edges: number; nodes: number; lights: number; start: number; clear: number }
interface TileHead { tile: [number, number]; edges: number; points: number; stops: number; things: number; rests?: number; green?: boolean; all: { edges: number; nodes: number; lights: number }; lights: [number, Plan][]; start: number; clear: number }

const CELL = 32, EMPTY: readonly number[] = [];

export class Net {
  readonly count: number;
  readonly a: Uint32Array; readonly b: Uint32Array; readonly first: Uint32Array; readonly n: Uint16Array;
  readonly kind: Uint8Array; readonly shops: Uint8Array; readonly desks: Uint8Array; readonly light: Int16Array;
  /** how busy the line is, 50 as its shops and offices say (0: not told, as 50) */
  readonly busy: Uint8Array;
  /** how much the line is the joggers' (beside a park, along the water): 0 .. 255 (the tile's `green`) */
  readonly jogs: Uint8Array;
  readonly len: Float32Array;
  /** whether the edge is there (its tile shown) */
  readonly present: Uint8Array;
  x: Float32Array; z: Float32Array; y: Float32Array; lo: Float32Array; hi: Float32Array; tilt: Float32Array;
  /** distance from the edge's begin */
  at: Float32Array;
  readonly stops: Stop[] = [];
  /** the places to rest of the tiles shown */
  readonly rests: Rest[] = [];
  readonly nodes: number;
  /** edges at a node: `around[from[n] .. from[n + 1]]` */
  readonly from: Uint32Array; readonly around: Uint32Array;
  /** the clock of the lights is part traffic's: its start plus the page's seconds; the last seconds of a green in which nobody should set off any more */
  readonly start: number; readonly clear: number;
  /** what stands beside the lines: per thing edge, from and to along it, from and to across it (metres), by edge and where it begins; the things of edge e are
   * `thingFrom[e] .. thingTo[e]`, the longest of them `thingLong[e]` */
  thingE: Uint32Array; thing: Float32Array; readonly thingFrom: Uint32Array; readonly thingTo: Uint32Array; readonly thingLong: Float32Array;
  /** changes whenever tiles come or go */
  version = 0;
  private readonly plans: Plan[];
  private readonly grid = new Map<number, number[]>();
  /** Net.city(): the tiles read, their edges, the grid's squares they touch, whether shown; points and things used of the pools */
  private readonly tiles = new Map<string, { edges: Uint32Array; keys: number[]; stops: Stop[]; rests: Rest[]; shown: boolean }>();   // keys: square, edge, square, edge ...
  private used = 0; private thingsUsed = 0;

  /** The whole city, empty: tiles come with add(). */
  static city(c: City): Net { return new Net(null, c); }

  constructor(file: ArrayBuffer | null, city?: City) {
    if (!file) {
      const E = (this.count = city!.edges);
      this.nodes = city!.nodes; this.plans = new Array<Plan>(city!.lights).fill([]); this.start = city!.start; this.clear = city!.clear;
      this.a = new Uint32Array(E); this.b = new Uint32Array(E); this.first = new Uint32Array(E); this.n = new Uint16Array(E); this.kind = new Uint8Array(E); this.shops = new Uint8Array(E);
      this.desks = new Uint8Array(E); this.busy = new Uint8Array(E); this.jogs = new Uint8Array(E); this.light = new Int16Array(E).fill(-1); this.len = new Float32Array(E); this.present = new Uint8Array(E);
      const P = 1 << 16; this.x = new Float32Array(P); this.z = new Float32Array(P); this.y = new Float32Array(P); this.lo = new Float32Array(P); this.hi = new Float32Array(P); this.tilt = new Float32Array(P); this.at = new Float32Array(P);
      this.from = new Uint32Array(this.nodes + 1); this.around = new Uint32Array(E * 2);
      this.thingE = new Uint32Array(1 << 14); this.thing = new Float32Array(4 << 14); this.thingFrom = new Uint32Array(E); this.thingTo = new Uint32Array(E); this.thingLong = new Float32Array(E);
      return;
    }
    const v = new DataView(file), l = v.getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(file, 4, l))) as Head;
    const E = (this.count = head.edges), P = head.points;
    this.nodes = head.nodes; this.plans = head.lights; this.start = head.start; this.clear = head.clear;
    this.a = new Uint32Array(E); this.b = new Uint32Array(E); this.first = new Uint32Array(E); this.n = new Uint16Array(E);
    this.kind = new Uint8Array(E); this.shops = new Uint8Array(E); this.desks = new Uint8Array(E); this.busy = new Uint8Array(E); this.jogs = new Uint8Array(E); this.light = new Int16Array(E); this.len = new Float32Array(E); this.present = new Uint8Array(E).fill(1);
    this.x = new Float32Array(P); this.z = new Float32Array(P); this.y = new Float32Array(P); this.lo = new Float32Array(P); this.hi = new Float32Array(P); this.tilt = new Float32Array(P); this.at = new Float32Array(P);
    const e0 = 4 + l, s0 = e0 + E * 32, p0 = s0 + head.stops * 20, t0 = p0 + P * 10 + (-(P * 10) & 3), degree = new Uint32Array(head.nodes + 1);
    for (let i = 0; i < head.stops; i++) { const o = s0 + i * 20; this.stops.push({ x: v.getFloat32(o, true), y: v.getFloat32(o + 4, true), z: v.getFloat32(o + 8, true), heading: v.getFloat32(o + 12, true), roof: v.getFloat32(o + 16, true) > 0 }); }
    for (let e = 0; e < E; e++) {
      const o = e0 + e * 32, x = v.getFloat32(o + 20, true), z = v.getFloat32(o + 24, true), y = v.getFloat32(o + 28, true), f = v.getUint32(o + 8, true), n = v.getUint16(o + 12, true);
      const a = (this.a[e] = v.getUint32(o, true)), b = (this.b[e] = v.getUint32(o + 4, true));
      this.first[e] = f; this.n[e] = n; this.kind[e] = v.getUint8(o + 14); this.shops[e] = v.getUint8(o + 15); this.light[e] = v.getInt16(o + 16, true); this.desks[e] = v.getUint8(o + 18); this.busy[e] = v.getUint8(o + 19);
      degree[a + 1]++; degree[b + 1]++;
      let run = 0, last = -1;
      for (let i = f; i < f + n; i++) {
        const q = p0 + i * 10;
        this.x[i] = x + v.getInt16(q, true) / 100; this.z[i] = z + v.getInt16(q + 2, true) / 100; this.y[i] = y + v.getInt16(q + 4, true) / 100;
        this.lo[i] = v.getInt8(q + 6) / 10; this.hi[i] = v.getInt8(q + 7) / 10; this.tilt[i] = v.getInt8(q + 8) / 500;
        if (i > f) run += Math.hypot(this.x[i] - this.x[i - 1], this.z[i] - this.z[i - 1]);
        this.at[i] = run;
        const k = this.key(this.x[i], this.z[i]);
        if (k !== last) { last = k; const c = this.grid.get(k); if (!c) this.grid.set(k, [e]); else if (c[c.length - 1] !== e) c.push(e); }
      }
      this.len[e] = run;
    }
    for (let i = 0; i < head.nodes; i++) degree[i + 1] += degree[i];
    this.from = degree; this.around = new Uint32Array(E * 2);
    const fill = degree.slice();
    for (let e = 0; e < E; e++) { this.around[fill[this.a[e]]++] = e; this.around[fill[this.b[e]]++] = e; }
    // things, sorted by edge and then by where they begin
    const T = head.things;
    this.thingE = new Uint32Array(T); this.thing = new Float32Array(T * 4); this.thingFrom = new Uint32Array(E + 1); this.thingTo = this.thingFrom.subarray(1); this.thingLong = new Float32Array(E);
    for (let i = 0; i < T; i++) {
      const o = t0 + i * 16, e = v.getUint32(o, true), s0 = v.getFloat32(o + 4, true), s1 = v.getFloat32(o + 8, true);
      this.thingE[i] = e; this.thing.set([s0, s1, v.getInt16(o + 12, true) / 100, v.getInt16(o + 14, true) / 100], i * 4);
      this.thingFrom[e + 1]++; this.thingLong[e] = Math.max(this.thingLong[e], s1 - s0);
    }
    for (let e = 0; e < E; e++) this.thingFrom[e + 1] += this.thingFrom[e];
  }

  /**
   * A tile's file (crowd_tile.mjs) under `name`: its lines come in and are shown. A tile read before is only shown again. Copies what it needs; the buffer may go.
   */
  add(file: ArrayBuffer, name: string): void {
    const had = this.tiles.get(name);
    if (had) { this.show(name, true); return; }
    const v = new DataView(file), l = v.getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(file, 4, l))) as TileHead, E = head.edges, P = head.points;
    if (head.all.edges !== this.count || head.all.nodes !== this.nodes) throw new Error(`crowd tile ${name}: of another city (${head.all.edges} edges, this ${this.count})`);
    const i0 = 4 + l, e0 = i0 + E * 4, s0 = e0 + E * 32, p0 = s0 + head.stops * 20, t0 = p0 + P * 10 + (-(P * 10) & 3), ids = new Uint32Array(E), keys: number[] = [], stops: Stop[] = [];
    this.room(this.used + P, this.thingsUsed + head.things);
    for (const [g, plan] of head.lights) this.plans[g] = plan;
    const base = this.used;
    for (let k = 0; k < E; k++) {
      const e = (ids[k] = v.getUint32(i0 + k * 4, true)), o = e0 + k * 32, x = v.getFloat32(o + 20, true), z = v.getFloat32(o + 24, true), y = v.getFloat32(o + 28, true), f = base + v.getUint32(o + 8, true), n = v.getUint16(o + 12, true);
      this.a[e] = v.getUint32(o, true); this.b[e] = v.getUint32(o + 4, true); this.first[e] = f; this.n[e] = n; this.kind[e] = v.getUint8(o + 14); this.shops[e] = v.getUint8(o + 15);
      this.light[e] = v.getInt16(o + 16, true); this.desks[e] = v.getUint8(o + 18); this.busy[e] = v.getUint8(o + 19);
      let run = 0, last = -1;
      for (let i = f; i < f + n; i++) {
        const q = p0 + (i - base) * 10;
        this.x[i] = x + v.getInt16(q, true) / 100; this.z[i] = z + v.getInt16(q + 2, true) / 100; this.y[i] = y + v.getInt16(q + 4, true) / 100;
        this.lo[i] = v.getInt8(q + 6) / 10; this.hi[i] = v.getInt8(q + 7) / 10; this.tilt[i] = v.getInt8(q + 8) / 500;
        if (i > f) run += Math.hypot(this.x[i] - this.x[i - 1], this.z[i] - this.z[i - 1]);
        this.at[i] = run;
        const c = this.key(this.x[i], this.z[i]); if (c !== last) { last = c; keys.push(c, e); }
      }
      this.len[e] = run; this.thingFrom[e] = this.thingTo[e] = 0; this.thingLong[e] = 0;
    }
    this.used += P;
    for (let i = 0; i < head.stops; i++) { const o = s0 + i * 20; stops.push({ x: v.getFloat32(o, true), y: v.getFloat32(o + 4, true), z: v.getFloat32(o + 8, true), heading: v.getFloat32(o + 12, true), roof: v.getFloat32(o + 16, true) > 0, tile: name }); }
    // things, by edge and where they begin, as the file has them
    for (let i = 0; i < head.things; i++) {
      const o = t0 + i * 16, e = ids[v.getUint32(o, true)], s0 = v.getFloat32(o + 4, true), s1 = v.getFloat32(o + 8, true), at = this.thingsUsed + i;
      if (this.thingFrom[e] === this.thingTo[e]) this.thingFrom[e] = this.thingTo[e] = at;
      this.thingE[at] = e; this.thing[at * 4] = s0; this.thing[at * 4 + 1] = s1; this.thing[at * 4 + 2] = v.getInt16(o + 12, true) / 100; this.thing[at * 4 + 3] = v.getInt16(o + 14, true) / 100;
      this.thingTo[e] = at + 1; this.thingLong[e] = Math.max(this.thingLong[e], s1 - s0);
    }
    this.thingsUsed += head.things;
    // places to rest, and how much each edge is the joggers', where the file has them
    const r0 = t0 + head.things * 16, R = head.rests ?? 0, rests: Rest[] = [];
    for (let i = 0; i < R; i++) {
      const o = r0 + i * 20, x = v.getFloat32(o, true), z = v.getFloat32(o + 8, true), h = Math.imul(Math.floor(x * 100), 73856093) ^ Math.imul(Math.floor(z * 100), 19349663);
      rests.push({ x, y: v.getFloat32(o + 4, true), z, heading: v.getInt16(o + 12, true) / 10000, kind: v.getUint8(o + 14), size: v.getUint8(o + 15), gx: v.getInt8(o + 16) / 100, gz: v.getInt8(o + 17) / 100,
        on: false, by: 0, like: (Math.imul(h ^ (h >>> 13), 0x5bd1e995) >>> 0) / 4294967296, tile: name });
    }
    if (head.green) for (let k = 0, g0 = r0 + R * 20; k < E; k++) this.jogs[ids[k]] = v.getUint8(g0 + k);
    this.tiles.set(name, { edges: ids, keys, stops, rests, shown: false });
    this.show(name, true);
  }

  /** Puts a tile read before out of the way (its lines out of near() and the nodes' lists, its stops out of `stops`), or back. */
  show(name: string, on: boolean): void {
    const t = this.tiles.get(name);
    if (!t || t.shown === on) return;
    t.shown = on;
    for (const e of t.edges) this.present[e] = on ? 1 : 0;
    const K = t.keys;
    for (let k = 0; k < K.length; k += 2) {
      const c = K[k], e = K[k + 1], list = this.grid.get(c);
      if (on) { if (!list) this.grid.set(c, [e]); else if (!list.includes(e)) list.push(e); }
      else if (list) { const at = list.indexOf(e); if (at >= 0) list.splice(at, 1); if (!list.length) this.grid.delete(c); }
    }
    if (on) this.stops.push(...t.stops); else { const keep = this.stops.filter((s) => s.tile !== name); this.stops.length = 0; this.stops.push(...keep); }
    for (const r of t.rests) r.on = on;
    if (on) this.rests.push(...t.rests); else { const keep = this.rests.filter((r) => r.tile !== name); this.rests.length = 0; this.rests.push(...keep); }
    // the nodes' lists of what is shown
    const F = this.from, A = this.around; F.fill(0);
    for (let e = 0; e < this.count; e++) if (this.present[e]) { F[this.a[e] + 1]++; F[this.b[e] + 1]++; }
    for (let i = 0; i < this.nodes; i++) F[i + 1] += F[i];
    const fill = F.slice();
    for (let e = 0; e < this.count; e++) if (this.present[e]) { A[fill[this.a[e]]++] = e; A[fill[this.b[e]]++] = e; }
    this.version++;
  }
  hide(name: string): void { this.show(name, false); }
  /** the tiles read, and whether each is shown */
  shown(): [string, boolean][] { return [...this.tiles].map(([k, t]) => [k, t.shown]); }

  /** pools big enough for so many points and things */
  private room(points: number, things: number): void {
    if (points > this.x.length) {
      let m = this.x.length; while (m < points) m *= 2;
      const grow = (a: Float32Array) => { const b = new Float32Array(m); b.set(a.subarray(0, this.used)); return b; };
      this.x = grow(this.x); this.z = grow(this.z); this.y = grow(this.y); this.lo = grow(this.lo); this.hi = grow(this.hi); this.tilt = grow(this.tilt); this.at = grow(this.at);
    }
    if (things > this.thingE.length) {
      let m = this.thingE.length; while (m < things) m *= 2;
      const e = new Uint32Array(m); e.set(this.thingE.subarray(0, this.thingsUsed)); this.thingE = e;
      const t = new Float32Array(m * 4); t.set(this.thing.subarray(0, this.thingsUsed * 4)); this.thing = t;
    }
  }

  private key(x: number, z: number): number { return (Math.floor(x / CELL) + 512) * 1024 + Math.floor(z / CELL) + 512; }
  /** Edges that touch the square of 32 m around a place. */
  near(x: number, z: number): readonly number[] { return this.grid.get(this.key(x, z)) ?? EMPTY; }

  /** The place `s` metres along an edge; direction as the edge runs. */
  spot(e: number, s: number, o: Spot): Spot {
    const f = this.first[e], A = this.at;
    let lo = f, hi = f + this.n[e] - 2;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (A[m] <= s) lo = m; else hi = m - 1; }
    const l = A[lo + 1] - A[lo] || 1e-6, t = Math.min(1, Math.max(0, (s - A[lo]) / l)), i = lo, j = lo + 1, X = this.x[j] - this.x[i], Z = this.z[j] - this.z[i];
    o.x = this.x[i] + X * t; o.z = this.z[i] + Z * t; o.y = this.y[i] + (this.y[j] - this.y[i]) * t; o.dx = X / l; o.dz = Z / l;
    o.lo = this.lo[i] + (this.lo[j] - this.lo[i]) * t; o.hi = this.hi[i] + (this.hi[j] - this.hi[i]) * t; o.tilt = this.tilt[i] + (this.tilt[j] - this.tilt[i]) * t;
    return o;
  }

  /** The place on an edge nearest to a point, looked for around `s`. */
  nearest(e: number, x: number, z: number, s: number, reach: number): number {
    const f = this.first[e], n = this.n[e], A = this.at, from = s - reach, to = s + reach;
    let best = 1e9, at = s, lo = f, hi = f + n - 2;
    // the first piece that reaches `from`, by halves; then on until one begins beyond `to`
    while (lo < hi) { const m = (lo + hi) >> 1; if (A[m + 1] < from) lo = m + 1; else hi = m; }
    for (let i = lo; i < f + n - 1; i++) {
      if (A[i] > to) break;
      if (A[i + 1] < from) continue;
      const X = this.x[i + 1] - this.x[i], Z = this.z[i + 1] - this.z[i], l = X * X + Z * Z || 1e-6, t = Math.min(1, Math.max(0, ((x - this.x[i]) * X + (z - this.z[i]) * Z) / l));
      const d = (x - this.x[i] - X * t) ** 2 + (z - this.z[i] - Z * t) ** 2;
      if (d < best) { best = d; at = A[i] + (A[i + 1] - A[i]) * t; }
    }
    return at;
  }

  /** Seconds of green left for the people on this crossing at `time` (the lights' clock); 0 while it's red, 99 where there is no light. */
  green(e: number, time: number): number {
    const g = this.light[e];
    if (g < 0) return 99;
    const p = this.plans[g];
    if (!p || !p.length) return 99;
    const t = (((time + p[1]) % p[0]) + p[0]) % p[0], w = p[2];
    for (let i = 0; i < w.length; i++) { const a = w[i][0], l = w[i][1]; if (t >= a && t < a + l) return a + l - t; }
    return 0;
  }
}
