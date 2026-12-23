/**
 * Where the crowd walks: moves_walkers.walks.bin (engine/export/walkers_net.mjs), the game's walks.bin (pipeline/walks.py, src/world/people/net.ts) cut to the nine tiles, in
 * scene coordinates. Lines along the kerbs and over the crossings, joined at nodes; a place is an edge, a distance along it and a step to the left of its direction. What
 * stands beside the lines comes in the same file (things.ts). Built once; nothing here allocates after that.
 */
export const SIDEWALK = 0, CROSSING = 1, UNPAINTED = 2;
export interface Spot { x: number; y: number; z: number; dx: number; dz: number; lo: number; hi: number; tilt: number }
export interface Stop { x: number; y: number; z: number; heading: number; roof: boolean }
type Plan = [number, number, [number, number][]] | [];
interface Head { edges: number; points: number; stops: number; nodes: number; things: number; lights: Plan[]; groups: (string | null)[]; start: number; clear: number }

const CELL = 32, EMPTY: readonly number[] = [];

export class Net {
  readonly count: number;
  readonly a: Uint32Array; readonly b: Uint32Array; readonly first: Uint32Array; readonly n: Uint16Array;
  readonly kind: Uint8Array; readonly shops: Uint8Array; readonly desks: Uint8Array; readonly light: Int16Array;
  readonly len: Float32Array;
  readonly x: Float32Array; readonly z: Float32Array; readonly y: Float32Array; readonly lo: Float32Array; readonly hi: Float32Array; readonly tilt: Float32Array;
  /** distance from the edge's begin */
  readonly at: Float32Array;
  readonly stops: Stop[] = [];
  readonly nodes: number;
  /** edges at a node: `around[from[n] .. from[n + 1]]` */
  readonly from: Uint32Array; readonly around: Uint32Array;
  /** the clock of the lights is part traffic's: its start plus the page's seconds; the last seconds of a green in which nobody should set off any more */
  readonly start: number; readonly clear: number;
  /** what stands beside the lines: per thing edge, from and to along it, from and to across it (metres), by edge and where it begins; the things of edge e are
   * `thingFrom[e] .. thingFrom[e + 1]`, the longest of them `thingLong[e]` */
  readonly thingE: Uint32Array; readonly thing: Float32Array; readonly thingFrom: Uint32Array; readonly thingLong: Float32Array;
  private readonly plans: Plan[];
  private readonly grid = new Map<number, number[]>();

  constructor(file: ArrayBuffer) {
    const v = new DataView(file), l = v.getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(file, 4, l))) as Head;
    const E = (this.count = head.edges), P = head.points;
    this.nodes = head.nodes; this.plans = head.lights; this.start = head.start; this.clear = head.clear;
    this.a = new Uint32Array(E); this.b = new Uint32Array(E); this.first = new Uint32Array(E); this.n = new Uint16Array(E);
    this.kind = new Uint8Array(E); this.shops = new Uint8Array(E); this.desks = new Uint8Array(E); this.light = new Int16Array(E); this.len = new Float32Array(E);
    this.x = new Float32Array(P); this.z = new Float32Array(P); this.y = new Float32Array(P); this.lo = new Float32Array(P); this.hi = new Float32Array(P); this.tilt = new Float32Array(P); this.at = new Float32Array(P);
    const e0 = 4 + l, s0 = e0 + E * 32, p0 = s0 + head.stops * 20, t0 = p0 + P * 10 + (-(P * 10) & 3), degree = new Uint32Array(head.nodes + 1);
    for (let i = 0; i < head.stops; i++) { const o = s0 + i * 20; this.stops.push({ x: v.getFloat32(o, true), y: v.getFloat32(o + 4, true), z: v.getFloat32(o + 8, true), heading: v.getFloat32(o + 12, true), roof: v.getFloat32(o + 16, true) > 0 }); }
    for (let e = 0; e < E; e++) {
      const o = e0 + e * 32, x = v.getFloat32(o + 20, true), z = v.getFloat32(o + 24, true), y = v.getFloat32(o + 28, true), f = v.getUint32(o + 8, true), n = v.getUint16(o + 12, true);
      const a = (this.a[e] = v.getUint32(o, true)), b = (this.b[e] = v.getUint32(o + 4, true));
      this.first[e] = f; this.n[e] = n; this.kind[e] = v.getUint8(o + 14); this.shops[e] = v.getUint8(o + 15); this.light[e] = v.getInt16(o + 16, true); this.desks[e] = v.getUint8(o + 18);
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
    this.thingE = new Uint32Array(T); this.thing = new Float32Array(T * 4); this.thingFrom = new Uint32Array(E + 1); this.thingLong = new Float32Array(E);
    for (let i = 0; i < T; i++) {
      const o = t0 + i * 16, e = v.getUint32(o, true), s0 = v.getFloat32(o + 4, true), s1 = v.getFloat32(o + 8, true);
      this.thingE[i] = e; this.thing.set([s0, s1, v.getInt16(o + 12, true) / 100, v.getInt16(o + 14, true) / 100], i * 4);
      this.thingFrom[e + 1]++; this.thingLong[e] = Math.max(this.thingLong[e], s1 - s0);
    }
    for (let e = 0; e < E; e++) this.thingFrom[e + 1] += this.thingFrom[e];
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
    const f = this.first[e], n = this.n[e], A = this.at;
    let best = 1e9, at = s;
    for (let i = f; i < f + n - 1; i++) {
      if (A[i + 1] < s - reach || A[i] > s + reach) continue;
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
    if (!p.length) return 99;
    const t = (((time + p[1]) % p[0]) + p[0]) % p[0], w = p[2];
    for (let i = 0; i < w.length; i++) { const a = w[i][0], l = w[i][1]; if (t >= a && t < a + l) return a + l - t; }
    return 0;
  }
}
