import type { Light } from "../signals";
import { at, beside, EASE, type Network, type Path, type Spot } from "./network";

/** What a body needs of space: length, distance between the axles, both in metres. `share`: how often it's seen, 1 for an ordinary car. */
export interface Body { length: number; base: number; share: number }

export interface Car {
  id: number; body: number; tint: number; path: Path; s: number; v: number; a: number; length: number; base: number;
  /** Next turn, chosen on entering a lane; `go` once the car may cross the junction. */
  next: Path | null; go: boolean; since: number; stood: number; stuck: number;
  prev: Path | null;
  /** Turns that its tail has not left yet, with the metres still to go. */
  tail: [Path, number][]; bold: number; side: number; still: number;
  x: number; z: number; heading: number; steer: number; roll: number; brake: boolean; blink: -1 | 0 | 1;
  /** where it points, as a direction */
  hx: number; hz: number;
  /** when it last looked at the others */
  thought: number;
  /** a bus: how many stops of this lane are behind it, and the seconds it still stands at the next one */
  halt: number; wait: number;
  /** metres it has drawn over to the kerb */
  over: number;
  /** metres it keeps to the left of its lane to pass somebody on a bicycle (below zero) */
  pass: number;
  /** somebody sees it, so its place has to be right in every frame and not only when it thinks; set by whoever draws */
  shown: boolean;
}
/** Somebody on a bicycle: where, which way, how fast. */
export interface Rider { x: number; z: number; hx: number; hz: number; v: number }
/** Somebody on foot: where, and how fast they walk, m/s. `room`: how far beside them there is enough of it, for what isn't a person. */
export interface Walker { x: number; z: number; vx: number; vz: number; room?: number }
export interface Lights { state(group: string): { light: Light; left: number } }

/** Every car looks around so often, seconds: half of them each time. In between they roll on. */
const THINK = 1 / 15;
/** Cars that may matter to a car are looked up by square: side in metres, and how many of them in a row before they begin again. */
const CELL = 32, ROW = 64;
/** Longer than this is a bus, metres. It stands so many seconds at a stop, and moves over by so much for it where nobody parks. */
const BUS = 9, STAND = 9, OVER = 0.55;
/** Half its width: a bus, a van, a car. */
export const halfWide = (c: { length: number }): number => (c.length > BUS ? 1.27 : c.length > 5.4 ? 1.0 : 0.92);
/** Metres that a car leaves between its side and somebody on a bicycle, half as wide as `ELBOW`; how far it moves over for that at most. */
const BESIDE = 1, ELBOW = 0.32, ACROSS = 1.9;
const ACC = 1.7, DEC = 2.3, GAP = 2.1, HEAD = 1.25, NEAR = 130, FAR = 400;

/** How much of its strength a car that drives `v` wants to brake with, `g` metres behind something that drives `vl`. */
const pull = (v: number, g: number, vl: number, s0: number): number => { const s = (s0 + Math.max(0, v * HEAD + (v * (v - vl)) / (2 * Math.sqrt(ACC * DEC)))) / Math.max(0.2, g); return s * s; };

/** Cars that keep their lane, their distance and the rules: lights, stop signs, right of way, never blocking a junction. */
export class Sim {
  readonly cars: Car[] = [];
  private readonly on = new Map<Path, Car[]>();                         // front car first
  private readonly held = new Map<Path, Set<Car>>();                    // cars that cross or are about to cross on this turn
  private readonly grid = new Map<number, Path[]>();
  private count = 0;
  private full = false;                                                 // may() said no because there's no room behind the junction
  private seed = 1;
  time = 0;
  private thought = 0;
  private half = 0;
  private readonly first = new Int16Array(ROW * ROW);
  private readonly after = new Int16Array(1024);
  /** Where buses stop: lane by name, metres from its start to the bus's nose (tools/halts.mjs). */
  private halts: Record<string, number[]> = {};
  /** Streets with bus lines: buses stay on them. */
  private readonly routes = new Set<string>();
  /** The car somebody drives: the others see it and stop for it. */
  player: { id: -1; path: null; x: number; z: number; heading: number; length: number; v: number } | null = null;
  /** People near a road, or on it: cars stop for whoever is in their way or about to walk into it. */
  readonly walkers: Walker[] = [];
  /** People on bicycles: cars keep away from their sides, and stay behind them until the way past is free. */
  readonly riders: Rider[] = [];
  /** squares of `first` with one of them close by */
  private readonly ridden = new Uint8Array(ROW * ROW);

  constructor(readonly net: Network, private readonly lights: Lights, private readonly bodies: Body[]) {
    const p = { x: 0, z: 0, dx: 0, dz: 0 };
    for (const l of net.lanes) {
      const seen = new Set<number>();
      for (let s = 0; s <= l.len; s += 20) { at(l, s, p); const k = this.key(p.x, p.z); if (!seen.has(k)) { seen.add(k); const c = this.grid.get(k); if (c) c.push(l); else this.grid.set(k, [l]); } }
    }
  }

  private key(x: number, z: number): number { return (Math.floor(x / 64) + 512) * 1024 + Math.floor(z / 64) + 512; }
  private rnd(): number { this.seed = (this.seed * 1664525 + 1013904223) >>> 0; return this.seed / 4294967296; }
  private list(p: Path): Car[] { let l = this.on.get(p); if (!l) this.on.set(p, (l = [])); return l; }

  /** New ones come between `near` and `far` metres away, in plain sight only beyond `open`. */
  readonly reach = { near: NEAR, far: FAR, open: 260 };

  /** Keeps about `want` cars around the viewer. `sees` says whether a spot is in the picture. */
  populate(x: number, z: number, want: number, sees: (x: number, z: number) => boolean, first = false): void {
    const { near, far, open } = this.reach;
    for (let i = this.cars.length - 1; i >= 0; i--) {
      const c = this.cars[i], d = Math.hypot(c.x - x, c.z - z);
      c.still = c.v < 0.3 ? c.still : this.time;
      if (d > far + 60 || (this.time - c.still > 90 && d > 120 && !sees(c.x, c.z))) this.remove(c);  // left the area, or part of a jam nobody sees
    }
    for (let tries = first ? want * 6 : this.cars.length < want * 0.8 ? 30 : 6; tries > 0 && this.cars.length < want; tries--) {
      const r = first ? far * Math.sqrt(this.rnd()) : near + (far - near) * Math.sqrt(this.rnd()), t = this.rnd() * 6.2832, cell = this.grid.get(this.key(x + r * Math.cos(t), z + r * Math.sin(t)));
      if (!cell) continue;
      const lane = cell[Math.floor(this.rnd() * cell.length)];
      if (this.rnd() * 3 > lane.lane!.busy || lane.len < 14) continue;
      const s = 5 + this.rnd() * (lane.len - 10), p = { x: 0, z: 0, dx: 0, dz: 0 };
      at(lane, s, p);
      const d = Math.hypot(p.x - x, p.z - z);
      if (!first && (d < near || (d < open && sees(p.x, p.z)))) continue;
      if (this.list(lane).some((c) => Math.abs(c.s - s) < 13)) continue;
      this.add(lane, s);
    }
  }

  /** The lane nearest to a spot, and how far along it that is. */
  nearest(x: number, z: number): { lane: Path; s: number; x: number; z: number; heading: number } | null {
    let best = 1e9, out: { lane: Path; s: number; x: number; z: number; heading: number } | null = null;
    const p = { x: 0, z: 0, dx: 0, dz: 0 };
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++)
      for (const lane of this.grid.get(this.key(x + a * 64, z + b * 64)) ?? [])
        for (let s = 0; s <= lane.len; s += 2) { at(lane, s, p); const d = Math.hypot(p.x - x, p.z - z); if (d < best) { best = d; out = { lane, s, x: p.x, z: p.z, heading: Math.atan2(p.dx, p.dz) }; } }
    return out;
  }

  /** The places on lanes around x, z, a step of 3 m apart, the nearest first. */
  *around(x: number, z: number, r: number): Generator<{ x: number; z: number; heading: number; ahead: (metres: number) => { x: number; z: number; dx: number; dz: number } }> {
    const p = { x: 0, z: 0, dx: 0, dz: 0 }, all: { lane: Path; s: number; d: number }[] = [];
    for (let a = -2; a <= 2; a++) for (let b = -2; b <= 2; b++)
      for (const lane of this.grid.get(this.key(x + a * 64, z + b * 64)) ?? [])
        for (let s = 0; s <= lane.len; s += 3) { at(lane, s, p); const d = Math.hypot(p.x - x, p.z - z); if (d < r) all.push({ lane, s, d }); }
    all.sort((a, b) => a.d - b.d);
    for (const { lane, s } of all) { at(lane, s, p); yield { x: p.x, z: p.z, heading: Math.atan2(p.dx, p.dz), ahead: (m) => (at(lane, Math.min(lane.len, s + m), p), p) }; }
  }

  /** Makes room: no other car stays within r metres. */
  clear(x: number, z: number, r: number): void {
    for (let i = this.cars.length - 1; i >= 0; i--) if (Math.hypot(this.cars[i].x - x, this.cars[i].z - z) < r) this.remove(this.cars[i]);
  }

  /** From now on buses keep to the streets with stops, and halt there. */
  lines(halts: Record<string, number[]>): void {
    const n = new Map<string, number>();
    this.halts = halts;
    for (const l of this.net.lanes) { const { name, edge } = l.lane!; if (halts[name]) n.set(edge.name, (n.get(edge.name) ?? 0) + halts[name].length); }
    for (const [k, v] of n) if (k && v >= 4) this.routes.add(k);
  }

  /** Which body drives next: most are ordinary cars, few are vans and cabs; a bus only where its line runs. */
  private draw(lane: Path): number {
    const line = this.routes.size ? (this.routes.has(lane.lane!.edge.name) ? 6 : 0) : 1, w = this.bodies.map((b) => b.share * (b.length > BUS ? line : 1));
    let r = this.rnd() * w.reduce((a, b) => a + b, 0);
    for (let i = 0; i < w.length; i++) if ((r -= w[i]) < 0) return i;
    return 0;
  }

  private add(lane: Path, s: number): void {
    const body = this.draw(lane), b = this.bodies[body];
    const c: Car = {
      id: this.count++, body, tint: Math.floor(this.rnd() * 16777216), path: lane, s, v: lane.speed * 0.6, a: 0, length: b.length, base: b.base, next: null, go: false, since: 0, stood: 0, stuck: 0, prev: null, tail: [],
      bold: 0.82 + 0.3 * this.rnd(), side: (this.rnd() - 0.5) * 0.35, still: this.time, x: 0, z: 0, heading: 0, steer: 0, roll: 0, brake: false, blink: 0, hx: 0, hz: 1, thought: this.time, shown: false, halt: 0, wait: 0, over: 0, pass: 0,
    };
    const at0 = this.stops(c);
    while (at0 && c.halt < at0.length && at0[c.halt] < s + c.length / 2) c.halt++;       // it has been there already
    this.choose(c);
    this.place(c);
    this.cars.push(c);
    const l = this.list(lane);
    l.push(c); l.sort((a, b2) => b2.s - a.s);
  }

  /** The stops of the lane a bus is on; null for everybody else. */
  private stops(c: Car): number[] | null { return c.length > BUS && c.path.lane ? this.halts[c.path.lane.name] ?? null : null; }

  private remove(c: Car): void {
    for (const p of [c.path, c.next]) { if (!p) continue; const l = this.on.get(p), i = l ? l.indexOf(c) : -1; if (i >= 0) l!.splice(i, 1); this.held.get(p)?.delete(c); }
    for (const [p] of c.tail) this.held.get(p)?.delete(c);
    this.cars.splice(this.cars.indexOf(c), 1);
  }

  private choose(c: Car): void {
    const t = c.path.lane!.turns, w = t.map((p) => ({ straight: 4, right: 1.1, left: 0.8, back: 0.5 })[p.turn!.way] * (0.4 + p.turn!.to.lane!.busy) * (c.length > BUS && this.routes.size && !this.routes.has(p.turn!.to.lane!.edge.name) ? 0.02 : 1)), sum = w.reduce((a, b) => a + b, 0);
    let r = this.rnd() * sum;
    c.next = t.length ? t[t.length - 1] : null;
    for (let i = 0; i < t.length; i++) if ((r -= w[i]) <= 0) { c.next = t[i]; break; }
    c.go = false; c.stood = 0; c.since = 0; c.stuck = 0;
  }

  /** May this car drive into the junction now? */
  private may(c: Car, line: number): boolean {
    const lane = c.path.lane!, t = c.next!, turn = t.turn!, d = line - c.s - c.length / 2;
    // no room behind the junction: wait before it instead of blocking it
    const ahead = this.on.get(turn.to), last = ahead?.length ? ahead[ahead.length - 1] : null, inside = this.held.get(t)?.size ?? 0;
    this.full = !!last && last.s - last.length / 2 < c.length + 1.5 + inside * 6.5 && last.v < 3;
    if (this.full) return false;
    let yields = false, own = "green" as Light;
    if (lane.ctl === "signal") {
      own = this.lights.state(lane.group!).light;
      const arrow = turn.way === "left" && lane.left ? this.lights.state(lane.left).light : "red";
      if (arrow === "green") own = "green";
      else if (turn.way === "left") yields = true;
      if (own === "red") {
        if (turn.way !== "right" || c.stood < 1.4) return false;       // right on red, after a stop
        yields = true;
      } else if (own === "yellow" && d > (c.v * c.v) / (2 * 3.2)) return false;
    } else if (lane.ctl === "stop") {
      if (c.stood < 0.7 + 0.5 * c.bold) return false;
      yields = true;
    } else if (turn.way === "left" || turn.way === "back") yields = true;
    for (const o of this.net.conflicts(t)) {
      const h = this.held.get(o);
      if (h?.size) for (const k of h) if (!(k.path === o && this.past(k, o, t))) return false;
      const from = o.turn!.from, other = from.lane!;
      const waiting = this.on.get(from)?.[0];
      if (!waiting || waiting.next !== o || waiting === c) continue;
      const far = other.stop - waiting.s - waiting.length / 2, soon = far / Math.max(3, waiting.v);
      if (lane.ctl === "stop" && other.ctl === "stop") {
        if (waiting.stood > 0 && waiting.since < c.since) return false;     // whoever came first goes first
      } else if (other.ctl === "signal") {
        if (yields && this.lights.state(other.group!).light === "green" && soon < 4.2 && !(o.turn!.way === "left" && waiting.v < 1)) return false;
      } else if (other.ctl === "none" && lane.ctl !== "signal") {
        if ((yields || (waiting.since && waiting.since < c.since)) && soon < 4.2 && !(lane.ctl === "none" && waiting.v < 0.5 && waiting.id > c.id)) return false;
      }
    }
    return true;
  }

  /** Is k on turn o already beyond where it meets turn t? */
  private past(k: Car, o: Path, t: Path): boolean {
    if (o.turn!.to === t.turn!.to) return false;
    const known = (o.turn!.meets ??= new Map<Path, number>());
    let meet = known.get(t);
    if (meet === undefined) {
      const p = { x: 0, z: 0, dx: 0, dz: 0 };
      meet = 0;
      for (let s = 0; s < o.len; s += 1.5) { at(o, s, p); for (let i = 0; i < t.pts.length; i += 2) if ((p.x - t.pts[i]) ** 2 + (p.z - t.pts[i + 1]) ** 2 < 5.3) { meet = s; break; } }
      known.set(t, meet);
    }
    return k.s - k.length / 2 > meet + 1;
  }

  step(dt: number): void {
    const { cars } = this;
    this.time += dt;
    if (this.time - this.thought >= THINK / 2) {
      // someone who comes late (long frames) lets everybody think once, not more often
      const both = this.time - this.thought >= THINK;
      this.thought = both ? this.time : this.thought + THINK / 2;
      for (const c of cars) if (!c.shown) this.place(c);
      this.sort();
      this.mark();
      for (let i = 0; i < cars.length; i++) { const c = cars[i]; if (both || ((c.id & 1) === this.half)) { this.think(c, this.time - c.thought); c.thought = this.time; } }
      this.half ^= 1;
    }
    for (let i = cars.length - 1; i >= 0; i--) this.move(cars[i], dt);
  }

  /** Puts every car into the square it's in. */
  private sort(): void {
    const { cars, first, after } = this;
    first.fill(-1);
    for (let i = 0; i < cars.length; i++) { const c = cars[i], k = (Math.floor(c.z / CELL) & (ROW - 1)) * ROW + (Math.floor(c.x / CELL) & (ROW - 1)); after[i] = first[k]; first[k] = i; }
  }

  /** Marks the squares from which a car may meet one of the riders. */
  private mark(): void {
    const { riders, ridden } = this;
    if (!riders.length && !this.marked) return;
    ridden.fill(0);
    this.marked = riders.length > 0;
    for (const r of riders) { const i = Math.floor(r.x / CELL), k = Math.floor(r.z / CELL); for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) ridden[((k + a) & (ROW - 1)) * ROW + ((i + b) & (ROW - 1))] = 1; }
  }
  private marked = false;

  /** How far a car can move to the left of the middle of this lane: onto the lane beside it, else up to its edge. */
  private room(p: Path): number {
    const l = p.lane;
    if (!l) return 0;                                                     // across a junction everybody keeps to the line
    if (l.room === undefined) {
      const { lanes } = l.edge, own = lanes.filter((o) => o.kind === "drive")[+l.name.split(":")[2]], left = own && lanes.some((o) => o.kind === "drive" && o !== own && (own.offset - o.offset) * l.dir > 0 && (own.offset - o.offset) * l.dir < own.width + 2);
      l.room = left ? ACROSS : Math.max(0, (own?.width ?? 3) / 2 - 1.05);
    }
    return l.room;
  }

  /** Whoever rides ahead or alongside, the same way: a metre from the car's side to the elbow. Past them on the other half of the street, if nobody comes there; until then behind them. */
  private keepAway(c: Car): void {
    const half = halfWide(c), back = c.length / 2 + 0.9;
    let want = 0;
    for (const r of this.riders) {
      const dx = r.x - c.x, dz = r.z - c.z;
      if (dx > 30 || dx < -30 || dz > 30 || dz < -30) continue;
      const f = dx * c.hx + dz * c.hz, s = dx * c.hz - dz * c.hx;
      if (f < -back - 1 || f > back + 22 || s > 7 || s < -7 || r.hx * c.hx + r.hz * c.hz < 0.75) continue;
      const { path, q } = this.follow(c, r.x, r.z);
      if (!path) continue;
      const ahead = this.u - c.s, off = (r.x - q.x) * q.dz - (r.z - q.z) * q.dx, need = off - half - ELBOW - BESIDE, g = ahead - back;
      if (ahead < -back - 0.6 || Math.abs(off) > 4 || need > 0.12 - c.side || off < -half - ELBOW - BESIDE) continue;
      const to = Math.max(-this.room(c.path), need) - Math.max(0, c.side);
      // one at the kerb, and there is room, or the car is at it already
      if (off > 0 && need > -this.room(c.path) - 0.25 && (g < 0 || this.free(c, r, ahead, to))) {
        want = Math.min(want, to);
        if (g < 0 || c.pass < to + 0.35) continue;                        // over there: past them
        if (g > 5) continue;
      } else if (g < -0.4) {
        // beside each other: in a street neither can do anything, where their ways across a junction meet the car lets go first whoever is level with its front
        if (c.path.lane || Math.abs(off) > half + ELBOW + 0.35 || ahead < (c.length > BUS ? 0.42 : 0.3) * c.length - 0.45) continue;
        if (this.gap > 0.3) { this.gap = 0.3; this.lead = r.v * 0.6; }
        continue;
      }
      if (g < this.gap) { this.gap = Math.max(0.3, g); this.lead = r.v; }
    }
    this.wish = want;
  }
  private wish = 0;

  /** Is the left free for as long as it takes car `c` to pass `r`, `ahead` metres before it? */
  private free(c: Car, r: Rider, ahead: number, to: number): boolean {
    const T = Math.min(9, (ahead + c.length / 2 + 4) / Math.max(1.5, Math.min(c.path.speed, c.v + 2) - r.v)), { hx, hz } = c;
    if (!c.path.lane || (c.path.len - c.s < ahead + 6 && c.path.lane.ctl !== "none")) return false;     // not before a stop line
    const clash = (o: { x: number; z: number; v: number; length: number }, ox: number, oz: number): boolean => {
      const dx = o.x - c.x, dz = o.z - c.z, f = dx * hx + dz * hz, s = dx * hz - dz * hx;
      if (f < -26 || f > 130 || s > -1.2 || s < to - 2.3) return false;
      return ox * hx + oz * hz > 0 ? f > -c.length - Math.max(0, o.v - c.v) * T && f < ahead + c.length : f > -4 && f < ahead + 8 + (c.v + o.v) * T;
    };
    for (const o of this.cars) if (o !== c && clash(o, o.hx, o.hz)) return false;
    const p = this.player;
    return !p || !clash(p, Math.sin(p.heading), Math.cos(p.heading));
  }

  private think(c: Car, dt: number): void {
    const p = c.path;
    let want = p.speed * (p.lane ? c.bold : 1), gap = 1e9, lead = 0;
    const row = this.on.get(p)!, i = row.indexOf(c);
    if (i > 0) { gap = row[i - 1].s - row[i - 1].length / 2 - c.s - c.length / 2; lead = row[i - 1].v; }
    let stop = 1e9, halt = 1e9;
    const calls = this.stops(c);
    if (calls && c.halt < calls.length) {
      halt = calls[c.halt] - c.s - c.length / 2;
      if (c.v < 0.25 && halt < 1.6) { if (!c.wait) c.wait = STAND * (0.7 + 1.1 * this.rnd()); if ((c.wait -= dt) <= 0) { c.wait = 0; c.halt++; halt = 1e9; } }
      else if (halt < -2) { c.halt++; c.wait = 0; halt = 1e9; }           // somebody pushed it past
    }
    c.over += ((halt < 16 ? OVER : 0) - c.over) * Math.min(1, dt * Math.min(1.2, c.v * 0.35));
    if (p.lane) {
      const lane = p.lane, d = lane.stop - c.s - c.length / 2, { bends } = p;
      if (bends) for (let k = 0; k < bends.length; k += 3) if (c.s < bends[k + 1] + 1 && bends[k] - c.s < 60) want = Math.min(want, Math.sqrt(bends[k + 2] * bends[k + 2] + 2 * 1.6 * Math.max(0, bends[k] - c.s)));
      if (i === 0 && c.next) {
        if (!c.go) {
          if (d < 40 && !c.since) c.since = this.time;
          c.stood = c.v < 0.25 && d < 2.6 ? c.stood + dt : c.stood;
          const reach = (c.v * c.v) / (2 * DEC) + 7;
          if (d < reach && halt > 1e8 && this.may(c, lane.stop)) { c.go = true; let h = this.held.get(c.next); if (!h) this.held.set(c.next, (h = new Set())); h.add(c); }
          else if (d < reach && this.full && c.v < 0.2 && (c.stuck += dt) > 14 && lane.turns.length > 1) { this.choose(c); c.stuck = 6; }   // jammed that way: take another one
          if (!c.go) stop = Math.max(0.01, d);
        }
        const v = c.next.speed;
        want = Math.min(want, Math.sqrt(v * v + 2 * 1.6 * Math.max(0, p.len - c.s)));
        if (c.go) { const [g, w] = this.beyond(c, p.len - c.s); if (g < gap) { gap = g; lead = w; } }
      } else if (!c.next) { want = Math.min(want, 0.5 + Math.sqrt(2 * 1.6 * Math.max(0, p.len - c.s))); }
    } else {
      const to = p.turn!.to, l = this.on.get(to), last = l?.length ? l[l.length - 1] : null;
      if (last) { const g = p.len - c.s + last.s - last.length / 2 - c.length / 2; if (g < gap) { gap = g; lead = last.v; } }
      for (const o of p.turn!.from.lane!.turns) {                         // the car in front may just have turned another way
        if (o === p) continue;
        const r = this.on.get(o); if (!r?.length) continue;
        const k = r[r.length - 1]; if (k.s >= c.s && k.s - k.length / 2 < 5 && k.s - c.s < 12) { const g = k.s - k.length / 2 - c.s - c.length / 2; if (g < gap) { gap = Math.max(0.3, g); lead = k.v; } }
      }
    }
    // lanes that run into each other or lie too close: whoever is ahead on the own way is followed, whatever lane it is on
    this.gap = gap; this.lead = lead;
    if (this.player) this.beside(c, this.player);
    for (const w of this.walkers) this.yieldTo(c, w);
    this.wish = 0;
    if (this.marked && this.ridden[(Math.floor(c.z / CELL) & (ROW - 1)) * ROW + (Math.floor(c.x / CELL) & (ROW - 1))]) this.keepAway(c);
    c.pass += Math.max(-1, Math.min(1, (this.wish - c.pass) * 2)) * Math.min(1.3, c.v * 0.3) * dt;
    const { cars, first, after } = this, i0 = Math.floor((c.x - 20) / CELL), i1 = Math.floor((c.x + 20) / CELL), k0 = Math.floor((c.z - 20) / CELL), k1 = Math.floor((c.z + 20) / CELL);
    for (let k = k0; k <= k1; k++) for (let j = i0; j <= i1; j++) for (let n = first[(k & (ROW - 1)) * ROW + (j & (ROW - 1))]; n >= 0; n = after[n]) { const o = cars[n]; if (o.path !== p) this.beside(c, o); }
    gap = this.gap; lead = this.lead;
    const free = 1 - (c.v / Math.max(0.5, want)) ** 4;
    let a = ACC * (free - (gap < 1e8 ? pull(c.v, gap, lead, GAP) : 0));
    if (halt < 1e8) stop = Math.min(stop, Math.max(0.01, halt));
    if (stop < 1e8) a = Math.min(a, ACC * (free - pull(c.v, stop + 0.9, 0, 1.0)));
    c.a += (Math.max(-7, Math.min(ACC, a)) - c.a) * Math.min(1, dt * 8);
  }

  private gap = 0;
  private lead = 0;
  /** Car `c` follows `o` too, if that one is ahead of it on a way that runs into its own. */
  private beside(c: Car, o: { id: number; x: number; z: number; heading: number; length: number; v: number; hx?: number; hz?: number }): void {
    const dx = o.x - c.x, dz = o.z - c.z, mine = o.id < 0;
    if (dx * dx + dz * dz > (mine ? 1600 : 400)) return;
    const { hx, hz } = c, f = dx * hx + dz * hz, ox = o.hx ?? Math.sin(o.heading), oz = o.hz ?? Math.cos(o.heading), with_ = ox * hx + oz * hz;
    if (f <= 1 || (!mine && with_ < 0.6)) return;
    const back = -(dx * ox + dz * oz);                                    // how far this car is ahead of the other: one of two gives way, never both
    if (!mine && back > 0 && (back > f || (back === f && o.id > c.id))) return;
    const p = c.path, q = this.q, rear = mine ? 0 : o.length / 2 - 0.4, tx = o.x - ox * rear, tz = o.z - oz * rear, u = c.s + Math.max(0, (tx - c.x) * hx + (tz - c.z) * hz);
    if (u <= p.len) at(p, u, q); else { const n = p.turn ? p.turn.to : c.next; if (!n) return; at(n, u - p.len, q); }
    if ((tx - q.x) ** 2 + (tz - q.z) ** 2 > (mine ? 4.4 : 2.7)) return;   // its tail is not in this car's way
    const g = u - c.s - c.length / 2 - (mine ? 2 : 0.4);
    if (g < this.gap && g > -1.5) { this.gap = Math.max(0.3, g); this.lead = Math.max(0, o.v * with_); }
  }

  /** Car `c` stops for somebody on foot who stands in its way, or will be there by the time it comes. */
  private yieldTo(c: Car, w: Walker): void {
    const dx = w.x - c.x, dz = w.z - c.z, d2 = dx * dx + dz * dz;
    if (d2 > 2500 || dx * c.hx + dz * c.hz < 0) return;
    const { path: p, q } = this.follow(c, w.x, w.z);
    if (!p) return;
    const g = this.u - c.s - c.length / 2 - 0.5;                          // from its bumper to the shoes
    if (g < -0.8 || g > 45) return;
    const off = (w.x - q.x) * q.dz - (w.z - q.z) * q.dx, across = w.vx * q.dz - w.vz * q.dx, then = off + across * Math.min(2.2, g / Math.max(2.5, c.v) + 0.6);
    // half a car and an elbow; whoever has just passed is no longer waited for
    const room = w.room ?? 1.55;
    if (Math.abs(off) > room && Math.abs(then) > room + 0.15 && off * then > 0) return;
    if (Math.abs(off) > room - 0.3 && off * across > 0.3) return;
    if (g < this.gap) { this.gap = Math.max(0.2, g); this.lead = 0; }
  }

  private u = 0;
  /** The point on the car's way (this lane or turn and the one after it) next to a spot: `u` metres from the start of its path. */
  private follow(c: Car, x: number, z: number): { path: Path | null; q: { x: number; z: number; dx: number; dz: number } } {
    const p = c.path, n = p.turn ? p.turn.to : c.next, o = this.found;
    let u = c.s + Math.hypot(x - c.x, z - c.z) * 0.8;
    o.path = null;
    for (let i = 0; i < 4; i++) {
      if (u > p.len && !n) return o;
      if (u <= p.len) at(p, Math.max(0, u), o.q); else at(n!, Math.min(n!.len, u - p.len), o.q);
      u += (x - o.q.x) * o.q.dx + (z - o.q.z) * o.q.dz;
    }
    this.u = u;
    o.path = p;
    return o;
  }
  private readonly found: { path: Path | null; q: { x: number; z: number; dx: number; dz: number } } = { path: null, q: { x: 0, z: 0, dx: 0, dz: 0 } };

  /** Free way past the junction that the car is about to cross. */
  private beyond(c: Car, rest: number): [number, number] {
    const t = c.next!, r = this.on.get(t);
    if (r?.length) { const k = r[r.length - 1]; return [rest + k.s - k.length / 2 - c.length / 2, k.v]; }
    const l = this.on.get(t.turn!.to);
    if (l?.length) { const k = l[l.length - 1]; return [rest + t.len + k.s - k.length / 2 - c.length / 2, k.v]; }
    return [1e9, 0];
  }

  private move(c: Car, dt: number): void {
    const v = Math.max(0, c.v + c.a * dt);
    const ds = ((c.v + v) / 2) * dt;
    c.s += ds;
    for (let i = c.tail.length - 1; i >= 0; i--) if ((c.tail[i][1] -= ds) <= 0) { this.held.get(c.tail[i][0])?.delete(c); c.tail.splice(i, 1); }
    c.brake = c.a < -0.5 || (v < 0.3 && c.v < 0.3);
    c.v = v;
    while (c.s > c.path.len) {
      const p = c.path;
      let to: Path | null;
      if (p.lane) {
        if (!c.next) { this.remove(c); return; }
        if (!c.go) { c.s = p.len; c.v = 0; break; }
        to = c.next;
      } else to = p.turn!.to;
      const l = this.on.get(p)!; l.splice(l.indexOf(c), 1);
      if (p.turn) c.tail.push([p, c.length / 2]);                        // the junction is free again once the tail is out
      c.s -= p.len - (p.turn ? p.turn.skip : 0); c.prev = p; c.path = to;
      const n = this.list(to); n.push(c);                                // the last car of its new way: everybody else came earlier
      for (let i = n.length - 1; i > 0 && n[i].s > n[i - 1].s; i--) { const t = n[i]; n[i] = n[i - 1]; n[i - 1] = t; }
      if (to.lane) { this.choose(c); c.halt = 0; c.wait = 0; }
    }
    if (c.shown) this.place(c);
  }

  private readonly q = { x: 0, z: 0, dx: 0, dz: 0 };
  private readonly f = { x: 0, z: 0, dx: 0, dz: 0 };
  private readonly r = { x: 0, z: 0, dx: 0, dz: 0 };
  /** The point of the car's way at `s` of its path: on that, or on the two before and behind it; next to a junction it lies beside the lane's own line. */
  private spot(c: Car, s: number, out: Spot): void {
    const p = c.path, n = p.turn ? p : c.next, l = p.turn ? p : c.prev;          // the turn that it comes to and the one that it came from
    let w = p.turn ? s : s - p.len;
    if (n && w > 0 && (n !== p || w > n.len)) {
      if (n !== p && w <= n.len) return at(n, w, out);
      w += n.turn!.skip - n.len;
      return this.aside(n.turn!.to, w, n.turn!.trail, w, out);
    }
    const t = l?.turn;
    if (t) {
      w = p.turn ? s : s + l!.len - t.skip;                                      // metres since the start of the turn
      if (w < 0) return this.aside(t.from, t.from.len + w, t.lead, -w, out);
      if (p.turn || w < l!.len) return at(l!, w, out);
      if (t.trail && s < t.trail.length) return this.aside(p, s, t.trail, s, out);
    }
    if (n?.turn!.lead && p.len - s < EASE) return this.aside(p, s, n.turn!.lead, p.len - s, out);
    at(p, s, out);
  }

  /** A point of a lane, moved to the side as `o` says for `k` metres from the junction. */
  private aside(p: Path, s: number, o: Float32Array | null, k: number, out: Spot): void {
    at(p, s, out);
    const by = beside(o, k);
    out.x += out.dz * by; out.z -= out.dx * by;
  }

  /** Where the car is and where it points, from how far along its way it has come. */
  place(c: Car): void {
    const { f, r } = this, h = c.base / 2;
    this.spot(c, c.s + h, f);
    this.spot(c, c.s - h, r);
    const dx = f.x - r.x, dz = f.z - r.z, l = Math.hypot(dx, dz) || 1, turn = Math.atan2(f.dx * dz - f.dz * dx, f.dx * dx + f.dz * dz);
    const side = c.side + c.over + c.pass;
    c.x = (f.x + r.x) / 2 + (dz / l) * side; c.z = (f.z + r.z) / 2 - (dx / l) * side;
    c.heading = Math.atan2(dx, dz); c.hx = dx / l; c.hz = dz / l;
    c.steer = -turn;
    const way = (c.path.turn ?? c.next?.turn)?.way;
    c.blink = way === "left" || way === "back" ? -1 : way === "right" ? 1 : 0;
    if (c.path.lane && c.path.len - c.s > 45) c.blink = 0;
    if (c.over > 0.12) c.blink = c.wait > 1.5 || c.v > 0.3 && c.a < 0 ? 1 : -1;   // to the kerb, and out again
  }
}
