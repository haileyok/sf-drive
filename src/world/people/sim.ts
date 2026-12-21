import { SIDEWALK, type Net, type Spot } from "./net";
import { Things } from "./things";

/**
 * People on foot around the viewer: they walk along the kerbs, keep to the right, step aside for each other, go round what stands there, wait for the light, for cars and for the bus,
 * look at shop windows, stand about and talk. No Babylon and no page here: it runs in a worker, ten steps a second, and in Node for tests.
 */
export const STEP = 0.1;
/** numbers per person in what the card gets, see `write` */
export const SIZE = 20;
/** numbers for a foot that comes down, see `treads` */
export const TREAD = 7;

/** What the sim has to know of a look: people.json. */
export interface Look { share: number; tall: [number, number]; kind: string[]; stride: number; walk: Clip; stands: Clip[]; /** where talking and then listening are in `stands`, behind the others; 0 for people who cannot */ talk: number; pace: number; choices: number[]; /** how somebody who runs walks when they are held up; as many moments as the run, the same heel first */ slow?: { walk: Clip; stride: number } }
export interface Clip { first: number; moments: number; seconds: number; /** looks where the clip itself looks: at a phone, at whoever they talk to */ still?: boolean }

const WALKS = 0, WAITS = 1, STANDS = 2;
/** Radians the head turns at most, and what they look at: where they go, a friend, a direction, somebody else. */
export const GAZE = 1.1;
const AHEAD = 0, FRIEND = 1, THERE = 2, SOMEBODY = 3;
/** a look with this pace or more runs, metres a second */
const RUNS = 2;
export interface Person {
  id: number; look: number; tall: number; colours: number; pace: number; bold: number; keep: number;
  /** what they do; the edge they are on, which way (1 or -1), the place ahead they walk to: distance along the edge, step to the left of it */
  does: number; e: number; dir: number; s: number; off: number;
  next: number; x: number; y: number; z: number; yaw: number; v: number; grade: number;
  /** a step ago */
  x0: number; y0: number; z0: number; yaw0: number;
  walk: number; walk0: number; stand: number; stand0: number; mix: number; mix0: number; clip: number;
  /** runs just now: then `mix` is the share of the run, the rest is their walk. Else, and for everybody else, the share of the walk, and the rest stands */
  runs: boolean;
  /** where they'd like to end up, as a direction */
  aim: number; since: number; until: number; face: number; waitAt: number;
  /** goes with: keeps beside that person, 1 on the right, -1 on the left */
  friend: Person | null; side: number;
  /** who goes beside them; no room there until then: behind, one after the other */
  mate: Person | null; behind: number;
  /** how often they had to turn back on this edge */
  turns: number;
  /** the bus stop they wait at, or -1 */
  stop: number;
  /** how far the head is turned, now and a step ago; what they look at, which way, whom, and until when; how far they stand turned away from the way over */
  gaze: number; gaze0: number; sees: number; way: number; whom: Person | null; till: number; turned: number;
  lat: number; flee: number; /** seconds they have been held up; below 0: they squeeze past */ held: number;
}
export interface Cars { n: number; /** x, z, speed to x, speed to z, half length for each */ data: Float32Array }

export interface World { hour: number; /** the clock of the traffic lights */ lights: number; x: number; y: number; z: number; /** the way the eye looks, and the cosine of half the angle it sees */ dx: number; dz: number; wide: number; cars: Cars; /** somebody else on foot (the player) */ other: { x: number; z: number; vx: number; vz: number } | null }

const near = (a: number) => { a %= 6.283185307; return a > Math.PI ? a - 6.283185307 : a < -Math.PI ? a + 6.283185307 : a; };
const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);
const bell = (h: number, at: number, w: number) => { let d = Math.abs(h - at); d = Math.min(d, 24 - d) / w; return Math.exp(-d * d); };
/** Metres around the eye in which there are people, and out of sight of which they come and go. */
export const FAR = 170, SOON = 75;
const CELL = 2.5;
/** Metres from one friend to the other, side by side. */
const BESIDE = 0.64;
/** Metres within which nobody should look like somebody else; how much it shows when two have the same skin, hair, top, jacket, trousers, shoes. */
const ALIKE = 30, SHOWS = [0.3, 1, 1.5, 2.5, 1.5, 0.3];

/** How many people are out at an hour, 0 .. 1: before shops, before offices, at home. */
export const shopping = (h: number) => Math.min(1, bell(h, 13, 3.2) + 0.9 * bell(h, 18.2, 2.4) + 0.22 * bell(h, 22, 2) + 0.012);
export const working = (h: number) => Math.min(1, 0.95 * bell(h, 8.6, 1) + 0.95 * bell(h, 12.6, 1.3) + bell(h, 17.4, 1.2) + 0.3 * bell(h, 14, 4) + 0.008);
export const living = (h: number) => Math.min(1, 0.6 * bell(h, 8, 1.6) + 0.55 * bell(h, 13, 4) + bell(h, 18, 2.2) + 0.2 * bell(h, 21.5, 1.6) + 0.015);

export class Sim {
  readonly people: Person[] = [];
  time = 0;
  /** for tests: what went on */
  readonly told = { red: 0, crossings: 0, bumps: 0, stuck: 0, closed: 0 };
  private ids = 0;
  /** edges where somebody found no way through */
  private readonly shut = new Set<number>();
  private seed = 7;
  private readonly cells = new Map<number, Person[]>();
  /** where people wait for the bus: the edge, how far along it, the pole's side of the line, how many like it here; the grid of 64 m they lie in */
  private readonly halts: { e: number; s: number; lat: number; like: number; here: number }[] = [];
  private readonly halting = new Map<number, number[]>();
  private readonly p: Spot = { x: 0, y: 0, z: 0, dx: 0, dz: 0, lo: 0, hi: 0, tilt: 0 };
  private readonly q: Spot = { x: 0, y: 0, z: 0, dx: 0, dz: 0, lo: 0, hi: 0, tilt: 0 };

  constructor(readonly net: Net, readonly looks: Look[], readonly most = 260, readonly things = new Things(0, async () => null)) {
    const n = net, o = this.p;
    for (const t of n.stops) {
      let best = 36, e = -1, s = 0;
      for (const c of n.near(t.x, t.z)) {
        if (n.kind[c] !== SIDEWALK) continue;
        const at = n.nearest(c, t.x, t.z, 0, 1e9); n.spot(c, at, o);
        const d = (o.x - t.x) ** 2 + (o.z - t.z) ** 2;
        if (d < best) { best = d; e = c; s = at; }
      }
      if (e < 0) continue;
      n.spot(e, s, o);
      const k = this.square(t.x, t.z), c = this.halting.get(k), i = this.halts.length;
      if (c) c.push(i); else this.halting.set(k, [i]);
      this.halts.push({ e, s, lat: (t.x - o.x) * -o.dz + (t.z - o.z) * o.dx, like: 0.5 + ((t.x * 7.31 + t.z * 3.17) % 1 + 1) % 1, here: 0 });
    }
  }

  private square(x: number, z: number): number { return (Math.floor(x / 64) + 256) * 512 + Math.floor(z / 64) + 256; }

  /** Those who wait for the bus: beside the pole or in front of the shelter, one next to the other, eyes on where it comes from. */
  private wait(w: World, first: boolean): void {
    const n = this.net;
    for (const t of this.halts) t.here = 0;
    for (const p of this.people) if (p.stop >= 0) this.halts[p.stop].here++;
    for (let a = -2; a <= 2; a++) for (let b = -2; b <= 2; b++) for (const i of this.halting.get(this.square(w.x + a * 64, w.z + b * 64)) ?? []) {
      const t = this.halts[i], S = n.shops[t.e] / 255, D = n.desks[t.e] / 255, h = w.hour;
      const all = Math.min(8, Math.round(t.like * (0.9 * living(h) + 2.6 * S * shopping(h) + 3.6 * D * working(h))));
      while (t.here < all && this.people.length < this.most) {
        const k = t.here++, s = Math.min(n.len[t.e] - 0.3, Math.max(0.3, t.s + (k & 1 ? -1 : 1) * (0.55 + 0.42 * k + 0.3 * this.rnd()))), o = n.spot(t.e, s, this.p);
        if (!first && this.sees(w, o.x, o.z, 150) || o.lo + o.hi < 0.2) break;
        const off = this.things.free(t.e, s, 1, 0, 0, clamp(t.lat + (t.lat < 0 ? 1 : -1) * (0.3 + 1.2 * this.rnd()), -o.lo, o.hi), o.lo, o.hi), x = o.x - o.dz * off, z = o.z + o.dx * off;
        if (this.people.some((p) => (p.x - x) ** 2 + (p.z - z) ** 2 < 0.4) || this.things.taken(t.e, s, 1, 0, 0, off)) continue;                   // no room beside the others: one fewer
        const p = this.come(t.e, s, h), q = n.spot(t.e, s, this.p);
        p.stop = i; p.does = STANDS; p.until = Infinity; p.waitAt = s; p.off = off;
        p.face = Math.atan2(q.dz, -q.dx) - 0.9 * this.rnd() + (this.rnd() < 0.2 ? 1.6 : 0.1);       // the street is on the right of the line, the bus comes from the left
        this.stand(p, q);
      }
    }
  }

  rnd(): number { this.seed = (this.seed * 1664525 + 1013904223) >>> 0; return this.seed / 4294967296; }

  /** People on 100 m of an edge at this hour. */
  rate(e: number, h: number): number {
    if (this.net.kind[e] !== SIDEWALK) return 0;
    const s = this.net.shops[e] / 255, d = this.net.desks[e] / 255;
    return 15 * s * s * shopping(h) + 5 * s * shopping(h) + 26 * d * working(h) + 1.1 * living(h);
  }

  private sees(w: World, x: number, z: number, r: number): boolean {
    const X = x - w.x, Z = z - w.z, d = Math.hypot(X, Z);
    return d < r && (d < 4 || (X * w.dx + Z * w.dz) / d > w.wide);
  }

  /** People come and go where nobody looks, so that as many are about as belong here at this hour. */
  private populate(w: World, first: boolean): void {
    const n = this.net, seen = new Set<number>();
    let want = 0;
    const edges: number[] = [], upTo: number[] = [];
    for (let a = -6; a <= 6; a++) for (let b = -6; b <= 6; b++)
      for (const e of n.near(w.x + a * 32, w.z + b * 32)) {
        if (n.kind[e] !== SIDEWALK || seen.has(e)) continue;
        seen.add(e);
        const m = n.first[e] + (n.n[e] >> 1), d = Math.hypot(n.x[m] - w.x, n.z[m] - w.z);
        if (d > FAR + n.len[e] / 2) continue;
        want += (n.len[e] / 100) * this.rate(e, w.hour) * Math.min(1, FAR / Math.max(1, d)); edges.push(e); upTo.push(want);
      }
    this.wait(w, first);
    let waiting = 0;
    for (const p of this.people) if (p.stop >= 0) waiting++;
    const full = want, all = Math.min(this.most, Math.round(want) + waiting);
    for (let i = this.people.length - 1; i >= 0; i--) {
      const p = this.people[i], d = Math.hypot(p.x - w.x, p.z - w.z), over = this.people.length > all * 1.15;
      if (d > FAR + 40 || ((over || p.turns > 1 || this.time - p.since > 400) && d > (p.turns > 1 ? 12 : SOON) && !this.sees(w, p.x, p.z, FAR)) || p.y < -900) this.drop(i);
    }
    if (!edges.length) return;
    for (let tries = first ? all * 5 : 14; tries > 0 && this.people.length < all; tries--) {
      const r = this.rnd() * full;
      let lo = 0, hi = edges.length - 1;
      while (lo < hi) { const m = (lo + hi) >> 1; if (upTo[m] < r) lo = m + 1; else hi = m; }
      const e = edges[lo], s = this.rnd() * n.len[e], o = n.spot(e, s, this.p), d = Math.hypot(o.x - w.x, o.z - w.z);
      if (d > FAR || (!first && (d < SOON * 0.6 || this.sees(w, o.x, o.z, 150))) || (first && d < 3)) continue;
      if (o.lo + o.hi < 0.1 && this.rnd() < 0.7) continue;
      const p = this.come(e, s, w.hour);
      const talk = this.people.length < all && this.rnd() < 0.24 && this.looks[p.look].pace < RUNS;
      if (this.rnd() < 0.16 && n.shops[e] > 40) {
        this.settle(p, 30 + this.rnd() * 160);
        if (talk && n.len[e] > 2) this.chat(p, this.come(e, s, w.hour));
      } else if (talk) { const f = this.come(e, s, w.hour); if (this.looks[f.look].pace >= RUNS) continue; f.friend = p; f.side = this.rnd() < 0.5 ? 1 : -1; f.pace = p.pace = Math.min(f.pace, p.pace) * 0.93; f.dir = p.dir; f.x += 0.6; this.keepStill(f); }
    }
  }

  private pick(hour: number): number {
    const L = this.looks, night = hour > 20.5 || hour < 5.5, desk = hour > 7 && hour < 18.5;
    const like = (l: Look) => l.share * (l.kind.includes("night") ? (night ? 3 : 0.4) : l.kind.includes("office") ? (desk ? 1.6 : 0.35) : l.kind.includes("old") ? (night ? 0.1 : 0.7) : 1);
    let sum = 0;
    for (const l of L) sum += like(l);
    let r = this.rnd() * sum;
    for (let i = 0; i < L.length; i++) if ((r -= like(L[i])) < 0) return i;
    return 0;
  }

  /**
   * A look and its colours for somebody who turns up at x, z, so that nobody meets their double: a look that nobody within ALIKE has if one of eight tries finds it, and of a dozen sets of
   * colours the one least like those of the others in the same look, the nearer the more it counts. What shows most counts most: the coat, then top and trousers, then hair.
   */
  private guise(hour: number, x: number, z: number): [number, number] {
    let look = 0, best = Infinity;
    for (let i = 0; i < 8 && best > 0; i++) {
      const l = this.pick(hour);
      let n = 0;
      for (const p of this.people) if (p.look === l) n += Math.max(0, 1 - Math.hypot(p.x - x, p.z - z) / ALIKE);
      if (n < best) { best = n; look = l; }
    }
    const c = this.looks[look].choices, same = this.people.filter((p) => p.look === look);
    let colours = 0;
    best = Infinity;
    for (let i = 0; i < 12 && best > 0; i++) {
      let code = 0, k = 1, n = 0;
      for (const m of c) { code += Math.floor(this.rnd() * m) * k; k *= 8; }
      for (const p of same) {
        let like = 0;
        for (let j = 0; j < c.length; j++) if (((p.colours >> (3 * j)) & 7) === ((code >> (3 * j)) & 7)) like += c[j] > 1 ? SHOWS[j] : 0;
        if (like > 2) n += (like - 2) / (1 + Math.hypot(p.x - x, p.z - z) / ALIKE);
      }
      if (n < best) { best = n; colours = code; }
    }
    return [look, colours];
  }

  private come(e: number, s: number, hour: number): Person {
    const at = this.net.spot(e, s, this.p), [look, colours] = this.guise(hour, at.x, at.z), l = this.looks[look], dir = this.rnd() < 0.5 ? 1 : -1, tall = l.tall[0] + (l.tall[1] - l.tall[0]) * this.rnd();
    const p: Person = {
      id: this.ids++, look, tall, colours, pace: l.pace * (0.88 + 0.26 * this.rnd()), bold: this.rnd(), keep: 0.08 + 0.5 * this.rnd(), does: WALKS, e, dir, s, off: 0, next: -1,
      x: 0, y: 0, z: 0, yaw: 0, v: 0, grade: 0, x0: 0, y0: 0, z0: 0, yaw0: 0, walk: this.rnd() * l.walk.moments, walk0: 0, stand: 0, stand0: 0, mix: 1, mix0: 1, runs: !!l.slow,
      clip: Math.floor(this.rnd() * (l.talk || l.stands.length)), aim: 0, since: this.time, until: 0, face: NaN, waitAt: 0, friend: null, side: 1, mate: null, behind: 0, turns: 0, stop: -1, gaze: 0, gaze0: 0, sees: AHEAD, way: 0, whom: null, till: 0, turned: 0, lat: 0, flee: 0, held: 0,
    };
    p.stand = this.rnd() * l.stands[p.clip].moments;
    const o = this.net.spot(e, s, this.p);
    p.off = this.things.free(e, s, dir, 0.4, 0.4, this.wish(p, o), o.lo, o.hi); p.x = o.x - o.dz * p.off; p.z = o.z + o.dx * p.off; p.y = o.y + o.tilt * p.off; p.yaw = Math.atan2(o.dx * dir, o.dz * dir); p.aim = p.yaw + (this.rnd() - 0.5) * 1.2; p.v = p.pace;
    this.keepStill(p);
    this.people.push(p);
    return p;
  }
  /** A run and a walk fade into each other, a walk and standing too; a run and standing, half and half, would be a crouch. The change comes where only the walk is there, so nobody sees it. */
  private gait(p: Person): void {
    if (p.runs && p.mix <= 0) { p.runs = false; p.mix = 1; } else if (!p.runs && p.mix >= 1 && p.v > 1.3 && this.looks[p.look].slow) { p.runs = true; p.mix = 0; }
  }
  private keepStill(p: Person): void { this.gait(p); p.x0 = p.x; p.y0 = p.y; p.z0 = p.z; p.yaw0 = p.yaw; p.walk0 = p.walk; p.stand0 = p.stand; p.mix0 = p.mix; p.gaze0 = p.gaze; }

  private drop(i: number): void {
    const p = this.people[i];
    for (const q of this.people) { if (q.friend === p) q.friend = null; if (q.whom === p) { q.whom = null; q.till = 0; } }
    this.people[i] = this.people[this.people.length - 1]; this.people.pop();
  }

  /** Where across the free width this person likes to walk: on the right, some more, some less. */
  private wish(p: Person, o: Spot): number {
    const w = o.lo + o.hi, q = p.dir > 0 ? p.keep : 1 - p.keep;            // the right of the line is where `lo` is
    return w > 4 ? (p.dir > 0 ? -o.lo + 0.3 + (3.4 * p.keep) : -o.lo + 0.3 + 3.4 * (1 - p.keep)) : -o.lo + w * q;
  }

  /** Somebody has stopped and stands for a while beside the wall, out of the others' way: back to it, or looking into the shop. */
  private settle(p: Person, secs: number): void {
    const n = this.net, was = p.s;
    let o = n.spot(p.e, was, this.p);
    p.off = Math.min(o.hi, 3.5);
    for (let k = 0; k < 9; k++) {                                          // not where a bin stands already
      const s = was + (k & 1 ? 1 : -1) * ((k + 1) >> 1) * 0.6;
      if (s < 0 || s > n.len[p.e]) continue;
      o = n.spot(p.e, s, this.p); p.s = s; p.off = Math.min(o.hi, 3.5);
      if (!this.things.taken(p.e, s, 1, 0, 0, p.off)) break;
    }
    const street = Math.atan2(o.dz, -o.dx);
    p.does = STANDS; p.until = this.time + secs; p.waitAt = p.s;
    p.face = this.rnd() < 0.3 ? street + Math.PI + (this.rnd() - 0.5) * 0.6 : street + (this.rnd() - 0.5) * 1.5;
    this.stand(p, o);
  }
  /** `f` stands in front of `p`, and they talk; later they go on together. */
  private chat(p: Person, f: Person): void {
    const n = this.net, gap = 0.72 + 0.2 * this.rnd(), here = (k: number) => { const s = p.s + k * gap; return s >= 0 && s <= n.len[p.e] && !this.things.taken(p.e, s, 1, 0, 0, p.off - 0.12); };
    let k = p.s > n.len[p.e] / 2 ? -1 : 1;
    if (!here(k) && here(-k)) k = -k;
    const s = clamp(p.s + k * gap, 0, n.len[p.e]), o = n.spot(p.e, s, this.p);
    f.friend = p; f.side = k; f.pace = p.pace = Math.min(f.pace, p.pace) * 0.93; f.dir = p.dir;
    f.does = STANDS; f.until = p.until; f.waitAt = s; f.off = clamp(p.off - 0.25 * this.rnd(), -o.lo, o.hi);
    this.stand(f, o);
    f.face = Math.atan2(p.x - f.x, p.z - f.z); p.face = f.face + Math.PI + (this.rnd() - 0.5) * 0.4; f.face += (this.rnd() - 0.5) * 0.4;
    f.yaw = f.face; p.yaw = p.face;
    const t = this.rnd(), says = this.rnd() < 0.5 ? 0 : 1;
    for (const q of [p, f]) { const l = this.looks[q.look]; if (l.talk) { q.clip = l.talk + (q === p ? says : 1 - says); q.stand = t * l.stands[q.clip].moments; } }
    this.keepStill(f); this.keepStill(p);
  }
  private stand(p: Person, o: Spot): void {
    p.x = o.x - o.dz * p.off; p.z = o.z + o.dx * p.off; p.y = o.y + o.tilt * p.off; p.yaw = p.face; p.v = 0; p.runs = false; p.mix = 0; this.keepStill(p);
  }

  /** Who has to wait at the kerb takes a free place there: beside those who stand already, or in a row behind them. */
  private queue(p: Person): void {
    const n = this.net, len = n.len[p.e], done = p.dir > 0 ? p.s : len - p.s, taken: number[] = [], o = this.q, with_ = this.people.find((q) => q.friend === p);
    for (const q of this.people) if (q !== p && q.friend !== p && q.does !== WALKS && Math.abs(q.x - p.x) < 6 && Math.abs(q.z - p.z) < 6) {
      if (q.friend || q.does === STANDS) { taken.push(q.x, q.z); continue; }                    // stands beside the friend, wherever that is
      n.spot(q.e, q.s, o); taken.push(o.x - o.dz * q.off, o.z + o.dx * q.off);
    }
    let best = Infinity, at = done, off = p.off;
    for (let row = 0; row < 5; row++) {
      const back = done - row * 0.62 - 0.12 * p.keep;
      if (back < 0 && row) break;
      n.spot(p.e, clamp(p.dir > 0 ? back : len - back, 0, len), o);
      for (let k = 0; k < 9; k++) {
        const y = clamp(p.off + (k & 1 ? 1 : -1) * ((k + 1) >> 1) * 0.36, -o.lo, o.hi), x = o.x - o.dz * y, z = o.z + o.dx * y;
        let v = 0.9 * row + 0.5 * Math.abs(y - p.off);
        const fx = x + o.dz * p.dir * BESIDE * (with_?.side ?? 0), fz = z - o.dx * p.dir * BESIDE * (with_?.side ?? 0);
        for (let i = 0; i < taken.length; i += 2) {
          const d = Math.min(Math.hypot(taken[i] - x, taken[i + 1] - z), Math.hypot(taken[i] - fx, taken[i + 1] - fz));
          if (d < 0.76) v += 6 * (0.76 - d) + 1;
        }
        if (v < best && this.things.taken(p.e, p.dir > 0 ? back : len - back, 1, 0.1, 0.1, y, 0.1)) v += 4;
        if (v < best && with_ && this.things.taken(p.e, p.dir > 0 ? back : len - back, 1, 0, 0, y - with_.side * p.dir * BESIDE)) v += 1.5;
        if (v < best) { best = v; at = back; off = y; }
      }
    }
    p.does = WAITS; p.s = clamp(p.dir > 0 ? at : len - at, 0, len); p.waitAt = p.s; p.off = off;
    // how they wait: two who are together talk, or turn a little towards each other; of the others some look down the street
    const r = this.rnd(), a = this.looks[p.look], b = with_ && this.looks[with_.look];
    p.turned = with_ ? 0.5 * with_.side : r < 0.3 ? (r < 0.15 ? 1 : -1) * (0.45 + 0.5 * this.rnd()) : (r - 0.65) * 0.7;
    if (with_ && b && a.talk && b.talk && this.rnd() < 0.7) {
      const t = this.rnd(), says = this.rnd() < 0.5 ? 0 : 1;
      p.clip = a.talk + says; with_.clip = b.talk + 1 - says; p.stand = t * a.stands[p.clip].moments; with_.stand = t * b.stands[with_.clip].moments; p.turned *= 1.6;
    } else p.clip = Math.floor(this.rnd() * (a.talk || a.stands.length));
  }

  /** What somebody looks at: mostly where they go, now and then at a friend, somebody who comes along, a window, the cars. The head follows, not farther than a neck turns. */
  private look(p: Person): void {
    const l = this.looks[p.look], still = p.runs || (p.mix > 0.5 ? l.walk.still : l.stands[p.clip].still);
    if (this.time > p.till) {
      const r = this.rnd(), f = p.friend ?? this.people.find((q) => q.friend === p) ?? null, stands = p.does !== WALKS;
      p.whom = null; p.sees = AHEAD; p.till = this.time + 1.4 + 3 * this.rnd();
      if (f && r < (stands ? 0.6 : 0.42)) { p.sees = FRIEND; p.whom = f; p.till = this.time + 1 + 2.4 * this.rnd(); }
      else if (stands && r < 0.85) { p.sees = THERE; p.way = p.yaw + (this.rnd() < 0.5 ? 1 : -1) * (0.35 + 0.75 * this.rnd()); p.till = this.time + 0.9 + 2.2 * this.rnd(); }
      else if (!stands && r > 0.78) {
        const q = this.cells.get(this.key(p.x + 2.6 * Math.sin(p.yaw), p.z + 2.6 * Math.cos(p.yaw)))?.find((q) => q !== p && q !== f);
        if (q) { p.sees = SOMEBODY; p.whom = q; p.till = this.time + 0.7 + 0.9 * this.rnd(); }
        else if (r > 0.88) { p.sees = THERE; p.way = p.yaw + (this.rnd() < 0.5 ? 1 : -1) * (0.3 + 0.6 * this.rnd()); p.till = this.time + 0.8 + 1.2 * this.rnd(); }
      }
    }
    let to = 0;
    if (!still && p.sees !== AHEAD) {
      const q = p.whom; to = near((q ? Math.atan2(q.x - p.x, q.z - p.z) : p.way) - p.yaw);
      if (Math.abs(to) > 1.9) { to = 0; p.till = Math.min(p.till, this.time + 0.3); }
    } else if (!still && p.does === WALKS && p.v > 0.3) to = near(Math.atan2(p.x - p.x0, p.z - p.z0) - p.yaw) * 0.5;       // into the bend
    p.gaze += clamp((clamp(to, -0.95, 0.95) - p.gaze) * 0.38, -0.27, 0.27);
  }

  /** The way on at the end of an edge. */
  private choose(p: Person, hour: number): number {
    const n = this.net, node = p.dir > 0 ? n.b[p.e] : n.a[p.e], o = this.q;
    n.spot(p.e, p.dir > 0 ? n.len[p.e] : 0, o);
    const cx = o.dx * p.dir, cz = o.dz * p.dir;
    let best = -1, top = -1e9;
    for (let i = n.from[node]; i < n.from[node + 1]; i++) {
      const e = n.around[i];
      if (e === p.e) continue;
      const out = n.a[e] === node, l = n.len[e], s = n.spot(e, out ? Math.min(6, l * 0.5) : l - Math.min(6, l * 0.5), this.q), sg = out ? 1 : -1, X = s.dx * sg, Z = s.dz * sg;
      let v = 1.4 * (X * Math.sin(p.aim) + Z * Math.cos(p.aim)) + 0.7 * (X * cx + Z * cz) + 1.1 * this.rnd();
      if (n.kind[e] !== SIDEWALK) v += n.kind[p.e] !== SIDEWALK ? -0.9 : 0.15; else v += Math.min(1.2, this.rate(e, hour) / 14);
      if (this.shut.has(e)) v -= 4;
      if (v > top) { top = v; best = e; }
    }
    return best;
  }

  /** May somebody step off the kerb? */
  private may(p: Person, e: number, w: World, secs: number): boolean {
    const n = this.net, g = n.green(e, w.lights), need = secs / (p.pace * 1.15);
    if (n.light[e] >= 0) {
      if (g > 11 || (g > need && p.bold > 0.75)) return true;
      if (g > 0 || p.bold < 0.9) return false;                              // the hand; a few go when nothing comes
    }
    // no light: look left and right
    const f = n.first[e], l = f + n.n[e] - 1, ax = n.x[f], az = n.z[f], X = n.x[l] - ax, Z = n.z[l] - az, L = Math.hypot(X, Z) || 1, dx = X / L, dz = Z / L, wait = this.time - p.until;
    const gap = n.light[e] >= 0 ? need + 2 : wait > 5 ? 2.2 : Math.min(need, 5) + 0.6;
    for (let i = 0; i < w.cars.n; i++) {
      const o = i * 5, D = w.cars.data, x = D[o] - ax, z = D[o + 1] - az, vx = D[o + 2], vz = D[o + 3], v = Math.hypot(vx, vz);
      const along = x * dx + z * dz, off = x * -dz + z * dx, to = vx * -dz + vz * dx;               // how far from the crossing's line, how fast towards it
      if (v < 0.6) { if (Math.abs(off) < D[o + 4] + 0.6 && along > 0 && along < L) return false; continue; }
      if (along + (vx * dx + vz * dz) * 2 < -3 || along > L + 3 || off * to > 0 && Math.abs(off) > D[o + 4] + 1) continue;
      if ((Math.abs(off) - D[o + 4]) / Math.max(0.5, Math.abs(to)) < gap) return false;
    }
    if (n.light[e] >= 0) this.told.red++;
    return true;
  }

  private key(x: number, z: number): number { return (Math.floor(x / CELL) + 4096) * 8192 + Math.floor(z / CELL) + 4096; }

  step(w: World, first = false): void {
    this.time += STEP;
    this.populate(w, first);
    this.cells.clear();
    for (const p of this.people) p.mate = null;
    for (const p of this.people) { if (p.friend) p.friend.mate = p; this.keepStill(p); const k = this.key(p.x, p.z), c = this.cells.get(k); if (c) c.push(p); else this.cells.set(k, [p]); }
    for (const p of this.people) this.move(p, w);
  }

  private move(p: Person, w: World): void {
    const n = this.net, l = this.looks[p.look];
    let tx: number, tz: number, want = p.pace, stop = false;
    const f = p.friend;
    if (f && f.does !== STANDS && p.does !== STANDS) {
      // beside the friend where there is room, behind where there isn't
      const s = clamp(n.nearest(f.e, f.x, f.z, f.s, 4), 0, n.len[f.e]), o = n.spot(f.e, s, this.p), sx = Math.cos(f.yaw), sz = -Math.sin(f.yaw), lat = (f.x + sx * BESIDE * p.side - o.x) * -o.dz + (f.z + sz * BESIDE * p.side - o.z) * o.dx;
      if (lat < -o.lo - 0.15 || lat > o.hi + 0.15 || this.things.taken(f.e, s, f.dir, 0.4, 1.7, lat)) p.behind = this.time + 0.8;
      const room = this.time > p.behind, k = room ? BESIDE * p.side : 0, b = room ? 0.05 : -0.85;
      tx = f.x + sx * k + Math.sin(f.yaw) * b; tz = f.z + sz * k + Math.cos(f.yaw) * b;
      if (!room) {                                                        // and not in what stands behind the friend
        const at = (tx - o.x) * -o.dz + (tz - o.z) * o.dx, y = this.things.free(f.e, s - 0.85 * f.dir, f.dir, 0.1, 0.1, at, o.lo + 0.2, o.hi + 0.2) - at;
        tx -= o.dz * y; tz += o.dx * y;
      }
      const X = tx - p.x, Z = tz - p.z, d = Math.hypot(X, Z), ahead = X * Math.sin(f.yaw) + Z * Math.cos(f.yaw);
      const same = p.e === f.e;
      p.e = f.e; p.dir = f.dir; p.off = f.off; p.does = f.does; p.waitAt = f.waitAt;
      p.s = clamp(n.nearest(p.e, p.x, p.z, same ? p.s : f.s, same ? 2.5 : d + 4), 0, n.len[p.e]);
      want = clamp(f.v + ahead * 1.3, 0, 2.4);
      if (d > 14) p.friend = null;
      tx += Math.sin(f.yaw) * 0.9; tz += Math.cos(f.yaw) * 0.9;
      if (d > 0.5) {
        // not there yet: something may stand on the straight way
        const o = n.spot(p.e, p.s, this.q), at = (p.x - o.x) * -o.dz + (p.z - o.z) * o.dx, end = (tx - o.x) * -o.dz + (tz - o.z) * o.dx, to = at + (end - at) * Math.min(1, 1.1 / Math.hypot(tx - p.x, tz - p.z));
        const y = this.things.free(p.e, p.s, p.dir, 0.15, 1.7, to, o.lo + 0.35, o.hi + 0.35);
        if (y !== to) { const q = n.spot(p.e, clamp(p.s + 1.1 * p.dir, 0, n.len[p.e]), this.q); tx = q.x - q.dz * y; tz = q.z + q.dx * y; }
      }
      if (f.v < 0.15 && d < (p.v < 0.05 ? 0.25 : 0.1)) stop = true; else if (f.v < 0.15) { tx = p.x + X; tz = p.z + Z; want = Math.min(0.9, d * 1.6); }
      if (stop) p.face = f.yaw + near(Math.atan2(f.x - p.x, f.z - p.z) - f.yaw) * 0.6;
    } else {
      if (p.does === STANDS) {
        const o = n.spot(p.e, p.waitAt, this.p); tx = o.x - o.dz * p.off; tz = o.z + o.dx * p.off;
        const d = Math.hypot(tx - p.x, tz - p.z);
        if (d < 0.2) stop = true; else want = Math.min(want, 0.3 + d);
        if (this.time > p.until) { p.does = WALKS; p.face = NaN; p.off = this.things.free(p.e, p.waitAt, 1, 0.3, 0.3, this.wish(p, o), o.lo, o.hi); }
      } else {
        // the place ahead: far enough on, across the ends of the edges
        for (let g = 0; g < 14; g++) {
          const o = n.spot(p.e, clamp(p.s, 0, n.len[p.e]), this.p);
          tx = o.x - o.dz * p.off; tz = o.z + o.dx * p.off;
          if (Math.hypot(tx - p.x, tz - p.z) > 0.95 || p.does === WAITS) break;
          const end = p.dir > 0 ? n.len[p.e] - p.s : p.s;
          if (n.kind[p.e] !== SIDEWALK) {
            // on the way to the kerb: may one go over?
            const kerb = (p.dir > 0 ? n.shops[p.e] : n.desks[p.e]) / 10, done = p.dir > 0 ? p.s : n.len[p.e] - p.s, whole = n.len[p.e];
            if (done < kerb && done + 0.16 > kerb - 0.35 && p.next !== -2) {
              if (!p.until) p.until = this.time;
              if (this.may(p, p.e, w, whole - kerb)) { p.next = -2; p.until = 0; this.told.crossings++; }
              else { this.queue(p); break; }
            }
          }
          if (end < 0.16) {
            const e = this.choose(p, w.hour), node = p.dir > 0 ? n.b[p.e] : n.a[p.e];
            if (e < 0) { p.dir = -p.dir; p.aim += Math.PI; p.off = this.wish(p, o); p.s += 0.15 * p.dir; continue; }
            p.e = e; p.dir = n.a[e] === node ? 1 : -1; p.s = p.dir > 0 ? 0 : n.len[e]; p.next = -1; p.until = 0; p.turns = 0;
            if (this.rnd() < 0.12) p.aim += (this.rnd() - 0.5) * 2.2;
            const q = n.spot(e, p.s, this.p); p.off = clamp(p.off, -q.lo, q.hi);
          } else p.s += 0.16 * p.dir;
          // sideways to where one likes to walk, not into what stands ahead
          const q = n.spot(p.e, p.s, this.p), m = p.mate && q.lo + q.hi > BESIDE + 0.2 ? -p.mate.side * p.dir * BESIDE : 0;                 // whoever goes beside them wants room too
          const off = this.things.steer(p.e, p.s, p.dir, clamp(p.off, -q.lo - 0.35, q.hi + 0.35), clamp(this.wish(p, q), Math.min(q.hi, -q.lo - Math.min(0, m)), Math.max(-q.lo, q.hi - Math.max(0, m))), q.lo, q.hi);
          if (!Number.isNaN(off)) p.off = off;
          else if (n.kind[p.e] === SIDEWALK && this.time > p.behind) {
            // no way through: back, and nobody else goes there; whoever is shut in from both sides stays and waits until nobody looks
            this.shut.add(p.e); this.told.closed++; p.behind = this.time + 4;
            if (++p.turns > 1) { p.does = STANDS; p.until = this.time + 90; p.waitAt = p.s = clamp(p.s - 1.2 * p.dir, 0, n.len[p.e]); p.face = p.yaw + (this.rnd() - 0.5); break; }
            p.dir = -p.dir; p.aim += Math.PI; p.s += 1.2 * p.dir;
          }
        }
        tx ??= p.x; tz ??= p.z;
        if (p.does === WAITS) {
          const d = Math.hypot(tx - p.x, tz - p.z);
          if (d < (p.v < 0.05 ? 0.2 : 0.09)) stop = true; else want = Math.min(want, 0.25 + d);
          const kerb = (p.dir > 0 ? n.shops[p.e] : n.desks[p.e]) / 10;
          if (this.may(p, p.e, w, n.len[p.e] - kerb)) { p.does = WALKS; p.next = -2; p.until = 0; this.told.crossings++; }
          const o = n.spot(p.e, n.len[p.e] / 2, this.p); p.face = Math.atan2(o.dx * p.dir, o.dz * p.dir) + p.turned;
        } else if (n.light[p.e] >= 0 && n.kind[p.e] !== SIDEWALK) { const g = n.green(p.e, w.lights); if (g < 6) want *= 1.3; }
      }
    }
    // the others: step aside early, slow down late
    let X = tx - p.x, Z = tz - p.z;
    const d = Math.hypot(X, Z) || 1e-6;
    X /= d; Z /= d;
    let push = 0, slow = 1, hx = 0, hz = 0;
    const cx = Math.floor(p.x / CELL), cz = Math.floor(p.z / CELL), hs = Math.sin(p.yaw), hc = Math.cos(p.yaw);
    const meet = (x: number, z: number, vx: number, vz: number, wide: number, friend: boolean) => {
      const rx = x - p.x, rz = z - p.z, r = Math.hypot(rx, rz);
      if (r > 4 || r < 1e-4) return;
      if (r < wide) { const k = (wide - r) / r; hx -= rx * k * 0.5; hz -= rz * k * 0.5; if (r < 0.3) this.told.bumps++; }
      if (friend || stop) return;
      const ahead = rx * hs + rz * hc, left = -rx * hc + rz * hs, close = p.v - (vx * hs + vz * hc);
      if (ahead < 0 || ahead > 3.4) return;
      if (r < 0.8 && Math.abs(left) < 0.35 && vx * hs + vz * hc > 0.2) slow = Math.min(slow, 0.7);         // too close behind somebody who goes the same way: fall back
      const t = close > 0.15 ? ahead / close : 9, miss = left + (-vx * hc + vz * hs) * Math.min(t, 2.5);
      if (t > 2.6 || Math.abs(miss) > wide + 0.18) return;
      const k = (1 - Math.abs(miss) / (wide + 0.18)) * (1.3 - t / 2.6);
      push += (miss > 0.04 ? 1 : miss < -0.04 ? -1 : 1) * k;                                          // to the right when they meet head on
      if (ahead < 1.1 && Math.abs(left) < wide) slow = Math.min(slow, clamp((vx * hs + vz * hc + 0.25 + (ahead - wide) * 0.8) / Math.max(0.4, p.pace), 0.05, 1));
    };
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {
      const c = this.cells.get((cx + a + 4096) * 8192 + cz + b + 4096);
      if (c) for (const q of c) if (q !== p) meet(q.x0, q.z0, Math.sin(q.yaw0) * q.v, Math.cos(q.yaw0) * q.v, 0.56, q.friend === p || p.friend === q);
    }
    if (w.other) meet(w.other.x, w.other.z, w.other.vx, w.other.vz, 0.6, false);
    // a car that comes right at one: run
    p.flee = Math.max(0, p.flee - STEP);
    let fx = 0, fz = 0;
    for (let i = 0; i < w.cars.n; i++) {
      const o = i * 5, D = w.cars.data, vx = D[o + 2], vz = D[o + 3], v = Math.hypot(vx, vz), rx = p.x - D[o], rz = p.z - D[o + 1];
      if (v < 2.5 || rx * rx + rz * rz > 900) continue;
      const ux = vx / v, uz = vz / v, ahead = rx * ux + rz * uz - D[o + 4], side = rx * uz - rz * ux;
      if (ahead < -1 || ahead > v * 1.15 || Math.abs(side) > 1.45) continue;
      const k = side >= 0 ? 1 : -1; fx = uz * k; fz = -ux * k; p.flee = 0.5;
    }
    if (p.flee > 0 && (fx || fz)) { X = fx; Z = fz; want = 4.4; stop = false; push = 0; slow = 1; p.x += fx * 0.12; p.z += fz * 0.12; }
    if (push) {
      // aside within the free width; the right of one's way is -left
      const o = n.spot(p.e, clamp(n.nearest(p.e, p.x, p.z, p.s, 3), 0, n.len[p.e]), this.p), lat = (p.x - o.x) * -o.dz + (p.z - o.z) * o.dx, room = push * p.dir > 0 ? lat + o.lo : o.hi - lat;
      const k = clamp(push, -1, 1) * clamp(room / 0.35, 0, 1) * (this.things.taken(p.e, p.s - 0.8 * p.dir, p.dir, 0.2, 1.1, lat - 0.3 * Math.sign(push) * p.dir) ? 0.2 : 1);
      X += hc * k * 0.75; Z -= hs * k * 0.75;
      if (Math.abs(k) < Math.abs(push) * 0.4) slow = Math.min(slow, 0.75);
      const m = Math.hypot(X, Z) || 1; X /= m; Z /= m;
    }
    p.held = stop || p.v > 0.25 ? (p.held < 0 ? p.held + STEP : 0) : p.held < 0 ? p.held + STEP : p.held > 2.2 ? -1.6 : p.held + STEP;
    if (p.held < 0) {
      slow = Math.max(slow, 0.6);
      const o = n.spot(p.e, clamp(p.s, 0, n.len[p.e]), this.p);
      if (o.lo + o.hi < 0.5) { hx = 0.025 * hc; hz = -0.025 * hs; }            // no room to step aside: both turn a shoulder and pass
    }
    const goal = stop ? 0 : want * slow, a = goal > p.v ? 1.5 : p.flee > 0 ? 9 : 2.6;
    p.v = p.flee > 0 ? Math.max(p.v, Math.min(goal, p.v + 0.8)) : p.v + clamp(goal - p.v, -a * STEP, a * STEP);
    // turn: quickly on the spot, in a curve while walking
    const yaw = stop ? (Number.isNaN(p.face) ? p.yaw : p.face) : Math.atan2(X, Z), turn = near(yaw - p.yaw), rate = stop ? 1.8 : 3.4 + 1.5 * Math.abs(turn);
    p.yaw += clamp(turn * (stop ? 0.16 : 0.42), -rate * STEP, rate * STEP);
    if (!stop && Math.abs(turn) > 1.2) p.v = Math.min(p.v, 0.55);
    p.x += Math.sin(p.yaw) * p.v * STEP + clamp(hx, -0.05, 0.05); p.z += Math.cos(p.yaw) * p.v * STEP + clamp(hz, -0.05, 0.05);
    // the ground
    const s = clamp(n.nearest(p.e, p.x, p.z, p.s, 2.5), 0, n.len[p.e]), o = n.spot(p.e, s, this.p);
    let lat = (p.x - o.x) * -o.dz + (p.z - o.z) * o.dx;
    if (!stop && Math.abs((p.x - o.x) * o.dx + (p.z - o.z) * o.dz) < 0.3) { const k = clamp(this.things.out(p.e, s, lat, p.off), -0.07, 0.07); if (k) { p.x -= o.dz * k; p.z += o.dx * k; lat += k; } }
    const y = o.y + o.tilt * clamp(lat, -o.lo - 0.5, o.hi + 0.5);
    p.lat = lat;
    p.y += clamp(y - p.y, -0.09, 0.09);
    const o2 = n.spot(p.e, clamp(s + 0.8 * p.dir, 0, n.len[p.e]), this.q), g = clamp((o2.y - o.y) / 0.8, -0.35, 0.35) * p.dir * (o.dx * Math.sin(p.yaw) + o.dz * Math.cos(p.yaw));
    p.grade += (g - p.grade) * 0.35;
    // the clips: a stride of the walk is as long as the leg allows, standing goes by the clock
    const own = l.slow, stride = (p.tall / 1.72) * (!own ? l.stride * (0.72 + 0.28 * Math.min(1.5, p.v / l.pace)) : p.runs ? own.stride + (l.stride * (0.72 + 0.28 * Math.min(1.5, p.v / l.pace)) - own.stride) * p.mix : own.stride * (0.72 + 0.28 * Math.min(1.5, p.v / 1.35)));
    p.walk += (p.v * STEP * l.walk.moments) / stride;
    const c = l.stands[p.clip], round = Math.floor(p.stand / c.moments); p.stand += (STEP * c.moments) / c.seconds;
    // two who talk take turns: both clips begin and end alike
    if (l.talk && p.clip >= l.talk && Math.floor(p.stand / c.moments) !== round) p.clip = p.clip === l.talk ? l.talk + 1 : l.talk;
    p.mix += clamp(clamp(p.runs ? (p.v - 1.1) / 0.8 : (p.v - 0.08) / 0.5, 0, 1) - p.mix, -0.25, 0.25);
    if (p.mix > 0.98 && p.does === WALKS && this.rnd() < 0.02) p.clip = Math.floor(this.rnd() * (l.talk || l.stands.length));
    this.look(p);
  }

  /**
   * What the card needs of everybody, sorted: into `out`, SIZE numbers each. `group` says which draw a person belongs to (or -1), `count` gets how many there are of each.
   *   0..3 place and heading at the last step, 4..7 at this one, 8..11 moment of the walk and of the standing at both, 12 13 share of the walk at both, 14 rise of the ground, 15 size
   *   16 the walk and 17 the standing: first row * 256 + moments, 18 look, and behind the point the turn of the head at both, 19 colours
   */
  write(out: Float32Array, groups: number, group: (p: Person) => number, count: Int32Array): number {
    count.fill(0);
    const P = this.people, g = new Int8Array(P.length), from = new Int32Array(groups + 1);
    for (let i = 0; i < P.length; i++) { g[i] = group(P[i]); if (g[i] >= 0) count[g[i]]++; }
    for (let i = 0; i < groups; i++) from[i + 1] = from[i] + count[i];
    for (let i = 0; i < P.length; i++) {
      if (g[i] < 0) continue;
      const p = P[i], l = this.looks[p.look], o = from[g[i]]++ * SIZE, w = p.runs || !l.slow ? l.walk : l.slow.walk, m = w.moments, c = p.runs ? l.slow!.walk : l.stands[p.clip], a = Math.floor(p.walk0 / m) * m, b = Math.floor(p.stand0 / c.moments) * c.moments;
      out[o] = p.x0; out[o + 1] = p.y0; out[o + 2] = p.z0; out[o + 3] = p.yaw0;
      out[o + 4] = p.x; out[o + 5] = p.y; out[o + 6] = p.z; out[o + 7] = p.yaw;
      out[o + 8] = p.walk0 - a; out[o + 9] = p.walk - a; out[o + 10] = p.runs ? p.walk0 - a : p.stand0 - b; out[o + 11] = p.runs ? p.walk - a : p.stand - b;
      out[o + 12] = p.mix0; out[o + 13] = p.mix; out[o + 14] = p.grade; out[o + 15] = p.tall;
      out[o + 16] = w.first * 256 + m; out[o + 17] = c.first * 256 + c.moments; out[o + 18] = p.look + (Math.round((p.gaze0 / GAZE + 1) * 127.5) * 256 + Math.round((p.gaze / GAZE + 1) * 127.5)) / 65536; out[o + 19] = p.colours;
    }
    return from[groups];
  }

  /**
   * Feet that come down within this step around a spot, the nearest first, for the ear: x, y, z, seconds since the step began, speed, who, which look. A stride of a walk begins with
   * one heel on the ground, the other one comes half a stride later.
   */
  treads(out: Float32Array, x: number, y: number, z: number, reach: number): number {
    const most = out.length / TREAD, far: number[] = [];
    let n = 0;
    for (const p of this.people) {
      const half = this.looks[p.look].walk.moments / 2, at = Math.ceil(p.walk0 / half) * half, d = (p.x - x) ** 2 + (p.y - y) ** 2 + (p.z - z) ** 2;
      if (!(at < p.walk) || (!p.runs && p.mix < 0.4) || d > reach * reach) continue;
      let i = Math.min(n, most - 1);
      if (n === most && far[i] <= d) continue;
      if (n < most) n++;
      for (; i > 0 && far[i - 1] > d; i--) { far[i] = far[i - 1]; out.copyWithin(i * TREAD, (i - 1) * TREAD, i * TREAD); }
      const k = (at - p.walk0) / (p.walk - p.walk0);
      far[i] = d;
      out.set([p.x0 + (p.x - p.x0) * k, p.y0 + (p.y - p.y0) * k, p.z0 + (p.z - p.z0) * k, k * STEP, p.v, p.id, p.look], i * TREAD);
    }
    return n;
  }

  /** People who are on a roadway or about to step on it, the nearest first: x, z and speed for each, for the cars. */
  onRoad(out: Float32Array, x: number, z: number): number {
    const n = this.net, most = out.length / 4, list: [number, Person][] = [];
    for (const p of this.people) if (n.kind[p.e] !== SIDEWALK && p.does === WALKS && (p.next === -2 || p.friend)) {
      const s = p.dir > 0 ? p.s : n.len[p.e] - p.s, far = n.len[p.e] - (p.dir > 0 ? n.desks[p.e] : n.shops[p.e]) / 10;
      if (s - 1 < far) list.push([(p.x - x) ** 2 + (p.z - z) ** 2, p]);
    }
    list.sort((a, b) => a[0] - b[0]);
    const k = Math.min(most, list.length);
    for (let i = 0; i < k; i++) { const p = list[i][1]; out[i * 4] = p.x; out[i * 4 + 1] = p.z; out[i * 4 + 2] = Math.sin(p.yaw) * p.v; out[i * 4 + 3] = Math.cos(p.yaw) * p.v; }
    return k;
  }
}
