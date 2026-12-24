/**
 * The crowd: people on foot around the eye. They walk along the kerbs, keep to the right, step aside for each other and for her, go round what stands there, wait for the
 * light (the clock of part traffic) and, where there is none, for the cars; they wait for the bus, look at shop windows, stand about and talk, and come and go where nobody
 * looks; they sit on benches, café chairs and picnic tables and sit and lie on the lawns, and some jog beside the parks and along the water (crowd_tile.mjs: rests,
 * green). The game's src/world/people/sim.ts, on a fixed pool and without allocating once it runs.
 *
 * Time: everybody thinks and moves ten times a second (STEP), each at a moment of their own, so that every frame does about as much; what is drawn lies between their last two
 * steps (`k`, from `t1`, `span` apart). Who is further from the eye does so less often: five times a second beyond FAR_STEP[0], three and two and a half beyond
 * FAR_STEP[1] and [2] (two who walk together five times, who stands still three times), and behind the eye as if half as far again; there a step's 30 to 55 cm are a
 * pixel or two, and script without a compiler has a half to a quarter of the work for them. Who is near whom is looked up in cells made anew every third frame or so.
 * No page here: it runs in node for tests
 * (tools/crowd_test.ts).
 */
import { SIDEWALK, LAWN, SEAT, type Net, type Spot, type Rest } from "./net.ts";
import { Things } from "./things.ts";

export const STEP = 0.1;
/** metres from the eye beyond which people step every 2, 3 and 4 STEP (two who walk together every 2 at most) */
const FAR_STEP = [15, 35, 60];
/** per step of 1 .. 4 STEP: how much of the way to where they want to face they turn (on the spot, walking), and the most a step changes the walk's share */
const TURN_STILL = [0, 0.16, 1 - 0.84 ** 2, 1 - 0.84 ** 3, 1 - 0.84 ** 4], TURN_WALK = [0, 0.42, 1 - 0.58 ** 2, 1 - 0.58 ** 3, 1 - 0.58 ** 4], GRADE = [0, 0.35, 1 - 0.65 ** 2, 1 - 0.65 ** 3, 1 - 0.65 ** 4];
/** a clip of moves_walkers.json: its number, frames and seconds; `still`: it looks where it looks itself (at a phone, at whoever they talk to) */
export interface Clip { id: number; frames: number; seconds: number; still: boolean }
/** a person of moves_walkers.json as the crowd knows them */
export interface Look {
  name: string; share: number; tall: [number, number]; kind: string[]; pace: number;
  /** their height as built (the figure is scaled to `tall`); metres a cycle of their walk covers at that height; how fast it goes as made */
  height: number; stride: number; natural: number;
  walk: Clip; stands: Clip[];
  /** where talking and then listening are in `stands`, behind the others; 0 for people who cannot */
  talk: number;
  /** at rest (walkers_life.py): on a seat upright, on a seat leaning back, on the ground, lying; none for who carries something */
  rests: Clip[];
  /** their jog, if they jog: its clip, metres a cycle at their height as built, how fast it goes as made */
  jog: Clip | null; jogStride: number; jogNatural: number;
  /** how many colour sets they have (figures.ts, people[].sets) */
  sets: number;
}

const WALKS = 0, WAITS = 1, STANDS = 2;
export const RESTS = 3;
/** the clips at rest, as Look.rests has them */
const SIT = 0, SIT_BACK = 1, GROUND = 2, LIE = 3;
/** Radians the head turns at most, and what they look at: where they go, a friend, a direction, somebody else. */
export const GAZE = 1.1;
const AHEAD = 0, FRIEND = 1, THERE = 2, SOMEBODY = 3;
export interface Person {
  /** its place in the pool, which is its figure's number too */
  slot: number; live: boolean; /** out, but not to be seen yet (begin()) */ veiled: boolean;
  id: number; look: number; tall: number; set: number; pace: number; bold: number; keep: number;
  /** what they do; the edge they are on, which way (1 or -1), the place ahead they walk to: distance along the edge, step to the left of it */
  does: number; e: number; dir: number; s: number; off: number;
  next: number; x: number; y: number; z: number; yaw: number; v: number; grade: number;
  /** how the ground rises under them to x and to z (metres a metre; kept for those near by, for their feet: wgsl/figure.wgsl legs()) */
  gx: number; gz: number;
  /** a step ago */
  x0: number; y0: number; z0: number; yaw0: number;
  walk: number; walk0: number; stand: number; stand0: number; mix: number; mix0: number; clip: number;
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
  /** where they rest (RESTS) and how (SIT .. LIE), or null; whether they jog */
  rest: Rest | null; rclip: number; jog: boolean;
  /** how far the head is turned, now and a step ago; what they look at, which way, whom, and until when; how far they stand turned away from the way over */
  gaze: number; gaze0: number; sees: number; way: number; whom: Person | null; till: number; turned: number;
  lat: number; flee: number; /** seconds they have been held up; below 0: they squeeze past */ held: number;
  /** when they step next, and when they last did */
  due: number; t1: number; /** seconds between their last two steps */ span: number;
  /** how far from the eye (squared), for the order in which they are drawn */
  d2: number;
}
/** cars as the crowd sees them, CAR numbers each: x, z, speed to x, speed to z, half length, half width, where it heads (x, z of a unit vector) */
export const CAR = 8;
export interface Cars { n: number; data: Float32Array }

export interface World {
  hour: number; /** the clock of the traffic lights */ lights: number; x: number; y: number; z: number;
  /** the way the eye looks, and the cosine of half the angle it sees */ dx: number; dz: number; wide: number;
  cars: Cars; /** somebody else on foot (her): `on` false when she isn't */ other: { on: boolean; x: number; z: number; vx: number; vz: number };
  /** the camera behind her while she walks: nobody walks into it (it would look out of a body) */ lens: { on: boolean; x: number; z: number };
}

const near = (a: number) => { a %= 6.283185307; return a > Math.PI ? a - 6.283185307 : a < -Math.PI ? a + 6.283185307 : a; };
const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);
const bell = (h: number, at: number, w: number) => { let d = Math.abs(h - at); d = Math.min(d, 24 - d) / w; return Math.exp(-d * d); };
/** Metres around the eye in which there are people, and out of sight of which they come and go. */
export const FAR = 120, SOON = 70;
const CELL = 2.5, CELLS = 4096;
/** Metres that two people keep between their middles at the least, and that each keeps from her and from the camera behind her. */
const APART = 0.46, FROM_HER = 0.52, FROM_LENS = 0.42;
/** Metres from one friend to the other, side by side. */
const BESIDE = 0.64;
/**
 * At first, and after a jump, the crowd comes over some pictures (begin(), then a little in every step), each step taking FILL_MS milliseconds at most with the moves of
 * those already out (but always a little): where people belong, those who wait for the bus, those further than NEAR_FILL metres or out of view, then those near by in
 * view, unseen until the last of them is there and each has made a step; then they show at once.
 */
const FILL_MS = 1.0, NEAR_FILL = 45;
/** A pavement narrower than NARROW metres (free width) has those who wait for the bus close by the pole or the wall; beyond WALL metres from the line there is no wall to
 * stand by (a square). */
const NARROW = 3.2, WALL = 6;
/** Metres within which nobody should look like somebody else. */
const ALIKE = 40;
/** how many of the game's people are out here (its rates are those of a busy day in the busiest streets; the crowd spreads over more ground with fewer) */
const DENSITY = 0.6;
/** the fastest anybody goes, fleeing from a car (the walk can't look like more) */
const FLEE = 2.4;
/**
 * At rest: of the seats (benches, café chairs, picnic tables) SEATED of them are taken at the busiest hour, of the lawns' spots LOUNGING (a group of one to four each);
 * beyond REST_NEAR metres from the eye fewer, as the square of the distance (so that the pool isn't all on a park's lawns); at most REST_SHARE of the pool rests.
 */
const SEATED = 0.45, LOUNGING = 0.22, REST_NEAR = 40, REST_SHARE = 0.4;
/** of those who come on an edge that is all the joggers' (net.ts jogs), so many jog at the hour they most do */
const JOGGERS = 0.3;

/** How many people are out at an hour, 0 .. 1: before shops, before offices, at home. */
export const shopping = (h: number) => Math.min(1, bell(h, 13, 3.2) + 0.9 * bell(h, 18.2, 2.4) + 0.22 * bell(h, 22, 2) + 0.012);
export const working = (h: number) => Math.min(1, 0.95 * bell(h, 8.6, 1) + 0.95 * bell(h, 12.6, 1.3) + bell(h, 17.4, 1.2) + 0.3 * bell(h, 14, 4) + 0.008);
export const living = (h: number) => Math.min(1, 0.6 * bell(h, 8, 1.6) + 0.55 * bell(h, 13, 4) + bell(h, 18, 2.2) + 0.2 * bell(h, 21.5, 1.6) + 0.015);
/** How many sit outside, lie on the lawns and jog at an hour, 0 .. 1. */
export const seated = (h: number) => Math.min(1, bell(h, 13, 3) + 0.7 * bell(h, 18.5, 2) + 0.25 * bell(h, 21.5, 1.5) + 0.03);
export const lounging = (h: number) => Math.min(1, bell(h, 14.5, 2.6) + 0.25 * bell(h, 18.5, 1.4) + 0.005);
export const jogging = (h: number) => Math.min(1, bell(h, 7.3, 1.3) + 0.8 * bell(h, 18, 1.6) + 0.3 * bell(h, 12.5, 2.5) + 0.01);

export class Crowd {
  /** the pool; `live[0 .. count]` are the slots of those who are out */
  readonly pool: Person[] = [];
  readonly live: Int32Array;
  count = 0;
  time = 0;
  /** for tests: what went on */
  readonly told = { red: 0, crossings: 0, bumps: 0, stuck: 0, closed: 0, turned: 0, steps: 0 };
  /** how many belong within `reach` of the eye now (before the pool's limit) */
  want = 0;
  /** metres round the eye in which people come and go: FAR, less where more belong there than the pool has (they keep as close together as they should, nearer the eye) */
  reach = FAR;
  readonly things: Things;
  private ids = 0;
  /** edges where somebody found no way through */
  private readonly shut: Uint8Array;
  private seed = 7;
  /** who is in which square of CELL metres: the first of each (hashed), the next after each, by slot; -1: none */
  private readonly cellFirst = new Int32Array(CELLS);
  /** move(): those in the nine cells round who moves now, for apart() too; the cars that go */
  private readonly nb = new Int32Array(64); private nbN = 0; private readonly fast = new Int32Array(256); private fastN = 0;
  private readonly cellNext: Int32Array;
  /** where people wait for the bus: the edge, how far along it, the pole's side of the line, how many like it here; the grid of 64 m they lie in */
  private readonly halts: { e: number; s: number; lat: number; like: number; here: number }[] = [];
  private readonly halting = new Map<number, number[]>();
  private readonly p: Spot = { x: 0, y: 0, z: 0, dx: 0, dz: 0, lo: 0, hi: 0, tilt: 0 };
  private readonly q: Spot = { x: 0, y: 0, z: 0, dx: 0, dz: 0, lo: 0, hi: 0, tilt: 0 };
  private readonly r: Spot = { x: 0, y: 0, z: 0, dx: 0, dz: 0, lo: 0, hi: 0, tilt: 0 };
  /** populate(): edges looked at in this round (by stamp), and the edges round the eye with their running sum of people wanted */
  private readonly stamp: Uint32Array; private round = 0;
  private readonly edges: Int32Array; private readonly upTo: Float64Array;
  /** queue(): places taken round the kerb */
  private readonly taken = new Float64Array(256);
  private lastFill = -1e9; private lastGrid = -1e9;
  /** coming at first (begin()): its stage (0 where people belong, in rounds; 1 those who wait for the bus; 2 those far off or out of view; 3 those near by
   * in view; 4 until they have stepped), rounds or tries left, how many in all, the weights' sum and the edges', those near by in view put off: edge and distance along it */
  private filling: { stage: number; tries: number; all: number; full: number; m: number; later: number[] } | null = null;

  constructor(readonly net: Net, readonly looks: Look[], readonly most = 140) {
    const n = net;
    this.things = new Things(net);
    this.live = new Int32Array(most); this.cellNext = new Int32Array(most); this.shut = new Uint8Array(n.count);
    this.stamp = new Uint32Array(n.count); this.edges = new Int32Array(n.count); this.upTo = new Float64Array(n.count);
    for (let i = 0; i < most; i++) this.pool.push(this.blank(i));
    this.halt(); this.version = n.version;
  }

  /** the net's version the halts and the people were last fitted to */
  private version = 0;
  /** Where people wait for the bus, from the net's stops (again when tiles come or go: those who wait keep waiting where their stop still is). */
  private halt(): void {
    const n = this.net, o = this.p, old = this.halts.slice();
    this.halts.length = 0; this.halting.clear();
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
    for (let i = 0; i < this.count; i++) {
      const p = this.pool[this.live[i]]; if (p.stop < 0) continue;
      const was = old[p.stop], k = was ? this.halts.findIndex((h) => h.e === was.e && Math.abs(h.s - was.s) < 0.5) : -1;
      p.stop = k; if (k < 0) p.until = this.time + 2 + 20 * this.rnd();                                   // their stop is gone: they go on before long
    }
  }

  /** Tiles came or went (net.ts): nobody stays on a line that isn't there, the halts are found again. */
  private refit(): void {
    const n = this.net;
    for (let i = this.count - 1; i >= 0; i--) { const p = this.pool[this.live[i]]; if (p.does === RESTS ? !p.rest?.on : !n.present[p.e]) this.drop(i); }
    this.halt(); this.version = n.version;
  }

  private blank(slot: number): Person {
    return {
      slot, live: false, veiled: false, id: 0, look: 0, tall: 1.7, set: 0, pace: 1.3, bold: 0, keep: 0, does: WALKS, e: 0, dir: 1, s: 0, off: 0, next: -1, x: 0, y: 0, z: 0, yaw: 0, v: 0, grade: 0, gx: 0, gz: 0,
      x0: 0, y0: 0, z0: 0, yaw0: 0, walk: 0, walk0: 0, stand: 0, stand0: 0, mix: 1, mix0: 1, clip: 0, aim: 0, since: 0, until: 0, face: NaN, waitAt: 0, friend: null, side: 1,
      mate: null, behind: 0, turns: 0, stop: -1, rest: null, rclip: 0, jog: false, gaze: 0, gaze0: 0, sees: AHEAD, way: 0, whom: null, till: 0, turned: 0, lat: 0, flee: 0, held: 0, due: 0, t1: 0, span: STEP, d2: 0,
    };
  }

  private square(x: number, z: number): number { return (Math.floor(x / 64) + 256) * 512 + Math.floor(z / 64) + 256; }

  rnd(): number { this.seed = (this.seed * 1664525 + 1013904223) >>> 0; return this.seed / 4294967296; }

  /** Those who wait for the bus: beside the pole or in front of the shelter, one next to the other, eyes on where it comes from. */
  private wait(w: World, first: boolean): void {
    const n = this.net, P = this.pool, L = this.live;
    for (const t of this.halts) t.here = 0;
    for (let i = 0; i < this.count; i++) { const p = P[L[i]]; if (p.stop >= 0) this.halts[p.stop].here++; }
    for (let a = -2; a <= 2; a++) for (let b = -2; b <= 2; b++) {
      const list = this.halting.get(this.square(w.x + a * 64, w.z + b * 64));
      if (list) for (const i of list) {
        const t = this.halts[i], S = n.shops[t.e] / 255, D = n.desks[t.e] / 255, h = w.hour;
        const all = Math.min(6, Math.round(t.like * (0.9 * living(h) + 2.6 * S * shopping(h) + 3.6 * D * working(h))));
        while (t.here < all && this.count < this.most) {
          const k = t.here++, s = Math.min(n.len[t.e] - 0.3, Math.max(0.3, t.s + (k & 1 ? -1 : 1) * (0.55 + 0.42 * k + 0.3 * this.rnd()))), o = n.spot(t.e, s, this.p);
          if ((!first && this.sees(w, o.x, o.z, FAR)) || o.lo + o.hi < 0.2 || Math.hypot(o.x - w.x, o.z - w.z) > this.reach) break;
          // beside the pole, a little way in; where the pavement is narrow close by it or back to the wall, out of the way of those who walk past
          const narrow = o.lo + o.hi < NARROW, back = narrow && this.rnd() < 0.35, from = narrow ? 0.25 + 0.3 * this.rnd() : 0.3 + 1.2 * this.rnd();
          const off = this.things.free(t.e, s, 1, 0, 0, back ? o.hi - 0.1 * this.rnd() : clamp(t.lat + (t.lat < 0 ? 1 : -1) * from, -o.lo, o.hi), o.lo, o.hi), x = o.x - o.dz * off, z = o.z + o.dx * off;
          if (this.crowded(x, z, 0.4) || this.things.taken(t.e, s, 1, 0, 0, off)) continue;                   // no room beside the others: one fewer
          const p = this.come(t.e, s, h);
          if (!p) return;
          const q = n.spot(t.e, s, this.p);
          p.stop = i; p.does = STANDS; p.until = Infinity; p.waitAt = s; p.off = off;
          p.face = Math.atan2(q.dz, -q.dx) - 0.9 * this.rnd() + (this.rnd() < 0.2 ? 1.6 : 0.1);       // the street is on the right of the line, the bus comes from the left
          this.stand(p, q);
        }
      }
    }
  }

  /**
   * Those at rest: on the seats and lawns round the eye (net.ts rests) as many as the hour has (SEATED, LOUNGING, fewer far off), coming where nobody looks, the
   * nearest first, REST_SHARE of the pool at most. A place stays as it is while its people are there; whether one is taken is the place's own (`like`).
   */
  private rest(w: World, first: boolean): void {
    const R = this.net.rests, P = this.pool, L = this.live, h = w.hour, cap = Math.round(this.most * REST_SHARE), reach = Math.min(this.reach + 20, FAR);
    if (!R.length) return;
    let resting = 0;
    for (let i = 0; i < this.count; i++) if (P[L[i]].does === RESTS) resting++;
    const seats = SEATED * seated(h), lawns = LOUNGING * lounging(h);
    for (let near = 1; near >= 0; near--) for (let k = 0; k < R.length; k++) {
      if (resting >= cap || this.count >= this.most) return;
      const r = R[k];
      if (r.by) continue;
      const d = Math.hypot(r.x - w.x, r.z - w.z);
      if (d > reach || (d < REST_NEAR) !== (near === 1)) continue;
      if (r.like >= (r.kind === LAWN ? lawns : seats) * (d < REST_NEAR ? 1 : (REST_NEAR / d) ** 2)) continue;
      if ((!first && this.sees(w, r.x, r.z, FAR)) || (w.other.on && Math.hypot(r.x - w.other.x, r.z - w.other.z) < 3) || (w.lens.on && Math.hypot(r.x - w.lens.x, r.z - w.lens.z) < 2)) continue;
      resting += this.sit(r, h);
    }
  }

  /**
   * Somebody at a place to rest: on the seat, upright or (a seat with a back) leaning back; on a lawn one alone, two side by side, three or four round, sitting or lying
   * (of those round, not more than half lie, heads in). How many came.
   */
  private sit(r: Rest, hour: number): number {
    const lawn = r.kind === LAWN, n = lawn ? Math.max(1, r.size) : 1, sx = Math.cos(r.heading), sz = -Math.sin(r.heading);
    let came = 0, lying = 0;
    for (let k = 0; k < n; k++) {
      let x = r.x, z = r.z, yaw = r.heading;
      if (n === 2) { const o = k ? 0.42 : -0.42; x += sx * o; z += sz * o; yaw += (this.rnd() - 0.5) * 0.3; }
      else if (n > 2) { const a = r.heading + (k / n) * 6.283185307 + (this.rnd() - 0.5) * 0.4; x += Math.sin(a) * 1.1; z += Math.cos(a) * 1.1; yaw = a + Math.PI; }
      const p = this.come(-1, 0, hour, x, z, 1);
      if (!p) break;
      const l = this.looks[p.look];
      if (l.rests.length <= LIE) { this.drop(this.count - 1); break; }                         // nobody of the crowd can rest: none (come() put them last)
      let c = SIT;
      if (!lawn) c = r.kind === SEAT && this.rnd() < 0.4 ? SIT_BACK : SIT;
      else if (this.rnd() < (n > 2 ? (lying < n / 2 ? 0.35 : 0) : 0.45)) { c = LIE; lying++; if (n > 2) yaw += Math.PI; }        // round: the head in
      else c = GROUND;
      p.does = RESTS; p.rest = r; p.rclip = c; p.yaw = p.face = yaw; p.y = r.y + (lawn ? r.gx * (x - r.x) + r.gz * (z - r.z) : 0); p.v = 0; p.mix = 0; p.until = Infinity;
      p.stand = this.rnd() * l.rests[c].frames; p.gx = lawn ? r.gx : 0; p.gz = lawn ? r.gz : 0;
      this.keepStill(p); r.by++; came++;
    }
    return came;
  }

  /** Is anybody within sqrt(r2) of a place? */
  private crowded(x: number, z: number, r2: number): boolean {
    const P = this.pool, L = this.live;
    for (let i = 0; i < this.count; i++) { const p = P[L[i]]; if ((p.x - x) ** 2 + (p.z - z) ** 2 < r2) return true; }
    return false;
  }

  /** People on 100 m of an edge at this hour. */
  rate(e: number, h: number): number {
    if (this.net.kind[e] !== SIDEWALK) return 0;
    const s = this.net.shops[e] / 255, d = this.net.desks[e] / 255;
    return (15 * s * s * shopping(h) + 5 * s * shopping(h) + 26 * d * working(h) + 1.1 * living(h)) * (this.net.busy[e] || 50) / 50;
  }

  private sees(w: World, x: number, z: number, r: number): boolean {
    const X = x - w.x, Z = z - w.z, d = Math.hypot(X, Z);
    return d < r && (d < 4 || (X * w.dx + Z * w.dz) / d > w.wide);
  }

  /** People come and go where nobody looks, so that as many are about as belong here at this hour. */
  private populate(w: World, first: boolean): void {
    const P = this.pool, L = this.live, { want, m } = this.gather(w, first);
    this.wait(w, first);
    this.rest(w, first);
    let waiting = 0;
    for (let i = 0; i < this.count; i++) if (P[L[i]].stop >= 0 || P[L[i]].does === RESTS) waiting++;
    this.want = want + waiting;
    const full = want, all = Math.min(this.most, Math.round(want) + waiting);
    for (let i = this.count - 1; i >= 0; i--) {
      const p = P[L[i]], d = Math.hypot(p.x - w.x, p.z - w.z), over = this.count > all * 1.15;
      if (d > FAR + 40 || (d > this.reach + 30 && !this.sees(w, p.x, p.z, FAR + 40)) || ((over || p.turns > 1 || this.time - p.since > 400) && d > (p.turns > 1 ? 12 : Math.min(SOON, this.reach * 0.8)) && !this.sees(w, p.x, p.z, FAR)) || p.y < -900) this.drop(i);
    }
    if (!m) return;
    for (let tries = first ? all * 5 : 14; tries > 0 && this.count < all; tries--) if (this.arrive(w, first, all, full, m, null) < 0) return;
  }

  /** The reach for as many as belong round the eye (`first`: from scratch), and the edges there with the running sum of people wanted (edges, upTo; m of them). */
  private gather(w: World, first: boolean, rounds = first ? 6 : 1): { want: number; m: number } {
    const n = this.net, edges = this.edges, upTo = this.upTo;
    let want = 0, m = 0;
    for (let tries = rounds; tries > 0; tries--) {
      const reach = this.reach, round = ++this.round;
      want = 0; m = 0;
      for (let a = -5; a <= 5; a++) for (let b = -5; b <= 5; b++) {
        const list = n.near(w.x + a * 32, w.z + b * 32);
        for (let j = 0; j < list.length; j++) {
          const e = list[j];
          if (n.kind[e] !== SIDEWALK || this.stamp[e] === round) continue;
          this.stamp[e] = round;
          const mid = n.first[e] + (n.n[e] >> 1), d = Math.hypot(n.x[mid] - w.x, n.z[mid] - w.z);
          if (d > reach + n.len[e] / 2) continue;
          want += (n.len[e] / 100) * this.rate(e, w.hour) * DENSITY; edges[m] = e; upTo[m++] = want;
        }
      }
      // as many as there are on so much ground grow with its area: the reach where the pool does (a tenth of it left for those who come)
      const to = clamp(reach * Math.sqrt((this.most * 0.9) / Math.max(1, want)), 45, FAR);
      this.reach += (to - reach) * (first ? 1 : 0.25);
    }
    return { want, m };
  }

  /**
   * One try at somebody new round the eye, as populate() makes them (`first`: anywhere but at the eye's feet; else only out of sight). `later`: whoever would stand near
   * by in view is put off into it (edge, distance along it) instead of coming. 1: somebody came, 0: nobody, 2: put off, -1: the pool is out.
   */
  private arrive(w: World, first: boolean, all: number, full: number, m: number, later: number[] | null): number {
    const n = this.net, edges = this.edges, upTo = this.upTo, r = this.rnd() * full;
    let lo = 0, hi = m - 1;
    while (lo < hi) { const k = (lo + hi) >> 1; if (upTo[k] < r) lo = k + 1; else hi = k; }
    const e = edges[lo], s = this.rnd() * n.len[e], o = n.spot(e, s, this.p), d = Math.hypot(o.x - w.x, o.z - w.z);
    if (d > this.reach || (!first && (d < Math.min(SOON * 0.6, this.reach * 0.5) || this.sees(w, o.x, o.z, FAR))) || (first && d < 3)) return 0;
    if ((w.other.on && Math.hypot(o.x - w.other.x, o.z - w.other.z) < 3) || (w.lens.on && Math.hypot(o.x - w.lens.x, o.z - w.lens.z) < 2)) return 0;       // not in her, nor at her elbow
    if (o.lo + o.hi < 0.1 && this.rnd() < 0.7) return 0;
    if (later && d < NEAR_FILL && this.sees(w, o.x, o.z, FAR)) { later.push(e, s); return 2; }
    return this.put(e, s, w, all) ? 1 : -1;
  }

  /** Somebody new at a place (arrive()): walking by, or sitting by a shop, now and then two together. False: the pool is out. */
  private put(e: number, s: number, w: World, all: number): boolean {
    const n = this.net, jog = n.jogs[e] > 0 && n.kind[e] === SIDEWALK && this.rnd() < (n.jogs[e] / 255) * JOGGERS * jogging(w.hour), p = this.come(e, s, w.hour, NaN, NaN, jog ? 2 : 0);
    if (!p) return false;
    const l = this.looks[p.look];
    if (jog && l.jog) {                                                        // a jogger: alone, on and on, as fast as their jog was made (some faster, some slower)
      p.jog = true; p.pace = p.v = l.jogNatural * (p.tall / l.height) * (0.85 + 0.25 * this.rnd()); p.walk = this.rnd() * l.jog.frames; this.keepStill(p);
      return true;
    }
    const talk = this.count < all && this.rnd() < 0.24;
    if (this.rnd() < 0.16 && n.shops[e] > 40) {
      this.settle(p, 30 + this.rnd() * 160);
      if (talk && n.len[e] > 2) { const f = this.come(e, s, w.hour); if (f) this.chat(p, f); }
    } else if (talk) {
      const f = this.come(e, s, w.hour);
      if (f) { f.friend = p; f.side = this.rnd() < 0.5 ? 1 : -1; f.pace = p.pace = Math.min(f.pace, p.pace) * 0.93; f.dir = p.dir; f.x += 0.6; this.keepStill(f); }
    }
    return true;
  }

  /** Whether the crowd is still coming after begin(). */
  get coming(): boolean { return this.filling !== null; }

  /** The crowd anew round the eye, as step(.., true) makes it at once, but over the next pictures (FILL_MS): see more(). */
  begin(): void {
    this.lastFill = this.time; this.lastGrid = -1e9;
    this.filling = { stage: 0, tries: 6, all: 0, full: 0, m: 0, later: [] };
  }

  /** begin()'s work for this step, until `t0` + FILL_MS (a round or one more at least). */
  private more(w: World, t0: number): void {
    const f = this.filling!, P = this.pool, L = this.live;
    if (f.stage === 0) {                                                       // where people belong: rounds of it while there is time, one at least
      let g = this.gather(w, true, 1);
      while (--f.tries > 0 && performance.now() - t0 < FILL_MS) g = this.gather(w, true, 1);
      if (f.tries > 0) return;
      const { want, m } = g;
      for (let i = this.count - 1; i >= 0; i--) { const p = P[L[i]], d = Math.hypot(p.x - w.x, p.z - w.z); if (d > FAR + 40 || (d > this.reach + 30 && !this.sees(w, p.x, p.z, FAR + 40))) this.drop(i); }
      Object.assign(f, { stage: 1, all: Math.min(this.most, Math.round(want)), full: want, m }); f.tries = f.all * 5; this.want = want; return;
    }
    if (f.stage === 1) {                                                       // those who wait for the bus, a step of their own; those near by in view unseen
      const before = this.count; this.wait(w, true);
      for (let i = before; i < this.count; i++) { const p = P[L[i]]; if (Math.hypot(p.x - w.x, p.z - w.z) < NEAR_FILL && this.sees(w, p.x, p.z, FAR)) p.veiled = true; }
      for (let i = 0; i < this.count; i++) if (P[L[i]].stop >= 0) f.all = Math.min(this.most, f.all + 1);
      f.stage = 2; return;
    }
    let one = true;
    while (f.stage < 4 && (one || performance.now() - t0 < FILL_MS)) {
      if (f.stage === 2) {
        if (!f.m || f.tries <= 0 || this.count + (f.later.length >> 1) >= f.all) { f.stage = 3; continue; }
        f.tries--;
        const r = this.arrive(w, true, f.all, f.full, f.m, f.later); if (r < 0) f.stage = 3; else if (r === 1) one = false;
      } else {
        if (!f.later.length || this.count >= f.all) { f.stage = 4; break; }
        const s = f.later.pop()!, e = f.later.pop()!, before = this.count; one = false;
        if (!this.put(e, s, w, f.all)) { f.later.length = 0; continue; }
        for (let i = before; i < this.count; i++) P[L[i]].veiled = true;
      }
    }
    if (f.stage !== 4) return;
    // all there: once every one of them unseen has made a step, they all show
    for (let i = 0; i < this.count; i++) { const p = P[L[i]]; if (p.veiled && p.t1 < p.since) return; }
    for (let i = 0; i < this.count; i++) P[L[i]].veiled = false;
    this.filling = null; this.lastFill = this.time;
  }

  private like(l: Look, night: boolean, desk: boolean): number {
    return l.share * (l.kind.includes("night") ? (night ? 3 : 0.4) : l.kind.includes("office") ? (desk ? 1.6 : 0.35) : l.kind.includes("old") ? (night ? 0.1 : 0.7) : 1);
  }
  /** a look for the hour; `need`: one who can rest (1) or jog (2), if anybody can */
  private pick(hour: number, need = 0): number {
    const L = this.looks, night = hour > 20.5 || hour < 5.5, desk = hour > 7 && hour < 18.5, can = (l: Look) => (need === 1 ? l.rests.length > LIE : need === 2 ? !!l.jog : true);
    let sum = 0;
    for (const l of L) if (can(l)) sum += this.like(l, night, desk);
    if (!sum) return need ? this.pick(hour) : 0;
    let r = this.rnd() * sum;
    for (let i = 0; i < L.length; i++) if (can(L[i]) && (r -= this.like(L[i], night, desk)) < 0) return i;
    return 0;
  }

  /**
   * A look and its colour set for somebody who turns up at x, z, so that nobody meets their double: a look that nobody near has, if one of eight tries finds it, and of its sets
   * the one least worn near here, the nearer the more it counts.
   */
  private guise(hour: number, x: number, z: number, need = 0): number {
    const P = this.pool, Lv = this.live;
    let look = 0, best = Infinity;
    for (let i = 0; i < 8 && best > 0; i++) {
      const l = this.pick(hour, need);
      let n = 0;
      for (let j = 0; j < this.count; j++) { const p = P[Lv[j]]; if (p.look === l) n += Math.max(0, 1 - Math.hypot(p.x - x, p.z - z) / ALIKE); }
      if (n < best) { best = n; look = l; }
    }
    const sets = Math.max(1, this.looks[look].sets);
    let set = 0;
    best = Infinity;
    for (let c = 0, from = Math.floor(this.rnd() * sets); c < sets; c++) {
      const k = (from + c) % sets;
      let n = 0;
      for (let j = 0; j < this.count; j++) { const p = P[Lv[j]]; if (p.look === look && p.set === k) n += 1 / (1 + Math.hypot(p.x - x, p.z - z) / 10); }
      if (n < best) { best = n; set = k; }
    }
    return look * 16 + set;
  }

  /** Somebody new from the pool at a place: on an edge, or (e < 0) at x, z, standing; `need` as pick(). Null when the pool is out. */
  private come(e: number, s: number, hour: number, X = NaN, Z = NaN, need = 0): Person | null {
    if (this.count >= this.most) return null;
    let slot = -1;
    for (let i = 0; i < this.most; i++) if (!this.pool[i].live) { slot = i; break; }
    if (slot < 0) return null;
    const at = e >= 0 ? this.net.spot(e, s, this.p) : null, g = this.guise(hour, at ? at.x : X, at ? at.z : Z, need), look = g >> 4, l = this.looks[look], dir = this.rnd() < 0.5 ? 1 : -1, tall = l.tall[0] + (l.tall[1] - l.tall[0]) * this.rnd();
    const p = this.pool[slot], o = e >= 0 ? this.net.spot(e, s, this.p) : null;
    p.live = true; p.veiled = false; p.id = this.ids++; p.look = look; p.tall = tall; p.set = g & 15; p.pace = l.pace * (0.88 + 0.26 * this.rnd()); p.bold = this.rnd(); p.keep = 0.08 + 0.5 * this.rnd();
    p.does = WALKS; p.e = Math.max(0, e); p.dir = dir; p.s = s; p.off = 0; p.next = -1; p.v = 0; p.grade = 0; p.gx = 0; p.gz = 0; p.walk = this.rnd() * l.walk.frames; p.stand = 0; p.mix = 1; p.mix0 = 1;
    p.clip = Math.floor(this.rnd() * (l.talk || l.stands.length)); p.since = this.time; p.until = 0; p.face = NaN; p.waitAt = 0; p.friend = null; p.side = 1; p.mate = null; p.behind = 0;
    p.turns = 0; p.stop = -1; p.rest = null; p.rclip = 0; p.jog = false; p.gaze = 0; p.gaze0 = 0; p.sees = AHEAD; p.way = 0; p.whom = null; p.till = 0; p.turned = 0; p.lat = 0; p.flee = 0; p.held = 0;
    p.stand = this.rnd() * l.stands[p.clip].frames;
    if (o) { p.off = this.things.free(e, s, dir, 0.4, 0.4, this.wish(p, o), o.lo, o.hi); p.x = o.x - o.dz * p.off; p.z = o.z + o.dx * p.off; p.y = o.y + o.tilt * p.off; p.yaw = Math.atan2(o.dx * dir, o.dz * dir); p.aim = p.yaw + (this.rnd() - 0.5) * 1.2; p.v = p.pace; }
    else { p.off = 0; p.x = X; p.z = Z; p.y = 0; p.yaw = 0; p.aim = 0; p.v = 0; }
    p.due = this.time + this.rnd() * STEP; p.t1 = p.due - STEP; p.span = STEP;
    this.keepStill(p);
    this.live[this.count++] = slot;
    return p;
  }
  private keepStill(p: Person): void {
    const l = this.looks[p.look], W = (p.jog && l.jog ? l.jog : l.walk).frames, S = l.stands[p.clip].frames;
    if (p.walk >= W) { const k = Math.floor(p.walk / W) * W; p.walk -= k; }
    if (p.stand >= S * 2) { const k = Math.floor(p.stand / S - 1) * S; p.stand -= k; }
    p.x0 = p.x; p.y0 = p.y; p.z0 = p.z; p.yaw0 = p.yaw; p.walk0 = p.walk; p.stand0 = p.stand; p.mix0 = p.mix; p.gaze0 = p.gaze;
  }

  private drop(i: number): void {
    const P = this.pool, L = this.live, p = P[L[i]];
    for (let j = 0; j < this.count; j++) { const q = P[L[j]]; if (q.friend === p) q.friend = null; if (q.mate === p) q.mate = null; if (q.whom === p) { q.whom = null; q.till = 0; } }
    p.live = false; p.friend = p.mate = p.whom = null;
    if (p.rest) { p.rest.by = Math.max(0, p.rest.by - 1); p.rest = null; }
    L[i] = L[--this.count];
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
    p.off = this.wall(o);
    for (let k = 0; k < 9; k++) {                                          // not where a bin stands already
      const s = was + (k & 1 ? 1 : -1) * ((k + 1) >> 1) * 0.6;
      if (s < 0 || s > n.len[p.e]) continue;
      o = n.spot(p.e, s, this.p); p.s = s; p.off = this.wall(o);
      if (!this.things.taken(p.e, s, 1, 0, 0, p.off)) break;
    }
    const street = Math.atan2(o.dz, -o.dx);
    p.does = STANDS; p.until = this.time + secs; p.waitAt = p.s;
    p.face = this.rnd() < 0.3 ? street + Math.PI + (this.rnd() - 0.5) * 0.6 : street + (this.rnd() - 0.5) * 1.5;
    this.stand(p, o);
  }
  /** How far across the way the wall is (as far as one may step to the left), as one stands with one's back to it; where that is farther than WALL (a square), 3.5 m. */
  private wall(o: Spot): number { return o.hi <= WALL ? o.hi : 3.5; }
  private here(p: Person, k: number, gap: number): boolean { const s = p.s + k * gap; return s >= 0 && s <= this.net.len[p.e] && !this.things.taken(p.e, s, 1, 0, 0, p.off - 0.12); }
  /** `f` stands in front of `p`, and they talk; later they go on together. */
  private chat(p: Person, f: Person): void {
    const n = this.net, gap = 0.72 + 0.2 * this.rnd();
    let k = p.s > n.len[p.e] / 2 ? -1 : 1;
    if (!this.here(p, k, gap) && this.here(p, -k, gap)) k = -k;
    const s = clamp(p.s + k * gap, 0, n.len[p.e]), o = n.spot(p.e, s, this.p);
    f.friend = p; f.side = k; f.pace = p.pace = Math.min(f.pace, p.pace) * 0.93; f.dir = p.dir;
    f.does = STANDS; f.until = p.until; f.waitAt = s; f.off = clamp(p.off - 0.25 * this.rnd(), -o.lo, o.hi);
    this.stand(f, o);
    f.face = Math.atan2(p.x - f.x, p.z - f.z); p.face = f.face + Math.PI + (this.rnd() - 0.5) * 0.4; f.face += (this.rnd() - 0.5) * 0.4;
    f.yaw = f.face; p.yaw = p.face;
    const t = this.rnd(), says = this.rnd() < 0.5 ? 0 : 1;
    for (let j = 0; j < 2; j++) { const q = j ? f : p, l = this.looks[q.look]; if (l.talk) { q.clip = l.talk + (q === p ? says : 1 - says); q.stand = t * l.stands[q.clip].frames; } }
    this.keepStill(f); this.keepStill(p);
  }
  private stand(p: Person, o: Spot): void {
    p.x = o.x - o.dz * p.off; p.z = o.z + o.dx * p.off; p.y = o.y + o.tilt * p.off; p.yaw = p.face; p.v = 0; p.mix = 0; this.keepStill(p);
  }

  /** Who has to wait at the kerb takes a free place there: beside those who stand already, or in a row behind them. */
  private queue(p: Person): void {
    const n = this.net, len = n.len[p.e], done = p.dir > 0 ? p.s : len - p.s, taken = this.taken, o = this.q, with_ = p.mate, P = this.pool, L = this.live;
    let T = 0;
    for (let i = 0; i < this.count && T < taken.length; i++) {
      const q = P[L[i]];
      if (q === p || q.friend === p || q.does === WALKS || Math.abs(q.x - p.x) >= 6 || Math.abs(q.z - p.z) >= 6) continue;
      if (q.friend || q.does === STANDS || q.does === RESTS) { taken[T++] = q.x; taken[T++] = q.z; continue; }                    // stands beside the friend, wherever that is
      n.spot(q.e, q.s, o); taken[T++] = o.x - o.dz * q.off; taken[T++] = o.z + o.dx * q.off;
    }
    // along the kerb first (beyond the crossing's own width where the paving round the corner goes on), in a row behind only where that is full
    let best = Infinity, at = done, off = p.off;
    const node = p.dir > 0 ? n.a[p.e] : n.b[p.e];
    for (let row = 0; row < 5; row++) {
      const back = done - row * 0.62 - 0.12 * p.keep;
      if (back < 0 && row) break;
      n.spot(p.e, clamp(p.dir > 0 ? back : len - back, 0, len), o);
      for (let k = 0; k < 13; k++) {
        const y0 = p.off + (k & 1 ? 1 : -1) * ((k + 1) >> 1) * 0.36, y = (y0 >= -o.lo && y0 <= o.hi) || this.paved(node, o.x - o.dz * y0, o.z + o.dx * y0) ? y0 : clamp(y0, -o.lo, o.hi);
        const x = o.x - o.dz * y, z = o.z + o.dx * y;
        let v = 1.4 * row + 0.28 * Math.abs(y - p.off);
        const side = with_ ? with_.side : 0, fx = x + o.dz * p.dir * BESIDE * side, fz = z - o.dx * p.dir * BESIDE * side;
        for (let i = 0; i < T; i += 2) {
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
      p.clip = a.talk + says; with_.clip = b.talk + 1 - says; p.stand = t * a.stands[p.clip].frames; with_.stand = t * b.stands[with_.clip].frames; p.turned *= 1.6;
    } else p.clip = Math.floor(this.rnd() * (a.talk || a.stands.length));
  }

  /** Whether a place is on the paving at a node: within the free width of a pavement line that meets there, not past its end, not in what stands on it. */
  private paved(node: number, x: number, z: number): boolean {
    const n = this.net, o = this.r;
    for (let i = n.from[node]; i < n.from[node + 1]; i++) {
      const e = n.around[i];
      if (n.kind[e] !== SIDEWALK || !n.present[e]) continue;
      const s = clamp(n.nearest(e, x, z, n.a[e] === node ? 0 : n.len[e], 8), 0, n.len[e]); n.spot(e, s, o);
      const along = (x - o.x) * o.dx + (z - o.z) * o.dz, lat = (x - o.x) * -o.dz + (z - o.z) * o.dx;
      if (Math.abs(along) < 0.25 && lat >= -o.lo && lat <= o.hi && !this.things.taken(e, s, 1, 0, 0, lat)) return true;
    }
    return false;
  }

  /** Somebody in the square ahead who isn't p or f, or null. */
  private ahead(p: Person, f: Person | null): Person | null {
    const x = p.x + 2.6 * Math.sin(p.yaw), z = p.z + 2.6 * Math.cos(p.yaw), cx = Math.floor(x / CELL), cz = Math.floor(z / CELL), P = this.pool;
    for (let i = this.cellFirst[this.cell(cx, cz)]; i >= 0; i = this.cellNext[i]) { const q = P[i]; if (q !== p && q !== f && Math.floor(q.x / CELL) === cx && Math.floor(q.z / CELL) === cz) return q; }
    return null;
  }
  /** What somebody looks at: mostly where they go, now and then at a friend, somebody who comes along, a window, the cars. The head follows, not farther than a neck turns. */
  private look(p: Person): void {
    const l = this.looks[p.look], still = p.mix > 0.5 ? l.walk.still : l.stands[p.clip].still;
    if (this.time > p.till) {
      const r = this.rnd(), f = p.friend ?? p.mate, stands = p.does !== WALKS;
      p.whom = null; p.sees = AHEAD; p.till = this.time + 1.4 + 3 * this.rnd();
      if (f && r < (stands ? 0.6 : 0.42)) { p.sees = FRIEND; p.whom = f; p.till = this.time + 1 + 2.4 * this.rnd(); }
      else if (stands && r < 0.85) { p.sees = THERE; p.way = p.yaw + (this.rnd() < 0.5 ? 1 : -1) * (0.35 + 0.75 * this.rnd()); p.till = this.time + 0.9 + 2.2 * this.rnd(); }
      else if (!stands && r > 0.78) {
        const q = this.ahead(p, f);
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
      if (this.shut[e]) v -= 4;
      if (v > top) { top = v; best = e; }
    }
    return best;
  }

  /**
   * Is a car where somebody on the road steps next (0.65 m on towards `tx, tz`), as it stands or as it will be in the next moment (a car that goes, swept on by its speed)?
   * 1: so it is; 2: they are in a car's outline (it came up to them), and `outX, outZ` is the nearest place beside it, where they step first; 0: neither.
   */
  private outX = 0; private outZ = 0;
  /**
   * She stands or walks on their way ahead: past her on the side with room (their right if both have), as wide of her as FROM_HER and a hand; `outX, outZ` the place
   * to make for. False if she isn't in the way.
   */
  private round_(p: Person, w: World): boolean {
    // from where they are (p.s is where they make for, about a metre on); she must be within reach of what follows (4 m along, the free width and 0.8 m across, at most 13.5 m)
    const h = w.other; if (Math.abs(h.x - p.x) > 18 || Math.abs(h.z - p.z) > 18) return false;
    const n = this.net, me = clamp(n.nearest(p.e, p.x, p.z, p.s, 3), 0, n.len[p.e]), s = clamp(n.nearest(p.e, h.x, h.z, me, 4), 0, n.len[p.e]), ahead = (s - me) * p.dir;
    if (ahead < -0.5 || ahead > 3.5) return false;
    const o = n.spot(p.e, s, this.q), across = (h.x - o.x) * -o.dz + (h.z - o.z) * o.dx, along = (h.x - o.x) * o.dx + (h.z - o.z) * o.dz;
    if (Math.abs(along) > 0.6 || across < -o.lo - 0.8 || across > o.hi + 0.8) return false;
    const off = clamp(p.off, -o.lo, o.hi), gap = FROM_HER + 0.14;
    if (Math.abs(off - across) >= gap && Math.abs(p.lat - across) >= gap * 0.8) return false;       // they pass wide enough as it is
    const left = across + gap, right = across - gap, lOk = left <= o.hi + 0.05, rOk = right >= -o.lo - 0.05;
    if (!lOk && !rOk) return false;                                                                   // no room either side: meet() slows them, and they turn in time
    // one's right is the edge's right going forward, its left going back
    const mine = p.dir > 0 ? right : left, other = p.dir > 0 ? left : right, mineOk = p.dir > 0 ? rOk : lOk, otherOk = p.dir > 0 ? lOk : rOk;
    const to = mineOk ? mine : other; void otherOk;
    const at = clamp(me + p.dir * clamp(ahead + 0.7, 0.6, 1.2), 0, n.len[p.e]), r = n.spot(p.e, at, this.q);
    this.outX = r.x - r.dz * to; this.outZ = r.z + r.dx * to;
    return true;
  }
  private blocked(p: Person, tx: number, tz: number, w: World): number {
    const X = tx - p.x, Z = tz - p.z, d = Math.hypot(X, Z) || 1, x = p.x + (X / d) * 0.65, z = p.z + (Z / d) * 0.65, D = w.cars.data;
    for (let i = 0; i < w.cars.n; i++) {
      const o = i * CAR, rx = x - D[o], rz = z - D[o + 1];
      if (rx * rx + rz * rz > 100) continue;
      const v = Math.hypot(D[o + 2], D[o + 3]), fx = D[o + 6], fz = D[o + 7], hl = D[o + 4], hw = D[o + 5];
      const qx = p.x - D[o], qz = p.z - D[o + 1], bl = qx * fx + qz * fz, bc = qx * fz - qz * fx;
      if (Math.abs(bl) < hl + 0.05 && Math.abs(bc) < hw + 0.05) {                         // in it already: out to the nearer side or end
        const side = hw - Math.abs(bc), end = hl - Math.abs(bl);
        const nl = side < end ? bl : Math.sign(bl || 1) * (hl + 0.4), nc = side < end ? Math.sign(bc || 1) * (hw + 0.4) : bc;
        this.outX = D[o] + fx * nl + fz * nc; this.outZ = D[o + 1] + fz * nl - fx * nc;
        return 2;
      }
      const al = rx * fx + rz * fz, ac = rx * fz - rz * fx, sweep = Math.min(5, v * 0.9);
      if (al <= -hl - 0.3 || al >= hl + 0.3 + sweep || Math.abs(ac) >= hw + 0.3) continue;
      return 1;
    }
    return 0;
  }

  /** Does a car stand on a crossing? */
  private across(e: number, w: World): boolean {
    const n = this.net, f = n.first[e], l = f + n.n[e] - 1, ax = n.x[f], az = n.z[f], X = n.x[l] - ax, Z = n.z[l] - az, L = Math.hypot(X, Z) || 1, dx = X / L, dz = Z / L, D = w.cars.data;
    for (let i = 0; i < w.cars.n; i++) {
      const o = i * CAR, x = D[o] - ax, z = D[o + 1] - az;
      if (D[o + 2] * D[o + 2] + D[o + 3] * D[o + 3] > 0.36) continue;
      const along = x * dx + z * dz, off = x * -dz + z * dx;
      if (Math.abs(off) < D[o + 4] + 0.6 && along > 0 && along < L) return true;
    }
    return false;
  }

  /** May somebody step off the kerb? */
  private may(p: Person, e: number, w: World, secs: number): boolean {
    const n = this.net, g = n.green(e, w.lights), need = secs / (p.pace * 1.15);
    if (n.light[e] >= 0) {
      if (g > n.clear || (g > need && p.bold > 0.75)) return !this.across(e, w);
      if (g > 0 || p.bold < 0.9) return false;                              // the hand; a few go when nothing comes
    }
    // no light: look left and right
    const f = n.first[e], l = f + n.n[e] - 1, ax = n.x[f], az = n.z[f], X = n.x[l] - ax, Z = n.z[l] - az, L = Math.hypot(X, Z) || 1, dx = X / L, dz = Z / L, wait = this.time - p.until;
    const gap = n.light[e] >= 0 ? need + 2 : wait > 5 ? 2.2 : Math.min(need, 5) + 0.6;
    for (let i = 0; i < w.cars.n; i++) {
      const o = i * CAR, D = w.cars.data, x = D[o] - ax, z = D[o + 1] - az, vx = D[o + 2], vz = D[o + 3], v = Math.hypot(vx, vz);
      const along = x * dx + z * dz, off = x * -dz + z * dx, to = vx * -dz + vz * dx;               // how far from the crossing's line, how fast towards it
      if (v < 0.6) { if (Math.abs(off) < D[o + 4] + 0.6 && along > 0 && along < L) return false; continue; }
      if (along + (vx * dx + vz * dz) * 2 < -3 || along > L + 3 || (off * to > 0 && Math.abs(off) > D[o + 4] + 1)) continue;
      if ((Math.abs(off) - D[o + 4]) / Math.max(0.5, Math.abs(to)) < gap) return false;
    }
    if (n.light[e] >= 0) this.told.red++;
    return true;
  }

  private cell(cx: number, cz: number): number { return ((cx * 73856093) ^ (cz * 19349663)) & (CELLS - 1); }

  /**
   * Time goes on by dt: who is due thinks and moves one step. People come and go twice a second (at once on the first call, everywhere round the eye: `first`; or over
   * some steps after begin()).
   */
  step(dt: number, w: World, first = false): void {
    this.time += dt;
    if (this.net.version !== this.version) { this.refit(); this.lastGrid = -1e9; }
    const P = this.pool, L = this.live;
    const t0 = performance.now();
    if (first) { this.filling = null; this.lastFill = this.time; this.populate(w, true); this.lastGrid = -1e9; }
    else if (!this.filling && this.time - this.lastFill >= 0.5) { this.lastFill = this.time; this.populate(w, false); this.lastGrid = -1e9; }
    // who is where (as last stepped), and who goes beside whom: anew every third frame or so, and whenever people came or went (a list of the cells some hundredths of a
    // second old still finds whoever is near: meet() and apart() take where they are now)
    if (this.time - this.lastGrid >= 0.045) {
      this.lastGrid = this.time;
      const head = this.cellFirst, next = this.cellNext;
      head.fill(-1);
      for (let i = 0; i < this.count; i++) { const p = P[L[i]]; p.mate = null; const c = ((Math.floor(p.x / CELL) * 73856093) ^ (Math.floor(p.z / CELL) * 19349663)) & (CELLS - 1); next[p.slot] = head[c]; head[c] = p.slot; }
      for (let i = 0; i < this.count; i++) { const p = P[L[i]]; if (p.friend) p.friend.mate = p; }
    }
    // the cars that go (faster than 2.5 m/s): only they make anybody step away (move())
    this.fastN = 0;
    for (let i = 0, D = w.cars.data; i < w.cars.n && this.fastN < this.fast.length; i++) { const o = i * CAR; if (D[o + 2] * D[o + 2] + D[o + 3] * D[o + 3] >= 6.25) this.fast[this.fastN++] = i; }
    const now = this.time;
    for (let i = 0; i < this.count; i++) {
      const p = P[L[i]];
      if (p.due > now) continue;
      // behind the eye (seen only in glass and in shadows) as if half as far again
      const dx = p.x - w.x, dz = p.z - w.z, e2 = dx * dx + dz * dz, d2 = dx * w.dx + dz * w.dz < 0 ? e2 * 2.25 : e2, F = FAR_STEP;
      let steps = d2 < F[0] * F[0] ? 1 : d2 < F[1] * F[1] ? 2 : d2 < F[2] * F[2] ? 3 : 4;
      // two who walk together every 2 at most; who stands still (not at a kerb, where the light may change) beyond FAR_STEP[0] every 3 at least: little of it to see
      const still = (p.does === STANDS && p.v < 0.05) || p.does === RESTS;
      if (steps > 2 && !still && (p.friend || p.mate)) steps = 2; else if (steps === 2 && still) steps = 3;
      const dt = steps * STEP;
      this.dt = p.span = dt; this.steps = steps; p.t1 = this.time; p.due = Math.max(p.due + dt, this.time + dt * 0.5);
      this.keepStill(p); this.move(p, w); this.told.steps++;
    }
    if (this.filling) { this.more(w, t0); this.lastGrid = -1e9; }                   // coming after begin(): with what is left of this step's time
  }

  // ---- move(): the others' pull, as meet() adds it up
  private push = 0; private slow = 1; private hx = 0; private hz = 0; private me!: Person; private hs = 0; private hc = 1; private stopped = false;
  private meet(x: number, z: number, vx: number, vz: number, wide: number, friend: boolean): void {
    const p = this.me, rx = x - p.x, rz = z - p.z, r = Math.hypot(rx, rz), hs = this.hs, hc = this.hc;
    if (r > 4 || r < 1e-4) return;
    if (r < wide) { const k = (wide - r) / r; this.hx -= rx * k * 0.5; this.hz -= rz * k * 0.5; if (r < 0.3) this.told.bumps++; }
    if (friend || this.stopped) return;
    const ahead = rx * hs + rz * hc, left = -rx * hc + rz * hs, close = p.v - (vx * hs + vz * hc);
    if (ahead < 0 || ahead > 3.4) return;
    if (r < 0.8 && Math.abs(left) < 0.35 && vx * hs + vz * hc > 0.2) this.slow = Math.min(this.slow, 0.7);         // too close behind somebody who goes the same way: fall back
    const t = close > 0.15 ? ahead / close : 9, miss = left + (-vx * hc + vz * hs) * Math.min(t, 2.5);
    if (t > 2.6 || Math.abs(miss) > wide + 0.18) return;
    const k = (1 - Math.abs(miss) / (wide + 0.18)) * (1.3 - t / 2.6);
    this.push += (miss > 0.04 ? 1 : miss < -0.04 ? -1 : 1) * k;                                          // to the right when they meet head on
    if (ahead < 1.1 && Math.abs(left) < wide) this.slow = Math.min(this.slow, clamp((vx * hs + vz * hc + 0.25 + (ahead - wide) * 0.8) / Math.max(0.4, p.pace), 0.05, 1));
  }

  /**
   * Nobody walks through her, the camera behind her, or anybody else: whoever has come nearer than APART to another (FROM_HER, FROM_LENS) steps out of them by the
   * shortest way, a share of it from each of two, all of it from her and the camera, at most 0.25 m a step, and not off the free width of the way. Her they see
   * coming and go round (meet()); the camera only nudges them aside, as it should not seem to be there.
   */
  private apart(p: Person, w: World): void {
    const P = this.pool, nb = this.nb, nn = this.nbN;
    let mx = 0, mz = 0;
    for (let j = 0; j < nn; j++) {
      const q = P[nb[j]], dx = p.x - q.x, dz = p.z - q.z, d2 = dx * dx + dz * dz;
      if (d2 >= APART * APART) continue;
      const d = Math.sqrt(d2);
      if (d < 1e-3) { mx += Math.cos(p.yaw) * APART * 0.5; mz -= Math.sin(p.yaw) * APART * 0.5; continue; }        // on the same spot: to one's right
      const k = ((APART - d) * 0.6) / d; mx += dx * k; mz += dz * k;
    }
    for (let o = 0; o < 2; o++) {
      const on = o ? w.lens.on : w.other.on, x = o ? w.lens.x : w.other.x, z = o ? w.lens.z : w.other.z, r = o ? FROM_LENS : FROM_HER;
      if (!on) continue;
      const dx = p.x - x, dz = p.z - z, d = Math.hypot(dx, dz);
      if (d >= r) continue;
      if (d < 1e-3) { mx += Math.cos(p.yaw) * r; mz -= Math.sin(p.yaw) * r; continue; }
      const k = (r - d) / d; mx += dx * k; mz += dz * k;
    }
    if (!mx && !mz) return;
    const m = Math.hypot(mx, mz); if (m > 0.25) { mx *= 0.25 / m; mz *= 0.25 / m; }
    // along the way it may go as it likes; across only within the free width
    const n = this.net, o = n.spot(p.e, clamp(n.nearest(p.e, p.x, p.z, p.s, 2.5), 0, n.len[p.e]), this.q), lat = (p.x - o.x) * -o.dz + (p.z - o.z) * o.dx;
    const along = mx * o.dx + mz * o.dz, across = mx * -o.dz + mz * o.dx, to = clamp(lat + across, Math.min(lat, -o.lo - 0.1), Math.max(lat, o.hi + 0.1)) - lat;
    p.x += o.dx * along - o.dz * to; p.z += o.dz * along + o.dx * to;
  }

  private move(p: Person, w: World): void {
    const n = this.net, l = this.looks[p.look];
    if (p.does === RESTS) {                                                    // at rest: the clip goes on, they look about (not lying)
      const c = l.rests[p.rclip]; p.stand += (this.dt * c.frames) / c.seconds; p.v = 0;
      if (this.steps < 3 && p.rclip !== LIE) this.look(p);
      return;
    }
    let tx = NaN, tz = NaN, want = p.pace, stop = false, passing = false;
    // held up beside her on the way to their friend: on alone (they meet again further on, or not)
    if (p.friend && w.other.on && p.held > 2 && Math.hypot(w.other.x - p.x, w.other.z - p.z) < 1.5) { p.friend = null; p.held = 0; }
    const f = p.friend;
    if (f && f.does !== STANDS && p.does !== STANDS) {
      // beside the friend where there is room, behind where there isn't
      const s = clamp(n.nearest(f.e, f.x, f.z, f.s, 4), 0, n.len[f.e]), o = n.spot(f.e, s, this.p), sx = Math.cos(f.yaw), sz = -Math.sin(f.yaw), lat = (f.x + sx * BESIDE * p.side - o.x) * -o.dz + (f.z + sz * BESIDE * p.side - o.z) * o.dx;
      if (lat < -o.lo - 0.15 || lat > o.hi + 0.15 || this.things.taken(f.e, s, f.dir, 0.4, 1.7, lat)) p.behind = this.time + 0.8;
      let room = this.time > p.behind;
      if (room && w.other.on && Math.hypot(f.x + sx * BESIDE * p.side - w.other.x, f.z + sz * BESIDE * p.side - w.other.z) < FROM_HER + 0.2) { p.behind = this.time + 0.8; room = false; }   // she stands there: behind the friend
      const k = room ? BESIDE * p.side : 0, b = room ? 0.05 : -0.85;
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
        const o2 = n.spot(p.e, p.s, this.q), at = (p.x - o2.x) * -o2.dz + (p.z - o2.z) * o2.dx, end = (tx - o2.x) * -o2.dz + (tz - o2.z) * o2.dx, to = at + (end - at) * Math.min(1, 1.1 / Math.hypot(tx - p.x, tz - p.z));
        const y = this.things.free(p.e, p.s, p.dir, 0.15, 1.7, to, o2.lo + 0.35, o2.hi + 0.35);
        if (y !== to) { const q = n.spot(p.e, clamp(p.s + 1.1 * p.dir, 0, n.len[p.e]), this.q); tx = q.x - q.dz * y; tz = q.z + q.dx * y; }
      }
      if (f.v < 0.15 && d < (p.v < 0.05 ? 0.25 : 0.1)) stop = true; else if (f.v < 0.15) { tx = p.x + X; tz = p.z + Z; want = Math.min(0.9, d * 1.6); }
      if (stop) p.face = f.yaw + near(Math.atan2(f.x - p.x, f.z - p.z) - f.yaw) * 0.6;
    } else if (p.does === STANDS) {
      const o = n.spot(p.e, p.waitAt, this.p); tx = o.x - o.dz * p.off; tz = o.z + o.dx * p.off;
      const d = Math.hypot(tx - p.x, tz - p.z);
      if (d < 0.2) stop = true; else want = Math.min(want, 0.3 + d);
      if (this.time > p.until) { p.does = WALKS; p.face = NaN; p.off = this.things.free(p.e, p.waitAt, 1, 0.3, 0.3, this.wish(p, o), o.lo, o.hi); }
    } else {
      // the place ahead: far enough on, across the ends of the edges, in steps of `inc` (longer for who steps seldom: their steps are longer too)
      const inc = this.steps > 2 ? 0.32 : this.steps === 2 ? 0.24 : 0.16;
      for (let g = 0; g < 14; g++) {
        const o = n.spot(p.e, clamp(p.s, 0, n.len[p.e]), this.p);
        tx = o.x - o.dz * p.off; tz = o.z + o.dx * p.off;
        if (Math.hypot(tx - p.x, tz - p.z) > 0.95 || p.does === WAITS) break;
        const end = p.dir > 0 ? n.len[p.e] - p.s : p.s;
        if (n.kind[p.e] !== SIDEWALK) {
          // on the way to the kerb: may one go over?
          const kerb = (p.dir > 0 ? n.shops[p.e] : n.desks[p.e]) / 10, done = p.dir > 0 ? p.s : n.len[p.e] - p.s, whole = n.len[p.e];
          if (done < kerb && done + inc > kerb - 0.35 && p.next !== -2) {
            if (!p.until) p.until = this.time;
            if (this.may(p, p.e, w, whole - kerb)) { p.next = -2; p.until = 0; this.told.crossings++; }
            else { this.queue(p); break; }
          }
        }
        if (end < inc) {
          const e = this.choose(p, w.hour), node = p.dir > 0 ? n.b[p.e] : n.a[p.e];
          if (e < 0) { p.dir = -p.dir; p.aim += Math.PI; p.off = this.wish(p, o); p.s += 0.15 * p.dir; continue; }
          p.e = e; p.dir = n.a[e] === node ? 1 : -1; p.s = p.dir > 0 ? 0 : n.len[e]; p.next = -1; p.until = 0; p.turns = 0;
          if (this.rnd() < 0.12) p.aim += (this.rnd() - 0.5) * 2.2;
          const q = n.spot(e, p.s, this.p); p.off = clamp(p.off, -q.lo, q.hi);
        } else p.s += inc * p.dir;
        // sideways to where one likes to walk, not into what stands ahead
        const q = n.spot(p.e, p.s, this.p), m = p.mate && q.lo + q.hi > BESIDE + 0.2 ? -p.mate.side * p.dir * BESIDE : 0;                 // whoever goes beside them wants room too
        const off = this.things.steer(p.e, p.s, p.dir, clamp(p.off, -q.lo - 0.35, q.hi + 0.35), clamp(this.wish(p, q), Math.min(q.hi, -q.lo - Math.min(0, m)), Math.max(-q.lo, q.hi - Math.max(0, m))), q.lo, q.hi);
        if (!Number.isNaN(off)) p.off = off;
        else if (n.kind[p.e] === SIDEWALK && this.time > p.behind) {
          // no way through: back, and nobody else goes there; whoever is shut in from both sides stays and waits until nobody looks
          this.shut[p.e] = 1; this.told.closed++; p.behind = this.time + 4;
          if (++p.turns > 1) {                                            // aside, by the wall where there is room
            p.does = STANDS; p.until = this.time + 90; p.waitAt = p.s = clamp(p.s - 1.2 * p.dir, 0, n.len[p.e]); p.face = p.yaw + (this.rnd() - 0.5);
            const r = n.spot(p.e, p.s, this.r); p.off = this.things.free(p.e, p.s, p.dir, 0.2, 0.2, this.wall(r), r.lo, r.hi); break;
          }
          p.dir = -p.dir; p.aim += Math.PI; p.s += 1.2 * p.dir;
        }
      }
      if (Number.isNaN(tx)) { tx = p.x; tz = p.z; }
      if (p.does === WALKS && w.other.on && this.round_(p, w)) { tx = this.outX; tz = this.outZ; passing = true; }
      if (p.does === WAITS) {
        const d = Math.hypot(tx - p.x, tz - p.z);
        if (d < (p.v < 0.05 ? 0.2 : 0.09)) stop = true; else want = Math.min(want, 0.25 + d);
        const kerb = (p.dir > 0 ? n.shops[p.e] : n.desks[p.e]) / 10;
        if (this.may(p, p.e, w, n.len[p.e] - kerb)) { p.does = WALKS; p.next = -2; p.until = 0; this.told.crossings++; }
        const o = n.spot(p.e, n.len[p.e] / 2, this.p); p.face = Math.atan2(o.dx * p.dir, o.dz * p.dir) + p.turned;
      } else if (n.light[p.e] >= 0 && n.kind[p.e] !== SIDEWALK) { const g = n.green(p.e, w.lights); if (g < 6) want *= 1.3; }
      if (n.kind[p.e] !== SIDEWALK && !stop) {
        const b = this.blocked(p, tx, tz, w);
        if (b === 1) { stop = true; p.face = p.yaw; } else if (b === 2) { tx = this.outX; tz = this.outZ; want = Math.min(want, 1.1); }
      }
    }
    // the others: step aside early, slow down late
    let X = tx - p.x, Z = tz - p.z;
    const d = Math.hypot(X, Z) || 1e-6;
    X /= d; Z /= d;
    this.push = 0; this.slow = 1; this.hx = 0; this.hz = 0; this.me = p; this.hs = Math.sin(p.yaw); this.hc = Math.cos(p.yaw); this.stopped = stop;
    // those in the nine cells round one (as the cells were at the frame's beginning; a collision of the cells' hash only brings somebody far), for apart() too
    const hs = this.hs, hc = this.hc, cx = Math.floor(p.x / CELL), cz = Math.floor(p.z / CELL), P = this.pool, first = this.cellFirst, next = this.cellNext, nb = this.nb, me = p.slot;
    let nn = 0;
    for (let b = -1; b <= 1; b++) {
      const hz = (cz + b) * 19349663;
      for (let a = -1; a <= 1; a++) for (let i = first[((cx + a) * 73856093 ^ hz) & (CELLS - 1)]; i >= 0; i = next[i]) if (i !== me && nn < 64) nb[nn++] = i;
    }
    this.nbN = nn;
    for (let j = 0; j < nn; j++) {
      const q = P[nb[j]], rx = q.x - p.x, rz = q.z - p.z;
      if (rx * rx + rz * rz > 16) continue;                                    // meet() takes nobody further than 4 m
      this.meet(q.x, q.z, Math.sin(q.yaw) * q.v, Math.cos(q.yaw) * q.v, 0.56, q.friend === p || p.friend === q);
    }
    const her = w.other;
    if (her.on) this.meet(her.x, her.z, her.vx, her.vz, passing ? 0.3 : 0.5, false);           // going round her (round_()), they slow only if still on her
    // she stands in a way too narrow to go round her (less than a body's room on either side): back after a while, as where things shut it
    if (her.on && p.held > 1.6 && this.time > p.behind && p.does === WALKS && !p.friend && (her.x - p.x) * this.hs + (her.z - p.z) * this.hc > 0 && Math.hypot(her.x - p.x, her.z - p.z) < 1.4) {
      const o = n.spot(p.e, clamp(n.nearest(p.e, her.x, her.z, p.s, 3), 0, n.len[p.e]), this.q), lat = (her.x - o.x) * -o.dz + (her.z - o.z) * o.dx;
      if (lat + o.lo + 0.1 < FROM_HER + 0.1 && o.hi + 0.1 - lat < FROM_HER + 0.1) { p.dir = -p.dir; p.aim += Math.PI; p.behind = this.time + 4; p.held = 0; this.told.turned++; }
    }
    // a car that comes right at one: away
    p.flee = Math.max(0, p.flee - this.dt);
    let fx = 0, fz = 0;
    for (let j = 0; j < this.fastN; j++) {
      const o = this.fast[j] * CAR, D = w.cars.data, rx = p.x - D[o], rz = p.z - D[o + 1];
      if (rx * rx + rz * rz > 900) continue;
      const vx = D[o + 2], vz = D[o + 3], v = Math.hypot(vx, vz);
      const ux = vx / v, uz = vz / v, ahead = rx * ux + rz * uz - D[o + 4], side = rx * uz - rz * ux;
      if (ahead < -1 || ahead > v * 1.15 || Math.abs(side) > 1.45) continue;
      const k = side >= 0 ? 1 : -1; fx = uz * k; fz = -ux * k; p.flee = 0.5;
    }
    let push = this.push, slow = this.slow, hx = this.hx, hz = this.hz;
    if (p.flee > 0 && (fx || fz)) { X = fx; Z = fz; want = FLEE; stop = false; push = 0; slow = 1; p.x += fx * 0.12; p.z += fz * 0.12; }
    if (push) {
      // aside within the free width; the right of one's way is -left
      const o = n.spot(p.e, clamp(n.nearest(p.e, p.x, p.z, p.s, 3), 0, n.len[p.e]), this.p), lat = (p.x - o.x) * -o.dz + (p.z - o.z) * o.dx, room = push * p.dir > 0 ? lat + o.lo : o.hi - lat;
      const k = clamp(push, -1, 1) * clamp(room / 0.35, 0, 1) * (this.things.taken(p.e, p.s - 0.8 * p.dir, p.dir, 0.2, 1.1, lat - 0.3 * Math.sign(push) * p.dir) ? 0.2 : 1);
      X += hc * k * 0.75; Z -= hs * k * 0.75;
      if (Math.abs(k) < Math.abs(push) * 0.4) slow = Math.min(slow, 0.75);
      const m = Math.hypot(X, Z) || 1; X /= m; Z /= m;
    }
    p.held = stop || p.v > 0.25 ? (p.held < 0 ? p.held + this.dt : 0) : p.held < 0 ? p.held + this.dt : p.held > 2.2 ? -1.6 : p.held + this.dt;
    // her they never squeeze past: only each other
    if (p.held < 0 && her.on) { const X = her.x - p.x, Z = her.z - p.z, a = X * this.hs + Z * this.hc; if (a > 0 && a < 1.2 && Math.abs(-X * this.hc + Z * this.hs) < 0.6) p.held = 0; }
    if (p.held < 0) {
      slow = Math.max(slow, 0.6);
      const o = n.spot(p.e, clamp(p.s, 0, n.len[p.e]), this.p);
      if (o.lo + o.hi < 0.5) { hx = 0.025 * hc; hz = -0.025 * hs; }            // no room to step aside: both turn a shoulder and pass
    }
    const goal = stop ? 0 : want * slow, a = goal > p.v ? 1.5 : p.flee > 0 ? 9 : 2.6;
    p.v = p.flee > 0 ? Math.max(p.v, Math.min(goal, p.v + 0.8)) : p.v + clamp(goal - p.v, -a * this.dt, a * this.dt);
    // turn: quickly on the spot, in a curve while walking
    const yaw = stop ? (Number.isNaN(p.face) ? p.yaw : p.face) : Math.atan2(X, Z), turn = near(yaw - p.yaw), rate = stop ? 1.8 : 3.4 + 1.5 * Math.abs(turn);
    const k = this.steps;                                                      // a step of two or three: as far as two or three of one go
    p.yaw += clamp(turn * (stop ? TURN_STILL[k] : TURN_WALK[k]), -rate * this.dt, rate * this.dt);
    if (!stop && Math.abs(turn) > 1.2) p.v = Math.min(p.v, 0.55);
    p.x += Math.sin(p.yaw) * p.v * this.dt + clamp(hx, -0.05, 0.05); p.z += Math.cos(p.yaw) * p.v * this.dt + clamp(hz, -0.05, 0.05);
    this.apart(p, w);
    // the ground
    const s = clamp(n.nearest(p.e, p.x, p.z, p.s, 2.5), 0, n.len[p.e]), o = n.spot(p.e, s, this.p);
    let lat = (p.x - o.x) * -o.dz + (p.z - o.z) * o.dx;
    if (!stop && Math.abs((p.x - o.x) * o.dx + (p.z - o.z) * o.dz) < 0.3) { const k = clamp(this.things.out(p.e, s, lat, p.off), -0.07, 0.07); if (k) { p.x -= o.dz * k; p.z += o.dx * k; lat += k; } }
    const y = o.y + o.tilt * clamp(lat, -o.lo - 0.5, o.hi + 0.5);
    p.lat = lat;
    p.y += clamp(y - p.y, -0.09 * k, 0.09 * k);
    // how steep their way is (they lean into it) and where they look: not for those far off (steps of three STEP or more), who are a few pixels high
    if (k < 3) {
      const tilt = o.tilt, ox = o.dx, oz = o.dz, s2 = clamp(s + 0.8 * p.dir, 0, n.len[p.e]), o2 = n.spot(p.e, s2, this.q), g = clamp((o2.y - o.y) / 0.8, -0.35, 0.35) * p.dir * (ox * Math.sin(p.yaw) + oz * Math.cos(p.yaw));
      p.grade += (g - p.grade) * GRADE[k];
      // the ground's slope as a whole: along the edge (rising to its end) and across it (o.tilt, rising to the left)
      const ds = s2 - s, along = Math.abs(ds) > 0.2 ? clamp((o2.y - o.y) / ds, -0.6, 0.6) : 0;
      p.gx += (along * ox - tilt * oz - p.gx) * GRADE[k]; p.gz += (along * oz + tilt * ox - p.gz) * GRADE[k];
    }
    // the clips: a stride of the walk as long as the legs and the speed have it (longer a little when faster than the walk was made for), standing by the clock
    const scale = p.tall / l.height, jog = p.jog && l.jog;
    if (jog) { const v0 = l.jogNatural * scale, stride = l.jogStride * scale * (0.6 + 0.4 * Math.min(1.3, p.v / v0)); p.walk += (p.v * this.dt * l.jog!.frames) / stride; }
    else { const v0 = l.natural * scale, stride = l.stride * scale * (0.72 + 0.28 * Math.min(1.5, p.v / v0)); p.walk += (p.v * this.dt * l.walk.frames) / stride; }
    const c = l.stands[p.clip], round = Math.floor(p.stand / c.frames); p.stand += (this.dt * c.frames) / c.seconds;
    // two who talk take turns: both clips begin and end alike
    if (l.talk && p.clip >= l.talk && Math.floor(p.stand / c.frames) !== round) p.clip = p.clip === l.talk ? l.talk + 1 : l.talk;
    p.mix += clamp(clamp((p.v - 0.08) / 0.5, 0, 1) - p.mix, -0.25 * k, 0.25 * k);
    if (p.mix > 0.98 && p.does === WALKS && this.rnd() < 0.02) p.clip = Math.floor(this.rnd() * (l.talk || l.stands.length));
    if (k < 3) this.look(p);
  }

  /** How far between its last two steps somebody is drawn now: 0 .. 1. */
  k(p: Person): number { return clamp((this.time - p.t1) / p.span, 0, 1); }
  /** the seconds of the step being made (move()), and how many of STEP that is */
  private dt = STEP; private steps = 1;
}
