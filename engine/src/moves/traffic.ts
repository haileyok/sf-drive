/**
 * Part traffic (engine/export/traffic.mjs): the cars that drive round the Columbus block, and the lit lenses of its signals.
 * The rules are the game's (src/world/traffic/sim.ts, signals.ts): lanes, gaps, signals with right on red, stop signs, who yields to whom, never into a full junction,
 * buses that halt at their stops. Cut down to some eighty cars by day (fewer at night) within 250 m of the block that come and go out of sight; most of them come up Columbus and Broadway
 * towards the eye, so that the crossing is seldom empty.
 *
 * Time: every car looks around and moves 15 times a second, a quarter of them at a time, so that every frame does about as much. What is drawn lies one such step behind
 * and glides between the last two: the body, the two front wheels (they steer), the rear wheels as one (rolling). The nearest cars within 70 m get a driver from a few places of their own.
 * Instance word of a body: paint 0-23 | dirt 24-27 | braking 28 | left blinker lit 29 | right blinker lit 30 | lamps on 31 (car_paint.wgsl, car_lamp.wgsl).
 */
import { road, MOST_CARS } from "../road.ts";   // with its ending, so that node (tools/drive_test.ts) finds it too
export interface Put { (slot: number, mesh: string, m: ArrayLike<number>, x?: number, tint?: number): void }
export interface Mover {
  slots: number;
  step(time: number, dt: number, eye: [number, number, number], put: Put): void;
  lights?(add: (l: { pos: number[]; dir: number[]; lumens: number; color: number[]; angle: [number, number] }) => void): void;
}

// ---------------------------------------------------------------- moves.json

interface BodyJ { key: string; kind: string; body: string; wheel: string; rear: string; whole?: string; driver: number[] | null; length: number; width: number; height: number; base: number; front: number; hubs: number[][]; radius: number; share: number; own: boolean }
interface PlanJ { id: string; cycle: number; offset: number; phases: { green: number; yellow: number; allred: number; approaches: string[] }[] }
interface LaneJ { name: string; street: string; ctl: string; group: string | null; left: string | null; stop: number; busy: number; turns: number[]; entry: boolean; halts: number[] | null }
interface TurnJ { from: number; to: number; way: string; skip: number; lead: number[] | null; trail: number[] | null; conflicts: number[] }
/** y: the ground every metre along it, [left, middle, right], world y; or yc: the same in cm, each the difference from the one a metre before on its side (export/traffic.mjs) */
interface PathJ { id: number; pts: number[]; speed: number; y?: number[]; yc?: number[]; bends?: number[]; lane?: LaneJ; turn?: TurnJ }
interface Data {
  bodies: BodyJ[]; paints: [number, number][]; plans: PlanJ[]; clear: number; start: number; paths: PathJ[]; cars?: number; night?: number; main?: string[]; drivers?: string[];
  carLenses: { plan: string; segs: [number, string | null][] }[];
  pedLenses: { group: string; walk: string | null; hand: string | null; flash: string | null; count: string | null }[];
}

// ---------------------------------------------------------------- the network

interface Group { plan: PlanJ; phases: number[] }
interface Lane { name: string; street: string; ctl: number; group: Group | null; left: Group | null; stop: number; busy: number; turns: Path[]; entry: boolean; halts: number[] | null }
interface Turn { from: Path; to: Path; way: number; skip: number; lead: number[] | null; trail: number[] | null; conflicts: Path[]; meets: Map<Path, number> | null }
interface Path { id: number; pts: Float64Array; cum: Float64Array; len: number; speed: number; lane: Lane | null; turn: Turn | null; bends: number[] | null; y: number[]; on: Car[]; held: Car[]; feeds: Path[] }
interface Spot { x: number; z: number; dx: number; dz: number }

const NONE = 0, STOP = 1, SIGNAL = 2;
const STRAIGHT = 0, RIGHT = 1, LEFT = 2, BACK = 3;
const GREEN = 0, YELLOW = 1, RED = 2;
const WAYS: Record<string, number> = { straight: STRAIGHT, right: RIGHT, left: LEFT, back: BACK }, WEIGHT = [4, 1.1, 0.8, 0.5];

/** Point and direction at distance s; before the start and past the end the line goes straight on (network.ts). */
function at(p: Path, s: number, out: Spot): void {
  const c = p.cum, n = c.length;
  let lo = 0, hi = n - 2;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (c[m] <= s) lo = m; else hi = m - 1; }
  const l = c[lo + 1] - c[lo] || 1e-6, t = (s - c[lo]) / l, x = p.pts[lo * 2], z = p.pts[lo * 2 + 1], ex = p.pts[lo * 2 + 2] - x, ez = p.pts[lo * 2 + 3] - z;
  out.x = x + ex * t; out.z = z + ez * t; out.dx = ex / l; out.dz = ez / l;
}
/** Metres to the right that a car keeps from its lane `k` metres before or behind a junction. */
function beside(o: number[] | null, k: number): number {
  if (!o || k >= o.length - 1) return 0;
  const i = Math.max(0, Math.floor(k)), t = Math.max(0, k - i);
  return o[i] * (1 - t) + o[i + 1] * t;
}
/** The ground under a path: k = 0 left, 1 middle, 2 right of it (0.78 m), metres along it. */
function yOn(p: Path, s: number, k: number): number {
  const y = p.y, n = y.length / 3 - 1, u = s < 0 ? 0 : s > n ? n : s, i = Math.floor(u), j = i < n ? i + 1 : n, a = y[i * 3 + k];
  return a + (y[j * 3 + k] - a) * (u - i);
}

// ---------------------------------------------------------------- cars

interface Body { mesh: string; wheel: string; rear: string; whole: string | null; driver: number[] | null; length: number; width: number; mid: number; base: number; share: number; radius: number; bus: boolean; hubs: number[][]; lamp: number[] }
interface Car {
  slot: number; live: boolean; id: number; body: Body; path: Path; s: number; v: number; a: number; length: number; base: number;
  next: Path | null; go: boolean; since: number; stood: number; stuck: number; prev: Path | null; tail: Path[]; tailLeft: number[];
  bold: number; side: number; still: number; x: number; z: number; heading: number; steer: number; hx: number; hz: number; brake: boolean; blink: number;
  halt: number; wait: number; over: number;
  /** its driver's place (-1: none); the frame in which it last went away */
  seat: number; gone: number;
  /** who drives it (a mesh of data.drivers) */
  who: string;
  /** paint and dirt; the hour after which its lamps burn; when its blinker flashes */
  word: number; dusk: number; beat: number;
  /** x, y, z, heading, pitch, roll, steer, spin: at the end of its last step (p1) and of the one before (p0) */
  p0: Float64Array; p1: Float64Array; t1: number; y: number; pitch: number; roll: number; pv: number;
  m: Float32Array[]; d2: number;
  /** it stood still over its last step; its matrices hold that place; they were made near (wheels that turn) */
  rest: boolean; drawn: boolean; near: boolean;
}

/** Longer than this is a bus, metres; it stands so many seconds at a stop, and moves over by so much for it. */
const BUS = 9, STAND = 9, OVER = 0.55;
const ACC = 1.7, DEC = 2.3, GAP = 2.1, HEAD = 1.25;
/** Cars come no nearer to the eye than this, and go beyond that; those that drive off go beyond GONE; seconds a car may stand in a jam nobody sees. */
const NEAR = 130, FAR = 250, GONE = 210, JAM = 90;
/** Nearer than this (squared metres) wheels turn and steer, each in a place of its own; beyond it a car is one mesh, its wheels in it (body.whole). */
const NEAR_WHEELS = 100 * 100;
/** Places for drivers, and how near a car must be to get one (squared metres). */
const DRIVERS = 24, SEATED = 70 * 70;
/** Spawning: the main streets weigh so much more than the rest. */
const MAIN = 4;
/** so many places the traffic may take (movers.ts) */
const ROOM = 450;
/** How often every car looks and moves, seconds. */
const TICK = 1 / 15;
const CELL = 32, ROW = 64;
/** Springs: how fast the body follows the road and the brakes, at one step. */
const K9 = 1 - Math.exp(-9 * TICK), K22 = 1 - Math.exp(-22 * TICK);
/** Head lamps: so many cars get lights of their own, two each. */
const LAMPS = 12, LAMP = { lumens: 1100, color: [1, 0.85, 0.74], angle: [14, 38] as [number, number] };
const ID = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]);

const pull = (v: number, g: number, vl: number, s0: number): number => { const s = (s0 + Math.max(0, v * HEAD + (v * (v - vl)) / (2 * Math.sqrt(ACC * DEC)))) / Math.max(0.2, g); return s * s; };
const clamp = (v: number, a: number): number => (v < -a ? -a : v > a ? a : v);

/** heights from cm steps (PathJ yc) */
function fromCm(c: number[]): number[] { const cm: number[] = [], y: number[] = []; for (let i = 0; i < c.length; i++) { const v = (i < 3 ? 0 : cm[i - 3]) + c[i]; cm.push(v); y.push(v / 100); } return y; }

export default function start(raw: unknown, clock: () => number): Mover {
  const data = raw as Data;
  // ---- signals
  const groups = new Map<string, Group>();
  for (const p of data.plans) p.phases.forEach((ph, i) => { for (const a of ph.approaches) { const g = groups.get(a); if (g) g.phases.push(i); else groups.set(a, { plan: p, phases: [i] }); } });
  let T = 0, left = 0;
  /** The colour of a group at T (signals.ts state()); `left`: seconds of green still to come. */
  const light = (g: Group | null): number => {
    left = 99;
    if (!g) return GREEN;
    const p = g.plan;
    let t = (((T + p.offset) % p.cycle) + p.cycle) % p.cycle;
    left = 0;
    for (let i = 0; i < p.phases.length; i++) {
      const ph = p.phases[i], len = ph.green + ph.yellow + ph.allred;
      if (t < len) {
        if (g.phases.indexOf(i) < 0) return RED;
        if (t < ph.green) { left = ph.green - t; return GREEN; }
        return t < ph.green + ph.yellow ? YELLOW : RED;
      }
      t -= len;
    }
    return RED;
  };

  // ---- paths
  const byId = new Map<number, Path>(), lanes: Path[] = [];
  for (const j of data.paths) {
    const pts = Float64Array.from(j.pts), cum = new Float64Array(pts.length / 2);
    for (let i = 1; i < cum.length; i++) cum[i] = cum[i - 1] + Math.hypot(pts[i * 2] - pts[i * 2 - 2], pts[i * 2 + 1] - pts[i * 2 - 1]);
    byId.set(j.id, { id: j.id, pts, cum, len: cum[cum.length - 1], speed: j.speed, lane: null, turn: null, bends: j.bends ?? null, y: j.y ?? fromCm(j.yc ?? [0, 0, 0]), on: [], held: [], feeds: [] });
  }
  const streets = new Map<string, number>();
  for (const j of data.paths) {
    const p = byId.get(j.id)!;
    if (j.lane) {
      const l = j.lane;
      p.lane = { name: l.name, street: l.street, ctl: l.ctl === 'signal' ? SIGNAL : l.ctl === 'stop' ? STOP : NONE, group: l.group ? groups.get(l.group) ?? null : null, left: l.left ? groups.get(l.left) ?? null : null, stop: l.stop, busy: l.busy, turns: l.turns.map((t) => byId.get(t)!), entry: l.entry, halts: l.halts };
      lanes.push(p);
      if (l.halts) streets.set(l.street, (streets.get(l.street) ?? 0) + l.halts.length);
    } else if (j.turn) {
      const t = j.turn;
      p.turn = { from: byId.get(t.from)!, to: byId.get(t.to)!, way: WAYS[t.way] ?? STRAIGHT, skip: t.skip, lead: t.lead, trail: t.trail, conflicts: [], meets: null };
    }
  }
  for (const j of data.paths) if (j.turn) { const p = byId.get(j.id)!; p.turn!.conflicts = j.turn.conflicts.map((c) => byId.get(c)!); p.turn!.to.feeds.push(p); }
  /** Streets that buses run on: two stops or more of theirs lie within reach. */
  const routes = new Set([...streets].filter(([, n]) => n >= 2).map(([k]) => k));
  const isRoute = (p: Path): boolean => routes.has(p.lane!.street);
  /** Where new cars come from: lanes by length and how busy they are, Columbus and Broadway (data.main) several times over; entries at the edges by how busy alone. */
  const main = new Set(data.main ?? ['Columbus Avenue', 'Broadway']);
  const weigh = (list: Path[], w: (p: Path) => number): { list: Path[]; cum: Float64Array } => {
    const cum = new Float64Array(list.length);
    let sum = 0;
    list.forEach((p, i) => { sum += p.lane!.busy > 0 && p.len >= 14 ? w(p) * (main.has(p.lane!.street) ? MAIN : 1) : 0; cum[i] = sum; });
    return { list, cum };
  };
  const anywhere = weigh(lanes, (p) => p.len * (0.3 + p.lane!.busy)), edges = weigh(lanes.filter((p) => p.lane!.entry), (p) => 0.3 + p.lane!.busy);
  const pick = (w: { list: Path[]; cum: Float64Array }): Path => {
    const x = rnd() * w.cum[w.cum.length - 1];
    let lo = 0, hi = w.cum.length - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; if (w.cum[m] <= x) lo = m + 1; else hi = m; }
    return w.list[lo];
  };

  // ---- bodies and their looks
  const people = data.drivers?.length ? data.drivers : ['driver'];
  const bodies: Body[] = data.bodies.map((b) => ({ mesh: b.body, wheel: b.wheel, rear: b.rear, whole: b.whole ?? null, driver: b.driver, length: b.length, width: b.width ?? 1.8, mid: b.front - b.length / 2, base: b.base, share: b.share, radius: b.radius, bus: b.length > BUS, hubs: b.hubs,
    lamp: [b.width / 2 - 0.36, Math.min(0.75, b.height * 0.45), b.front - 0.12] }));
  let paintSum = 0;
  for (const [, w] of data.paints) paintSum += w;

  let seed = 7;
  const rnd = (): number => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };

  // ---- the cars: one place in the pool each, for as long as they live
  // all that moves in the city shares 512 places: the coupe and the people on foot need some too
  const N = Math.min(data.cars ?? 48, Math.floor((ROOM - DRIVERS - data.carLenses.length - data.pedLenses.length) / 4)), pool: Car[] = [];
  for (let i = 0; i < N; i++) pool.push({
    slot: i, live: false, id: 0, body: bodies[0], path: lanes[0], s: 0, v: 0, a: 0, length: 4, base: 2.6, next: null, go: false, since: 0, stood: 0, stuck: 0, prev: null, tail: [], tailLeft: [],
    bold: 1, side: 0, still: 0, x: 0, z: 0, heading: 0, steer: 0, hx: 0, hz: 1, brake: false, blink: 0, halt: 0, wait: 0, over: 0, seat: -1, gone: -1, who: 'driver', word: 0, dusk: 18, beat: 0,
    p0: new Float64Array(8), p1: new Float64Array(8), t1: 0, y: 0, pitch: 0, roll: 0, pv: 0, m: [new Float32Array(12), new Float32Array(12), new Float32Array(12), new Float32Array(12), new Float32Array(12)], d2: 0,
    rest: false, drawn: false, near: false,
  });
  let count = 0, live = 0, buses = 0, now = 0, frame = 0;
  /** As many cars as the hour wants: all of them by day, data.night of them from midnight to five, and between the two in the hours before and after. */
  const NIGHT = Math.min(N, data.night ?? Math.round(N * 0.4));
  const crowd = (h: number): number => {
    const k = h >= 7 && h <= 22 ? 1 : h > 22 ? 1 - (h - 22) / 2 : h < 5 ? 0 : (h - 5) / 2;
    return Math.round(NIGHT + (N - NIGHT) * k);
  };
  let want = crowd(clock());
  const first = new Int16Array(ROW * ROW), after = new Int16Array(N);
  const q: Spot = { x: 0, z: 0, dx: 0, dz: 0 }, f: Spot = { x: 0, z: 0, dx: 0, dz: 0 }, r: Spot = { x: 0, z: 0, dx: 0, dz: 0 }, o: Spot = { x: 0, z: 0, dx: 0, dz: 0 };

  const out = (list: Car[], c: Car): void => { const i = list.indexOf(c); if (i >= 0) list.splice(i, 1); };
  const drop = (c: Car): void => {
    out(c.path.on, c);
    if (c.next) { out(c.next.on, c); out(c.next.held, c); }
    out(c.path.held, c);
    for (const p of c.tail) out(p.held, c);
    c.tail.length = 0; c.tailLeft.length = 0;
    if (c.body.bus) buses--;
    c.live = false; live--; c.gone = frame;
  };
  const hold = (p: Path, c: Car): void => { if (p.held.indexOf(c) < 0) p.held.push(c); };

  /** Which body drives next: most are ordinary cars, a few vans and cabs; a bus only where its line runs, and three at most. */
  const draw = (lane: Path): Body => {
    const line = isRoute(lane) && buses < 3 ? 0.6 : 0;
    let sum = 0;
    for (const b of bodies) sum += b.bus ? line : b.share;
    let x = rnd() * sum;
    for (const b of bodies) if ((x -= b.bus ? line : b.share) < 0) return b;
    return bodies[0];
  };
  const paint = (): number => {
    let x = rnd() * paintSum;
    for (const [c, w] of data.paints) if ((x -= w) < 0) return c;
    return 0xeceae5;
  };
  /** The stops of the lane a bus is on; null for everybody else. */
  const stops = (c: Car): number[] | null => (c.body.bus && c.path.lane ? c.path.lane.halts : null);

  const choose = (c: Car): void => {
    const t = c.path.lane!.turns;
    let sum = 0;
    for (const p of t) sum += WEIGHT[p.turn!.way] * (0.4 + p.turn!.to.lane!.busy) * (c.body.bus && !isRoute(p.turn!.to) ? 0.02 : 1);
    let x = rnd() * sum;
    c.next = t.length ? t[t.length - 1] : null;
    for (const p of t) if ((x -= WEIGHT[p.turn!.way] * (0.4 + p.turn!.to.lane!.busy) * (c.body.bus && !isRoute(p.turn!.to) ? 0.02 : 1)) <= 0) { c.next = p; break; }
    c.go = false; c.stood = 0; c.since = 0; c.stuck = 0;
  };

  const add = (c: Car, lane: Path, s: number, body: Body): void => {
    c.live = true; live++; c.id = count++; c.body = body; c.path = lane; c.s = s; c.v = lane.speed * 0.6; c.a = 0; c.length = body.length; c.base = body.base;
    c.next = null; c.go = false; c.since = 0; c.stood = 0; c.stuck = 0; c.prev = null; c.tail.length = 0; c.tailLeft.length = 0;
    c.bold = 0.82 + 0.3 * rnd(); c.side = (rnd() - 0.5) * 0.35; c.still = now; c.halt = 0; c.wait = 0; c.over = 0; c.brake = false; c.blink = 0; c.rest = false; c.drawn = false;
    const dirt = Math.min(15, Math.floor(rnd() * rnd() * 14 + 1));
    c.word = ((paint() & 0xffffff) | 1 | (dirt << 24)) >>> 0; c.dusk = 0.7 * rnd(); c.beat = rnd();
    c.who = people[Math.floor(rnd() * people.length)];
    if (body.bus) buses++;
    const calls = stops(c);
    while (calls && c.halt < calls.length && calls[c.halt] < s + c.length / 2) c.halt++;
    choose(c);
    const l = lane.on;
    l.push(c); l.sort((a, b) => b.s - a.s);
    place(c);
    pose(c, true);
    c.p0.set(c.p1); c.t1 = now;
  };

  // ---- may a car drive into the junction now (sim.ts may())
  let full = false, heldUp = false;
  /** Car `k` on `o` is out of the way of `t`: its rear is past the last point where `o` comes within 2.3 m of `t` (two ways that run close for a while, as on a narrow street, are both). */
  const past = (k: Car, o: Path, t: Path): boolean => {
    if (o.turn!.to === t.turn!.to) return false;
    const known = (o.turn!.meets ??= new Map<Path, number>());
    let meet = known.get(t);
    if (meet === undefined) {
      meet = 0;
      const P = t.pts;
      for (let s = 0; s <= o.len + 0.5; s += 0.5) {
        at(o, Math.min(s, o.len), q);
        for (let i = 0; i + 3 < P.length; i += 2) {
          const ax = P[i], az = P[i + 1], ex = P[i + 2] - ax, ez = P[i + 3] - az, l = ex * ex + ez * ez, u = l > 0 ? Math.max(0, Math.min(1, ((q.x - ax) * ex + (q.z - az) * ez) / l)) : 0;
          if ((q.x - ax - ex * u) ** 2 + (q.z - az - ez * u) ** 2 < 5.3) { meet = Math.min(s, o.len); break; }
        }
      }
      known.set(t, meet);
    }
    return k.s - k.length / 2 > meet + 1;
  };
  const may = (c: Car, line: number): boolean => {
    const lane = c.path.lane!, t = c.next!, turn = t.turn!, d = line - c.s - c.length / 2;
    const ahead = turn.to.on, last = ahead.length ? ahead[ahead.length - 1] : null;
    // into the junction only with room in the lane beyond for the whole body, after those on their way into it from whichever side, and counting as if all there stood
    // at its stop line (nobody blocks the junction); into an empty one that nobody else is driving into always
    let coming = 0, packed = 0;
    for (const u of turn.to.feeds) coming += u.held.length;
    for (const k of ahead) packed += k.length + GAP;
    const room = Math.min(last ? last.s - last.length / 2 : 1e9, turn.to.lane!.stop - packed);
    full = (!!last || coming > 0) && room < c.length + GAP + 0.4 + coming * 6.5;
    heldUp = false;
    if (full) return false;
    let yields = false, own = GREEN;
    if (lane.ctl === SIGNAL) {
      own = light(lane.group);
      const arrow = turn.way === LEFT && lane.left ? light(lane.left) : RED;
      if (arrow === GREEN) own = GREEN;
      else if (turn.way === LEFT) yields = true;
      if (own === RED) {
        if (turn.way !== RIGHT || c.stood < 1.4) return false;          // right on red, after a stop
        yields = true;
      } else if (own === YELLOW && d > (c.v * c.v) / (2 * 3.2)) return false;
    } else if (lane.ctl === STOP) {
      if (c.stood < 0.7 + 0.5 * c.bold) return false;
      yields = true;
    } else if (turn.way === LEFT || turn.way === BACK) yields = true;
    for (const o2 of turn.conflicts) {
      for (const k of o2.held) if (!(k.path === o2 && past(k, o2, t))) { heldUp = true; return false; }
      const from = o2.turn!.from, other = from.lane!, waiting = from.on[0];
      if (!waiting || waiting.next !== o2 || waiting === c) continue;
      const far = other.stop - waiting.s - waiting.length / 2, soon = far / Math.max(3, waiting.v);
      if (lane.ctl === STOP && other.ctl === STOP) {
        if (waiting.stood > 0 && waiting.since < c.since) return false;   // whoever came first goes first
      } else if (other.ctl === SIGNAL) {
        if (yields && light(other.group) === GREEN && soon < 4.2 && !(o2.turn!.way === LEFT && waiting.v < 1)) return false;
      } else if (other.ctl === NONE && lane.ctl !== SIGNAL) {
        if ((yields || (waiting.since && waiting.since < c.since)) && soon < 4.2 && !(lane.ctl === NONE && waiting.v < 0.5 && waiting.id > c.id)) return false;
      }
    }
    return true;
  };

  // ---- looking around (sim.ts think(), without people and bicycles)
  let gap = 0, lead = 0;
  /** Car `c` follows `o` too, if that one is ahead of it on a way that runs into its own. */
  const follow = (c: Car, o2: Car): void => {
    const dx = o2.x - c.x, dz = o2.z - c.z;
    if (dx * dx + dz * dz > 400) return;
    const hx = c.hx, hz = c.hz, fw = dx * hx + dz * hz, ox = o2.hx, oz = o2.hz, w = ox * hx + oz * hz;
    if (fw <= 1 || w < 0.6) return;
    const back = -(dx * ox + dz * oz);
    if (back > 0 && (back > fw || (back === fw && o2.id > c.id))) return;
    const p = c.path, rear = o2.length / 2 - 0.4, tx = o2.x - ox * rear, tz = o2.z - oz * rear, u = c.s + Math.max(0, (tx - c.x) * hx + (tz - c.z) * hz);
    if (u > p.len && !p.turn && !c.next) return;
    spot(c, u, q);                                                    // where it will drive, moved aside as it will be before and after a junction
    if ((tx - q.x) ** 2 + (tz - q.z) ** 2 > 2.7) return;
    const g = u - c.s - c.length / 2 - 0.4;
    if (g < gap && g > -1.5) { gap = Math.max(0.3, g); lead = Math.max(0, o2.v * w); }
  };
  /**
   * The coupe one drives (road.ts) in the way: somewhere on this car's way ahead (its path, then the next), as it stands now or as it will be in a second,
   * within a reach that grows with speed. Followed like a car ahead at its speed along this one's heading: behind it a car brakes, before a coupe that
   * crosses it stops, and at a junction it waits until the coupe is through.
   */
  const guest = (c: Car, me: typeof road.me): void => {
    const dx = me.x - c.x, dz = me.z - c.z;
    if (dx * dx + dz * dz > 50 * 50) return;
    const reach = 6 + c.v * 2.4, w = c.body.width / 2 + 0.5, p = c.path, n = p.turn ? p.turn.to : c.next;
    for (let u = 0; u <= reach; u += 1.25) {
      const s = c.s + c.length / 2 + u;
      if (s <= p.len) at(p, s, q); else if (n) at(n, Math.min(n.len, s - p.len), q); else return;
      for (let k = 0; k < 2; k++) {
        const mx = me.x + me.vx * k, mz = me.z + me.vz * k, ex = q.x - mx, ez = q.z - mz;
        const al = ex * me.hx + ez * me.hz, ac = ex * me.hz - ez * me.hx;
        if (Math.abs(al) > me.hl + w || Math.abs(ac) > me.hw + w) continue;
        const g = Math.max(0.3, u - 0.6), along = me.vx * c.hx + me.vz * c.hz;
        if (g < gap) { gap = g; lead = k === 0 && along > 0 ? along : 0; }
        return;
      }
    }
  };
  const beyond = (c: Car, rest: number): void => {
    const t = c.next!, a = t.on;
    if (a.length) { const k = a[a.length - 1], g = rest + k.s - k.length / 2 - c.length / 2; if (g < gap) { gap = g; lead = k.v; } return; }
    const b = t.turn!.to.on;
    if (b.length) { const k = b[b.length - 1], g = rest + t.len + k.s - k.length / 2 - c.length / 2; if (g < gap) { gap = g; lead = k.v; } }
  };
  const think = (c: Car, dt: number): void => {
    const p = c.path;
    let want = p.speed * (p.lane ? c.bold : 1);
    gap = 1e9; lead = 0;
    const row = p.on, i = row.indexOf(c);
    if (i > 0) { gap = row[i - 1].s - row[i - 1].length / 2 - c.s - c.length / 2; lead = row[i - 1].v; }
    let stop = 1e9, halt = 1e9;
    const calls = stops(c);
    if (calls && c.halt < calls.length) {
      halt = calls[c.halt] - c.s - c.length / 2;
      if (c.v < 0.25 && halt < 1.6) { if (!c.wait) c.wait = STAND * (0.7 + 1.1 * rnd()); if ((c.wait -= dt) <= 0) { c.wait = 0; c.halt++; halt = 1e9; } }
      else if (halt < -2) { c.halt++; c.wait = 0; halt = 1e9; }
    }
    c.over += ((halt < 16 ? OVER : 0) - c.over) * Math.min(1, dt * Math.min(1.2, c.v * 0.35));
    if (p.lane) {
      const lane = p.lane, d = lane.stop - c.s - c.length / 2, bends = p.bends;
      if (bends) for (let k = 0; k < bends.length; k += 3) if (c.s < bends[k + 1] + 1 && bends[k] - c.s < 60) want = Math.min(want, Math.sqrt(bends[k + 2] * bends[k + 2] + 2 * 1.6 * Math.max(0, bends[k] - c.s)));
      if (i === 0 && c.next) {
        if (!c.go) {
          if (d < 40 && !c.since) c.since = now;
          c.stood = c.v < 0.25 && d < 2.6 ? c.stood + dt : c.stood;
          const reach = (c.v * c.v) / (2 * DEC) + 7;
          if (d < reach && halt > 1e8 && may(c, lane.stop)) { c.go = true; hold(c.next, c); }
          else if (d < reach && (full || heldUp) && c.v < 0.2 && (c.stuck += dt) > 14 && lane.turns.length > 1) { choose(c); c.stuck = 6; }   // jammed that way: another one
          if (!c.go) stop = Math.max(0.01, d);
        }
        const v = c.next.speed;
        want = Math.min(want, Math.sqrt(v * v + 2 * 1.6 * Math.max(0, p.len - c.s)));
        if (c.go) beyond(c, p.len - c.s);
      } else if (!c.next) want = Math.min(want, 0.5 + Math.sqrt(2 * 1.6 * Math.max(0, p.len - c.s)));
    } else {
      const to = p.turn!.to.on, last = to.length ? to[to.length - 1] : null;
      if (last) { const g = p.len - c.s + last.s - last.length / 2 - c.length / 2; if (g < gap) { gap = g; lead = last.v; } }
      for (const o2 of p.turn!.from.lane!.turns) {                         // the car in front may just have turned another way
        if (o2 === p || !o2.on.length) continue;
        const k = o2.on[o2.on.length - 1];
        if (k.s >= c.s && k.s - k.length / 2 < 5 && k.s - c.s < 12) { const g = k.s - k.length / 2 - c.s - c.length / 2; if (g < gap) { gap = Math.max(0.3, g); lead = k.v; } }
      }
    }
    // whoever is ahead on the own way is followed, whatever lane it is on
    const i0 = Math.floor((c.x - 20) / CELL), i1 = Math.floor((c.x + 20) / CELL), k0 = Math.floor((c.z - 20) / CELL), k1 = Math.floor((c.z + 20) / CELL);
    for (let k = k0; k <= k1; k++) for (let j = i0; j <= i1; j++) for (let n = first[(k & (ROW - 1)) * ROW + (j & (ROW - 1))]; n >= 0; n = after[n]) { const o2 = pool[n]; if (o2 !== c && o2.path !== p) follow(c, o2); }
    if (road.me.on) guest(c, road.me);
    if (road.her.on) guest(c, road.her);
    for (let k = 0; k < road.feet.n; k++) guest(c, road.feet.list[k]);
    const free = 1 - (c.v / Math.max(0.5, want)) ** 4;
    let a = ACC * (free - (gap < 1e8 ? pull(c.v, gap, lead, GAP) : 0));
    if (halt < 1e8) stop = Math.min(stop, Math.max(0.01, halt));
    if (stop < 1e8) a = Math.min(a, ACC * (free - pull(c.v, stop + 0.9, 0, 1.0)));
    c.a += (Math.max(-7, Math.min(ACC, a)) - c.a) * Math.min(1, dt * 8);
  };

  // ---- moving on (sim.ts move())
  const move = (c: Car, dt: number): void => {
    const v = Math.max(0, c.v + c.a * dt), ds = ((c.v + v) / 2) * dt;
    c.s += ds;
    for (let i = c.tail.length - 1; i >= 0; i--) if ((c.tailLeft[i] -= ds) <= 0) { out(c.tail[i].held, c); c.tail.splice(i, 1); c.tailLeft.splice(i, 1); }
    c.brake = c.a < -0.5 || (v < 0.3 && c.v < 0.3);
    c.v = v;
    while (c.s > c.path.len) {
      const p = c.path;
      let to: Path;
      if (p.lane) {
        if (!c.next) { drop(c); return; }                                  // out at the edge
        if (!c.go) { c.s = p.len; c.v = 0; break; }
        to = c.next;
      } else to = p.turn!.to;
      out(p.on, c);
      if (p.turn) { c.tail.push(p); c.tailLeft.push(c.length / 2); }       // the junction is free again once the tail is out
      c.s -= p.len - (p.turn ? p.turn.skip : 0); c.prev = p; c.path = to;
      const n = to.on; n.push(c);
      for (let i = n.length - 1; i > 0 && n[i].s > n[i - 1].s; i--) { const t = n[i]; n[i] = n[i - 1]; n[i - 1] = t; }
      if (to.lane) { choose(c); c.halt = 0; c.wait = 0; }
    }
  };

  // ---- where it is (sim.ts spot(), place())
  const aside = (p: Path, s: number, off: number[] | null, k: number, out: Spot): void => { at(p, s, out); const by = beside(off, k); out.x += out.dz * by; out.z -= out.dx * by; };
  const spot = (c: Car, s: number, out: Spot): void => {
    const p = c.path, n = p.turn ? p : c.next, l = p.turn ? p : c.prev;
    let w = p.turn ? s : s - p.len;
    if (n && w > 0 && (n !== p || w > n.len)) {
      if (n !== p && w <= n.len) return at(n, w, out);
      w += n.turn!.skip - n.len;
      return aside(n.turn!.to, w, n.turn!.trail, w, out);
    }
    const t = l ? l.turn : null;
    if (t) {
      w = p.turn ? s : s + l!.len - t.skip;
      if (w < 0) return aside(t.from, t.from.len + w, t.lead, -w, out);
      if (p.turn || w < l!.len) return at(l!, w, out);
      if (t.trail && s < t.trail.length) return aside(p, s, t.trail, s, out);
    }
    if (n && n.turn!.lead && p.len - s < 16) return aside(p, s, n.turn!.lead, p.len - s, out);
    at(p, s, out);
  };
  const place = (c: Car): void => {
    const h = c.base / 2;
    spot(c, c.s + h, f);
    spot(c, c.s - h, r);
    const dx = f.x - r.x, dz = f.z - r.z, l = Math.hypot(dx, dz) || 1, turn = Math.atan2(f.dx * dz - f.dz * dx, f.dx * dx + f.dz * dz), side = c.side + c.over;
    c.x = (f.x + r.x) / 2 + (dz / l) * side; c.z = (f.z + r.z) / 2 - (dx / l) * side;
    c.heading = Math.atan2(dx, dz); c.hx = dx / l; c.hz = dz / l;
    c.steer = -turn;
    const t = c.path.turn ?? (c.next ? c.next.turn : null), way = t ? t.way : STRAIGHT;
    c.blink = way === LEFT || way === BACK ? -1 : way === RIGHT ? 1 : 0;
    if (c.path.lane && c.path.len - c.s > 45) c.blink = 0;
    if (c.over > 0.12) c.blink = c.wait > 1.5 || (c.v > 0.3 && c.a < 0) ? 1 : -1;   // to the kerb, and out again
  };

  /** The ground under the car `s` metres along its path, on its way before or after. */
  const ground = (c: Car, s: number, k: number): number => {
    const p = c.path;
    if (s > p.len) { const n = p.turn ? p.turn.to : c.next; if (n) return yOn(n, s - p.len + (p.turn ? p.turn.skip : 0), k); }
    else if (s < 0 && c.prev) return yOn(c.prev, c.prev.len + s, k);
    return yOn(p, s, k);
  };
  /** Stands on its four wheels; springs even out the road, the nose dips when braking, the body leans out of a bend (traffic.ts pose()). */
  const pose = (c: Car, born: boolean): void => {
    const b = c.base / 2, fl = ground(c, c.s + b, 0), fr = ground(c, c.s + b, 2), rl = ground(c, c.s - b, 0), rr = ground(c, c.s - b, 2);
    const a = born ? 0 : Math.max(-6, Math.min(3, (c.v - c.pv) / TICK));
    c.pv = c.v;
    const slope = clamp(Math.atan2((fl + fr - rl - rr) / 2, c.base), 0.42), lean = clamp(Math.atan2((fl + rl - fr - rr) / 2, 1.56), 0.26), sideways = (c.v * c.v * Math.tan(c.steer)) / c.base;
    const pitch = -slope - 0.0065 * a, roll = -lean + 0.006 * clamp(sideways, 6), mean = (fl + fr + rl + rr) / 4;
    if (born) { c.pitch = pitch; c.roll = roll; c.y = mean; }
    c.pitch += (pitch - c.pitch) * K9; c.roll += (roll - c.roll) * K9; c.y += (mean - c.y) * K22;
    const P = c.p1, P0 = c.p0;
    P0.set(P);
    let spin = P[7] + (c.v * TICK) / c.body.radius;
    if (spin > 62.83) { spin -= 62.83; P0[7] -= 62.83; }
    P[0] = c.x; P[1] = c.y; P[2] = c.z; P[3] = c.heading; P[4] = c.pitch; P[5] = c.roll; P[6] = clamp(c.steer, 0.6); P[7] = born ? 0 : spin;
    if (born) P0.set(P);
    const rest = Math.abs(P[0] - P0[0]) + Math.abs(P[1] - P0[1]) + Math.abs(P[2] - P0[2]) + Math.abs(P[3] - P0[3]) + Math.abs(P[4] - P0[4]) + Math.abs(P[5] - P0[5]) + Math.abs(P[6] - P0[6]) + Math.abs(P[7] - P0[7]) < 1e-6;
    if (!rest || !c.rest) c.drawn = false;
    c.rest = rest;
  };

  // ---- coming and going
  const sort = (): void => {
    first.fill(-1);
    for (let i = 0; i < N; i++) { const c = pool[i]; if (!c.live) continue; const k = (Math.floor(c.z / CELL) & (ROW - 1)) * ROW + (Math.floor(c.x / CELL) & (ROW - 1)); after[i] = first[k]; first[k] = i; }
  };
  /** Somewhere on a lane, `near` to `far` metres from the eye (anywhere when far < 0), with room: the car is added there. */
  const tryAdd = (ex: number, ez: number, near: number, far: number, entry: boolean): boolean => {
    let c: Car | null = null;
    for (const k of pool) if (!k.live && k.gone !== frame) { c = k; break; }      // a place given up this frame stays empty for it (the picture's memory)
    if (!c) return false;
    const lane = pick(entry ? edges : anywhere);
    const s = entry ? Math.min(6, lane.len / 2) : 5 + rnd() * (lane.len - 10);
    at(lane, s, o);
    const d = Math.hypot(o.x - ex, o.z - ez);
    if (far > 0 && (d < near || d > far)) return false;
    if (far > 0 && (ex - o.x) * o.dx + (ez - o.z) * o.dz < 0.2 * d && rnd() < 0.7) return false;   // mostly cars that come this way
    for (const k of lane.on) if (Math.abs(k.s - s) < 13) return false;
    if (road.me.on && (o.x - road.me.x) ** 2 + (o.z - road.me.z) ** 2 < 10 * 10) return false;   // not on top of the coupe
    add(c, lane, s, draw(lane));
    return true;
  };
  const populate = (ex: number, ez: number): void => {
    for (const c of pool) {
      if (!c.live) continue;
      if (c.v >= 0.3) c.still = now;
      const d = Math.hypot(c.x - ex, c.z - ez);
      const off = (c.x - ex) * c.hx + (c.z - ez) * c.hz;
      if (d > FAR + 40 || (d > GONE && off > 0.3 * d) || (now - c.still > JAM && d > NEAR + 20)) drop(c);   // gone away, or part of a jam nobody sees
      else if (live > want && d > NEAR + 20 && off > 0) drop(c);                // fewer at night: those driving off
    }
    for (let tries = live < want * 0.8 ? 24 : 6; tries > 0 && live < want; tries--) tryAdd(ex, ez, NEAR, FAR, (tries & 1) === 0);
  };

  // ---- one step of a quarter of the cars
  const quarter = (k: number, ex: number, ez: number): void => {
    if (k === 0) populate(ex, ez);
    sort();
    for (let i = k; i < N; i += 4) {
      const c = pool[i];
      if (!c.live) continue;
      think(c, TICK);
      move(c, TICK);
      if (!c.live) continue;
      place(c);
      pose(c, false);
      c.t1 = now;
    }
  };

  // the first cars stand anywhere, and drive for a while before anybody looks; at time 0 the signals show what they show at `start` (as part props drew them)
  const skew = 12, at0 = data.start - skew;
  T = at0;
  for (let tries = N * 8; tries > 0 && live < want; tries--) tryAdd(0, 0, 0, -1, false);
  let next = 0, k = 0;
  while (now < skew) { now += TICK / 4; T = at0 + now; quarter(k, 0, 0); k = (k + 1) & 3; }
  next = now;

  // ---- lenses
  const carL = data.carLenses.map((l) => ({ plan: data.plans.find((p) => p.id === l.plan)!, segs: l.segs }));
  const pedL = data.pedLenses.map((l) => ({ ...l, g: groups.get(l.group) ?? null }));
  const slots = N * 4 + DRIVERS + carL.length + pedL.length;
  /** who sits in which driver's place */
  const seats: (Car | null)[] = new Array(DRIVERS).fill(null), freed = new Int32Array(DRIVERS).fill(-1);
  let lamps = false, hour = 12, lastHour = -1;
  const beams = Array.from({ length: LAMPS * 2 }, () => ({ pos: [0, 0, 0], dir: [0, 0, 1], lumens: LAMP.lumens, color: LAMP.color, angle: LAMP.angle })), best: Car[] = [];

  return {
    slots,
    step(time: number, _dt: number, eye: [number, number, number], put: Put) {
      const t = time + skew, ex = eye[0], ez = eye[2];
      frame++;
      if (t - next > 1) next = t;                                         // after a long pause no catching up
      while (next <= t) { next += TICK / 4; now = next; T = at0 + now; quarter(k, ex, ez); k = (k + 1) & 3; }
      now = t; T = at0 + t;
      if (Math.abs(time - lastHour) > 1) { hour = clock(); lastHour = time; lamps = hour > 16.9 || hour < 7.2; want = crowd(hour); }
      // cars: one step behind, between their last two
      const R = t - TICK, flash = (time * 1.6) % 1;
      let shown = 0;
      for (let i = 0; i < N; i++) {
        const c = pool[i];
        if (!c.live) continue;
        const P0 = c.p0, P1 = c.p1, b = c.body, slot = i * 4, M = c.m[0];
        // a car that stood still over its last step keeps the matrices it has, unless it came near or went far meanwhile
        const still = c.rest && c.drawn;
        if (still) c.d2 = (P1[0] - ex) * (P1[0] - ex) + (P1[2] - ez) * (P1[2] - ez);
        if (!still || c.near !== c.d2 < NEAR_WHEELS) {
          const A = still ? 1 : Math.max(0, Math.min(1, (R - c.t1) / TICK + 1));
          let dh = P1[3] - P0[3];
          if (dh > Math.PI) dh -= 2 * Math.PI; else if (dh < -Math.PI) dh += 2 * Math.PI;
          const x = P0[0] + (P1[0] - P0[0]) * A, y = P0[1] + (P1[1] - P0[1]) * A, z = P0[2] + (P1[2] - P0[2]) * A, h = P0[3] + dh * A, pi = P0[4] + (P1[4] - P0[4]) * A, ro = P0[5] + (P1[5] - P0[5]) * A;
          c.d2 = (x - ex) * (x - ex) + (z - ez) * (z - ez);
          const sh = Math.sin(h), ch = Math.cos(h), sp = Math.sin(pi), cp = Math.cos(pi), sr = Math.sin(ro), cr = Math.cos(ro);
          const X0 = cr * ch + sr * sp * sh, X1 = sr * cp, X2 = -cr * sh + sr * sp * ch, Y0 = -sr * ch + cr * sp * sh, Y1 = cr * cp, Y2 = sr * sh + cr * sp * ch, Z0 = cp * sh, Z1 = -sp, Z2 = cp * ch;
          M[0] = X0; M[1] = Y0; M[2] = Z0; M[3] = x; M[4] = X1; M[5] = Y1; M[6] = Z1; M[7] = y; M[8] = X2; M[9] = Y2; M[10] = Z2; M[11] = z;
          const near = c.d2 < NEAR_WHEELS;
          c.near = near; c.drawn = c.rest;
          if (near || !b.whole) {
            // wheels: spin about the axle; the front ones steer about their hub
            const st = P0[6] + (P1[6] - P0[6]) * A, sp0 = P0[7] + (P1[7] - P0[7]) * A;
            const cs = near ? Math.cos(sp0) : 1, ss = near ? Math.sin(sp0) : 0, ct = near ? Math.cos(st) : 1, sn = near ? Math.sin(st) : 0;
            for (let w = 0; w < 2; w++) {
              const hub = b.hubs[w], fl = hub[0] < 0 ? -1 : 1, W = c.m[1 + w];
              const a = ct * fl, cc = -sn * fl, d = ss * sn, e = ss * ct, g = cs * sn * fl, hh = -ss * fl, kk = cs * ct * fl;
              W[0] = a * X0 + cc * Z0; W[4] = a * X1 + cc * Z1; W[8] = a * X2 + cc * Z2;
              W[1] = d * X0 + cs * Y0 + e * Z0; W[5] = d * X1 + cs * Y1 + e * Z1; W[9] = d * X2 + cs * Y2 + e * Z2;
              W[2] = g * X0 + hh * Y0 + kk * Z0; W[6] = g * X1 + hh * Y1 + kk * Z1; W[10] = g * X2 + hh * Y2 + kk * Z2;
              W[3] = hub[0] * X0 + hub[1] * Y0 + hub[2] * Z0 + x; W[7] = hub[0] * X1 + hub[1] * Y1 + hub[2] * Z1 + y; W[11] = hub[0] * X2 + hub[1] * Y2 + hub[2] * Z2 + z;
            }
            const hub = b.hubs[2], W = c.m[3];
            W[0] = X0; W[4] = X1; W[8] = X2;
            W[1] = cs * Y0 + ss * Z0; W[5] = cs * Y1 + ss * Z1; W[9] = cs * Y2 + ss * Z2;
            W[2] = -ss * Y0 + cs * Z0; W[6] = -ss * Y1 + cs * Z1; W[10] = -ss * Y2 + cs * Z2;
            W[3] = hub[1] * Y0 + hub[2] * Z0 + x; W[7] = hub[1] * Y1 + hub[2] * Z1 + y; W[11] = hub[1] * Y2 + hub[2] * Z2 + z;
          }
        }
        // the driver, where a window lets one see in
        const at = b.driver;
        if (at && c.d2 < SEATED * 1.2) {
          const D = c.m[4];
          D[0] = M[0]; D[1] = M[1]; D[2] = M[2]; D[4] = M[4]; D[5] = M[5]; D[6] = M[6]; D[8] = M[8]; D[9] = M[9]; D[10] = M[10];
          D[3] = at[0] * M[0] + at[1] * M[1] + at[2] * M[2] + M[3]; D[7] = at[0] * M[4] + at[1] * M[5] + at[2] * M[6] + M[7]; D[11] = at[0] * M[8] + at[1] * M[9] + at[2] * M[10] + M[11];
        }
        // for the coupe to run into: where it is drawn
        if (shown < MOST_CARS && (road.me.on && (M[3] - road.me.x) * (M[3] - road.me.x) + (M[11] - road.me.z) * (M[11] - road.me.z) < 60 * 60 || road.her.on && (M[3] - road.her.x) * (M[3] - road.her.x) + (M[11] - road.her.z) * (M[11] - road.her.z) < 40 * 40)) {
          const o = shown++ * 8, C = road.cars, hl = Math.sqrt(M[2] * M[2] + M[10] * M[10]) || 1, fx = M[2] / hl, fz = M[10] / hl;
          C[o] = M[3] + fx * b.mid; C[o + 1] = M[11] + fz * b.mid; C[o + 2] = b.length / 2; C[o + 3] = b.width / 2;
          C[o + 4] = fz; C[o + 5] = fx; C[o + 6] = c.hx * c.v; C[o + 7] = c.hz * c.v;
        }
        const lit = lamps && hour > 16.9 + c.dusk || lamps && hour < 7.2 - c.dusk, blinkOn = c.blink !== 0 && (flash + c.beat) % 1 < 0.5;
        const word = (c.word | (c.brake ? 1 << 28 : 0) | (blinkOn && c.blink < 0 ? 1 << 29 : 0) | (blinkOn && c.blink > 0 ? 1 << 30 : 0) | (lit ? 1 << 31 : 0)) >>> 0;
        if (c.near || !b.whole) {
          put(slot, b.mesh, M, word);
          put(slot + 1, b.wheel, c.m[1], word);
          put(slot + 2, b.wheel, c.m[2], word);
          put(slot + 3, b.rear, c.m[3], word);
        } else put(slot, b.whole, M, word);
      }
      road.count = shown;
      // drivers: a car keeps its place while it is near; a newcomer gets a free one, or the one of the farthest if it is much nearer. A place given up this frame stays empty for it.
      for (let j = 0; j < DRIVERS; j++) { const c = seats[j]; if (c && (!c.live || c.d2 > SEATED * 1.2)) { c.seat = -1; seats[j] = null; freed[j] = frame; } }
      for (let i = 0; i < N; i++) {
        const c = pool[i];
        if (!c.live || c.seat >= 0 || !c.body.driver || c.d2 >= SEATED) continue;
        let j = seats.indexOf(null);
        while (j >= 0 && freed[j] === frame) { const k = seats.indexOf(null, j + 1); j = k; }
        if (j < 0) {
          let far = -1;
          for (let k = 0; k < DRIVERS; k++) { const o2 = seats[k]; if (o2 && (far < 0 || o2.d2 > seats[far]!.d2)) far = k; }
          if (far < 0 || seats[far]!.d2 < c.d2 * 2) continue;
          seats[far]!.seat = -1; seats[far] = null; freed[far] = frame; continue;   // given up now, taken next frame
        }
        seats[j] = c; c.seat = j;
      }
      for (let j = 0; j < DRIVERS; j++) { const c = seats[j]; if (c && c.d2 < SEATED * 1.2) put(N * 4 + j, c.who, c.m[4]); }
      // lenses: the car heads of each plan as its cycle says, the hands and figures for people on foot as their group's green
      let s = N * 4 + DRIVERS;
      for (const l of carL) {
        const p = l.plan, u = (((T + p.offset) % p.cycle) + p.cycle) % p.cycle;
        let mesh: string | null = null;
        for (const g of l.segs) if (u < g[0]) { mesh = g[1]; break; }
        if (mesh) put(s, mesh, ID);
        s++;
      }
      const blink = Math.floor(T * 2) % 2;
      for (const l of pedL) {
        const c = light(l.g), mesh = c !== GREEN ? l.hand : left > data.clear ? l.walk : blink ? l.flash : l.count;
        if (mesh) put(s, mesh, ID);
        s++;
      }
    },
    lights(add) {
      if (!lamps) return;
      // the nearest cars with their lamps on, two beams each, a little down the road
      best.length = 0;
      for (const c of pool) {
        if (!c.live || !(hour > 16.9 + c.dusk || hour < 7.2 - c.dusk)) continue;
        if (best.length < LAMPS) best.push(c);
        else if (c.d2 < best[LAMPS - 1].d2) best[LAMPS - 1] = c;
        else continue;
        for (let i = best.length - 1; i > 0 && best[i].d2 < best[i - 1].d2; i--) { const t = best[i]; best[i] = best[i - 1]; best[i - 1] = t; }
      }
      let n = 0;
      for (const c of best) {
        const M = c.m[0], fx = c.body.lamp[0], fy = c.body.lamp[1], fz = c.body.lamp[2];
        for (let side = -1; side <= 1; side += 2) {
          const l = beams[n++], sx = side * fx, p = l.pos, d = l.dir;
          p[0] = M[0] * sx + M[1] * fy + M[2] * fz + M[3]; p[1] = M[4] * sx + M[5] * fy + M[6] * fz + M[7]; p[2] = M[8] * sx + M[9] * fy + M[10] * fz + M[11];
          d[0] = M[2]; d[1] = M[6] - 0.03; d[2] = M[10];
          add(l);
        }
      }
    },
  };
}
