import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Scene } from "@babylonjs/core/scene";
import type { Heights } from "../../core/heights";
import { track } from "../../core/progress";
import { view } from "../../core/view";
import { type Approach, at, type Graph, type GraphEdge, Network, type Path } from "./network";
import { BODIES, type Body, type Clip, NUMBERS, RiderBodies } from "./riderBodies";
import { FIELDS, LEAN, type LookFile, NONE, RidersShade, ROOM } from "./ridersShade";
import { type Car, halfWide, type Lights, Sim, type Walker } from "./sim";

/*
 * People on bicycles. They keep to the painted bicycle lanes, and where there is none to the right edge of the street, along the parked cars. They drive in a
 * simulation of their own (sim.ts on a network of their lanes): the same lights, stop signs and distances. Cars keep a metre beside them (`Sim.riders`) and
 * wait for those who cross a junction, as for people on foot; riders wait for the cars in the junction. Whoever is run into falls over and gets up again.
 *
 * Here is said where each of them is and how the cranks stand; the card puts bodies, wheels and legs together from that (ridersShade.ts).
 */

interface Ride {
  car: Car; seen: number; asked: number; hidden: boolean; posed: number; key: number; form: number;
  x: number; y: number; z: number; heading: number; pitch: number; roll: number; way: number; v: number;
  /** height and slope of the street under it, asked for only now and then far away */
  ground: number; slope: number;
  /** how the cranks stand, radians; how fast they turn; 1 with a foot on the ground */
  crank: number; turns: number; foot: number;
  /** seconds since somebody ran into it, -1: never; to which side it falls, 1 = right; how far it has been pushed off its way, and how fast it slides, m and m/s */
  fell: number; side: number; ox: number; oz: number; vx: number; vz: number; tip: number;
  /** who sits on it, if not the plain figure, and its numbers in the last picture (riderBodies.ts) */
  body: Body | null; last: Float32Array;
}

/** Metres up to which the finest and the middle form are drawn, and up to which anything is. */
const NEAR = 13, MIDDLE = 42, REACH = 260;
/** Somebody who fell: seconds until they lie, how long they do, and how long they take to get up; how far the bicycle tips, radians. */
const DROP = 0.55, LIE = 4.2, RISE = 1.5, FLAT = 1.27;
/** Seconds in which somebody lets go of the bars, and takes them again. Nobody's body changes while one looks, unless from farther than this, m. */
const LOOSE = 0.25, UNSEEN = 25;
/** Bicycles and plain figures: blender/props/kerb/rider.py. */
const FILE = "assets/props/riders.eacd3165.bin";
type Stand = { x: number; z: number; heading: number; length: number; width: number };
/** The folder with riders.json: people for the bicycles. Without it, or with &riders=, plain figures stay on them. */
const PEOPLE = new URLSearchParams(location.search).get("riders") ?? "assets/people/";
/** What they wear on top, linear. */
const WEAR = [0x23262b, 0x2d3f5e, 0x8c2f2a, 0xc9c6bd, 0x4d6b57, 0xd8b52a, 0x6f7f8c, 0x1f5a6e, 0xb9592b, 0x5b4a66, 0x9aa39a, 0xd7e04a].map((c) => Float32Array.of(((c >> 16) / 255) ** 2.2 * 1.33, (((c >> 8) & 255) / 255) ** 2.2 * 1.33, ((c & 255) / 255) ** 2.2 * 1.33, 1));
/** Riders for each 100 m of bicycle lane within 300 m, by hour of the day. */
const HOURS = [0.06, 0.04, 0.03, 0.02, 0.04, 0.14, 0.4, 0.8, 1, 0.8, 0.62, 0.62, 0.7, 0.68, 0.64, 0.7, 0.85, 1, 0.95, 0.7, 0.45, 0.32, 0.2, 0.12];

/** The city as they ride it: every street, with their own lane where one is painted, else a strip along its right edge. `edges` fills while one goes through this. */
export function* bikeways(g: Graph, edges: GraphEdge[]): Generator<void> {
  for (const e of g.edges) {
    yield;
    if (e.level !== 0) continue;
    const lanes: GraphEdge["lanes"] = [];
    let own = false;
    for (const dir of [1, -1]) {
      const last = (kind: string) => e.lanes.filter((l) => l.dir === dir && l.kind === kind).sort((a, b) => dir * (b.offset - a.offset))[0];
      const bike = last("bike"), drive = last("drive"), room = e.clear?.[dir > 0 ? 0 : 1] ?? 99;
      if (bike) {                                   // round docks and cars that reach into it from outside; those farther in stand between it and the traffic
        const at = bike.offset * dir, over = at - (room - 0.6);
        lanes.push({ ...bike, offset: over > 0 && over < 1.3 ? dir * (room - 0.6) : bike.offset, kind: "drive" }); own = true;
      }
      else if (drive) {                             // between those who drive and those who park, out of reach of the parked cars
        const mid = drive.offset * dir, out = mid + (last("parking") ? Math.max(1.45, drive.width / 2 - 0.1) : drive.width / 2 - 0.6);
        lanes.push({ dir, offset: dir * Math.max(mid, Math.min(out, room - 0.6)), width: 1.2, kind: "drive" });
      }
    }
    if (lanes.length) edges.push({ ...e, lanes, speed: 13, cls: OFF.has(e.cls) ? e.cls : own ? "trunk" : "living_street" });
  }
}
const OFF = new Set(["busway", "service", "motorway", "motorway_link", "trunk_link"]);

/** Two rows of a clip and how far it is from the one to the other. */
function moment(W: Float32Array, o: number, c: Clip, at: number, closed: boolean): void {
  const n = c.moments, t = closed ? at % n : Math.min(at, n - 1), a = Math.min(n - 1, Math.floor(t));
  W[o] = c.first + a; W[o + 1] = c.first + (closed ? (a + 1) % n : Math.min(a + 1, n - 1)); W[o + 2] = t - a;
}

export class Riders {
  readonly sim: Sim;
  private readonly rides = new Map<Car, Ride>();
  /** middle, length and share of the painted lanes, for how many belong around the viewer */
  private readonly painted: number[][] = [];
  private wish = 0;
  private wx = 1e9;
  private wz = 1e9;
  private frame = 0;
  private ready = false;

  constructor(scene: Scene, shadows: CascadedShadowGenerator | null, night: () => number, private readonly graph: Graph, approaches: Approach[], lights: Lights, private readonly heights: Heights) {
    this.shade = new RidersShade(scene, shadows, night);
    this.people = PEOPLE ? new RiderBodies(scene, shadows) : null;
    this.net = new Network({ nodes: graph.nodes, edges: this.edges }, approaches, {}, true);
    this.sim = new Sim(this.net, lights, this.bodies);
    Object.assign(this.sim.reach, { near: 80, far: 220, open: 170 });    // nobody can tell them from further away
  }
  private readonly shade: RidersShade;
  private readonly people: RiderBodies | null;
  private readonly bodies: { length: number; base: number; share: number }[] = [];
  private readonly net: Network;
  private readonly edges: GraphEdge[] = [];

  /** Their network is half a second's work where the browser compiles nothing: a little of it in each picture. */
  private *plan(): Generator<void> {
    yield* bikeways(this.graph, this.edges);
    yield* this.net.work;
    // the simulation found no lanes when it was made: it learns of them here, as in its constructor
    const { grid } = this.sim as unknown as { grid: Map<number, Path[]> }, key = (x: number, z: number) => (this.sim as unknown as { key(x: number, z: number): number }).key(x, z), p = { x: 0, z: 0, dx: 0, dz: 0 };
    for (const l of this.net.lanes) {
      yield;
      this.suit(l);
      const seen = new Set<number>();
      for (let s = 0; s <= l.len; s += 20) { at(l, s, p); const k = key(p.x, p.z); if (!seen.has(k)) { seen.add(k); const c = grid.get(k); if (c) c.push(l); else grid.set(k, [l]); } }
    }
  }

  /** How fast one rides here: slowly uphill, faster down. And no way round a corner that leads over the sidewalk, or across the cars. */
  private suit(l: Path): void {
    const { heights: h } = this, n = l.pts.length, lane = l.lane!;
    const grade = l.len > 8 ? (h.at(l.pts[n - 2], l.pts[n - 1]) - h.at(l.pts[0], l.pts[1])) / l.len : 0;
    l.speed = grade > 0 ? Math.max(1.9, 5.8 - 42 * grade) : Math.min(8.8, 5.8 - 30 * grade);
    const on = lane.turns.some((t) => t.turn!.way === "straight"), free = lane.turns.filter((t) => {
      if (t.turn!.way !== "right") return t.turn!.way !== "left" || !on;   // to the left across the cars only where the street ends
      let off = 0;
      for (let i = 0; i < t.pts.length; i += 2) { const s = h.surfaceAt(t.pts[i], t.pts[i + 1]); if (s === 2 || s === 0 || s === 8) off++; }
      return off < 2;
    });
    if (free.length) lane.turns = free;
    if (lane.busy > 2) { const m = (n >> 2) * 2; this.painted.push([l.pts[m], l.pts[m + 1], l.len]); }
  }

  /** Gets them; until then nobody rides. */
  async load(): Promise<void> {
    const work = this.plan();
    for (let done = false; !done; await new Promise((r) => requestAnimationFrame(r))) { const end = performance.now() + 2; do { for (let i = 0; i < 8 && !done; i++) done = !!work.next().done; } while (!done && performance.now() < end); }
    const file = await track("props", fetch(FILE).then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(`${FILE}: HTTP ${r.status}`)))));
    const text = new Uint32Array(file, 0, 1)[0], { looks } = JSON.parse(new TextDecoder().decode(new Uint8Array(file, 4, text))) as { looks: LookFile[] };
    await this.shade.load(looks, file, 4 + text);
    for (const l of looks) this.bodies.push({ length: l.length, base: l.hubs[0][1] - l.hubs[1][1], share: 1 });
    this.ready = this.bodies.length > 0;
  }
  /** Who there is to take the place of the plain figures close by; each comes when needed. `turn`: when the next part of them may go to the card. */
  async dress(turn: () => Promise<void>): Promise<void> { await this.people?.load(PEOPLE, turn); }

  /** How many belong around the viewer now. */
  private want(x: number, z: number, hours: number): number {
    if (Math.hypot(x - this.wx, z - this.wz) > 40) {
      this.wx = x; this.wz = z;
      let sum = 0;
      for (const [a, b, l] of this.painted) if (Math.abs(a - x) < 300 && Math.abs(b - z) < 300) sum += l;
      this.wish = 3 + sum / 100;
    }
    const h = hours % 24, i = Math.floor(h), f = h - i;
    return Math.round(Math.min(ROOM, this.wish) * (HOURS[i] * (1 - f) + HOURS[(i + 1) % 24] * f));
  }

  /** `jumped`: the viewer has just arrived here, so nobody can have seen the street empty. */
  update(dt: number, x: number, z: number, hours: number, sees: (x: number, z: number) => boolean, jumped: boolean, cars: Sim): void {
    if (!this.ready) return;
    const { sim } = this, { walkers } = sim;
    sim.player = cars.player;
    walkers.length = 0;
    for (const w of cars.walkers) walkers.push(w);
    // whatever stands or crosses in a junction, and buses at the kerb, which are in the way of the lane beside it
    for (const c of cars.cars) {
      if (c.path.lane && c.v < 3 && Math.abs(c.x - x) + Math.abs(c.z - z) < 250) this.behind(c);
      if (!(c.path.turn || c.wait > 0) || Math.abs(c.x - x) + Math.abs(c.z - z) > 250) continue;
      for (const k of c.length > 8 ? [-0.42, -0.14, 0.14, 0.42] : [-0.3, 0.3]) walkers.push({ x: c.x + c.hx * k * c.length, z: c.z + c.hz * k * c.length, vx: c.hx * c.v, vz: c.hz * c.v });
    }
    if (jumped) {
      sim.populate(x, z, this.want(x, z, hours), sees, true);
      for (const w of cars.walkers) sim.clear(w.x, w.z, 4);
      for (let i = 0; i < 40; i++) sim.step(1 / 15);
    } else if (this.frame % 9 === 0) sim.populate(x, z, this.want(x, z, hours), sees);
    sim.step(Math.min(dt, 0.1));
    this.fallen(dt);
    // whom the cars see beside the lane they drive in
    const list = cars.riders;
    list.length = 0;
    for (const c of sim.cars) { const r = this.rides.get(c); if (!r || r.fell < 0) list.push(c); }
  }

  /** A car that stands in the lane, or creeps: whoever comes up behind it stays there, unless there is room between its side and the kerb. */
  private behind(c: Car): void {
    for (const r of this.sim.cars) {
      const dx = r.x - c.x, dz = r.z - c.z;
      if (dx > 26 || dx < -26 || dz > 26 || dz < -26) continue;
      const tail = c.length / 2, f = dx * c.hx + dz * c.hz, s = dx * c.hz - dz * c.hx;
      if (f > -tail - 0.5 || f < -tail - 18 || s > 3 || s < -3 || r.hx * c.hx + r.hz * c.hz < 0.75) continue;
      const half = halfWide(c), a = Math.max(-half, Math.min(half, s));
      this.sim.walkers.push({ x: c.x - c.hx * tail + c.hz * a, z: c.z - c.hz * tail - c.hx * a, vx: 0, vz: 0, room: 0.4 });
    }
  }

  /** Those who were run into: slide a little, lie there, get up, and go back to where they rode. */
  private fallen(dt: number): void {
    if (this.down) {
      this.down = false;
      for (const r of this.rides.values()) {
        if (r.fell < 0) continue;
        this.down = true;
        r.fell += dt;
        const v = Math.hypot(r.vx, r.vz), k = v > 0.01 ? Math.max(0, v - 7 * dt) / v : 0;
        r.ox += r.vx * dt; r.oz += r.vz * dt; r.vx *= k; r.vz *= k;
        for (const o of this.stands) {                                     // not into what stands there: parked cars, poles, trees
          const dx = r.car.x + r.ox - o.x, dz = r.car.z + r.oz - o.z;
          if (Math.abs(dx) > 6 || Math.abs(dz) > 6) continue;
          const sh = Math.sin(o.heading), ch = Math.cos(o.heading), f = dx * sh + dz * ch, s = dx * ch - dz * sh, wide = r.fell < DROP + LIE ? 0.7 : 0.35;
          const F = o.length / 2 + wide - Math.abs(f), S = o.width / 2 + wide - Math.abs(s);
          if (F <= 0 || S <= 0) continue;
          if (S < F) { r.ox += ch * Math.sign(s) * S; r.oz -= sh * Math.sign(s) * S; } else { r.ox += sh * Math.sign(f) * F; r.oz += ch * Math.sign(f) * F; }
        }
        if (r.fell > DROP + LIE + RISE + 0.8) {                          // riding again, back into the lane
          const o = Math.hypot(r.ox, r.oz), b = o > 0.02 ? Math.max(0, o - 0.7 * dt) / o : 0;
          r.ox *= b; r.oz *= b;
          if (!b) r.fell = -1;
        } else { r.car.v = 0; r.car.a = -7; }
      }
    }
  }
  private down = false;
  /** boxes of what stands around whoever drives */
  private stands: Stand[] = [];

  /**
   * A car somebody drives, at x, z, `u` m/s ahead, `half` its half length and `wide` its half width: whoever it runs into falls over and is pushed out of its way.
   * True for each new one. `stands`: what else is there, for those who are pushed.
   */
  meet(x: number, z: number, heading: number, u: number, half: number, wide: number, dt: number, stands: Stand[]): boolean {
    if (!this.ready) return false;
    this.stands = stands;
    const sh = Math.sin(heading), ch = Math.cos(heading), fast = Math.abs(u) > 1.3;
    let hit = false;
    for (const c of this.sim.cars) {
      if (Math.abs(c.x - x) > 9 || Math.abs(c.z - z) > 9) continue;
      const r = this.rides.get(c);
      if (!r) continue;
      const dx = c.x + r.ox - x, dz = c.z + r.oz - z, f = dx * sh + dz * ch, s = dx * ch - dz * sh, lies = r.fell >= 0 && r.fell < DROP + LIE;
      if (Math.abs(f) > half + (lies ? 0.75 : 0.7) || Math.abs(s) > wide + (lies ? 1.0 : 0.32)) continue;
      const to = s < 0 ? -1 : 1;
      if (r.fell < 0) r.fell = fast ? 0 : DROP + LIE + RISE + 0.8;       // a slow car only pushes
      else if (fast && !lies) r.fell = 0;
      if (fast && !r.fell) {
        const push = Math.min(3.2, Math.abs(u) * 0.35), a = Math.sign(u) * push;
        hit = true;
        r.vx = sh * a + ch * to * 1.6; r.vz = ch * a - sh * to * 1.6;
        r.side = to * (ch * c.hz + sh * c.hx > 0 ? 1 : -1);              // away from the car, as the rider sees it
      }
      const need = Math.min(wide + (lies ? 1.05 : 0.4) - Math.abs(s), 7 * dt) * to;
      r.ox += ch * need; r.oz -= sh * need;
      this.down = true;
    }
    return hit;
  }

  /** Those whom the cars have to look out for as for people on foot. */
  *amongCars(x: number, z: number): Generator<Walker> {
    if (this.ready) for (const c of this.sim.cars) {
      if (Math.abs(c.x - x) + Math.abs(c.z - z) > 160) continue;
      const lane = c.path.lane, r = this.rides.get(c);
      if (r && r.fell >= 0) yield { x: c.x + r.ox, z: c.z + r.oz, vx: 0, vz: 0 };
      else if (!lane || lane.busy < 1 || c.path.len - c.s < 9) yield { x: c.x, z: c.z, vx: c.hx * c.v, vz: c.hz * c.v };
    }
  }

  private readonly shown: Ride[] = [];
  draw(dt: number, x: number, z: number, fx: number, fz: number, cut: number, night: number): void {
    const frame = ++this.frame, horizon = view.off ? null : view.horizon, { shown, shade, people } = this;
    shade.clear(); people?.clear();
    if (!this.ready) { people?.done(); return shade.done(); }
    shown.length = 0;
    for (const c of this.sim.cars) {
      const dx = c.x - x, dz = c.z - z, d = Math.sqrt(dx * dx + dz * dz);
      let r = this.rides.get(c);
      if (!r) this.rides.set(c, (r = { car: c, seen: 0, asked: -9, hidden: false, posed: -9, key: 0, form: 0, x: 0, y: 0, z: 0, heading: 0, pitch: 0, roll: 0, way: c.tint % 7, v: c.v, ground: 0, slope: 0, crank: c.tint % 6, turns: 5, foot: 0, fell: -1, side: 1, ox: 0, oz: 0, vx: 0, vz: 0, tip: 0, body: null, last: new Float32Array(16).fill(-1) }));
      r.seen = frame;
      const all = people?.on[c.body], look = all ? all[c.tint % all.length] : null;
      if (look) people!.wish(look, d);
      if (d > REACH || (d > 30 && (dx * fx + dz * fz) / d < cut)) { c.shown = false; continue; }
      if (d > 25 && horizon) {
        if (!r.hidden || frame - r.asked > 3) { r.hidden = horizon.hides(c.x - 1, r.y, c.z - 1, c.x + 1, r.y + 1.8, c.z + 1, 3); r.asked = frame; }
        if (r.hidden) { c.shown = false; continue; }
      }
      if (!c.shown) { c.shown = true; this.sim.place(c); }
      r.form = d < NEAR ? 0 : d < MIDDLE ? 1 : 2;
      r.key = c.body * 3 + r.form;
      if (!look) r.body = null;
      else if (!r.body && look.body && (d > UNSEEN || r.posed < frame - 1)) r.body = look.body;
      // in the order of their looks, as the card wants them
      let i = shown.length;
      while (i > 0 && shown[i - 1].key > r.key) { shown[i] = shown[i - 1]; i--; }
      shown[i] = r;
    }
    for (let i = 0; i < shown.length && shade.n < ROOM; i++) this.pose(shown[i], dt, night);
    shade.done(); people?.done();
    if (frame % 30 === 0) for (const [c, r] of this.rides) if (r.seen !== frame) this.rides.delete(c);
  }

  /** On both wheels, leaning into the bend; the cranks turn while there is something to push. */
  private pose(r: Ride, dt: number, night: number): void {
    const c = r.car, h = this.heights, { frame, shade } = this, W = shade.who, o = shade.n * FIELDS, born = r.posed < frame - 1, x = c.x + r.ox, z = c.z + r.oz;
    if (born || r.form < 2 || (frame + c.id) % 4 === 0) {
      const b = c.base / 2, front = h.at(x + c.hx * b, z + c.hz * b), rear = h.at(x - c.hx * b, z - c.hz * b);
      r.ground = (front + rear) / 2; r.slope = (front - rear) / c.base;
    } else r.ground += r.slope * c.v * dt;
    r.posed = frame;
    const a = born ? 0 : (c.v - r.v) / Math.max(dt, 1e-3), { slope } = r, k = 1 - Math.exp(-dt * 7), before = r.crank;
    r.v = c.v;
    const still = c.v < 0.35, push = still || slope < -0.035 || a < -0.6 ? 0 : 1;
    r.foot += ((still && !(r.fell >= 0 && r.fell < DROP + LIE) ? 1 : 0) - r.foot) * (born ? 1 : 1 - Math.exp(-dt * (still ? 6 : 9)));
    r.turns += (push * Math.min(9.2, Math.max(4.2, 3.2 + c.v * 0.95)) - r.turns) * (born ? 1 : 1 - Math.exp(-dt * 5));
    r.crank -= r.turns * dt;                                              // against the sense in which the angle grows: the upper pedal goes ahead
    if (still) {                                                          // whoever stands has the left pedal down
      const e = r.crank + 1.5708, off = e - 6.283185 * Math.round(e / 6.283185);
      r.crank -= off * (born ? 1 : 1 - Math.exp(-dt * 5));
    }
    const bend = Math.max(-0.42, Math.min(0.42, (c.v * c.v * c.steer) / c.base / 9.81)), sway = 0.018 * Math.sin(r.crank) * Math.min(1, r.turns / 5) * (slope > 0.03 ? 2.2 : 1);
    const pitch = -Math.atan(slope), up = 1 - r.foot, roll = (sway - bend) * up - LEAN * r.foot, was = r.roll + r.tip, way = c.v * dt;
    if (born) { r.pitch = pitch; r.roll = roll; r.y = r.ground; r.x = x; r.z = z; r.heading = c.heading; }
    r.pitch += (pitch - r.pitch) * k; r.roll += (roll - r.roll) * k;
    const y = r.y + (r.ground - r.y) * (1 - Math.exp(-dt * 22));
    r.tip = 0;
    if (r.fell >= 0 && r.fell < DROP + LIE + RISE) {
      const t = r.fell < DROP ? (r.fell / DROP) ** 2 : r.fell < DROP + LIE ? 1 : 0.5 + 0.5 * Math.cos((3.1416 * (r.fell - DROP - LIE)) / RISE);
      r.tip = (-r.side * FLAT - r.roll) * t;
    }
    r.way += way;
    if (r.way > 500) r.way -= 500;                                        // or the wheels would turn in steps
    if (r.crank < -628) r.crank += 628.3185;
    const body = this.people && r.form < 2 && this.people.n < BODIES ? r.body : null;
    if (body) this.sit(this.people!, r, body, x, y, z, born); else r.last[7] = -1;
    let turn = c.heading - r.heading;
    if (turn > 3.1416) turn -= 6.2832; else if (turn < -3.1416) turn += 6.2832;
    W[o] = x; W[o + 1] = y; W[o + 2] = z; W[o + 3] = c.heading;
    W[o + 4] = r.pitch; W[o + 5] = r.roll + r.tip; W[o + 6] = r.crank; W[o + 7] = r.foot;
    W[o + 8] = r.way; W[o + 9] = way; W[o + 10] = born ? 0 : r.crank - before; W[o + 11] = turn;
    const top = WEAR[c.tint % WEAR.length], lit = night > 0.05 && c.tint % 6 > 0;   // one in six rides without lamps; most of the red ones blink
    W[o + 12] = top[0]; W[o + 13] = top[1]; W[o + 14] = top[2];
    W[o + 15] = lit ? Math.round(255 * night) + (c.tint % 4 && Math.sin((this.sim.time + c.id * 0.41) * 13) < 0 ? 0 : night * 0.99) : 0;
    W[o + 16] = x - r.x; W[o + 17] = y - r.y; W[o + 18] = z - r.z; W[o + 19] = born ? 0 : r.roll + r.tip - was;
    r.x = x; r.y = y; r.z = z; r.heading = c.heading;
    shade.put(c.body, r.form, body ? body.saddle : NONE, x, y, z);
  }

  /** Two poses at most, each between two moments of its clip: on the saddle, with a foot down, off the bicycle. They lean with it, except whoever has fallen. */
  private sit(people: RiderBodies, r: Ride, b: Body, x: number, y: number, z: number, born: boolean): void {
    const W = people.who, o = people.n * NUMBERS, down = r.foot * r.foot * (3 - 2 * r.foot), end = DROP + LIE + RISE, roll = r.roll + r.tip, time = this.sim.time + r.car.id * 1.7;
    W[o] = x; W[o + 1] = y; W[o + 2] = z; W[o + 3] = r.car.heading; W[o + 4] = r.pitch; W[o + 5] = W[o + 6] = roll; W[o + 7] = b.look;
    const turned = -r.crank / 6.283185, ride = (turned - Math.floor(turned)) * b.ride.moments;
    if (r.fell >= 0 && r.fell < end) {
      if (down > 0.5) moment(W, o + 8, b.stop, (time / b.stop.seconds) * b.stop.moments, true); else moment(W, o + 8, b.ride, ride, true);
      const f = r.side > 0 ? b.right : b.left;
      moment(W, o + 12, f, (r.fell / f.seconds) * f.moments, false);
      W[o + 6] = 0; W[o + 11] = Math.max(0, 1 - r.fell / LOOSE, 1 - (end - r.fell) / LOOSE);
    } else {
      moment(W, o + 8, b.ride, ride, true);
      moment(W, o + 12, b.stop, (time / b.stop.seconds) * b.stop.moments, true);
      W[o + 11] = 1 - down;
    }
    let tint = 0;
    for (let k = 0, q = (r.car.tint * 7919) % 100003; k < b.choices.length; k++) { tint += (q % b.choices[k]) * 8 ** k; q = (q * 31 + 17) % 100003; }
    W[o + 15] = tint;
    const { last } = r;
    if (born || last[7] !== b.look) for (let i = 0; i < 16; i++) last[i] = W[o + i];
    for (let i = 0; i < 16; i++) { W[o + 16 + i] = last[i]; last[i] = W[o + i]; }
    people.put(b.look, r.form, x, y, z);
  }
}
