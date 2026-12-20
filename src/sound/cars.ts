import { loop, type Bank, type Sample } from "./bank";
import { clamp, db, ease, Knob, mix, type Desk } from "./desk";
import type { Ear } from "./coupe";
import type { Lights } from "./town";
import { at, type Path } from "../world/traffic/network";

/** what is asked of a car of the traffic (sim.ts) */
export interface Moving { id: number; body: number; x: number; z: number; hx: number; hz: number; v: number; a: number; length: number; /** its way, how far along, and what comes after */ path?: Path; s?: number; next?: Path | null; /** a bus at its stop: seconds it still stands there, and how far it has drawn over to the kerb */ wait?: number; over?: number }
/** somebody's coupe */
export interface Own { x: number; z: number; heading: number; length: number; v: number }
export interface Streets { sim: { readonly cars: readonly Moving[]; readonly walkers: readonly { x: number; z: number; vx: number; vz: number }[]; readonly player?: Own | null } | null; readonly bodies: readonly { group: string; length: number }[] }

/** idle and running loops, how fast the second turns at a cruise, how loud engine and tyres are, how deep */
interface Kind { idle: string; run: string; pull: string; rate: number; engine: number; still: number; tyres: number; reach: number }
const kind = (idle: string, run: string, pull: string, rate: number, engine: number, still: number, tyres: number, reach: number): Kind => ({ idle, run, pull, rate, engine, still, tyres, reach });
const KINDS = {
  car: kind("car_idle", "car_run", "car_pull", 1, db(-3), db(-13), 1, 66),
  van: kind("car_idle", "car_pull", "car_pull", 0.86, db(-1), db(-11), db(1.5), 70),
  old: kind("car_idle", "car_pull", "car_pull", 0.92, db(4), db(-6), 1, 80),
  electric: kind("", "ev_run", "ev_run", 1, db(-7), 0, 1, 60),
  truck: kind("bus_idle", "bus_run", "bus_run", 1.22, db(1), db(-7), db(3), 85),
  bus: kind("bus_idle", "bus_run", "bus_run", 1, db(3), db(-5), db(3), 95),
  trolley: kind("", "trolley_run", "trolley_run", 1, db(-1), 0, db(3), 80),
} as const;
type Name = keyof typeof KINDS;

const VOICES = 8, LOOK = 24, BUILDING = 8, SOUND = 343, NEAR = 3.5, HOME = 5 * db(6.5), LOOKS = 0.4, IN_LANE = 1.5;
/** A bus at its stop is heard as far as this; its doors begin to close so many seconds before it goes; so many buses at a time. */
const STOPS = 42, SHUT = 2.5, BUSES = 2, LEAVES = 2.6;
const BIG = ["air_0", "air_1", "air_2", "door_0", "door_1", "chime"] as const;
/** revs a minute for each metre a second, gear by gear */
const GEARS = [255, 158, 109, 81, 63];

/** One car that is heard: its loops run only as long as it is near. */
class Voice {
  car: Moving | null = null;
  far = 1e9;
  /** a bus's doors: shut, open, closing; and until when its stop is heard */
  doors: 0 | 1 | 2 = 0; until = 0;
  /** it is about to go: the engine is there before the wheels turn */
  private leaves = 0;
  private what: Kind = KINDS.car; private name: Name = "car";
  private readonly filter: BiquadFilterNode; private readonly all: GainNode; private readonly side: StereoPannerNode;
  private readonly loud: Knob; private readonly cut: Knob; private readonly pan: Knob;
  private loops: { node: AudioBufferSourceNode; share: GainNode; gain: Knob; rate: Knob }[] = [];
  private hidden = 0; private looked = 0; private was = 0; private rolled = 0; private stopped = 0; private gear = 1;

  constructor(private readonly desk: Desk, private readonly bank: Bank) {
    const c = desk.ctx;
    this.filter = c.createBiquadFilter(); this.filter.type = "lowpass"; this.filter.Q.value = 0.3;
    this.all = c.createGain(); this.side = c.createStereoPanner();
    this.filter.connect(this.all).connect(this.side).connect(desk.cars);
    this.loud = new Knob(this.all.gain, 0, 0.07); this.cut = new Knob(this.filter.frequency, 8000, 0.09); this.pan = new Knob(this.side.pan, 0, 0.07);
  }

  begin(car: Moving, name: Name, wet: boolean, chance: () => number): void {
    this.end();
    const c = this.desk.ctx, now = c.currentTime, k = KINDS[name];
    this.car = car; this.what = k; this.name = name; this.hidden = 1; this.looked = 0; this.was = 0; this.rolled = car.v; this.stopped = 0; this.gear = 1; this.doors = car.wait ? 1 : 0; this.until = 0; this.leaves = 0;
    this.all.gain.cancelScheduledValues(now); this.all.gain.value = 0; this.loud.to(0, now);
    const add = (s: Sample) => { const share = c.createGain(), node = loop(c, s, share); share.gain.value = 0; share.connect(this.filter); node.start(now, s.from + chance() * (s.to - s.from)); this.loops.push({ node, share, gain: new Knob(share.gain, 0, 0.09), rate: new Knob(node.playbackRate, 1, 0.09) }); };
    add(this.bank.get(wet && this.bank.has("tyre_wet") ? "tyre_wet" : "tyre_dry")); add(this.bank.get(car.id % 3 ? k.run : k.pull));
    if (k.idle) add(this.bank.get(k.idle));
  }

  /** are its sounds awake? Those of a bus only are while one is near */
  ready(name: Name = this.name): boolean {
    const k = KINDS[name], b = this.bank, a = b.has(k.run), c = b.has(k.pull), d = !k.idle || b.has(k.idle);
    if (name === "bus" || name === "trolley" || name === "truck") for (const s of BIG) b.has(s);
    return a && c && d;
  }

  end(): void {
    const t = this.desk.ctx.currentTime;
    this.car = null; this.far = 1e9;
    for (const l of this.loops) { l.gain.to(0, t, 0.05); l.node.stop(t + 0.35); l.node.onended = () => l.share.disconnect(); }
    this.loops = [];
  }

  /** a moment's sound from where the car is */
  one(name: string, gain: number, rate = 1, wait = 0): void {
    if (!this.bank.has(name)) return;
    const c = this.desk.ctx, s = c.createBufferSource(), g = c.createGain();
    s.buffer = this.bank.get(name).buffer; s.playbackRate.value = rate; g.gain.value = gain;
    s.connect(g).connect(this.filter); s.start(c.currentTime + wait); s.onended = () => g.disconnect();
  }

  tick(dt: number, ear: Ear, wet: number, surface: (x: number, z: number) => number, chance: () => number, duck: number): void {
    const car = this.car!, k = this.what, now = this.desk.ctx.currentTime, dx = car.x - ear.x, dz = car.z - ear.z, flat = Math.hypot(dx, dz), far = Math.hypot(flat, ear.up), v = car.v, nx = dx / Math.max(flat, 0.1), nz = dz / Math.max(flat, 0.1);
    this.far = far;
    // walls between: looked for twice a second at three places on the way
    if ((this.looked -= dt) < 0) {
      this.looked = 0.45;
      let walls = 0;
      if (flat > 14 && ear.up < 14) for (let i = 1; i < 4; i++) if (surface(ear.x + dx * i * 0.25, ear.z + dz * i * 0.25) === BUILDING) walls++;
      this.was = Math.min(1, walls * 0.6);
    }
    this.hidden += (this.was - this.hidden) * Math.min(1, dt * 3.5);
    const ahead = nx * Math.sin(ear.yaw) + nz * Math.cos(ear.yaw), right = nx * Math.cos(ear.yaw) - nz * Math.sin(ear.yaw), open = 1 - this.hidden, edge = clamp((k.reach - far) / 18, 0, 1);
    this.loud.to(duck * edge * (HOME / Math.max(NEAR, far)) * mix(0.3, 1, open), now);
    this.cut.to(Math.max(420, (1500 + 14500 * (1 - Math.min(1, far / 85)) ** 1.6) * mix(0.09, 1, open * open) * (ahead < 0 ? 1 + 0.3 * ahead : 1)), now);
    this.pan.to(clamp(right * 0.9 * Math.min(1, flat / 5), -0.9, 0.9), now);
    // towards one: higher; it falls as the car goes by
    const nears = -(car.hx * nx + car.hz * nz) * v + (ear.vx * nx + ear.vz * nz), shift = SOUND / (SOUND - clamp(nears, -45, 45));
    const L = this.loops, roll = Math.min(1.8, (v / 13) ** 1.5) * k.tyres * mix(1, 1.45, ease(wet, 0.3, 0.7));
    L[0].gain.to(v < 0.3 ? 0 : roll, now); if (v > 0.3) L[0].rate.to(shift * (0.72 + 0.28 * Math.min(1.7, v / 13)) * (k.tyres > 1.2 ? 0.88 : 1), now);
    // engine: a gearbox that keeps it between 1250 and 2700 turns; electric ones have none
    const pull = clamp(car.a / 1.4 + v * 0.012, 0, 1);
    let rate: number;
    if (!k.idle) rate = 0.35 + 0.65 * Math.min(1.5, v / 11);
    else {
      while (this.gear < 5 && GEARS[this.gear - 1] * v > mix(1900, 2700, pull)) this.gear++;
      while (this.gear > 1 && GEARS[this.gear - 1] * v < 1150) this.gear--;
      rate = Math.max(800, GEARS[this.gear - 1] * v + (this.gear === 1 && pull > 0.3 ? 500 * (1 - Math.min(1, v / 6)) : 0)) / 2500;
      if (this.name === "bus" || this.name === "truck") rate = 0.62 + rate * 0.6;
    }
    if (this.leaves > 0) this.leaves -= dt;
    const goes = Math.max(ease(v, 0.4, 2.2), this.leaves > 0 ? 0.75 * Math.min(1, (LEAVES - this.leaves) / 0.9) : 0), id = (car.id * 0.618) % 1;
    L[1].gain.to(goes * k.engine * mix(0.42, 1, pull), now); L[1].rate.to(shift * rate * k.rate * (0.93 + 0.14 * id), now);
    if (k.idle) { L[2].gain.to((1 - goes) * k.still, now); L[2].rate.to(shift * k.rate * (0.9 + 0.2 * id), now); }
    // coming to a stop: a brake that sings now and then, the air of a bus
    if (this.rolled > 1.2 && v < this.rolled) this.stopped = 1;
    if (this.stopped && v < 0.9) {
      this.stopped = 0;
      const heavy = this.name === "bus" || this.name === "trolley" || this.name === "truck", d = chance();
      if (d < (heavy ? 0.4 : this.name === "old" ? 0.25 : 0.05)) this.one("squeak_0", (heavy ? 0.16 : 0.09) * (0.6 + 0.8 * chance()), (heavy ? 0.7 : 1) * (0.9 + 0.25 * chance()));
      if (heavy && d > 0.25 && !((car.over ?? 0) > 0.05)) this.one(chance() < 0.5 ? "air_0" : "air_1", 0.13, 0.9 + 0.2 * chance());
    }
    this.rolled = v;
  }

  /** A bus comes to its stop: the brake that holds it, its doors, a chime; before it goes on the doors again. `heard`: others may be too many already. */
  halt(wait: number, now: number, heard: boolean, chance: () => number): string {
    if (this.doors === 0 && wait > 0) {
      this.doors = 1;
      if (!heard) return "";
      const own = 0.97 + 0.06 * chance();
      this.until = now + 4.2; this.one("air_2", 0.15, own, 0.15); this.one("door_0", 0.2, own, 0.95); this.one("chime", 0.17, 1, 2.65);
      return "a bus opens its doors";
    }
    if (this.doors === 1 && wait > 0 && wait < SHUT) {
      this.doors = 2;
      if (!heard) return "";
      this.until = now + SHUT + 0.6; this.one("door_1", 0.2, 0.97 + 0.06 * chance());
      return "a bus closes its doors";
    }
    if (this.doors && !wait) {
      const sounds = this.doors === 2 && now < this.until + 0.5;
      this.doors = 0; this.leaves = LEAVES;
      if (sounds) { this.one("air_1", 0.09, 0.95 + 0.1 * chance()); return "a bus goes on"; }
    }
    return "";
  }
}

/** The traffic one hears: at most eight of the nearest cars, whatever the city holds. */
export class Cars {
  private readonly voices: Voice[] = [];
  private from = 0; private clock = 0; private patience = 0; private hooted = -40; private readonly spot = { x: 0, z: 0 };
  /** the coupe in somebody's way: for how long, where it stood, how often they have hooted there, when it was last looked at */
  private held = 0; private times = 0; private asked = 0; private readonly place = { x: 1e9, z: 1e9 }; private readonly q = { x: 0, z: 0, dx: 0, dz: 0 };

  constructor(desk: Desk, bank: Bank, private readonly surface: (x: number, z: number) => number, private readonly wires: () => number, private readonly lights: Lights | null = null, private readonly chance: () => number = Math.random) { for (let i = 0; i < VOICES; i++) this.voices.push(new Voice(desk, bank)); }

  /** what came last, for tests */
  last = "";
  /** how many are heard now */
  get count(): number { let n = 0; for (const v of this.voices) if (v.car) n++; return n; }

  private kindOf(c: Moving, s: Streets): Name {
    const b = s.bodies[c.body], d = ((c.id * 2654435761) >>> 0) / 4294967296;
    if (c.length > 10) return this.wires() > 0.5 ? "trolley" : "bus";
    if (c.length > 6.4) return "truck";
    return d < 0.16 ? "electric" : d > 0.93 ? "old" : b?.group === "van" ? "van" : "car";
  }

  /** Some of the cars are looked at in every round, never all: whoever is nearer than the farthest voice takes it over. */
  scan(s: Streets, ear: Ear, wet: number): void {
    const cars = s.sim?.cars;
    if (!cars) return;
    for (const v of this.voices) if (v.car && v.car.length > 6.4) v.ready();
    for (const v of this.voices) if (v.car && (v.far > KINDS.bus.reach + 5 || cars.indexOf(v.car) < 0)) v.end();
    for (let n = Math.min(LOOK, cars.length); n > 0; n--) {
      const c = cars[(this.from = (this.from + 1) % cars.length)], dx = c.x - ear.x, dz = c.z - ear.z, far = Math.sqrt(dx * dx + dz * dz + ear.up * ear.up), big = c.length > 6.4 ? 0.7 : c.v < 0.5 ? 1.5 : 1;
      if (far * (c.length > 6.4 ? 1 : 1.25) > 78) continue;
      let worst: Voice | null = null, most = 0, mine = false;
      for (const v of this.voices) { if (v.car === c) { mine = true; break; } const score = v.car && v.until > this.clock ? 0 : v.car ? v.far * (v.car.length > 6.4 ? 0.7 : v.car.v < 0.5 ? 1.5 : 1) : 1e8; if (score > most) { most = score; worst = v; } }
      if (mine || !worst || far * big > most * 0.75) continue;
      const kind = this.kindOf(c, s);
      if (!worst.ready(kind)) continue;                                     // it is looked at again in a moment
      worst.begin(c, kind, wet > 0.4, this.chance);
      worst.far = far;
    }
  }

  tick(dt: number, s: Streets, ear: Ear, wet: number, duck: number): void {
    this.clock += dt;
    let held = false;
    for (const v of this.voices) {
      const c = v.car;
      if (!c) continue;
      v.tick(dt, ear, wet, this.surface, this.chance, duck);
      if (c.length > 10 && (c.wait || v.doors)) {
        let busy = 0;
        for (const o of this.voices) if (o !== v && o.car && o.until > this.clock) busy++;
        const told = v.halt(c.wait ?? 0, this.clock, v.far < STOPS && busy < BUSES, this.chance);
        if (told) this.last = told;
      }
      // somebody stands in front of it and doesn't move on: after a while a tap on the horn, rarely
      if (c.v < 0.4 && v.far < 12 && !held && !c.wait) for (const w of s.sim!.walkers) {
        const dx = w.x - c.x, dz = w.z - c.z, on = dx * c.hx + dz * c.hz - c.length / 2;
        if (on < -0.3 || on > 4.5 || Math.abs(dx * c.hz - dz * c.hx) > 1.2) continue;
        if (Math.hypot(w.x - this.spot.x, w.z - this.spot.z) > 0.6) { this.spot.x = w.x; this.spot.z = w.z; continue; }
        held = true;
        if (this.patience > 5 && this.clock - this.hooted > 25 && this.chance() < dt * 0.4) { this.hooted = this.clock; this.patience = 0; this.last = "a car hoots at somebody"; v.one(c.length > 6.4 ? "horn_3" : this.chance() < 0.12 ? "horn_4" : `horn_${c.id % 4}`, 0.3, c.length > 6.4 ? 0.74 : 0.96 + (c.id % 7) * 0.013); }
        break;
      }
    }
    this.patience = held ? this.patience + dt : 0;
    if (s.sim?.player && this.clock > this.asked) { this.asked = this.clock + LOOKS; this.wait(s.sim.player, s.sim.walkers); }
  }

  /** The coupe stands in a lane and a car can't get by: after some seconds its driver hoots, then less and less often. Asked a few times a second. */
  private wait(p: Own, walkers: readonly { x: number; z: number }[]): void {
    if (Math.hypot(p.x - this.place.x, p.z - this.place.z) > 2.5) { this.place.x = p.x; this.place.z = p.z; this.held = this.times = 0; }
    const v = p.v < 0.4 ? this.voices.find((v) => v.car && v.car.v < 0.4 && !v.car.wait && v.far < 40 && this.behind(v.car, p)) : undefined;
    if (!v || !this.free(p, v.car!, walkers)) { this.held = 0; return; }
    this.held += LOOKS;
    if (this.held < 6 || this.clock - this.hooted < 14 * 2 ** Math.min(3, this.times) || this.chance() > LOOKS * 0.4) return;
    this.hooted = this.clock; this.times++; this.last = "a car hoots at the coupe";
    const c = v.car!, big = c.length > 6.4, name = big ? "horn_3" : `horn_${c.id % 3}`, rate = big ? 0.74 : 0.96 + (c.id % 7) * 0.013;
    // once, twice, or leaning on it
    if (this.times > 1 && !big && this.chance() < 0.3) v.one("horn_4", 0.3, rate);
    else { v.one(name, 0.3, rate); if (this.chance() < 0.4) v.one(name, 0.32, rate, 0.42 + 0.2 * this.chance()); }
  }

  /** Does `c` stand right behind the coupe, whose middle is in its lane, with nothing to wait for but the coupe? */
  private behind(c: Moving, p: Own): boolean {
    const dx = p.x - c.x, dz = p.z - c.z, on = dx * c.hx + dz * c.hz, gap = on - (c.length + p.length) / 2;
    if (gap < -1.5 || gap > 5) return false;
    let off = dx * c.hz - dz * c.hx;
    const way = c.path;
    if (way) {
      const q = this.q, u = c.s! + on, then = way.turn ? way.turn.to : c.next;
      if (u <= way.len) at(way, u, q); else if (then) at(then, u - way.len, q); else return false;
      off = (p.x - q.x) * q.dz - (p.z - q.z) * q.dx;
      const lane = way.lane;
      // nobody goes while it is red; whoever stops at a sign may take a moment longer
      if (lane?.ctl === "signal" && lane.group && this.lights && this.lights.state(lane.group).light !== "green") return false;
    }
    return Math.abs(off) < IN_LANE;                                       // farther to the side is where one parks
  }

  /** nothing stands in front of the coupe either: nobody on foot, no other car */
  private free(p: Own, c: Moving, walkers: readonly { x: number; z: number }[]): boolean {
    const hx = Math.sin(p.heading), hz = Math.cos(p.heading), ahead = (x: number, z: number, more: number): boolean => { const dx = x - p.x, dz = z - p.z, on = dx * hx + dz * hz - p.length / 2; return on > -0.5 && on < 5 + more && Math.abs(dx * hz - dz * hx) < 1.7; };
    for (const w of walkers) if (ahead(w.x, w.z, 0)) return false;
    for (const v of this.voices) if (v.car && v.car !== c && ahead(v.car.x, v.car.z, v.car.length / 2)) return false;
    return true;
  }
}
