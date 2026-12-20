import { loop, type Bank, type Sample } from "./bank";
import { clamp, db, ease, Knob, mix, type Desk } from "./desk";
import type { Ear } from "./coupe";

/** what is asked of a car of the traffic (sim.ts) */
export interface Moving { id: number; body: number; x: number; z: number; hx: number; hz: number; v: number; a: number; length: number }
export interface Streets { sim: { readonly cars: readonly Moving[]; readonly walkers: readonly { x: number; z: number; vx: number; vz: number }[] } | null; readonly bodies: readonly { group: string; length: number }[] }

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

const VOICES = 8, LOOK = 24, BUILDING = 8, SOUND = 343, NEAR = 3.5, HOME = 5 * db(6.5);
/** revs a minute for each metre a second, gear by gear */
const GEARS = [255, 158, 109, 81, 63];

/** One car that is heard: its loops run only as long as it is near. */
class Voice {
  car: Moving | null = null;
  far = 1e9;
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
    this.car = car; this.what = k; this.name = name; this.hidden = 1; this.looked = 0; this.was = 0; this.rolled = car.v; this.stopped = 0; this.gear = 1;
    this.all.gain.cancelScheduledValues(now); this.all.gain.value = 0; this.loud.to(0, now);
    const add = (s: Sample) => { const share = c.createGain(), node = loop(c, s, share); share.gain.value = 0; share.connect(this.filter); node.start(now, s.from + chance() * (s.to - s.from)); this.loops.push({ node, share, gain: new Knob(share.gain, 0, 0.09), rate: new Knob(node.playbackRate, 1, 0.09) }); };
    add(this.bank.get(wet ? "tyre_wet" : "tyre_dry")); add(this.bank.get(car.id % 3 ? k.run : k.pull));
    if (k.idle) add(this.bank.get(k.idle));
  }

  end(): void {
    const t = this.desk.ctx.currentTime;
    this.car = null; this.far = 1e9;
    for (const l of this.loops) { l.gain.to(0, t, 0.05); l.node.stop(t + 0.35); l.node.onended = () => l.share.disconnect(); }
    this.loops = [];
  }

  /** a moment's sound from where the car is */
  one(name: string, gain: number, rate = 1): void {
    const c = this.desk.ctx, s = c.createBufferSource(), g = c.createGain();
    s.buffer = this.bank.get(name).buffer; s.playbackRate.value = rate; g.gain.value = gain;
    s.connect(g).connect(this.filter); s.start(); s.onended = () => g.disconnect();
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
    const goes = ease(v, 0.4, 2.2), id = (car.id * 0.618) % 1;
    L[1].gain.to(goes * k.engine * mix(0.42, 1, pull), now); L[1].rate.to(shift * rate * k.rate * (0.93 + 0.14 * id), now);
    if (k.idle) { L[2].gain.to((1 - goes) * k.still, now); L[2].rate.to(shift * k.rate * (0.9 + 0.2 * id), now); }
    // coming to a stop: a brake that sings now and then, the air of a bus
    if (this.rolled > 1.2 && v < this.rolled) this.stopped = 1;
    if (this.stopped && v < 0.9) {
      this.stopped = 0;
      const heavy = this.name === "bus" || this.name === "trolley" || this.name === "truck", d = chance();
      if (d < (heavy ? 0.4 : this.name === "old" ? 0.25 : 0.05)) this.one("squeak_0", (heavy ? 0.16 : 0.09) * (0.6 + 0.8 * chance()), (heavy ? 0.7 : 1) * (0.9 + 0.25 * chance()));
      if (heavy && d > 0.25) this.one(chance() < 0.5 ? "air_0" : "air_1", 0.13, 0.9 + 0.2 * chance());
    }
    this.rolled = v;
  }
}

/** The traffic one hears: at most eight of the nearest cars, whatever the city holds. */
export class Cars {
  private readonly voices: Voice[] = [];
  private from = 0; private clock = 0; private patience = 0; private hooted = -40; private readonly spot = { x: 0, z: 0 };

  constructor(desk: Desk, bank: Bank, private readonly surface: (x: number, z: number) => number, private readonly wires: () => number, private readonly chance: () => number = Math.random) { for (let i = 0; i < VOICES; i++) this.voices.push(new Voice(desk, bank)); }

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
    for (const v of this.voices) if (v.car && (v.far > KINDS.bus.reach + 5 || cars.indexOf(v.car) < 0)) v.end();
    for (let n = Math.min(LOOK, cars.length); n > 0; n--) {
      const c = cars[(this.from = (this.from + 1) % cars.length)], dx = c.x - ear.x, dz = c.z - ear.z, far = Math.sqrt(dx * dx + dz * dz + ear.up * ear.up), big = c.length > 6.4 ? 0.7 : c.v < 0.5 ? 1.5 : 1;
      if (far * (c.length > 6.4 ? 1 : 1.25) > 78) continue;
      let worst: Voice | null = null, most = 0, mine = false;
      for (const v of this.voices) { if (v.car === c) { mine = true; break; } const score = v.car ? v.far * (v.car.length > 6.4 ? 0.7 : v.car.v < 0.5 ? 1.5 : 1) : 1e8; if (score > most) { most = score; worst = v; } }
      if (mine || !worst || far * big > most * 0.75) continue;
      worst.begin(c, this.kindOf(c, s), wet > 0.4, this.chance);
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
      // somebody stands in front of it and doesn't move on: after a while a tap on the horn, rarely
      if (c.v < 0.4 && v.far < 12 && !held) for (const w of s.sim!.walkers) {
        const dx = w.x - c.x, dz = w.z - c.z, on = dx * c.hx + dz * c.hz - c.length / 2;
        if (on < -0.3 || on > 4.5 || Math.abs(dx * c.hz - dz * c.hx) > 1.2) continue;
        if (Math.hypot(w.x - this.spot.x, w.z - this.spot.z) > 0.6) { this.spot.x = w.x; this.spot.z = w.z; continue; }
        held = true;
        if (this.patience > 5 && this.clock - this.hooted > 25 && this.chance() < dt * 0.4) { this.hooted = this.clock; this.patience = 0; v.one(c.length > 6.4 ? "horn_3" : this.chance() < 0.12 ? "horn_4" : `horn_${c.id % 4}`, 0.3, c.length > 6.4 ? 0.74 : 0.96 + (c.id % 7) * 0.013); }
        break;
      }
    }
    this.patience = held ? this.patience + dt : 0;
  }
}
