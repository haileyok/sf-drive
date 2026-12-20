import type { CarPhysics, Input } from "../game/carPhysics";
import { loop, type Bank, type Sample } from "./bank";
import { clamp, db, ease, Knob, mix, Shots, type Desk } from "./desk";
import { Gears } from "./gears";

/** what of the car is listened to (drive.ts) */
export interface Driven { on: boolean; view: number; car: CarPhysics; pedals: Readonly<Input> }
/** where one listens from; `up`: metres above the ground beyond a person's height; how fast it moves */
export interface Ear { x: number; z: number; yaw: number; up: number; vx: number; vz: number }

/** Loops of one kind, each recorded at other revs: two neighbours are heard at a time. All turn in step, so they add up like one engine. */
class Row {
  private readonly at: number[] = [];
  private readonly gains: { gain: AudioParam; was: number }[] = [];
  readonly level: number[] = [];
  constructor(readonly loops: Sample[], gains: GainNode[], private readonly alike: number) { loops.forEach((l, i) => { this.at.push(Math.log2(l.rpm)); this.gains.push({ gain: gains[i].gain, was: 0 }); this.level.push(0); }); }
  /** shares of the loops for revs given as log2, times `gain` */
  share(l: number, gain: number): void {
    const { at, level } = this, n = at.length;
    for (let i = 0; i < n; i++) level[i] = 0;
    if (l <= at[0]) { level[0] = gain; return; }
    if (l >= at[n - 1]) { level[n - 1] = gain; return; }
    let i = 0;
    while (l > at[i + 1]) i++;
    const b = ease(l, at[i], at[i + 1]), a = 1 - b, k = gain / Math.sqrt(a * a + b * b + 2 * this.alike * a * b);   // half alike, half their own: as loud in between as at the ends
    level[i] = a * k; level[i + 1] = b * k;
  }
  apply(now: number, first = 0): void {
    for (let i = first; i < this.gains.length; i++) {
      const g = this.gains[i], v = this.level[i], d = Math.abs(v - g.was);
      if (d === 0 || (d < 0.025 * g.was + 0.0005 && v !== 0)) continue;
      g.was = v;
      g.gain.setTargetAtTime(v, now, 0.045);
    }
  }
}

const table = (x: number, xs: readonly number[], ys: readonly number[]): number => { let i = 0; while (i < xs.length - 2 && x > xs[i + 1]) i++; return mix(ys[i], ys[i + 1], clamp((x - xs[i]) / (xs[i + 1] - xs[i]), 0, 1)); };
// how loud the exhaust and the engine itself are by revs, in dB: pulling, and pushed along
const REVS = [800, 1500, 2500, 4000, 5600, 7300] as const, ON = [-3.5, 0.5, 3, 5, 6.5, 8] as const, OFF = [-3.5, -4, -3.5, -3, -2, -0.5] as const;
const GRASS = 4, ROCK = 5, FAINT = 1e-4;

interface Noise { name: string; gain: Knob | null; rate: Knob | null; now: number }
/** noises that have to be there as soon as it rolls or slides */
const SOON = ["roll", "air", "squeal_deep", "squeal_high"] as const;

/** Everything that turns while somebody drives. It is put together piece by piece while nobody does, so that getting in costs no frame; its loops can run only once. */
class Rig {
  readonly speed: Knob;
  pull!: Row; push!: Row; bayPull!: Row; bayPush!: Row; idle!: Knob;
  /** road, air, gears, squeal: long loops, each made once it is heard for the first time */
  readonly noises: Noise[] = [];
  private readonly turn: ConstantSourceNode;
  private readonly all: AudioBufferSourceNode[] = []; private readonly nodes: AudioNode[] = [];
  private readonly todo: (() => void)[] = []; private done = 0;

  constructor(private readonly desk: Desk, private readonly bank: Bank, exhaust: AudioNode, bay: AudioNode, private readonly chance: () => number) {
    const c = desk.ctx, todo = this.todo;
    this.turn = c.createConstantSource();
    this.turn.offset.value = 0;
    this.speed = new Knob(this.turn.offset, 860 / 120, 0.035);
    // one number, cycles a second, drives the speed of every engine loop: they can't get out of step
    const engine = (s: Sample, to: AudioNode, into: GainNode[]) => () => {
      const g = c.createGain(), n = loop(c, s, g), k = c.createGain();
      g.gain.value = 0; g.connect(to);
      k.gain.value = 1 / s.fc; n.playbackRate.value = 0; this.turn.connect(k).connect(n.playbackRate);
      this.all.push(n); this.nodes.push(g, k); into.push(g);
    };
    const row = (start: string, to: AudioNode, alike: number, done: (r: Row) => void, first?: Sample) => {
      const l = bank.row(start), g: GainNode[] = [];
      for (const s of l) todo.push(engine(s, to, g));
      todo.push(() => done(first ? new Row([first, ...l], [still[0], ...g], alike) : new Row(l, g, alike)));
    };
    const idle = bank.get("ex_idle"), still: GainNode[] = [];
    todo.push(engine(idle, exhaust, still), () => { this.idle = new Knob(still[0].gain, 0, 0.05); });
    row("ex_on_", exhaust, 0.6, (r) => { this.pull = r; }, idle); row("ex_off_", exhaust, 0.6, (r) => { this.push = r; }, idle);
    row("bay_on_", bay, 0.5, (r) => { this.bayPull = r; }); row("bay_off_", bay, 0.5, (r) => { this.bayPush = r; });
    for (const name of ["roll", "roll_wet", "roll_soft", "air", "gears", "squeal_deep", "squeal_high", "slide_soft"]) this.noises.push({ name, gain: null, rate: null, now: 0 });
  }

  /** one more piece; true once there are none left */
  more(): boolean { if (this.done < this.todo.length) this.todo[this.done++](); return this.done === this.todo.length; }

  /** a noise this loud and this fast; it is asked for even if it isn't awake yet */
  noise(i: number, gain: number, rate: number, now: number): void {
    const n = this.noises[i];
    n.now = gain;
    if (gain < FAINT) { n.gain?.to(0, now); return; }
    if (!this.bank.has(n.name)) return;
    if (!n.gain) {
      const g = this.desk.ctx.createGain(), s = loop(this.desk.ctx, this.bank.get(n.name), g);
      g.gain.value = 0; g.connect(this.desk.coupe); this.all.push(s); this.nodes.push(g);
      n.gain = new Knob(g.gain, 0, 0.06); n.rate = new Knob(s.playbackRate, rate, 0.08);
      s.start(now, s.loopStart + 0.7 * (s.loopEnd - s.loopStart) * this.chance());
    }
    n.gain.to(gain, now); n.rate!.to(rate, now);
  }

  start(): void {
    while (!this.more()) { /* somebody was quicker */ }
    const at = this.desk.ctx.currentTime + 0.02;
    for (const n of this.all) n.start(at, n.loopStart);
    this.turn.start(at);
  }

  stop(at: number): void {
    const { all, nodes } = this;
    for (const n of all) n.stop(at);
    this.turn.stop(at);
    all[0].onended = () => { for (const n of nodes) n.disconnect(); for (const n of all) n.disconnect(); };
  }
}

/** The coupe: engine, gears, tyres, wind, knocks. Its loops exist only while somebody drives. */
export class Coupe {
  readonly gears = new Gears();
  /** the one that runs, and the one for the next drive */
  private live: Rig | null = null; private next: Rig | null = null; private rest = 0;
  private on = false;
  /** seconds since the key was turned; the engine is only heard by its loops once it has caught */
  private since = 0;
  private starter: AudioParam | null = null;
  private readonly shots: Shots; private readonly pipe: Shots;
  private readonly tail: BiquadFilterNode; private readonly aside: StereoPannerNode; private readonly lid: BiquadFilterNode;
  private readonly exhaust: Knob; private readonly dull: Knob; private readonly bay: Knob; private readonly lidDull: Knob; private readonly pan: Knob;
  private readonly exhaustIn: GainNode; private readonly bayIn: GainNode;
  private readonly wheels = [0, 0, 0, 0];
  private thumped = 0; private crashed = 0; private flew = false; private squeals = 0; private pops = 0; private nextPop = 0; private lastOne = -1; private clock = 0;
  private handOn = false; private ground = 1; private revsAt = 0;

  constructor(private readonly desk: Desk, private readonly bank: Bank, private readonly surface: (x: number, z: number) => number, private readonly wet: () => number, private readonly chance: () => number = Math.random) {
    const c = desk.ctx;
    this.shots = new Shots(c, desk.coupe, 10);
    this.tail = c.createBiquadFilter(); this.tail.type = "lowpass"; this.tail.Q.value = 0.4;
    this.lid = c.createBiquadFilter(); this.lid.type = "lowpass"; this.lid.Q.value = 0.4;
    this.aside = c.createStereoPanner();
    this.exhaustIn = c.createGain(); this.bayIn = c.createGain();
    this.exhaustIn.connect(this.tail).connect(this.aside).connect(desk.coupe);
    this.bayIn.connect(this.lid).connect(desk.coupe);
    this.pipe = new Shots(c, this.exhaustIn, 6);
    this.exhaust = new Knob(this.exhaustIn.gain, 1, 0.08); this.bay = new Knob(this.bayIn.gain, 0.3, 0.08);
    this.dull = new Knob(this.tail.frequency, 18000, 0.08); this.lidDull = new Knob(this.lid.frequency, 9000, 0.08); this.pan = new Knob(this.aside.pan, 0, 0.08);
  }

  /** the gear one hears, for the line at the bottom of the screen */
  get gear(): number { return this.gears.gear; }

  private one(name: string, count: number): string { let i = Math.floor(this.chance() * count); if (i === this.lastOne) i = (i + 1) % count; this.lastOne = i; return `${name}_${i}`; }

  /** every frame: what happens at a moment */
  frame(dt: number, d: Driven): void {
    const { car } = d, now = this.desk.ctx.currentTime;
    this.clock += dt;
    if (d.on !== this.on) {
      this.on = d.on;
      if (d.on) this.getIn(); else this.getOut(now);
    }
    if (!this.on) {
      if ((this.rest -= dt) < 0) { if (!this.next) this.next = new Rig(this.desk, this.bank, this.exhaustIn, this.bayIn, this.chance); else this.next.more(); }
      return;
    }
    this.since += dt;
    const p = d.pedals, g = this.gears, runs = this.since > 1.12;
    g.step(dt, car.u, runs ? p.gas : 0, runs ? p.brake : p.brake, p.hand, car.air);
    // revs are what one hears best: twice as often as the rest
    if (now - this.revsAt > 0.028) { this.revsAt = now; this.live!.speed.to(g.heard / 120, now); }
    if (g.changed) {
      this.pipe.play(this.bank.get(this.one("claw", 2)).buffer, 0.10 + 0.12 * g.pulled, 0.95 + 0.1 * this.chance());
      if (g.changed > 0 && g.pulled > 0.5) this.pipe.play(this.bank.get(this.one("cut", 3)).buffer, (0.2 + 0.4 * g.pulled) * ease(g.rpm, 2600, 6500), 0.95 + 0.1 * this.chance(), 0, 0.012);
    }
    if (g.lifted > 0.25 && this.chance() < 0.45 + 0.5 * g.lifted) { this.pops = 1 + Math.floor(this.chance() * (1.5 + 5 * g.lifted)); this.nextPop = this.clock + 0.12 + 0.2 * this.chance(); }
    if (this.pops > 0 && this.clock > this.nextPop) {
      if (p.gas > 0.2 || g.rpm < 2100) this.pops = 0;
      else { this.pops--; this.nextPop = this.clock + 0.05 + 0.42 * this.chance() ** 2; this.pipe.play(this.bank.get(this.one("pop", 6)).buffer, (0.16 + 0.42 * this.chance() ** 2) * ease(g.rpm, 1500, 5000), 0.88 + 0.26 * this.chance(), 0.3 * (this.chance() - 0.5)); }
    }
    // wheels: a kerb or a hole moves them fast
    let hard = 0;
    for (let i = 0; i < 4; i++) { const w = car.wheels[i], s = Math.abs(w - this.wheels[i]) / Math.max(dt, 0.004); this.wheels[i] = w; if (s > hard) hard = s; }
    if (this.flew && !car.air) hard = Math.max(hard, 2.2);
    this.flew = car.air;
    if (hard > 0.42 && this.clock - this.thumped > 0.085) { this.thumped = this.clock; const k = clamp(hard / 2.4, 0.1, 1); this.shots.play(this.bank.get(this.one("thump", 5)).buffer, 0.06 + 0.75 * k ** 1.3, 1.12 - 0.22 * k + 0.1 * this.chance(), 0.24 * (this.chance() - 0.5)); }
    if (car.crash > 0.35 && this.clock - this.crashed > 0.22) {
      this.crashed = this.clock;
      const c = car.crash, k = clamp(c / 9, 0.05, 1);
      this.shots.play(this.bank.get(this.one("knock", 3)).buffer, 0.2 + 0.8 * Math.min(1, c / 4), 0.9 + 0.2 * this.chance());
      if (c > 2.2) this.shots.play(this.bank.get(this.one("crash_sheet", 2)).buffer, 0.18 + 0.4 * k, 0.94 + 0.16 * this.chance());
      if (c > 4.5) this.shots.play(this.bank.get("crash_metal").buffer, 0.25 + 0.5 * k, 0.94 + 0.12 * this.chance());
      if (c > 7) this.shots.play(this.bank.get("crash_hard").buffer, 0.35 + 0.55 * k, 0.95 + 0.1 * this.chance());
    }
    if (p.hand !== this.handOn) { this.handOn = p.hand; if (p.hand && car.speed < 2) this.shots.play(this.bank.get("handbrake").buffer, 0.5, 1, -0.05); }
  }

  /** some 18 times a second: everything that glides */
  tick(d: Driven, ear: Ear): void {
    if (!this.on || !this.live) return;
    const { car } = d, rig = this.live, now = this.desk.ctx.currentTime, g = this.gears, v = car.speed, bonnet = d.view === 2, wet = this.wet();
    // ---- engine: until it has caught one hears the starter; then the loops come up under it
    const up = this.since > 2.95 ? 1 : p01((this.since - (d.pedals.gas > 0 || Math.abs(car.u) > 1 ? 1.1 : 2.0)) / 0.95);
    if (this.starter && this.since > 1.1) { if (this.since > 2.7) this.starter = null; else if (d.pedals.gas > 0) this.fadeStarter(now); }
    const l = Math.log2(g.rpm), pull = Math.sqrt(clamp(g.load, 0, 1)), k = 1 / Math.sqrt(pull * pull + (1 - pull) ** 2 + 1.2 * pull * (1 - pull));
    rig.pull.share(l, up * pull * k * db(table(g.rpm, REVS, ON))); rig.push.share(l, up * (1 - pull) * k * db(table(g.rpm, REVS, OFF)));
    rig.idle.to(rig.pull.level[0] + rig.push.level[0], now);
    rig.pull.apply(now, 1); rig.push.apply(now, 1);
    rig.bayPull.share(l, up * (0.25 + 0.75 * pull) * db(table(g.rpm, REVS, ON) - 2)); rig.bayPush.share(l, up * (1 - pull) * db(table(g.rpm, REVS, OFF) - 3));
    rig.bayPull.apply(now); rig.bayPush.apply(now);
    // ---- where one is: behind the car the pipes, on the bonnet the wind and, far behind, the engine
    const dx = ear.x - car.x, dz = ear.z - car.z, far = Math.max(1, Math.hypot(dx, dz)), s = Math.sin(car.yaw), c = Math.cos(car.yaw), behind = clamp(0.5 - (dx * s + dz * c) / far / 2, 0, 1), side = clamp(((car.x - 2 * s - ear.x) * Math.cos(ear.yaw) - (car.z - 2 * c - ear.z) * Math.sin(ear.yaw)) / far, -1, 1);
    const near = clamp(6.2 / far, 0.5, 1.15);
    this.exhaust.to(bonnet ? db(-6.5) : near * mix(db(-5.5), 1, behind), now); this.dull.to(bonnet ? 2100 : mix(3200, 18000, behind * behind), now);
    this.bay.to(bonnet ? db(-11) : near * db(-12), now); this.lidDull.to(bonnet ? 2600 : 9000, now);
    this.pan.to(bonnet ? 0 : 0.35 * side, now);
    // ---- road and air
    this.ground = this.surface(car.x, car.z);
    const soft = this.ground === GRASS || this.ground === ROCK, roll = Math.min(1.9, (v / 18) ** (v < 18 ? 1.4 : 0.8)) * (car.air ? 0.05 : 1) * (bonnet ? 1 : near), w = ease(wet, 0.12, 0.6), set = (i: number, gain: number, rate: number) => rig.noise(i, gain, rate, now);
    for (const n of SOON) this.bank.has(n);
    set(0, soft ? 0 : db(-5) * roll * (1 - 0.5 * w), 0.78 + 0.22 * (v / 18));
    set(1, soft ? 0 : db(-2) * roll * w, 0.82 + 0.18 * (v / 14));
    set(2, soft ? db(-1) * Math.min(1.6, (v / 8) ** 1.1) * (car.air ? 0.05 : 1) : 0, 0.8 + 0.2 * (v / 8));
    set(3, (bonnet ? db(1.5) : db(-6.5)) * Math.min(1.5, (v / 30) ** 2.4), 0.82 + 0.18 * (v / 30));
    set(4, up * db(bonnet ? -16 : -19) * Math.min(1, v / 9) * (g.gear < 0 ? 4.5 : 0.35 + 0.65 * g.load), Math.min(3, (v / 20) * (g.gear < 0 ? 2.6 : 1)) + 0.02);
    // ---- tyres that slide: a cornering tyre sings deeper than one that spins or locks; water takes the song away
    const slip = v > 1.5 && !car.air ? Math.max(car.slide, d.pedals.brake > 0.9 && v > 7 && !soft ? 0.16 : 0) : d.pedals.gas > 0.8 && v < 4 ? car.slide : 0;
    this.squeals += (slip - this.squeals) * (slip > this.squeals ? 0.55 : 0.3);
    const cry = this.squeals < 0.03 ? 0 : this.squeals ** 0.8 * Math.min(1, 0.3 + v / 9), lock = d.pedals.hand || d.pedals.gas > 0.7 ? 0.75 : 0.3, song = 0.88 + 0.16 * Math.min(1, v / 22) + 0.03 * Math.sin(this.clock * 7.3) + 0.02 * Math.sin(this.clock * 17.9);
    set(5, soft ? 0 : db(8) * cry * (1 - lock * 0.7) * (1 - 0.85 * w), song); set(6, soft ? 0 : db(6.5) * cry * lock * (1 - 0.85 * w), song + 0.03); set(7, soft ? db(5) * cry : w * db(1) * cry, 0.9 + 0.2 * Math.min(1, v / 15));
  }

  private fadeStarter(now: number): void { this.starter!.setTargetAtTime(0, now, 0.12); this.starter = null; }

  private getIn(): void {
    if (this.live) this.live.stop(this.desk.ctx.currentTime);
    this.gears.reset(); this.since = -0.34; this.wheels.fill(0); this.squeals = this.pops = 0; this.thumped = this.clock + 0.4; this.handOn = true;
    this.live = this.next ?? new Rig(this.desk, this.bank, this.exhaustIn, this.bayIn, this.chance); this.next = null;
    this.live.start();
    this.shots.play(this.bank.get("door_shut").buffer, 0.55, 1, -0.1, 0.02);
    this.starter = this.pipe.play(this.bank.get("start").buffer, db(-6), 1, 0, 0.34);
  }

  private getOut(now: number): void {
    const live = this.live!; this.live = null; this.rest = 1.5;
    if (this.starter) this.fadeStarter(now);
    for (const r of [live.pull, live.push, live.bayPull, live.bayPush]) { r.level.fill(0); r.apply(now); }
    live.idle.to(0, now, 0.03);
    for (const n of live.noises) n.gain?.to(0, now, 0.03);
    this.pipe.play(this.bank.get("stop").buffer, db(-6));
    this.shots.play(this.bank.get("door_open").buffer, 0.5, 1, 0.1, 0.25); this.shots.play(this.bank.get("door_shut").buffer, 0.5, 0.98, 0.15, 1.35);
    live.stop(now + 0.5);
  }
}

const p01 = (v: number): number => { const t = clamp(v, 0, 1); return Math.sin((t * Math.PI) / 2); };
