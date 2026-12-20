import { loop, type Bank } from "./bank";
import { clamp, db, ease, Knob, mix, type Desk } from "./desk";
import { EarMap, Is, LAYERS } from "./map";
import type { Ear } from "./coupe";

/** hour and weather (env.ts) */
export interface Sky { hours: number; night: number; wetness: number; marine: number }
export interface Lights { state(group: string): { light: string; left: number } }

/** how much goes on in the streets, hour by hour */
const BUSY = [0.34, 0.24, 0.17, 0.12, 0.15, 0.3, 0.6, 0.88, 1, 0.95, 0.92, 0.95, 1, 1, 0.97, 1, 1, 1, 0.98, 0.9, 0.78, 0.68, 0.57, 0.45];
const hourly = (t: readonly number[], h: number): number => { const i = Math.floor(h) % 24; return mix(t[i], t[(i + 1) % 24], h - Math.floor(h)); };
/** 1 between two hours, softly in and out; may run over midnight */
const between = (h: number, a: number, b: number, soft = 0.7): number => { const k = (((h - a) % 24) + 24) % 24, long = (((b - a) % 24) + 24) % 24; return k > long ? 0 : ease(Math.min(k, long - k), 0, soft); };

/** the wind off the ocean: from late morning until midnight, stronger when it brings the fog */
const breeze = (h: number, sea: number): number => (0.45 + 0.55 * between(h, 11, 0.8, 3.5)) * (0.7 + 0.6 * sea);

/** A bed: a loop that only runs while it is heard, and that breathes: every so often it comes a little nearer or goes a little farther off. */
class Bed {
  private node: AudioBufferSourceNode | null = null;
  private readonly gain: GainNode; private readonly knob: Knob;
  private quiet = 0; private breath = 0.85; private to_ = 0.85; private next = 0;
  constructor(private readonly desk: Desk, private readonly bank: Bank, private readonly name: string, private readonly level: number, private readonly chance: () => number, private readonly depth = 0.45, private readonly rate = 1) { this.gain = desk.ctx.createGain(); this.gain.connect(desk.town); this.knob = new Knob(this.gain.gain, 0, 0.5); }
  /** `v`: 0 to 1 and a little above */
  set(v: number, dt: number): void {
    if ((this.next -= dt) < 0) { this.next = 7 + 16 * this.chance(); this.to_ = 1 - this.depth * this.chance(); }
    this.breath += (this.to_ - this.breath) * Math.min(1, dt * 0.35);
    const now = this.desk.ctx.currentTime, on = v > 0.004 && this.bank.has(this.name);
    if (on && !this.node) { const s = this.bank.get(this.name); this.node = loop(this.desk.ctx, s, this.gain); this.node.playbackRate.value = this.rate; this.node.start(now, s.from + this.chance() * (s.to - s.from)); }
    this.knob.to(on ? v * this.level * this.breath : 0, now);
    this.quiet = on ? 0 : this.quiet + dt;
    if (this.node && this.quiet > 3) { this.node.stop(); this.node.disconnect(); this.node = null; }
  }
}

/** Something that sounds at a place in the street: a crossing's post, the door of a bar. */
class Spot {
  key = -1; x = 0; z = 0; what = 0; far = 1e9;
  readonly filter: BiquadFilterNode; private readonly gain: GainNode; private readonly side: StereoPannerNode;
  readonly loud: Knob; readonly cut: Knob; private readonly pan: Knob;
  private nodes: AudioBufferSourceNode[] = []; private names: [string, number][] = [];
  constructor(private readonly desk: Desk) {
    const c = desk.ctx;
    this.filter = c.createBiquadFilter(); this.filter.type = "lowpass"; this.filter.Q.value = 0.4; this.gain = c.createGain(); this.side = c.createStereoPanner();
    this.filter.connect(this.gain).connect(this.side).connect(desk.town);
    this.loud = new Knob(this.gain.gain, 0, 0.12); this.cut = new Knob(this.filter.frequency, 6000, 0.12); this.pan = new Knob(this.side.pan, 0, 0.1);
  }
  start(bank: Bank, names: [string, number][], chance: () => number): void {
    const c = this.desk.ctx;
    this.names = names;
    for (const [name, gain] of names) { const s = bank.get(name), g = c.createGain(), n = loop(c, s, g); g.gain.value = gain; g.connect(this.filter); n.start(c.currentTime, s.from + chance() * (s.to - s.from)); n.onended = () => g.disconnect(); this.nodes.push(n); }
  }
  /** what it plays must not go to sleep */
  keep(bank: Bank): void { if (this.key >= 0) for (const n of this.names) bank.has(n[0]); }
  stop(): void { const t = this.desk.ctx.currentTime; this.loud.to(0, t, 0.06); for (const n of this.nodes) n.stop(t + 0.4); this.nodes = []; this.key = -1; }
  aim(ear: Ear): number { const dx = this.x - ear.x, dz = this.z - ear.z, flat = Math.max(0.3, Math.hypot(dx, dz)); this.pan.to(clamp(((dx * Math.cos(ear.yaw) - dz * Math.sin(ear.yaw)) / flat) * 0.8 * Math.min(1, flat / 3), -0.8, 0.8), this.desk.ctx.currentTime); return (this.far = Math.hypot(flat, ear.up)); }
}

const SIDE = 0.8;

/** Far things that are heard for a while: a few places in turn, each with the air in between. They stay where they are, or go their way, while she turns her head. */
class Distance {
  private readonly places: { gain: GainNode; air: BiquadFilterNode; pan: StereoPannerNode; knob: Knob; from: number; to: number; at: number; long: number }[] = [];
  private next = 0;
  constructor(private readonly desk: Desk, private readonly bank: Bank, to: AudioNode, count: number) {
    const c = desk.ctx;
    for (let i = 0; i < count; i++) { const pan = c.createStereoPanner(), p = { gain: c.createGain(), air: c.createBiquadFilter(), pan, knob: new Knob(pan.pan, 0, 0.12), from: 0, to: 0, at: 0, long: 0 }; p.air.type = "lowpass"; p.air.Q.value = 0.3; p.gain.connect(p.air).connect(p.pan).connect(to); this.places.push(p); }
  }
  /** from which direction (radians, as a camera's yaw), and to which it goes while it lasts */
  play(name: string, gain: number, cut: number, yaw: number, from: number, to = from, rate = 1, wait = 0): void {
    const c = this.desk.ctx, p = this.places[(this.next = (this.next + 1) % this.places.length)];
    if (p.at + p.long > c.currentTime) return;                                           // never one on top of another
    if (!this.bank.has(name)) { void this.bank.wake(name)?.then(() => { if (this.bank.has(name)) this.play(name, gain, cut, yaw, from, to, rate, wait); }); return; }
    const s = c.createBufferSource(), b = this.bank.get(name).buffer, at = c.currentTime + wait;
    s.buffer = b; s.playbackRate.value = rate;
    p.gain.gain.value = gain; p.air.frequency.value = cut; p.from = from; p.to = to; p.at = at; p.long = b.duration / rate;
    p.knob.to(Math.sin(from - yaw) * SIDE, c.currentTime, 0.004);
    s.connect(p.gain); s.start(at);
  }
  turn(yaw: number): void {
    const now = this.desk.ctx.currentTime;
    for (const p of this.places) { const t = (now - p.at) / p.long; if (t < 1 && p.long > 0.5) p.knob.to(Math.sin(mix(p.from, p.to, clamp(t, 0, 1)) - yaw) * SIDE, now); }
  }
}

/** the strokes a gripman gives the gong, seconds */
const GONGS = [[0, 0.42], [0, 0.24, 0.48], [0, 0.42, 0.62, 0.84], [0, 0.2, 0.4, 0.82, 1.02], [0, 0.5, 0.72, 0.94, 1.36, 1.58]];
/** The city around her: beds by place and hour, things that come now and then, posts that tick and doors behind which there is music. */
export class Town {
  /** what it is like here (map.ts), gliding */
  readonly here = new Float32Array(LAYERS);
  private readonly raw = new Float32Array(LAYERS);
  private readonly city: Bed; private readonly far: Bed; private readonly wind: Bed; private readonly ridge: Bed; private readonly leaves: Bed; private readonly birds: Bed; private readonly bay: Bed; private readonly cricket: Bed; private readonly hum: Bed; private readonly cable: Bed;
  private readonly posts: Spot[]; private readonly bars: Spot[]; private readonly mouths: Spot[];
  /** Sutro Tower: its steel in the wind, and the house at its foot */
  private readonly mast: Spot; private readonly station: Spot;
  private readonly off: Distance;
  private started = false; private clock = 0; private sought = 0; private gust = 0.5; private gustTo = 0.5; private gustNext = 0; private hush = 9; private horn = 14; private second = 0; private turn = 0;
  /** what came last, for tests */
  last = "";
  private readonly near: { q: number; far: number; x: number; z: number; what: number }[] = [];

  constructor(private readonly desk: Desk, private readonly bank: Bank, private readonly map: EarMap, private readonly sky: Sky, private readonly lights: Lights | null, private readonly chance: () => number = Math.random) {
    const bed = (name: string, level: number, depth?: number, rate?: number) => new Bed(desk, bank, name, level, chance, depth, rate);
    // loops lie at -26 (birds and crickets -30, leaves and water -28) LUFS
    this.city = bed("bed_city", db(-5), 0.4); this.far = bed("bed_far", db(-10), 0.35); this.wind = bed("bed_wind", db(-6), 0.3); this.ridge = bed("bed_wind", db(-6.5), 0.55, 0.81); this.leaves = bed("bed_leaves", db(-7), 0.3); this.birds = bed("bed_birds", db(-5), 0.75);
    this.bay = bed("bed_bay", db(-7), 0.3); this.cricket = bed("loop_cricket", db(-13), 0.9); this.hum = bed("loop_hum", db(-13), 0.3); this.cable = bed("loop_cable", db(-10), 0.2);
    this.posts = [new Spot(desk), new Spot(desk)]; this.bars = [new Spot(desk), new Spot(desk)]; this.mouths = [new Spot(desk)]; this.mast = new Spot(desk); this.station = new Spot(desk);
    for (const s of [this.mast, this.station]) [s.x, s.z] = map.mast;
    this.off = new Distance(desk, bank, desk.town, 14);
  }

  /** Some nine times a second, in two halves. `duck`: how much of all this gets past one's own engine. */
  tick(dt: number, ear: Ear, duck: number): void {
    this.clock += dt;
    if ((this.turn ^= 1)) this.beds(dt * 2, ear, duck); else { this.places(dt * 2, ear, duck); this.events(dt * 2, ear, duck); }
  }

  private beds(dt: number, ear: Ear, duck: number): void {
    const { sky, here, raw } = this, h = sky.hours, act = hourly(BUSY, h), k = this.started ? Math.min(1, dt * 0.8) : 1;
    this.map.read(ear.x, ear.z, raw);
    for (let i = 0; i < LAYERS; i++) here[i] += (raw[i] - here[i]) * k;
    this.started = true;
    if ((this.gustNext -= dt) < 0) { this.gustNext = 2 + 6 * this.chance(); this.gustTo = this.chance() ** 1.4; }
    this.gust += (this.gustTo - this.gust) * Math.min(1, dt * 0.5);
    const up = ease(ear.up, 6, 70), peak = here[Is.peak], day = between(h, 5.4, 19.6, 1.3), dawn = 1 + 0.7 * between(h, 5.2, 8.6, 1), sea = sky.marine, blow = breeze(h, sea) + 0.3 * peak * sea, dry = 1 - 0.75 * ease(sky.wetness, 0.3, 0.8);
    this.city.set(duck * act * clamp(0.12 + 0.6 * here[Is.towers] + 0.55 * here[Is.near] + 0.25 * here[Is.bars] * between(h, 11, 1.5, 2) - 0.3 * here[Is.green], 0.02, 1.1) * (1 - 0.55 * up), dt);
    this.far.set(duck * (0.3 + 0.7 * act) * (0.35 + 0.55 * here[Is.roar] + 0.25 * here[Is.high] + 0.3 * peak + 0.35 * up), dt);
    // on the ridge a second, deeper one lies under it with gusts of its own: one alone would be known by heart after a minute
    this.ridge.set(duck * peak * blow * (0.4 + 0.9 * (1 - this.gust) * this.gustTo + 0.35 * this.gust), dt);
    this.wind.set(duck * clamp(ease(here[Is.high], 0.2, 1) * 0.85 + 0.25 * here[Is.bay] + 0.85 * up + 0.12 * here[Is.towers], 0, 1.2) * blow * (0.45 + 0.75 * this.gust) * (1 + 0.45 * this.gust * peak), dt);
    this.leaves.set(duck * clamp(here[Is.green] * 1.1 - 0.08, 0, 1) * (0.35 + 0.65 * this.gust) * (0.6 + 0.4 * blow) * (1 - up) * (1 - 0.72 * peak), dt);                // up there only grass and scrub
    this.birds.set(duck * day * dawn * dry * ease(here[Is.green], 0.18, 0.75) * (1 - 0.8 * up) * (1 - 0.6 * peak), dt);
    this.bay.set(duck * ease(here[Is.bay], 0.25, 1) * (1 - 0.7 * up), dt);
    this.cricket.set(duck * sky.night * dry * ease(here[Is.green], 0.4, 0.9) * (1 - ease(sea, 0.3, 0.7)) * between(h, 19.5, 2.5, 1) * (1 - up), dt);
    this.hum.set(duck * ease(here[Is.wires], 0.55, 1) * (0.6 + 0.4 * ease(sky.wetness, 0.2, 0.7) + 0.4 * sea) * (1 - up), dt);
    this.cable.set(duck * ease(here[Is.cable], 0.35, 1) * between(h, 6.2, 0.4, 0.2) * (1 - up), dt);
  }

  /** the nearest posts, doors and mouths keep their voices as long as they stay the nearest */
  private seek(list: "posts" | "bars" | "mouths", spots: Spot[], ear: Ear, reach: number, fits: (q: number, what: number) => boolean): void {
    const near = this.near;
    near.length = 0;
    this.map.around(this.map[list], ear.x, ear.z, reach, (q, far, x, z, what) => { if (fits(q, what)) { near.push({ q, far, x, z, what }); if (near.length > spots.length) { let k = 0; for (let i = 1; i < near.length; i++) if (near[i].far > near[k].far) k = i; near.splice(k, 1); } } });
    for (const s of spots) if (s.key >= 0 && !near.some((n) => n.q === s.key)) s.stop();
    for (const n of near) if (!spots.some((s) => s.key === n.q)) { const s = spots.find((s) => s.key < 0); if (s) { s.key = n.q; s.x = n.x; s.z = n.z; s.what = n.what; if (!this.open(list, s)) s.key = -1; } }
  }

  /** false if its sounds aren't awake yet: then it opens the next time */
  private open(list: "posts" | "bars" | "mouths", s: Spot): boolean {
    if (!this.bank.has(list === "mouths" ? "loop_tunnel" : list === "posts" ? "loop_walk" : "loop_people")) return false;
    if (list === "mouths") { s.start(this.bank, [["loop_tunnel", 1]], this.chance); return true; }
    if (list === "posts") { s.start(this.bank, [["loop_walk", 1]], this.chance); s.cut.to(5200, this.desk.ctx.currentTime); return true; }
    // a restaurant has people, a bar music too, each its own
    const song = s.what > 0 && s.what !== 1 ? `loop_song_${s.key & 1}` : "";
    if (song && !this.bank.has(song)) return false;
    s.start(this.bank, song ? [["loop_people", 0.7], [song, 1]] : [["loop_people", 0.85]], this.chance);
    return true;
  }

  private places(dt: number, ear: Ear, duck: number): void {
    const now = this.desk.ctx.currentTime, h = this.sky.hours, late = between(h, 17.2, 1.8, 0.8), low = ear.up < 12;
    if ((this.sought -= dt) < 0) {
      this.sought = 0.5;
      // one crossing in three has posts that can be heard
      this.seek("posts", this.posts, ear, low && this.lights ? 17 : 0, (_q, g) => (Math.imul(g + 7, 2654435761) >>> 0) % 100 < 36);
      this.seek("bars", this.bars, ear, low && late > 0 ? 34 : 0, (_q, what) => what >= 1 && (what > 1 || h < 22.6 && h > 12));
      this.seek("mouths", this.mouths, ear, low ? 85 : 0, () => true);
      for (const s of this.bars) s.keep(this.bank);
      for (const s of this.mouths) s.keep(this.bank);
      this.stand(this.mast, ear, "loop_mast", 420); this.stand(this.station, ear, "loop_station", 130);
    }
    // one knock a second, kept by the clock of the sound itself: an ear hears a hundredth of a second
    const beat = now + 0.3 > this.second, wait = Math.max(0, this.second - now);
    if (beat) this.second = Math.max(this.second + 1, now + 0.7);
    for (const s of this.posts) {
      if (s.key < 0) continue;
      const far = s.aim(ear), l = this.lights!.state(this.map.groups[s.what]), walk = l.light === "green" && l.left > 11, k = duck * db(-17) * (3 / Math.max(2, far)) * ease(17 - far, 0, 5);
      s.loud.to(walk ? k : 0, now);
      if (beat && !walk) this.off.play("tick", k * 0.75, 4200, ear.yaw, Math.atan2(s.x - ear.x, s.z - ear.z), undefined, 1, wait);
    }
    for (const s of this.bars) {
      if (s.key < 0) continue;
      const far = s.aim(ear);
      s.loud.to(duck * late * db(-5) * (6 / Math.max(5, far)) ** 1.3 * ease(34 - far, 0, 12), now); s.cut.to(clamp(9000 / Math.max(4, far), 380, 1500), now);
    }
    for (const s of this.mouths) {
      if (s.key < 0) continue;
      const far = s.aim(ear), cars = s.what === 1;
      s.loud.to(duck * (cars ? db(-1) * (0.4 + 0.6 * hourly(BUSY, h)) : db(-10)) * (12 / Math.max(9, far)) ** 1.2 * ease(85 - far, 0, 35), now); s.cut.to(clamp((cars ? 26000 : 9000) / Math.max(8, far), 260, cars ? 2400 : 900), now);
    }
    if (this.mast.key >= 0) {
      // it is as high as it is wide around: from its foot on it falls off slowly
      const { mast, sky } = this, far = mast.aim(ear), blow = breeze(this.sky.hours, sky.marine);
      mast.loud.to(duck * db(1) * blow * (0.35 + 0.95 * this.gust) * (90 / Math.max(60, far)) * ease(420 - far, 0, 160), now); mast.cut.to(clamp(320000 / Math.max(60, far), 700, 4200), now);
    }
    if (this.station.key >= 0) { const far = this.station.aim(ear); this.station.loud.to(duck * db(-5) * (28 / Math.max(24, far)) * ease(130 - far, 0, 50), now); this.station.cut.to(clamp(60000 / Math.max(20, far), 450, 2600), now); }
  }

  /** something that always stands at its place: runs only while one is near enough */
  private stand(s: Spot, ear: Ear, name: string, reach: number): void {
    const near = Math.hypot(s.x - ear.x, s.z - ear.z, ear.up) < reach && this.bank.has(name);
    if (near && s.key < 0) { s.key = 0; s.start(this.bank, [[name, 1]], this.chance); } else if (!near && s.key >= 0) s.stop();
  }

  /** Things that come now and then. After each it is quiet for a while. */
  private events(dt: number, ear: Ear, duck: number): void {
    const { sky, here, chance } = this, h = sky.hours, act = hourly(BUSY, h), up = ease(ear.up, 6, 70), day = between(h, 6, 19.5, 0.8), yaw = ear.yaw, side = chance() * 6.283, way = side + 1.2 - 2.4 * chance();
    this.off.turn(yaw);
    // the foghorns keep their time: two notes, one after the other, as long as the fog is in
    if ((this.horn -= dt) < 0 && sky.marine > 0.32) {
      const g = duck * db(-14) * clamp(7000 / Math.hypot(this.map.bridge[0] - ear.x, this.map.bridge[1] - ear.z), 0.8, 1.7) * ease(sky.marine, 0.3, 0.75) * (0.55 + 0.35 * here[Is.high] + 0.3 * here[Is.bay] + 0.2 * up - 0.25 * here[Is.towers]);
      const [bx, bz] = this.map.bridge, to = Math.atan2(bx - ear.x, bz - ear.z);
      this.horn = 38 + 14 * chance();
      this.off.play("foghorn", g, 700, yaw, to, to, 0.84); if (chance() < 0.7) this.off.play("foghorn", g * 0.8, 800, yaw, to + 0.1, to + 0.1, 1.06, 8.5);
      this.last = "foghorn";
    }
    if ((this.hush -= dt) > 0) return;
    // times a minute each may come, here and now
    let d = chance() / (dt / 60);
    const come = (per: number): boolean => d < per || ((d -= per), false);
    const jump = (name: string) => { this.last = name; this.hush = 5 + 12 * chance(); };
    if (come(1.6 * ease(here[Is.cable], 0.15, 0.9) * between(h, 6.8, 23.6, 0.4))) { const g = duck * db(-8 - 9 * chance()), cut = 1800 + 4200 * chance(), p = GONGS[Math.floor(chance() * GONGS.length)], v = chance() < 0.5 ? "gong_0" : "gong_1", rate = 0.97 + 0.06 * chance(); for (const t of p) this.off.play(v, g * (0.7 + 0.4 * chance()), cut, yaw, side, side, rate, t); jump("gong"); }
    else if (come((0.9 * here[Is.green] + 0.1) * day * (1 - 0.6 * here[Is.towers]))) { this.off.play(`crow_${Math.floor(chance() * 3)}`, duck * db(-12 - 9 * chance()), 2200 + 3500 * chance(), yaw, side, way, 0.94 + 0.12 * chance()); jump("crow"); }
    else if (come((0.9 * here[Is.bay] + 0.13) * day)) { this.off.play(`gull_${Math.floor(chance() * 2)}`, duck * db(-13 - 9 * chance()), 2600 + 4000 * chance(), yaw, side, way, 0.92 + 0.14 * chance()); jump("gull"); }
    else if (come(0.16 * ease(here[Is.green], 0.2, 0.8) * day)) { this.off.play("parrots_0", duck * db(-11 - 7 * chance()), 5200, yaw, side, way, 0.97 + 0.08 * chance()); jump("parrots"); }
    else if (come(0.42 * (1 - ease(here[Is.towers], 0.15, 0.5)) * between(h, 6.5, 23.5, 1) * (1 - up))) { this.off.play(`dog_${Math.floor(chance() * 3)}`, duck * db(-15 - 9 * chance()), 900 + 1500 * chance(), yaw, side, side, 0.9 + 0.2 * chance()); jump("dog"); }
    else if (come(0.55 * act * (0.25 + here[Is.towers]))) { this.off.play(`horn_${Math.floor(chance() * 4)}`, duck * db(-26 - 7 * chance()), 900 + 900 * chance(), yaw, side, side, 0.92 + 0.14 * chance()); jump("horn"); }
    else if (come(0.13 * (0.5 + 0.5 * here[Is.roar]) * (0.5 + 0.5 * act))) { this.off.play("siren", duck * db(-15 - 6 * chance()), 1100 + 900 * chance(), yaw, side, way, 0.98 + 0.04 * chance()); this.last = "siren"; this.hush = 24 + 20 * chance(); }
    else if (come(0.12 * between(h, 6, 0.5, 0.5))) { this.off.play("jet", duck * db(-14 - 5 * chance()) * (1 - 0.4 * here[Is.towers]), 1800, yaw, side, side + 2.6, 0.88 + 0.16 * chance()); this.last = "jet"; this.hush = 20; }
  }
}
