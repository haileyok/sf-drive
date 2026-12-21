import "@babylonjs/core/Meshes/thinInstanceMesh";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { SpotLight } from "@babylonjs/core/Lights/spotLight";
import type { ClusteredLightContainer } from "@babylonjs/core/Lights/Clustered/clusteredLightContainer";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { Buffer } from "@babylonjs/core/Buffers/buffer";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../../core/env";
import type { Heights } from "../../core/heights";
import { MoverPlugin, type Movers } from "../../core/movers";
import { track } from "../../core/progress";
import { whenIdle } from "../../core/turns";
import { view } from "../../core/view";
import { farFile, type Manifest, loadManifest, loadProps, withFirst } from "../../props-dev/loader";
import { Gangs, type Hand, looks, placesOf, storeOf, type Troop } from "../../props-dev/gang";
import { plainLook } from "../../props-dev/plain";
import type { ShadeWish } from "../../props-dev/glb";
import { InstanceGlowPlugin } from "../instanceGlow";
import { SLOTS } from "../props";
import type { Signals } from "../signals";
import { byIntensity } from "../streetLights";
import { Network, type Approach, type Graph } from "./network";
import { Riders } from "./riders";
import { Sim, type Car } from "./sim";
import { NIGHT } from "../../core/accents";

/** Paint as it's seen on San Francisco's streets, with how common it is. */
const PAINT: [number, number][] = [
  [0xeceae5, 21], [0x17181b, 17], [0x4c5054, 15], [0x9ea2a5, 14], [0x2a2d31, 7], [0x1d2f4d, 7], [0x2f5b8c, 4], [0x6e1416, 5], [0xb3282a, 2],
  [0x35443a, 2], [0x5d6b52, 1], [0x8a7d66, 2], [0xc9c0ad, 2], [0x7f3a1d, 1], [0xd9a520, 0.5], [0x71858f, 2],
];
const SUM = PAINT.reduce((a, b) => a + b[1], 0);
/** A paint as linear colour. */
const linear = (c: number): Float32Array => Float32Array.of(((c >> 16) / 255) ** 2.2, (((c >> 8) & 255) / 255) ** 2.2, ((c & 255) / 255) ** 2.2, 1);
const clamp = (v: number, most: number): number => Math.max(-most, Math.min(most, v));
const COLOUR = PAINT.map(([c]) => linear(c)), BARE = Float32Array.of(0, 0, 0, 1);
/** Share of the busiest hour, by hour of the day. The small hours are far busier than the city's (0.06 at three): a night here lasts five minutes, and streets without a car look like a fault. */
const HOURS = [0.5, 0.42, 0.36, 0.34, 0.36, 0.42, 0.55, 0.8, 1, 0.92, 0.82, 0.84, 0.88, 0.88, 0.9, 0.95, 1, 1, 0.98, 0.88, 0.8, 0.72, 0.64, 0.56];
/** Slot of a lamp -> what makes it shine. */
type Lamp = "head" | "tail" | "brake" | "left" | "right" | "reverse";
const LAMP: Record<string, Lamp> = { head: "head", head_light: "head", tail: "tail", tail_light: "tail", brake: "brake", blink_l: "left", blink_r: "right", reverse: "reverse" };
const MOST = 220, BEAMS = 20, REDS = 8;
/** Up to here a car is drawn with its close-up model, metres. */
const CLOSE = 20;
/** From where on the forms after LOD1 stand in: the middle one of four (3,000 triangles, dark panes, wheels as part of the body; later for a bus with its large panes), the last one. */
const MIDDLE = 45, MIDDLE_BUS = 90, LAST = 120, LAST_OF_THREE = 95;

interface Batch { mesh: Mesh; hand: Hand; lamp: Lamp | null; paint: Float32Array | null; glow: Float32Array | null; fresh: boolean }
/** Meshes that are always drawn together, at the same places. Babylon doesn't see them one by one (gang.ts). `id`: the number of each car, null for a shadow. */
interface Group extends Troop { batches: Batch[]; n: number; maps: Int32Array; casts: boolean; places: Buffer | null; id: Float32Array | null; fresh: boolean }
/** `far`, `close`: the file with LOD1 and coarser, the one with LOD0. `used`: when somebody was last near enough for LOD0, ms. */
interface Body { key: string; group: "car" | "van" | "bus"; far: Fetched; close: Fetched; used: number; shade: [Group, Group] | null; lods: (Group | null)[]; wheels: (Group | null)[] | null; inside: Inside | null; hubs: number[][]; radius: number; length: number; base: number; share: number }
/** The two doors of a body that has them apart, in the order of `doors` in the manifest. */
const DOORS = ["door_l", "door_r"];
/** What isn't part of the body in the close-up model of the car one drives: its steering wheel, which turns, somebody to drive it and its doors. `at`: middle of the wheel and how far it leans, radians; the hinge of a door. */
interface Inside { at: number[]; steer: (Group | null)[]; driver: (Group | null)[]; doors: { at: number[]; group: (Group | null)[] }[] }
type Fetched = "no" | "loading" | "yes";
/** What a car keeps between frames for its springs, wheels and the averaging of frames. */
interface Ride {
  id: number; pitch: number; roll: number; y: number; spin: number; v: number; m: Float32Array; seen: number; colour: Float32Array;
  /** the frame in which it was last put on the road; the one in which somebody last asked whether houses hide it, and the answer */
  posed: number; asked: number; hidden: boolean;
}

/** The car somebody drives (game/drive.ts), drawn along with the others. m = matrix of the body, lift = how far each wheel stands off its place.
 *  `turn`: written here, how far the steering wheel is turned, radians, to the right as the driver sees it. `driven`: a figure of one's own sits in it, so nobody else does.
 *  `door`: how far each stands open, radians, 0 = shut, about 1.1 at most. */
export interface Guest { body: number; paint: number; m: Float32Array; spin: number[]; steer: number; lift: number[]; brake: boolean; reverse: boolean; turn?: number; driven?: boolean; door?: { left: number; right: number } }

/** Rarer than ordinary cars: a sports car (the one the player has more than others), cabs, the vans of companies, a bus. */
const SHARE: Record<string, number> = { "car.v7": 0.5, "car.v11": 0.08, "car.v20": 0.15, "car.v21": 0.15, "car.v22": 0.3, "car.v12": 0.25, "car.v13": 0.25, "car.v14": 0.25, "car.v15": 0.25, "car.v16": 0.25, "car.v17": 0.25, "car.v18": 0.25, "car.v19": 0.2 };

/** Cars that drive: the simulation (sim.ts) around the viewer, and its picture. */
export class Traffic {
  sim: Sim | null = null;
  /** people on bicycles; their simulation has the same shape as the cars' */
  riders: Riders | null = null;
  readonly bodies: Body[] = [];
  on = true;
  guest: Guest | null = null;
  private guestId = 0;
  drawn = 0;
  /** milliseconds of the last frame's simulation and drawing preparation */
  cost = 0;
  private readonly rides = new Map<Car, Ride>();
  private readonly gangs: Gangs;
  private readonly beams: SpotLight[] = [];
  private readonly reds: SpotLight[] = [];
  private frame = 0;
  private lx = 1e9;
  private lz = 1e9;

  constructor(
    private readonly scene: Scene, private readonly env: Env, private readonly heights: Heights, private readonly signals: Signals,
    private readonly movers: Movers, private readonly shadows: CascadedShadowGenerator | null, lights: ClusteredLightContainer,
  ) {
    this.gangs = new Gangs(scene, shadows);
    for (let i = 0; i < BEAMS; i++) {
      const l = new SpotLight(`beam${i}`, new Vector3(0, -1000, 0), new Vector3(0, 0, 1), 1.0, 14, scene, true);
      l.diffuse = l.specular = new Color3(1, 0.95, 0.86);
      l.range = 34;
      l.intensity = 0;
      byIntensity(l);
      this.beams.push(l);
      lights.addLight(l);
    }
    // what tail and brake lamps throw on the road and on the next car: found among the reflections it would sparkle
    for (let i = 0; i < REDS; i++) {
      const l = new SpotLight(`red${i}`, new Vector3(0, -1000, 0), new Vector3(0, 0, 1), 2.85, 1, scene, true);
      l.diffuse = l.specular = new Color3(1, 0.035, 0.02);
      l.range = 12;
      l.intensity = 0;
      byIntensity(l);
      this.reds.push(l);
      lights.addLight(l);
    }
  }

  /** `shown`: when the first picture is there. Until then only what can't wait is fetched. */
  async init(shown: Promise<void> = Promise.resolve()): Promise<void> {
    void shown.then(() => { this.early = false; });
    const dir = "assets/props/", [graph, plan, manifest, laid, halts] = await Promise.all([
      fetch("data/roadgraph.json").then((r) => r.json() as Promise<Graph>), fetch("data/signals.json").then((r) => r.json() as Promise<{ intersections: { approaches: Approach[] }[] }>), withFirst(dir, loadManifest(dir)),
      fetch("data/turns.json").then((r) => (r.ok ? r.json() as Promise<Record<string, number[] | null>> : {})).catch(() => ({})),
      fetch("data/halts.json").then((r) => (r.ok ? r.json() as Promise<Record<string, number[]>> : {})).catch(() => ({})),
    ]);
    const kinds = manifest.kinds, split = Object.keys(kinds).filter((k) => /^car\.v\d+$/.test(k)), keys = split.length ? split : ["parked_car.v0"];
    this.manifest = manifest;
    for (const key of keys) {
      const e = kinds[key], hubs = (e.wheels as number[][] | undefined) ?? [], split = !!e.near;
      const base = hubs.length ? Math.abs(hubs[0][2] - hubs[hubs.length - 1][2]) : e.size[2] * 0.59;
      this.bodies.push({
        key, group: e.size[2] > 8 ? "bus" : e.size[1] > 2.2 ? "van" : "car", far: "no", close: split ? "no" : "yes", used: 0, shade: null, lods: e.lods.map(() => null), wheels: `${key}.wheel` in kinds && hubs.length === 4 ? kinds[`${key}.wheel`].lods.map(() => null) : null,
        inside: `${key}.steer` in kinds && e.helm ? { at: e.helm as number[], steer: [null], driver: [null], doors: ((e.doors as number[][] | undefined) ?? []).map((at) => ({ at, group: [null] })) } : null, hubs, radius: (e.radius as number | undefined) ?? 0.33, length: e.size[2], base, share: SHARE[key] ?? (e.share as number | undefined) ?? 1,
      });
    }
    // The far forms of one car, one van and one bus stand in for those that aren't here yet; the rest comes while the city is already on the screen.
    const first = (["car", "van", "bus"] as const).map((g) => this.bodies.find((b) => b.group === g)).filter((b) => !!b);
    await Promise.all(first.map((b) => (b.far === "no" ? this.fetch(b, "far", true) : null))); // one file may hold several bodies
    void shown.then(() => { for (const b of this.bodies) if (b.far === "no") void this.fetch(b, "far"); });
    const approaches = plan.intersections.flatMap((i) => i.approaches);
    this.sim = new Sim(new Network(graph, approaches, laid), this.signals, this.bodies);
    this.sim.lines(halts);
    const riders = new Riders(this.scene, this.shadows, () => this.env.night, graph, approaches, this.signals, this.heights);
    this.riders = riders;
    void shown.then(() => riders.load()).then(() => { this.came = true; return riders.dress(whenIdle()); }).catch((e) => console.error("riders:", e));
  }

  private early = true;
  /** the riders are here, and nobody rides yet */
  private came = false;
  private manifest: Manifest = { kinds: {} };
  /** Gets one file: "far" has LOD1 and coarser of this body and of all others in the same file, "near" LOD0. A body in a single file has all of them in "far". */
  private async fetch(body: Body, part: "far" | "near", urgent = false): Promise<void> {
    const { kinds } = this.manifest, all = part === "near" ? [body] : this.bodies.filter((b) => b.far === "no" && farFile(kinds[b.key]) === farFile(kinds[body.key]));
    for (const b of all) if (part === "far") b.far = "loading"; else b.close = "loading";
    const names = all.flatMap((b) => [b.key, ...(b.wheels ? [`${b.key}.wheel`] : []), ...(b.inside && part === "near" ? [`${b.key}.steer`, `${b.key}.driver`, ...b.inside.doors.map((_, i) => `${b.key}.${DOORS[i]}`)] : [])]);
    try {
      const got = await track("props", loadProps(this.scene, "assets/props/", this.manifest, names, part, part === "far" ? (n) => this.shades(n) : undefined, urgent));
      const take = (to: (Group | null)[], key: string) => got.get(key)!.lods.forEach((l, i) => { if (l.length) to[i] = this.group(l, i); });
      for (const b of all) {
        take(b.lods, b.key);
        if (b.wheels) take(b.wheels, `${b.key}.wheel`);
        if (b.inside && part === "near") { take(b.inside.steer, `${b.key}.steer`); take(b.inside.driver, `${b.key}.driver`); b.inside.doors.forEach((d, i) => take(d.group, `${b.key}.${DOORS[i]}`)); }
        if (part === "far") { b.far = "yes"; this.shade(b, got.get(b.key)!.shade); } else b.close = "yes";
      }
    } catch (e) { console.error(`traffic ${names.join(" ")} (${part}):`, e); } // stays "loading": not asked for again
  }

  /** Two meshes for the shadow of a body with its wheels: the finer one for the two sharpest maps, the coarse one for the third (shadeForms.ts). */
  private shades(key: string): ShadeWish[] {
    const b = this.bodies.find((o) => o.key === key), { kinds } = this.manifest, lods = kinds[key].lods, top = lods.length - 1;
    if (!this.shadows || !b || b.shade || top < 2) return [];
    const wheels = top > 2 || !b.wheels ? [] : b.hubs.map((at) => ({ node: kinds[`${key}.wheel`].lods[1].node, at }));
    return [{ name: `shade ${key}.l${top - 1}`, parts: [{ node: lods[top - 1].node }, ...wheels], shrink: top > 2 ? 0.01 : 0 }, { name: `shade ${key}.l${top}`, parts: [{ node: lods[top].node }], shrink: 0.03 }];
  }

  private shade(b: Body, made: (Mesh | null)[]): void {
    if (made.length !== 2 || !made[0] || !made[1]) return;
    b.shade = (made as Mesh[]).map((mesh, i): Group => {
      const g = this.empty(i, true);
      g.places = placesOf(this.scene.getEngine(), g.matrix, [mesh]);
      g.batches.push({ mesh, hand: this.gangs.join(mesh, g, true, []), lamp: null, paint: null, glow: null, fresh: false });
      return g;
    }) as [Group, Group];
  }

  /** The close-up models of cars nobody has been near for a while go. */
  private leave(now: number): void {
    for (const b of this.bodies) {
      if (b.close !== "yes" || !this.manifest.kinds[b.key].near || now - b.used < 20000) continue;
      for (const l of [b.lods, ...(b.wheels ? [b.wheels] : []), ...(b.inside ? [b.inside.steer, b.inside.driver, ...b.inside.doors.map((d) => d.group)] : [])]) {
        for (const k of l[0]?.batches ?? []) k.mesh.dispose(false, false);
        l[0]?.places?.dispose();
        l[0] = null;
      }
      b.close = "no";
    }
  }

  /** The body to draw at this distance and how fine: another one of its class while its own file is on the way. A car is never missing. */
  private form(body: Body, d: number, now: number, own = false): [Body, number] {
    if (own && body.far === "no") void this.fetch(body, "far", true);
    if (body.far !== "yes") return [this.bodies.find((b) => b.group === body.group && b.far === "yes") ?? this.bodies.find((b) => b.far === "yes") ?? body, 9];
    if (d < CLOSE * 1.7) {
      body.used = now;
      if (body.close === "no" && view.speed < 20 && (own || !this.early)) void this.fetch(body, "near");
    }
    return [body, d < CLOSE && body.close === "yes" ? 0 : body.lods.length < 4 ? (d < LAST_OF_THREE ? 1 : 2) : d < (body.group === "bus" ? MIDDLE_BUS : MIDDLE) ? 1 : d < LAST ? 2 : 3];
  }

  private empty(l: number, casts: boolean): Group {
    return { l, picture: 0, maps: new Int32Array(4), mirror: 0, matrix: new Float32Array(MOST * 16), x0: 0, y0: 0, z0: 0, x1: 0, y1: 0, z1: 0, batches: [], n: 0, casts, places: null, id: casts ? null : new Float32Array(MOST), fresh: false };
  }

  private group(meshes: Mesh[], l: number): Group {
    const g = this.empty(l, false);
    g.places = placesOf(this.scene.getEngine(), g.matrix, meshes);
    for (const mesh of meshes) {
      const mat = mesh.material as PBRMaterial, slot = mat.name.replace(/\.\d+$/, ""), lamp = LAMP[slot] ?? null;
      if (lamp && !mat.pluginManager?.getPlugin("InstanceGlow")) {
        mat.emissiveColor = Color3.Black();
        mat.emissiveTexture = null;
        new InstanceGlowPlugin(mat, SLOTS[slot] ?? { head: [1, 0.95, 0.86], tail: [1, 0.03, 0.02], brake: [1, 0.03, 0.02], left: [1, 0.36, 0.02], right: [1, 0.36, 0.02], reverse: [1, 0.96, 0.9] }[lamp], () => this.env.night, lamp === "head" ? NIGHT.head : NIGHT.tail, lamp === "head" ? NIGHT.beam : 0);
      }
      MoverPlugin.on(mat);
      mat.maxSimultaneousLights = 4;
      plainLook(mat);
      const lead = looks.get(mat)?.lead;
      if (lead) MoverPlugin.on(lead as PBRMaterial);
      mesh.isPickable = false;
      mesh.receiveShadows = true;
      const paint = slot === "paint" ? new Float32Array(MOST * 4) : null, glow = lamp ? new Float32Array(MOST) : null;
      if (paint) mesh.thinInstanceSetBuffer("color", paint, 4, false);
      if (glow) mesh.thinInstanceSetBuffer("glow", glow, 1, false);
      mesh.thinInstanceSetBuffer("mover", g.id, 1, false);
      g.batches.push({ mesh, hand: this.gangs.join(mesh, g, false, []), lamp, paint, glow, fresh: false });
    }
    return g;
  }

  /** How many cars belong around the viewer now. */
  private want(): number {
    const h = this.env.hours % 24, i = Math.floor(h), f = h - i;
    return Math.round(150 * (HOURS[i] * (1 - f) + HOURS[(i + 1) % 24] * f));
  }

  update(dt: number, x: number, z: number, yaw: number, fov: number, aspect: number): void {
    const sim = this.sim, t0 = performance.now();
    if (!sim || !this.on) return;
    const fx = Math.sin(yaw), fz = Math.cos(yaw), cut = Math.cos(Math.min(1.5, Math.atan(Math.tan(fov / 2) * aspect) + 0.08));
    const sees = (px: number, pz: number) => { const dx = px - x, dz = pz - z, d = Math.hypot(dx, dz) || 1; return (dx * fx + dz * fz) / d > cut; };
    let jumped = this.came;
    this.came = false;
    if (Math.hypot(x - this.lx, z - this.lz) > 250 && view.speed < 60) {    // arrived somewhere else: fill the streets at once, let queues form
      this.lx = x; this.lz = z;
      const raced = view.speed > 1;                                        // there are cars already, and nobody jumped
      if (!raced || sim.cars.length < this.want() * 0.5) sim.populate(x, z, this.want(), sees, true);
      for (const w of sim.walkers) sim.clear(w.x, w.z, 7);                 // nobody starts on top of somebody
      if (!raced) for (let i = 0; i < 150; i++) sim.step(1 / 15);
      jumped ||= !raced;
    }
    if (view.speed < 60) { this.lx = x; this.lz = z; }
    if (this.frame % 5 === 0) sim.populate(x, z, this.want(), sees);
    if (!this.early && this.frame % 12 === 6) this.gangs.warm();
    if (this.riders) {
      this.riders.update(dt, x, z, this.env.hours, sees, jumped, sim);
      for (const w of this.riders.amongCars(x, z)) sim.walkers.push(w);
    }
    sim.step(Math.min(dt, 0.1));
    this.draw(dt, x, z, fx, fz, cut);
    this.cost = performance.now() - t0;
  }

  private draw(dt: number, x: number, z: number, fx: number, fz: number, cut: number): void {
    const frame = ++this.frame, before = this.used, used = this.used = this.spare, now = performance.now();
    this.spare = before;
    for (const g of before) { g.n = 0; for (const b of g.batches) storeOf(b.mesh).instancesCount = 0; }
    used.length = 0;
    if (frame % 120 === 0) this.leave(now);
    const sim = this.sim!, horizon = view.off ? null : view.horizon, night = this.env.night, near: [number, Car | null, Float32Array, Body][] = [], { lit } = this, dark = night > 0.25;
    this.drawn = 0;
    for (const c of sim.cars) {
      const dx = c.x - x, dz = c.z - z, d = Math.sqrt(dx * dx + dz * dz), body = this.bodies[c.body], ahead = d <= 45 || (dx * fx + dz * fz) / d >= cut;
      let r = this.rides.get(c);
      if (!r) this.rides.set(c, (r = { id: 0, pitch: 0, roll: 0, y: this.heights.at(c.x, c.z), spin: 0, v: c.v, m: new Float32Array(16), seen: 0, colour: this.paint(c.tint), posed: -9, asked: -9, hidden: false }));
      r.seen = frame;
      if (!ahead) { c.shown = false; continue; }
      let hidden = false;                                                 // behind houses or a hill
      if (d > 25 && horizon) {
        if (!r.hidden || frame - r.asked > 3) { r.hidden = horizon.hides(c.x - 2.5, r.y, c.z - 2.5, c.x + 2.5, r.y + (body.group === "car" ? 1.8 : 3.5), c.z + 2.5, 3); r.asked = frame; }
        hidden = r.hidden;
      }
      if (hidden && !(dark && d < 170)) { c.shown = false; continue; }    // its lamps may shine past the corner
      if (!c.shown) { c.shown = true; sim.place(c); }
      // whoever comes back into sight has a new number: how it moved since the last time is of no use to the averaging of frames
      const born = r.posed < frame - 1;
      if (born) { if (r.id) this.movers.free(r.id); r.id = this.movers.take(); }
      r.posed = frame;
      this.pose(c, r, born ? 1 : dt, born);
      this.movers.set(r.id, r.m);
      if (dark && d < 170) near.push([d, c, r.m, body]);
      if (hidden) continue;
      const [as, fine] = this.form(body, d, now), lod = Math.min(as.lods.length - 1, fine), blink = c.blink && Math.sin((sim.time + c.id * 0.37) * 8.4) > 0 ? 1 : 0;
      lit.head = night > 0.05 ? 1.6 * night : 0; lit.tail = 0.10 * Math.min(1, night * 3) + (c.brake ? 0.55 : 0); lit.brake = c.brake ? 0.9 : 0; lit.left = c.blink < 0 ? blink : 0; lit.right = c.blink > 0 ? blink : 0; lit.reverse = 0;
      if (as.shade && d < 240) this.put(as.shade[d < 60 ? 0 : 1], r.m, BARE, r.id);
      if (as.shade && d < 60) this.put(as.shade[1], r.m, BARE, r.id);
      this.put(as.lods[lod], r.m, r.colour, r.id);
      if (as.wheels && lod < as.wheels.length) for (let i = 0; i < as.hubs.length; i++) { this.wheel(r.m, r.spin, as.hubs[i], i < 2 ? c.steer : 0, 0); this.put(as.wheels[lod], this.w, r.colour, r.id); }
      if (as.inside && !lod) { this.helm(r.m, as.inside.at, clamp(c.steer * 4, 1.75)); this.put(as.inside.steer[0], this.w, r.colour, r.id); this.put(as.inside.driver[0], r.m, r.colour, r.id); as.inside.doors.forEach((o) => { this.hinge(r.m, o.at, 0); this.put(o.group[0], this.w, r.colour, r.id); }); }
      this.drawn++;
    }
    const g = this.guest;
    if (g) {
      this.guestId ||= this.movers.take();
      this.movers.set(this.guestId, g.m);
      const [body, fine] = this.form(this.bodies[g.body], 0, now, true), lod = Math.min(body.lods.length - 1, fine), colour = this.colours.get(g.paint) ?? linear(g.paint);
      this.colours.set(g.paint, colour);
      lit.head = night > 0.05 ? 1.6 * night : 0; lit.tail = 0.10 * Math.min(1, night * 3) + (g.brake ? 0.55 : 0); lit.brake = g.brake ? 0.9 : 0; lit.left = lit.right = 0; lit.reverse = g.reverse ? 1 : 0;
      this.put(body.lods[lod], g.m, colour, this.guestId);
      if (body.shade) { this.put(body.shade[0], g.m, BARE, this.guestId); this.put(body.shade[1], g.m, BARE, this.guestId); }
      if (body.wheels && lod < body.wheels.length) for (let i = 0; i < body.hubs.length; i++) { this.wheel(g.m, g.spin[i >> 1], body.hubs[i], i < 2 ? g.steer : 0, g.lift[i]); this.put(body.wheels[lod], this.w, colour, this.guestId); }
      g.turn = clamp(g.steer * 4, 1.75);
      if (body.inside && !lod) { this.helm(g.m, body.inside.at, g.turn); this.put(body.inside.steer[0], this.w, colour, this.guestId); if (!g.driven) this.put(body.inside.driver[0], g.m, colour, this.guestId); body.inside.doors.forEach((o, i) => { this.hinge(g.m, o.at, i ? -(g.door?.right ?? 0) : g.door?.left ?? 0); this.put(o.group[0], this.w, colour, this.guestId); }); }
      if (dark) near.push([-1, null, g.m, body]);
    } else if (this.guestId) { this.movers.free(this.guestId); this.guestId = 0; }
    this.riders?.draw(dt, x, z, fx, fz, cut, night);
    if (frame % 30 === 0) for (const [c, r] of this.rides) if (r.seen !== frame) { this.movers.free(r.id); this.rides.delete(c); }
    this.gangs.clear();
    for (const g of used) {
      const { n, maps } = g, [first, second] = g.l === 0 ? [n, 0] : [0, n];
      if (g.casts) { maps[0] = maps[1] = first; maps[2] = second; } else g.picture = n;
      g.places!.updateDirectly(g.matrix.subarray(0, n * 16), 0);
      for (const b of g.batches) {
        const { mesh } = b;
        storeOf(mesh).instancesCount = n;                                 // streetMirror.ts looks where the cars are
        if (g.fresh) mesh.thinInstancePartialBufferUpdate("mover", g.id!.subarray(0, n), 0);
        if (b.fresh) {
          b.fresh = false;
          if (b.paint) mesh.thinInstancePartialBufferUpdate("color", b.paint.subarray(0, n * 4), 0);
          if (b.glow) mesh.thinInstancePartialBufferUpdate("glow", b.glow.subarray(0, n), 0);
        }
        b.hand.gang.add(b.hand);
      }
      g.fresh = false;
    }
    this.gangs.sort();
    near.sort((a, b) => a[0] - b[0]);
    this.beams.forEach((l, i) => {
      const n = near[i];
      if (!n) { l.intensity = 0; l.position.y = -1000; return; }
      const m = n[2], f = n[3].length / 2 + 0.1;
      l.position.set(m[12] + m[8] * f + m[4] * 0.68, m[13] + m[9] * f + m[5] * 0.68, m[14] + m[10] * f + m[6] * 0.68);
      l.direction.set(m[8] - m[4] * 0.085, m[9] - m[5] * 0.085, m[10] - m[6] * 0.085);
      l.intensity = NIGHT.headlight * night;
    });
    this.reds.forEach((l, i) => {
      const n = near[i];
      if (!n) { l.intensity = 0; l.position.y = -1000; return; }
      const m = n[2], b = -n[3].length / 2 - 0.25, brake = n[1] ? n[1].brake : g?.brake;
      l.position.set(m[12] + m[8] * b + m[4] * 0.74, m[13] + m[9] * b + m[5] * 0.74, m[14] + m[10] * b + m[6] * 0.74);
      l.direction.set(-m[8] - m[4] * 0.8, -m[9] - m[5] * 0.8, -m[10] - m[6] * 0.8);       // from the bumper on; the bumper itself stays out of it
      l.intensity = (brake ? NIGHT.brakeLight : NIGHT.tailLight) * night;
    });
  }

  /** The groups that are drawn in this frame, and an empty list for the next one. */
  private used: Group[] = [];
  private spare: Group[] = [];
  private readonly lit: Record<Lamp, number> = { head: 0, tail: 0, brake: 0, left: 0, right: 0, reverse: 0 };
  private readonly colours = new Map<number, Float32Array>();

  private paint(tint: number): Float32Array {
    let k = (tint / 16777216) * SUM, i = 0;
    while (i < PAINT.length - 1 && (k -= PAINT[i][1]) > 0) i++;
    return COLOUR[i];
  }

  /** One more of these, at `m`. The lamps shine as `lit` says. */
  private put(g: Group | null, m: Float32Array, colour: Float32Array, id: number): void {
    if (!g) return;
    const n = g.n, x = m[12], y = m[13], z = m[14], r = 8;                  // r: half a bus and its mirrors
    if (n >= MOST) return;
    if (!n) {
      this.used.push(g);
      g.x0 = g.y0 = g.z0 = 1e9; g.x1 = g.y1 = g.z1 = -1e9;
    }
    g.n = n + 1;
    g.matrix.set(m, n * 16);
    if (x - r < g.x0) g.x0 = x - r;
    if (x + r > g.x1) g.x1 = x + r;
    if (y - 1 < g.y0) g.y0 = y - 1;
    if (y + 4 > g.y1) g.y1 = y + 4;
    if (z - r < g.z0) g.z0 = z - r;
    if (z + r > g.z1) g.z1 = z + r;
    if (!g.id) return;
    if (g.id[n] !== id) { g.id[n] = id; g.fresh = true; }
    for (let i = 0; i < g.batches.length; i++) {
      const b = g.batches[i], { paint: p, glow } = b, o = n * 4;
      if (p && (p[o] !== colour[0] || p[o + 1] !== colour[1] || p[o + 2] !== colour[2])) { p.set(colour, o); b.fresh = true; }
      if (glow) { const v = Math.fround(this.lit[b.lamp!]); if (glow[n] !== v) { glow[n] = v; b.fresh = true; } }
    }
  }

  /** Stands on its four wheels; springs even out the road, the nose dips when braking, the body leans out of a bend. */
  private pose(c: Car, r: Ride, dt: number, born: boolean): void {
    const h = this.heights, sh = Math.sin(c.heading), ch = Math.cos(c.heading), b = c.base / 2, w = 0.76;
    const y = (f: number, s: number) => h.at(c.x + sh * f + ch * s, c.z + ch * f - sh * s);
    const fl = y(b, -w), fr = y(b, w), rl = y(-b, -w), rr = y(-b, w), a = born ? 0 : Math.max(-6, Math.min(3, (c.v - r.v) / Math.max(dt, 1e-3)));
    r.v = c.v;
    // No street is steeper than this. On a step in the ground, such as a wall beside the road, a car would lie on its side.
    const slope = clamp(Math.atan2((fl + fr - rl - rr) / 2, c.base), 0.42), lean = clamp(Math.atan2((fl + rl - fr - rr) / 2, 2 * w), 0.26), k = 1 - Math.exp(-dt * 9), side = (c.v * c.v * Math.tan(c.steer)) / c.base;
    const pitch = -slope - 0.0065 * a, roll = -lean + 0.006 * Math.min(6, Math.max(-6, side)), mean = (fl + fr + rl + rr) / 4;
    if (born) { r.pitch = pitch; r.roll = roll; r.y = mean; }
    r.pitch += (pitch - r.pitch) * k; r.roll += (roll - r.roll) * k; r.y += (mean - r.y) * (1 - Math.exp(-dt * 22));
    r.spin = (r.spin + (c.v * dt) / this.bodies[c.body].radius) % 6.283185;
    const cp = Math.cos(r.pitch), sp = Math.sin(r.pitch), cr = Math.cos(r.roll), sr = Math.sin(r.roll), m = r.m;
    m[0] = cr * ch + sr * sp * sh; m[1] = sr * cp; m[2] = -cr * sh + sr * sp * ch; m[3] = 0;
    m[4] = -sr * ch + cr * sp * sh; m[5] = cr * cp; m[6] = sr * sh + cr * sp * ch; m[7] = 0;
    m[8] = cp * sh; m[9] = -sp; m[10] = cp * ch; m[11] = 0;
    m[12] = c.x; m[13] = r.y; m[14] = c.z; m[15] = 1;
  }

  private readonly w = new Float32Array(16);
  /** Wheel matrix = spin about its axle, steering, place under the body. */
  private wheel(M: Float32Array, spin: number, hub: number[], steer: number, lift: number): void {
    const s = spin, cs = Math.cos(s), ss = Math.sin(s), ct = Math.cos(steer), st = Math.sin(steer), w = this.w, flip = hub[0] < 0 ? -1 : 1;
    // rows of (spin about x) times (turn about y); the left wheels show their outside to the left
    const a = ct * flip, c = -st * flip, d = ss * st, f = ss * ct, g = cs * st * flip, h = -ss * flip, k = cs * ct * flip;
    for (let j = 0; j < 3; j++) {
      const x = M[j], y = M[4 + j], z = M[8 + j];
      w[j] = a * x + c * z;
      w[4 + j] = d * x + cs * y + f * z;
      w[8 + j] = g * x + h * y + k * z;
    }
    w[3] = w[7] = w[11] = 0;
    for (let j = 0; j < 3; j++) w[12 + j] = hub[0] * M[j] + (hub[1] + lift) * M[4 + j] + hub[2] * M[8 + j] + M[12 + j];
    w[15] = 1;
  }

  /** A door: turned about the upright axis of its hinges, `a` radians, the left one outwards with a > 0. */
  private hinge(M: Float32Array, [x, y, z]: number[], a: number): void {
    const { w } = this, c = Math.cos(a), s = Math.sin(a);
    for (let j = 0; j < 3; j++) {
      w[j] = c * M[j] - s * M[8 + j];
      w[4 + j] = M[4 + j];
      w[8 + j] = s * M[j] + c * M[8 + j];
      w[12 + j] = x * M[j] + y * M[4 + j] + z * M[8 + j] + M[12 + j];
    }
    w[3] = w[7] = w[11] = 0;
    w[15] = 1;
  }

  /** Steering wheel: turned about its own axis, leaning away from the driver, in its place in the body. */
  private helm(M: Float32Array, [x, y, z, lean]: number[], turn: number): void {
    const { w } = this, c = Math.cos(turn), s = Math.sin(turn), cl = Math.cos(lean), sl = Math.sin(lean);
    for (let j = 0; j < 3; j++) {
      const r = M[j], up = M[4 + j] * cl + M[8 + j] * sl, on = M[8 + j] * cl - M[4 + j] * sl;
      w[j] = c * r - s * up;
      w[4 + j] = s * r + c * up;
      w[8 + j] = on;
      w[12 + j] = x * M[j] + y * M[4 + j] + z * M[8 + j] + M[12 + j];
    }
    w[3] = w[7] = w[11] = 0;
    w[15] = 1;
  }
}
