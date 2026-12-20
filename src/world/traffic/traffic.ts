import "@babylonjs/core/Meshes/thinInstanceMesh";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { SpotLight } from "@babylonjs/core/Lights/spotLight";
import type { ClusteredLightContainer } from "@babylonjs/core/Lights/Clustered/clusteredLightContainer";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../../core/env";
import type { Heights } from "../../core/heights";
import { MoverPlugin, type Movers } from "../../core/movers";
import { track } from "../../core/progress";
import { view } from "../../core/view";
import { casterLayers } from "../../core/shadowCull";
import { type Manifest, loadManifest, loadProps } from "../../props-dev/loader";
import type { ShadeWish } from "../../props-dev/glb";
import { InstanceGlowPlugin } from "../instanceGlow";
import { SLOTS } from "../props";
import type { Signals } from "../signals";
import { Network, type Approach, type Graph } from "./network";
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
const COLOUR = PAINT.map(([c]) => linear(c)), BARE = Float32Array.of(0, 0, 0, 1);
/** Share of the busiest hour, by hour of the day. */
const HOURS = [0.18, 0.1, 0.07, 0.06, 0.09, 0.2, 0.45, 0.8, 1, 0.92, 0.82, 0.84, 0.88, 0.88, 0.9, 0.95, 1, 1, 0.98, 0.85, 0.7, 0.58, 0.45, 0.3];
/** Slot of a lamp -> what makes it shine. */
type Lamp = "head" | "tail" | "brake" | "left" | "right" | "reverse";
const LAMP: Record<string, Lamp> = { head: "head", head_light: "head", tail: "tail", tail_light: "tail", brake: "brake", blink_l: "left", blink_r: "right", reverse: "reverse" };
const MOST = 220, BEAMS = 20;
/** Up to here a car is drawn with its close-up model, metres. */
const CLOSE = 20;
/** From where on the forms after LOD1 stand in: the middle one of four (3,000 triangles, dark panes, wheels as part of the body; later for a bus with its large panes), the last one. */
const MIDDLE = 45, MIDDLE_BUS = 90, LAST = 120, LAST_OF_THREE = 95;

interface Batch { mesh: Mesh; lamp: Lamp | null; m: Float32Array; paint: Float32Array | null; glow: Float32Array | null; id: Float32Array; n: number }
/** Meshes that are always drawn together, at the same places. */
type Group = Batch[];
/** `far`, `close`: the file with LOD1 and coarser, the one with LOD0. `used`: when somebody was last near enough for LOD0, ms. */
interface Body { key: string; group: "car" | "van" | "bus"; far: Fetched; close: Fetched; used: number; shade: [Group, Group] | null; lods: Batch[][]; wheels: Batch[][] | null; hubs: number[][]; radius: number; length: number; base: number; share: number }
type Fetched = "no" | "loading" | "yes";
/** What a car keeps between frames for its springs, wheels and the averaging of frames. */
interface Ride {
  id: number; pitch: number; roll: number; y: number; spin: number; v: number; m: Float32Array; seen: number; colour: Float32Array;
  /** the frame in which it was last put on the road; the one in which somebody last asked whether houses hide it, and the answer */
  posed: number; asked: number; hidden: boolean;
}

/** The car somebody drives (game/drive.ts), drawn along with the others. m = matrix of the body, lift = how far each wheel stands off its place. */
export interface Guest { body: number; paint: number; m: Float32Array; spin: number[]; steer: number; lift: number[]; brake: boolean; reverse: boolean }

/** Rarer than ordinary cars: a sports car (the one the player has more than others), cabs, the vans of companies, a bus. */
const SHARE: Record<string, number> = { "car.v7": 0.5, "car.v11": 0.08, "car.v20": 0.15, "car.v21": 0.15, "car.v22": 0.3, "car.v12": 0.25, "car.v13": 0.25, "car.v14": 0.25, "car.v15": 0.25, "car.v16": 0.25, "car.v17": 0.25, "car.v18": 0.25, "car.v19": 0.2 };

/** Cars that drive: the simulation (sim.ts) around the viewer, and its picture. */
export class Traffic {
  sim: Sim | null = null;
  readonly bodies: Body[] = [];
  on = true;
  guest: Guest | null = null;
  private guestId = 0;
  drawn = 0;
  /** milliseconds of the last frame's simulation and drawing preparation */
  cost = 0;
  private readonly rides = new Map<Car, Ride>();
  private readonly beams: SpotLight[] = [];
  private frame = 0;
  private lx = 1e9;
  private lz = 1e9;

  constructor(
    private readonly scene: Scene, private readonly env: Env, private readonly heights: Heights, private readonly signals: Signals,
    private readonly movers: Movers, private readonly shadows: CascadedShadowGenerator | null, lights: ClusteredLightContainer,
  ) {
    for (let i = 0; i < BEAMS; i++) {
      const l = new SpotLight(`beam${i}`, new Vector3(0, -1000, 0), new Vector3(0, 0, 1), 1.0, 14, scene, true);
      l.diffuse = l.specular = new Color3(1, 0.95, 0.86);
      l.range = 34;
      l.intensity = 0;
      this.beams.push(l);
      lights.addLight(l);
    }
  }

  async init(): Promise<void> {
    const dir = "assets/props/", [graph, plan, manifest] = await Promise.all([
      fetch("data/roadgraph.json").then((r) => r.json() as Promise<Graph>), fetch("data/signals.json").then((r) => r.json() as Promise<{ intersections: { approaches: Approach[] }[] }>), loadManifest(dir),
    ]);
    const kinds = manifest.kinds, split = Object.keys(kinds).filter((k) => /^car\.v\d+$/.test(k)), keys = split.length ? split : ["parked_car.v0"];
    this.manifest = manifest;
    for (const key of keys) {
      const e = kinds[key], hubs = (e.wheels as number[][] | undefined) ?? [], split = !!e.near;
      const base = hubs.length ? Math.abs(hubs[0][2] - hubs[hubs.length - 1][2]) : e.size[2] * 0.59;
      this.bodies.push({
        key, group: e.size[2] > 8 ? "bus" : e.size[1] > 2.2 ? "van" : "car", far: "no", close: split ? "no" : "yes", used: 0, shade: null, lods: e.lods.map(() => []), wheels: `${key}.wheel` in kinds && hubs.length === 4 ? kinds[`${key}.wheel`].lods.map(() => []) : null,
        hubs, radius: (e.radius as number | undefined) ?? 0.33, length: e.size[2], base, share: SHARE[key] ?? (e.share as number | undefined) ?? 1,
      });
    }
    // The far forms of one car, one van and one bus stand in for those that aren't here yet; the rest comes while the city is already on the screen.
    const first = (["car", "van", "bus"] as const).map((g) => this.bodies.find((b) => b.group === g)).filter((b) => !!b);
    await Promise.all(first.map((b) => (b.far === "no" ? this.fetch(b, "far", true) : null))); // one file may hold several bodies
    for (const b of this.bodies) if (b.far === "no") void this.fetch(b, "far");
    this.sim = new Sim(new Network(graph, plan.intersections.flatMap((i) => i.approaches)), this.signals, this.bodies);
  }

  private manifest: Manifest = { kinds: {} };
  /** Gets one file: "far" has LOD1 and coarser of this body and of all others in the same file, "near" LOD0. A body in a single file has all of them in "far". */
  private async fetch(body: Body, part: "far" | "near", urgent = false): Promise<void> {
    const { kinds } = this.manifest, all = part === "near" ? [body] : this.bodies.filter((b) => b.far === "no" && kinds[b.key].glb === kinds[body.key].glb);
    for (const b of all) if (part === "far") b.far = "loading"; else b.close = "loading";
    const names = all.flatMap((b) => (b.wheels ? [b.key, `${b.key}.wheel`] : [b.key]));
    try {
      const got = await track("props", loadProps(this.scene, "assets/props/", this.manifest, names, part, part === "far" ? (n) => this.shades(n) : undefined, urgent));
      const take = (to: Batch[][], key: string) => got.get(key)!.lods.forEach((l, i) => { if (l.length) to[i] = this.batches(l); });
      for (const b of all) {
        take(b.lods, b.key);
        if (b.wheels) take(b.wheels, `${b.key}.wheel`);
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
      const m = new Float32Array(MOST * 16);
      mesh.thinInstanceSetBuffer("matrix", m, 16, false);
      mesh.thinInstanceCount = 0;
      (mesh as unknown as { _markSubMeshesAsAttributesDirty(): void })._markSubMeshesAsAttributesDirty();
      this.shadows!.addShadowCaster(mesh, false);
      casterLayers.set(mesh, i ? [false, false, true, false] : [true, true, false, false]);
      return [{ mesh, lamp: null, m, paint: null, glow: null, id: new Float32Array(MOST), n: 0 }];
    }) as [Group, Group];
  }

  /** The close-up models of cars nobody has been near for a while go. */
  private leave(now: number): void {
    for (const b of this.bodies) {
      if (b.close !== "yes" || !this.manifest.kinds[b.key].near || now - b.used < 20000) continue;
      for (const l of [b.lods, ...(b.wheels ? [b.wheels] : [])]) {
        for (const k of l[0]) k.mesh.dispose(false, false);
        l[0] = [];
      }
      b.close = "no";
    }
  }

  /** The body to draw at this distance and how fine: another one of its class while its own file is on the way. A car is never missing. */
  private form(body: Body, d: number, now: number): [Body, number] {
    if (body.far !== "yes") return [this.bodies.find((b) => b.group === body.group && b.far === "yes") ?? this.bodies.find((b) => b.far === "yes") ?? body, 9];
    if (d < CLOSE * 1.7) {
      body.used = now;
      if (body.close === "no" && view.speed < 20) void this.fetch(body, "near");
    }
    return [body, d < CLOSE && body.close === "yes" ? 0 : body.lods.length < 4 ? (d < LAST_OF_THREE ? 1 : 2) : d < (body.group === "bus" ? MIDDLE_BUS : MIDDLE) ? 1 : d < LAST ? 2 : 3];
  }

  private batches(meshes: Mesh[]): Batch[] {
    const info = new BoundingInfo(new Vector3(-1, -1, -1), new Vector3(1, 1, 1));
    return meshes.map((mesh) => {
      const mat = mesh.material as PBRMaterial, slot = mat.name.replace(/\.\d+$/, ""), lamp = LAMP[slot] ?? null;
      if (lamp && !mat.pluginManager?.getPlugin("InstanceGlow")) {
        mat.emissiveColor = Color3.Black();
        mat.emissiveTexture = null;
        new InstanceGlowPlugin(mat, SLOTS[slot] ?? { head: [1, 0.95, 0.86], tail: [1, 0.03, 0.02], brake: [1, 0.03, 0.02], left: [1, 0.36, 0.02], right: [1, 0.36, 0.02], reverse: [1, 0.96, 0.9] }[lamp], () => this.env.night, lamp === "head" ? NIGHT.head : NIGHT.tail, lamp === "head" ? NIGHT.beam : 0);
      }
      MoverPlugin.on(mat);
      mat.maxSimultaneousLights = 4;
      mesh.isPickable = false;
      mesh.receiveShadows = true;
      mesh.alwaysSelectAsActiveMesh = true;
      mesh.doNotSyncBoundingInfo = true;
      mesh.setBoundingInfo(info);                                         // one for all of them
      mesh.setEnabled(false);
      const b: Batch = { mesh, lamp, m: new Float32Array(MOST * 16), paint: slot === "paint" ? new Float32Array(MOST * 4) : null, glow: lamp ? new Float32Array(MOST) : null, id: new Float32Array(MOST), n: 0 };
      mesh.thinInstanceSetBuffer("matrix", b.m, 16, false);
      if (b.paint) mesh.thinInstanceSetBuffer("color", b.paint, 4, false);
      if (b.glow) mesh.thinInstanceSetBuffer("glow", b.glow, 1, false);
      mesh.thinInstanceSetBuffer("mover", b.id, 1, false);
      this.moves.add(b);
      mesh.thinInstanceCount = 0;
      // The picture may have asked for its shader before it had a paint of its own per car; without this they'd all stay white.
      (mesh as unknown as { _markSubMeshesAsAttributesDirty(): void })._markSubMeshesAsAttributesDirty();
      return b;
    });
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
    if (Math.hypot(x - this.lx, z - this.lz) > 250 && view.speed < 60) {    // arrived somewhere else: fill the streets at once, let queues form
      this.lx = x; this.lz = z;
      sim.populate(x, z, this.want(), sees, true);
      for (let i = 0; i < 150; i++) sim.step(1 / 15);
    }
    if (view.speed < 60) { this.lx = x; this.lz = z; }
    if (this.frame % 5 === 0) sim.populate(x, z, this.want(), sees);
    sim.step(Math.min(dt, 0.1));
    this.draw(dt, x, z, fx, fz, cut);
    this.cost = performance.now() - t0;
  }

  private draw(dt: number, x: number, z: number, fx: number, fz: number, cut: number): void {
    const frame = ++this.frame, before = this.used, used = this.used = this.spare, now = performance.now();
    this.spare = before;
    for (const l of before) for (const k of l) k.n = 0;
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
      this.drawn++;
    }
    const g = this.guest;
    if (g) {
      this.guestId ||= this.movers.take();
      this.movers.set(this.guestId, g.m);
      const [body, fine] = this.form(this.bodies[g.body], 0, now), lod = Math.min(body.lods.length - 1, fine), colour = this.colours.get(g.paint) ?? linear(g.paint);
      this.colours.set(g.paint, colour);
      lit.head = night > 0.05 ? 1.6 * night : 0; lit.tail = 0.10 * Math.min(1, night * 3) + (g.brake ? 0.55 : 0); lit.brake = g.brake ? 0.9 : 0; lit.left = lit.right = 0; lit.reverse = g.reverse ? 1 : 0;
      this.put(body.lods[lod], g.m, colour, this.guestId);
      for (const l of body.shade ?? []) this.put(l, g.m, BARE, this.guestId);
      if (body.wheels && lod < body.wheels.length) for (let i = 0; i < body.hubs.length; i++) { this.wheel(g.m, g.spin[i >> 1], body.hubs[i], i < 2 ? g.steer : 0, g.lift[i]); this.put(body.wheels[lod], this.w, colour, this.guestId); }
      if (dark) near.push([-1, null, g.m, body]);
    } else if (this.guestId) { this.movers.free(this.guestId); this.guestId = 0; }
    if (frame % 30 === 0) for (const [c, r] of this.rides) if (r.seen !== frame) { this.movers.free(r.id); this.rides.delete(c); }
    for (const l of before) if (!l[0].n) for (const b of l) { b.mesh.setEnabled(false); b.mesh.thinInstanceCount = 0; }
    for (const l of used) {
      const n = l[0].n;
      this.bounds(l[0]);
      for (const b of l) {
        const { mesh } = b;
        if (!mesh.isEnabled(false)) mesh.setEnabled(true);
        if (mesh.thinInstanceCount !== n) mesh.thinInstanceCount = n;
        mesh.thinInstancePartialBufferUpdate("matrix", b.m.subarray(0, n * 16), 0);
        if (b.paint) mesh.thinInstancePartialBufferUpdate("color", b.paint.subarray(0, n * 4), 0);
        if (b.glow) mesh.thinInstancePartialBufferUpdate("glow", b.glow.subarray(0, n), 0);
        if (this.moves.has(b)) mesh.thinInstancePartialBufferUpdate("mover", b.id.subarray(0, n), 0);
      }
    }
    near.sort((a, b) => a[0] - b[0]);
    this.beams.forEach((l, i) => {
      const n = near[i];
      if (!n) { l.intensity = 0; l.position.y = -1000; return; }
      const m = n[2], f = n[3].length / 2 + 0.1;
      l.position.set(m[12] + m[8] * f + m[4] * 0.68, m[13] + m[9] * f + m[5] * 0.68, m[14] + m[10] * f + m[6] * 0.68);
      l.direction.set(m[8] - m[4] * 0.085, m[9] - m[5] * 0.085, m[10] - m[6] * 0.085);
      l.intensity = NIGHT.headlight * night;
    });
  }

  /** The groups that are drawn in this frame, and an empty list for the next one. */
  private used: Group[] = [];
  private spare: Group[] = [];
  /** the batches that have a number per instance (the shadows have none) */
  private readonly moves = new WeakSet<Batch>();
  private readonly lit: Record<Lamp, number> = { head: 0, tail: 0, brake: 0, left: 0, right: 0, reverse: 0 };
  private readonly colours = new Map<number, Float32Array>();

  /** Where the instances stand. Without it they'd all count as standing at the middle of the map, and no shadow map would ask for them. */
  private bounds(b: Batch): void {
    let x0 = 1e9, y0 = 1e9, z0 = 1e9, x1 = -1e9, y1 = -1e9, z1 = -1e9;
    const { m, n } = b;
    for (let i = 0, o = 12; i < n; i++, o += 16) {
      const x = m[o], y = m[o + 1], z = m[o + 2];
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (z < z0) z0 = z; if (z > z1) z1 = z;
    }
    const r = 8;                                                          // half a bus and its mirrors
    this.lo.set(x0 - r, y0 - 1, z0 - r);
    this.hi.set(x1 + r, y1 + 4, z1 + r);
    b.mesh.getBoundingInfo().reConstruct(this.lo, this.hi);
  }
  private readonly lo = new Vector3();
  private readonly hi = new Vector3();

  private paint(tint: number): Float32Array {
    let k = (tint / 16777216) * SUM, i = 0;
    while (i < PAINT.length - 1 && (k -= PAINT[i][1]) > 0) i++;
    return COLOUR[i];
  }

  /** One more of these, at `m`. The lamps shine as `lit` says. */
  private put(l: Group, m: Float32Array, colour: Float32Array, id: number): void {
    if (!l.length) return;
    const n = l[0].n;
    if (n >= MOST) return;
    if (!n) this.used.push(l);
    for (let i = 0; i < l.length; i++) {
      const b = l[i];
      b.m.set(m, n * 16);
      if (b.paint) b.paint.set(colour, n * 4);
      if (b.glow) b.glow[n] = this.lit[b.lamp!];
      b.id[n] = id;
      b.n = n + 1;
    }
  }

  /** Stands on its four wheels; springs even out the road, the nose dips when braking, the body leans out of a bend. */
  private pose(c: Car, r: Ride, dt: number, born: boolean): void {
    const h = this.heights, sh = Math.sin(c.heading), ch = Math.cos(c.heading), b = c.base / 2, w = 0.76;
    const y = (f: number, s: number) => h.at(c.x + sh * f + ch * s, c.z + ch * f - sh * s);
    const fl = y(b, -w), fr = y(b, w), rl = y(-b, -w), rr = y(-b, w), a = born ? 0 : Math.max(-6, Math.min(3, (c.v - r.v) / Math.max(dt, 1e-3)));
    r.v = c.v;
    const slope = Math.atan2((fl + fr - rl - rr) / 2, c.base), lean = Math.atan2((fl + rl - fr - rr) / 2, 2 * w), k = 1 - Math.exp(-dt * 9), side = (c.v * c.v * Math.tan(c.steer)) / c.base;
    const pitch = -slope - 0.0065 * a, roll = -lean + 0.006 * side, mean = (fl + fr + rl + rr) / 4;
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
}
