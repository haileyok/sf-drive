import "@babylonjs/core/Meshes/thinInstanceMesh";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { SpotLight } from "@babylonjs/core/Lights/spotLight";
import type { ClusteredLightContainer } from "@babylonjs/core/Lights/Clustered/clusteredLightContainer";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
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

/** Paint as it's seen on San Francisco's streets, with how common it is. */
const PAINT: [number, number][] = [
  [0xeceae5, 21], [0x17181b, 17], [0x4c5054, 15], [0x9ea2a5, 14], [0x2a2d31, 7], [0x1d2f4d, 7], [0x2f5b8c, 4], [0x6e1416, 5], [0xb3282a, 2],
  [0x35443a, 2], [0x5d6b52, 1], [0x8a7d66, 2], [0xc9c0ad, 2], [0x7f3a1d, 1], [0xd9a520, 0.5], [0x71858f, 2],
];
const SUM = PAINT.reduce((a, b) => a + b[1], 0);
/** Share of the busiest hour, by hour of the day. */
const HOURS = [0.18, 0.1, 0.07, 0.06, 0.09, 0.2, 0.45, 0.8, 1, 0.92, 0.82, 0.84, 0.88, 0.88, 0.9, 0.95, 1, 1, 0.98, 0.85, 0.7, 0.58, 0.45, 0.3];
/** Slot of a lamp -> what makes it shine. */
type Lamp = "head" | "tail" | "brake" | "left" | "right" | "reverse";
const LAMP: Record<string, Lamp> = { head: "head", head_light: "head", tail: "tail", tail_light: "tail", brake: "brake", blink_l: "left", blink_r: "right", reverse: "reverse" };
const MOST = 220, BEAMS = 20;
/** Up to here a car is drawn with its close-up model, metres. */
const CLOSE = 24;
/** From where on the forms after LOD1 stand in: the middle one of four (3,000 triangles, dark panes, wheels as part of the body; later for a bus with its large panes), the last one. */
const MIDDLE = 45, MIDDLE_BUS = 90, LAST = 120, LAST_OF_THREE = 95;

interface Batch { mesh: Mesh; lamp: Lamp | null; m: Float32Array; paint: Float32Array | null; glow: Float32Array | null; id: Float32Array; n: number }
/** `far`, `close`: the file with LOD1 and coarser, the one with LOD0. `used`: when somebody was last near enough for LOD0, ms. */
interface Body { key: string; group: "car" | "van" | "bus"; far: Fetched; close: Fetched; used: number; shade: [Batch, Batch] | null; lods: Batch[][]; wheels: Batch[][] | null; hubs: number[][]; radius: number; length: number; base: number; share: number }
type Fetched = "no" | "loading" | "yes";
/** What a car keeps between frames for its springs, wheels and the averaging of frames. */
interface Ride { id: number; pitch: number; roll: number; y: number; spin: number; v: number; m: Float32Array; seen: number }

/** The car somebody drives (game/drive.ts), drawn along with the others. m = matrix of the body, lift = how far each wheel stands off its place. */
export interface Guest { body: number; paint: number; m: Float32Array; spin: number[]; steer: number; lift: number[]; brake: boolean; reverse: boolean }

/** Rarer than ordinary cars: a sports car (the one the player has more than others), cabs, the vans of companies, a bus. */
const SHARE: Record<string, number> = { "car.v7": 0.5, "car.v11": 0.08, "car.v20": 0.15, "car.v21": 0.15, "car.v22": 0.3, "car.v12": 0.25, "car.v13": 0.25, "car.v14": 0.25, "car.v15": 0.25, "car.v16": 0.25, "car.v17": 0.25, "car.v18": 0.25, "car.v19": 0.2 };

const all = (b: Body): Batch[][] => [...b.lods, ...(b.wheels ?? []), ...(b.shade ? [b.shade] : [])];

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
    await Promise.all(first.map((b) => (b.far === "no" ? this.fetch(b, "far") : null))); // one file may hold several bodies
    for (const b of this.bodies) if (b.far === "no") void this.fetch(b, "far");
    this.sim = new Sim(new Network(graph, plan.intersections.flatMap((i) => i.approaches)), this.signals, this.bodies);
  }

  private manifest: Manifest = { kinds: {} };
  /** Gets one file: "far" has LOD1 and coarser of this body and of all others in the same file, "near" LOD0. A body in a single file has all of them in "far". */
  private async fetch(body: Body, part: "far" | "near"): Promise<void> {
    const { kinds } = this.manifest, all = part === "near" ? [body] : this.bodies.filter((b) => b.far === "no" && kinds[b.key].glb === kinds[body.key].glb);
    for (const b of all) if (part === "far") b.far = "loading"; else b.close = "loading";
    const names = all.flatMap((b) => (b.wheels ? [b.key, `${b.key}.wheel`] : [b.key]));
    try {
      const got = await track("props", loadProps(this.scene, "assets/props/", this.manifest, names, part, part === "far" ? (n) => this.shades(n) : undefined));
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
    b.shade = (made as Mesh[]).map((mesh, i): Batch => {
      const m = new Float32Array(MOST * 16);
      mesh.thinInstanceSetBuffer("matrix", m, 16, false);
      mesh.thinInstanceCount = 0;
      (mesh as unknown as { _markSubMeshesAsAttributesDirty(): void })._markSubMeshesAsAttributesDirty();
      this.shadows!.addShadowCaster(mesh, false);
      casterLayers.set(mesh, i ? [false, false, true, false] : [true, true, false, false]);
      return { mesh, lamp: null, m, paint: null, glow: null, id: new Float32Array(MOST), n: 0 };
    }) as [Batch, Batch];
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
    return meshes.map((mesh) => {
      const mat = mesh.material as PBRMaterial, slot = mat.name.replace(/\.\d+$/, ""), lamp = LAMP[slot] ?? null;
      if (lamp && !mat.pluginManager?.getPlugin("InstanceGlow")) {
        mat.emissiveColor = Color3.Black();
        mat.emissiveTexture = null;
        new InstanceGlowPlugin(mat, SLOTS[slot] ?? { head: [1, 0.95, 0.86], tail: [1, 0.03, 0.02], brake: [1, 0.03, 0.02], left: [1, 0.36, 0.02], right: [1, 0.36, 0.02], reverse: [1, 0.96, 0.9] }[lamp]);
      }
      MoverPlugin.on(mat);
      mat.maxSimultaneousLights = 4;
      mesh.isPickable = false;
      mesh.receiveShadows = true;
      mesh.alwaysSelectAsActiveMesh = true;
      mesh.doNotSyncBoundingInfo = true;
      const b: Batch = { mesh, lamp, m: new Float32Array(MOST * 16), paint: slot === "paint" ? new Float32Array(MOST * 4) : null, glow: lamp ? new Float32Array(MOST) : null, id: new Float32Array(MOST), n: 0 };
      mesh.thinInstanceSetBuffer("matrix", b.m, 16, false);
      if (b.paint) mesh.thinInstanceSetBuffer("color", b.paint, 4, false);
      if (b.glow) mesh.thinInstanceSetBuffer("glow", b.glow, 1, false);
      mesh.thinInstanceSetBuffer("mover", b.id, 1, false);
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
    if (Math.hypot(x - this.lx, z - this.lz) > 250) {                      // arrived somewhere else: fill the streets at once, let queues form
      sim.populate(x, z, this.want(), sees, true);
      for (let i = 0; i < 240; i++) sim.step(1 / 24);
    }
    this.lx = x; this.lz = z;
    sim.populate(x, z, this.want(), sees);
    for (let left = Math.min(dt, 0.1); left > 1e-4; left -= 1 / 30) sim.step(Math.min(left, 1 / 30));
    this.draw(dt, x, z, fx, fz, cut);
    this.cost = performance.now() - t0;
  }

  private draw(dt: number, x: number, z: number, fx: number, fz: number, cut: number): void {
    this.frame++;
    for (const b of this.bodies) for (const l of all(b)) for (const k of l) k.n = 0;
    const now = performance.now();
    if (this.frame % 120 === 0) this.leave(now);
    const horizon = view.off ? null : view.horizon, night = this.env.night, near: [number, Car | null, Float32Array, Body][] = [];
    this.drawn = 0;
    for (const c of this.sim!.cars) {
      let r = this.rides.get(c);
      const born = !r;
      if (!r) this.rides.set(c, (r = { id: this.movers.take(), pitch: 0, roll: 0, y: 0, spin: 0, v: c.v, m: new Float32Array(16), seen: 0 }));
      r.seen = this.frame;
      this.pose(c, r, born ? 1 : dt, born);
      this.movers.set(r.id, r.m);
      const dx = c.x - x, dz = c.z - z, d = Math.hypot(dx, dz), body = this.bodies[c.body];
      if (night > 0.25 && d < 170) near.push([d, c, r.m, body]);
      if (d > 45 && (dx * fx + dz * fz) / d < cut) continue;
      if (d > 25 && horizon?.hides(c.x - 2.5, r.y, c.z - 2.5, c.x + 2.5, r.y + (body.group === "car" ? 1.8 : 3.5), c.z + 2.5, 3)) continue; // behind houses or a hill
      const [as, fine] = this.form(body, d, now), lod = Math.min(as.lods.length - 1, fine), blink = c.blink && Math.sin((this.sim!.time + c.id * 0.37) * 8.4) > 0 ? 1 : 0;
      const lit = { head: night > 0.05 ? 1.6 * night : 0, tail: 0.10 * Math.min(1, night * 3) + (c.brake ? 0.55 : 0), brake: c.brake ? 0.9 : 0, left: c.blink < 0 ? blink : 0, right: c.blink > 0 ? blink : 0, reverse: 0 };
      const paint = this.paint(c.tint);
      if (as.shade && d < 240) this.put(as.shade[d < 60 ? 0 : 1], r.m, 0, r.id, 0);
      if (as.shade && d < 60) this.put(as.shade[1], r.m, 0, r.id, 0);
      for (const b of as.lods[lod]) this.put(b, r.m, paint, r.id, b.lamp ? lit[b.lamp] : 0);
      if (as.wheels && lod < as.wheels.length) as.hubs.forEach((h, i) => { this.wheel(r!.m, r!.spin, h, i < 2 ? c.steer : 0, 0); for (const b of as.wheels![lod]) this.put(b, this.w, paint, r!.id, 0); });
      this.drawn++;
    }
    const g = this.guest;
    if (g) {
      this.guestId ||= this.movers.take();
      this.movers.set(this.guestId, g.m);
      const [body, fine] = this.form(this.bodies[g.body], 0, now), lod = Math.min(body.lods.length - 1, fine), lit = { head: night > 0.05 ? 1.6 * night : 0, tail: 0.10 * Math.min(1, night * 3) + (g.brake ? 0.55 : 0), brake: g.brake ? 0.9 : 0, left: 0, right: 0, reverse: g.reverse ? 0.7 : 0 };
      for (const b of body.lods[lod]) this.put(b, g.m, g.paint, this.guestId, b.lamp ? lit[b.lamp] : 0);
      for (const b of body.shade ?? []) this.put(b, g.m, 0, this.guestId, 0);
      if (body.wheels && lod < body.wheels.length) body.hubs.forEach((h, i) => { this.wheel(g.m, g.spin[i >> 1], h, i < 2 ? g.steer : 0, g.lift[i]); for (const b of body.wheels![lod]) this.put(b, this.w, g.paint, this.guestId, 0); });
      if (night > 0.25) near.push([-1, null, g.m, body]);
    } else if (this.guestId) { this.movers.free(this.guestId); this.guestId = 0; }
    for (const [c, r] of this.rides) if (r.seen !== this.frame) { this.movers.free(r.id); this.rides.delete(c); }
    for (const body of this.bodies)
      for (const l of all(body))
        for (const b of l) {
          b.mesh.setEnabled(b.n > 0);
          b.mesh.thinInstanceCount = b.n;
          if (!b.n) continue;
          this.bounds(b, 1 + body.length * 0.6);
          b.mesh.thinInstancePartialBufferUpdate("matrix", b.m.subarray(0, b.n * 16), 0);
          if (b.paint) b.mesh.thinInstancePartialBufferUpdate("color", b.paint.subarray(0, b.n * 4), 0);
          if (b.glow) b.mesh.thinInstancePartialBufferUpdate("glow", b.glow.subarray(0, b.n), 0);
          if (l !== body.shade) b.mesh.thinInstancePartialBufferUpdate("mover", b.id.subarray(0, b.n), 0);
        }
    near.sort((a, b) => a[0] - b[0]);
    this.beams.forEach((l, i) => {
      const n = near[i];
      if (!n) { l.intensity = 0; l.position.y = -1000; return; }
      const m = n[2], f = n[3].length / 2 + 0.1;
      l.position.set(m[12] + m[8] * f + m[4] * 0.68, m[13] + m[9] * f + m[5] * 0.68, m[14] + m[10] * f + m[6] * 0.68);
      l.direction.set(m[8] - m[4] * 0.085, m[9] - m[5] * 0.085, m[10] - m[6] * 0.085);
      l.intensity = 9 * night;
    });
  }

  /** Where the instances stand. Without it they'd all count as standing at the middle of the map, and no shadow map would ask for them. */
  private bounds(b: Batch, r: number): void {
    const lo = this.lo.setAll(1e9), hi = this.hi.setAll(-1e9);
    for (let i = 0; i < b.n; i++) {
      const o = i * 16 + 12, x = b.m[o], y = b.m[o + 1], z = b.m[o + 2];
      lo.minimizeInPlaceFromFloats(x - r, y - 1, z - r);
      hi.maximizeInPlaceFromFloats(x + r, y + 4, z + r);
    }
    b.mesh.getBoundingInfo().reConstruct(lo, hi);
  }
  private readonly lo = new Vector3();
  private readonly hi = new Vector3();

  private paint(tint: number): number {
    let k = (tint / 16777216) * SUM, i = 0;
    while (i < PAINT.length - 1 && (k -= PAINT[i][1]) > 0) i++;
    return PAINT[i][0];
  }

  private put(b: Batch, m: Float32Array, paint: number, id: number, glow: number): void {
    if (b.n >= MOST) return;
    b.m.set(m, b.n * 16);
    if (b.paint) {
      const o = b.n * 4;
      b.paint[o] = Math.pow((paint >> 16) / 255, 2.2); b.paint[o + 1] = Math.pow(((paint >> 8) & 255) / 255, 2.2); b.paint[o + 2] = Math.pow((paint & 255) / 255, 2.2); b.paint[o + 3] = 1;
    }
    if (b.glow) b.glow[b.n] = glow;
    b.id[b.n++] = id;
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
    const R = [ct * flip, 0, -st * flip, ss * st, cs, ss * ct, cs * st * flip, -ss * flip, cs * ct * flip];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) w[i * 4 + j] = R[i * 3] * M[j] + R[i * 3 + 1] * M[4 + j] + R[i * 3 + 2] * M[8 + j];
      w[i * 4 + 3] = 0;
    }
    for (let j = 0; j < 3; j++) w[12 + j] = hub[0] * M[j] + (hub[1] + lift) * M[4 + j] + hub[2] * M[8 + j] + M[12 + j];
    w[15] = 1;
  }
}
