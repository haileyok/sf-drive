import "@babylonjs/core/Meshes/thinInstanceMesh";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import { inside, TILE } from "../core/extent";
import type { Heights } from "../core/heights";
import { type Manifest, loadManifest, loadProps, type Prop } from "../props-dev/loader";
import { paintFor } from "../props-dev/carPaint";
import { track } from "../core/progress";
import { view } from "../core/view";
import { FarTrees } from "../props-dev/farTrees";
import type { ShadeWish } from "../props-dev/glb";
import { setBand, setupTree, TREE_LODS, wind } from "../props-dev/trees";
import { casterLayers } from "../core/shadowCull";
import { BladePlugin, BladeText } from "./bladeText";
import { InstanceGlowPlugin } from "./instanceGlow";

/** x, y, z (world), heading, scale, variant, then whatever the kind adds. */
export type Row = number[] & { extra?: unknown };
type Rows = Record<string, (number | string)[][]>;

/** How far away each family of things is still drawn, and where the coarse model takes over. */
const RANGE: [RegExp, number, number][] = [
  [/^tree_|^palm_/, 1400, 45],
  [/^lamp_|^signal_(mast|pole|post)|^utility_pole|^muni_pole/, 700, 45],
  [/^signal_head/, 500, 40],
  [/^parked_car/, 420, 16],
  [/^treefoot/, 130, 25],
  [/^bus_shelter|^subway|^ad_column|^street_toilet|^flagpole|^parklet/, 420, 45],
  [/^sign$|^street_blade|^sign_post/, 190, 22],
  [/./, 170, 18],
];

/** From here on all looks of a car or a pole share the form of the first: paint and place tell them apart, and every look less is a handful of draws less. */
const SHARED = 70;
const SHARES = /^(parked_car|lamp_|signal_|muni_pole|utility_pole|meter|hydrant|bike_rack|bin|sign\.v0)/;

/** From where on LOD2 and LOD3 stand in, as multiples of `near`. Cars have a middle form (LOD2 of four) of some 3,000 triangles from 45 m on; at 90 m a car is 60 pixels long. */
const steps = (key: string, forms: number): [number, number] => (!/^parked_car/.test(key) ? [5, Infinity] : forms > 3 ? [2.8, 7.4] : [5.75, Infinity]);
/** Shadows of cars come from meshes of their own (shade.ts): the finer one within so many metres, for the two sharpest maps, the coarse one for the third. */
const SHADE = 60, SHADE_FAR = 240, CARS = /^parked_car/;
/** A tree so far away may still shade what stands before the viewer: with a low sun its shadow is ten times as long as the tree is tall. */
const TREE_SHADE = 180;

interface Bucket {
  mesh: Mesh;
  slot: string;
  matrix: Float32Array;
  color: Float32Array | null;
  glow: Float32Array | null;
  sign: Float32Array | null;
  n: number;
  /** Instances are sorted. The first `seen` stand in the picture, up to `fine` they throw their shadow into the finest map too, all of them into the coarser ones. */
  seen: number;
  fine: number;
}
interface Kind {
  key: string;
  prop: Prop;
  range: number;
  near: number;
  lods: Bucket[][];
  /** Meshes for its shadow, if it has any of its own. Cars: a finer and a coarse one, all looks of a body use those of the first. Trees: one, for LOD0 and 1. */
  shade: Bucket[];
  /** where LOD2 and LOD3 begin, m */
  coarse: number;
  rough: number;
  /** the LOD0 file: not asked for, on its way, there (or no such file) */
  close: "no" | "loading" | "yes";
  /** the LOD that throws the shadow into the finest map: cars have 70 to 90 k triangles near by, there LOD1 does it */
  fine: number;
  /** last time somebody stood near enough to need it, ms */
  used: number;
}
interface Placed {
  key: string;
  m: Float32Array; // 16
  x: number; y: number; z: number;
  tint: number;
  glow: Float32Array | null; // one value per emissive slot, owned by whoever drives it
  text?: [string, number, boolean]; // street name, block, large
}

/** Emissive slots and the light they give when fully on (linear, scene units). */
export const SLOTS: Record<string, [number, number, number]> = {
  lens_red: [1.0, 0.035, 0.02], lens_yellow: [1.0, 0.42, 0.02], lens_green: [0.05, 1.0, 0.42],
  ped_hand: [1.0, 0.24, 0.02], ped_walk: [0.9, 0.95, 1.0], ped_count: [1.0, 0.24, 0.02],
  lamp_glow: [1.0, 0.86, 0.68], head_light: [1, 0.96, 0.9], tail_light: [1.0, 0.03, 0.02],
};

export class Props {
  private manifest: Manifest = { kinds: {} };
  private readonly kinds = new Map<string, Kind | "loading" | "missing">();
  private readonly tiles = new Map<string, Placed[] | "loading">();
  private readonly fixed: Placed[] = [];
  private lx = 1e9;
  private lz = 1e9;
  private lyaw = 9;
  private dirty = true;
  private loads = 0;
  private readonly plain = new Map<string, string>();
  private readonly names: BladeText;
  /** what is in use, for the counts per pass */
  private live: Bucket[] = [];
  private lpitch = 9;
  private readonly far: FarTrees;
  radius = 700;
  count = 0;
  /** With it, trees in lawns get a mound of bare soil with leaves round their foot. */
  heights: Heights | null = null;

  constructor(private readonly scene: Scene, private readonly env: Env, private readonly shadows: CascadedShadowGenerator | null) {
    this.names = new BladeText(scene);
    this.far = new FarTrees(scene, "assets/props/", () => this.manifest, shadows);
    // the shadow maps need things that the picture doesn't, and each map its own form of them
    const map = shadows?.getShadowMap();
    map?.onBeforeRenderObservable.add((layer) => {
      for (const b of this.live) b.mesh.thinInstanceCount = layer === 0 ? b.fine || b.n : b.n;
    });
    map?.onAfterUnbindObservable.add(() => {
      for (const b of this.live) b.mesh.thinInstanceCount = b.seen || b.n; // never 0: that would mean a plain mesh
    });
  }

  async init(): Promise<void> {
    this.manifest = await loadManifest("assets/props/");
  }

  get settled(): boolean {
    return this.loads === 0 && !this.dirty;
  }

  /** What stands on the ground around x, z, as boxes a car can run into. */
  solids(x: number, z: number, r: number, out: { x: number; z: number; heading: number; length: number; width: number; v: number }[]): void {
    out.length = 0;
    const add = (p: Placed) => {
      if (Math.abs(p.x - x) > r || Math.abs(p.z - z) > r) return;
      const car = p.key.startsWith("parked_car");
      if (!car && !/^(tree_|palm_|lamp_|signal_(pole|post|cab)|muni_pole|utility_pole|hydrant|mailbox|bus_shelter)/.test(p.key)) return;
      const e = this.manifest.kinds[p.key], s = p.key.startsWith("bus_shelter") || p.key.startsWith("signal_cab");
      out.push({ x: p.x, z: p.z, heading: Math.atan2(p.m[8], p.m[10]), length: car || s ? e.size[2] : 0.34, width: car ? e.size[0] - 0.25 : s ? e.size[0] : 0.34, v: 0 });
    };
    for (const t of this.tiles.values()) if (t !== "loading") for (const p of t) add(p);
    for (const p of this.fixed) add(p);
  }

  /** Things placed by code rather than by tile files (signal heads). Returns handles whose `glow` may be changed. */
  addFixed(kind: string, variant: number, x: number, y: number, z: number, heading: number, glow: Float32Array | null): void {
    const key = this.look(`${kind}.v${variant}`, x, z, []) ?? this.resolve(kind, variant);
    if (!key) return;
    this.fixed.push(this.make(key, x, y, z, heading, 1, 0, 0, -1, glow));
    this.dirty = true;
  }

  private resolve(kind: string, variant: number): string | null {
    const k = this.manifest.kinds;
    // a species without a model yet borrows one of about its shape
    if (kind.startsWith("tree_") && !(kind in k) && !(`${kind}.v0` in k)) kind = /ficus|magnolia|pitto|metros|olive|brisbane/.test(kind) ? "tree_ficus" : "tree_plane";
    return `${kind}.v${variant}` in k ? `${kind}.v${variant}` : kind in k ? kind : `${kind}.v0` in k ? `${kind}.v0` : null;
  }

  /** A look for something standing at x, z: always the same one for a spot, and not one that already stands within 45 m if that can be had. */
  private look(kind: string, x: number, z: number, out: Placed[]): string | null {
    const n = this.manifest.looks?.[kind] ?? 0;
    if (n < 2) return null;
    let h = (Math.imul(Math.round(x * 10), 73856093) ^ Math.imul(Math.round(z * 10), 19349663)) >>> 0;
    const near = new Set<string>();
    for (const p of out) if (Math.abs(p.x - x) < 45 && Math.abs(p.z - z) < 45) near.add(p.key);
    let key = "";
    for (let k = 0; k < 8; k++) {
      h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
      key = `${kind}.v${((h ^ (h >>> 13)) >>> 0) % n}`;
      if (!near.has(key)) break;
    }
    return key in this.manifest.kinds ? key : null;
  }

  /** A tree of about the wanted height (scale x the kind's reference height). A look is drawn between 0.8 and 1.25 times its own size, so that leaves
   *  and bark keep theirs. The nearest height wins, but not over a look that already stands within 45 m; chance decides between equals. */
  private tree(kind: string, x: number, z: number, scale: number, out: Placed[]): { key: string; scale: number } | null {
    const n = this.manifest.looks?.[kind] ?? 0, ref = this.manifest.kinds[`${kind}.v0`]?.ref as number | undefined;
    if (n < 2 || !ref) return null;
    const near = new Set<string>();
    for (const p of out) if (Math.abs(p.x - x) < 45 && Math.abs(p.z - z) < 45) near.add(p.key);
    let h = (Math.imul(Math.round(x * 10), 73856093) ^ Math.imul(Math.round(z * 10), 19349663)) >>> 0;
    let best: { key: string; scale: number } | null = null, least = Infinity;
    for (let k = 0; k < n; k++) {
      h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
      const key = `${kind}.v${k}`, own = this.manifest.kinds[key]?.height as number | undefined;
      if (!own) continue;
      const r = (scale * ref) / own, off = Math.abs(Math.log(r));
      const cost = Math.max(0, off - 0.223) * 20 + Math.max(0, off - 0.08) * 3 + (near.has(key) ? 1.2 : 0) + ((h ^ (h >>> 13)) >>> 0) / 4294967296;
      if (cost < least) [best, least] = [{ key, scale: Math.min(1.25, Math.max(0.8, r)) }, cost];
    }
    return best;
  }

  /** Bare soil with fallen leaves or needles for a tree in a lawn, turned to the slope. */
  private foot(key: string, t: Placed, out: Placed[]): Placed | null {
    const g = this.heights, c = g?.surfaceAt(t.x, t.z);
    if (!g || (c !== 4 && c !== 5) || !this.manifest.looks?.treefoot) return null;
    const own = (this.manifest.kinds[key].height as number | undefined) ?? 8, tall = own * Math.hypot(t.m[4], t.m[5], t.m[6]);
    const needles = /cypress|pine|redwood/.test(key);
    const look = needles ? `treefoot.v${(Math.round(t.x * 7) & 1) * 4 + 2}` : this.look("treefoot", t.x, t.z, out);
    if (!look || !(look in this.manifest.kinds)) return null;
    const n = { x: 0, y: 1, z: 0 }, h = (Math.abs(Math.sin(t.x * 12.9898 + t.z * 78.233)) * 43758.5453) % 6.283;
    g.normalTo(t.x, t.z, n, 1);
    const cy = Math.cos(h), sy = Math.sin(h), side = n.x * cy - n.z * sy, front = n.x * sy + n.z * cy;
    return this.make(look, t.x, t.y - 0.025, t.z, h, Math.min(1.7, Math.max(0.6, 0.5 + tall / 16)), Math.atan2(front, n.y), -Math.asin(side), -1, null);
  }

  /** The look that stands for all of them in the distance. */
  private common(key: string): string {
    let c = this.plain.get(key);
    if (c === undefined) {
      const e = this.manifest.kinds[key], own = e?.own || e?.lods.some((l) => l.slots.some((q) => /^(paint_|car_cover)/.test(q))); // a company's van keeps its colours, a covered car its cover
      c = SHARES.test(key) && !own ? key.replace(/(\.v\d+)\.v\d+$/, "$1.v0") : key;
      if (!(c in this.manifest.kinds)) c = key;
      this.plain.set(key, c);
    }
    return c;
  }

  private make(key: string, x: number, y: number, z: number, h: number, s: number, pitch: number, roll: number, tint: number, glow: Float32Array | null): Placed {
    // Babylon: rotation = (pitch, heading, roll) as yaw-pitch-roll, row vectors
    const cy = Math.cos(h), sy = Math.sin(h), cp = Math.cos(pitch), sp = Math.sin(pitch), cr = Math.cos(roll), sr = Math.sin(roll);
    const m = new Float32Array([
      s * (cr * cy + sr * sp * sy), s * sr * cp, s * (-cr * sy + sr * sp * cy), 0,
      s * (-sr * cy + cr * sp * sy), s * cr * cp, s * (sr * sy + cr * sp * cy), 0,
      s * cp * sy, s * -sp, s * cp * cy, 0,
      x, y, z, 1,
    ]);
    return { key, m, x, y, z, tint, glow };
  }

  private ensure(key: string): Kind | null {
    const k = this.kinds.get(key);
    if (k === "loading" || k === "missing") return null;
    if (k) return k;
    // everything in the same file comes along, so that it's fetched once
    const glb = this.manifest.kinds[key].glb;
    const names = Object.keys(this.manifest.kinds).filter((n) => this.manifest.kinds[n].glb === glb);
    for (const n of names) this.kinds.set(n, "loading");
    this.loads++;
    track("props", loadProps(this.scene, "assets/props/", this.manifest, names, "far", (n) => this.shades(n)))
      .then((map) => {
        for (const [n, prop] of map) this.kinds.set(n, this.prepare(n, prop));
      })
      .catch((e) => {
        console.error(`props ${glb}:`, e);
        for (const n of names) this.kinds.set(n, "missing");
      })
      .finally(() => {
        this.loads--;
        this.dirty = true;
      });
    return null;
  }

  /** The meshes a kind needs for its shadow alone. Cars: a finer and a coarse one, for all looks of a body together; trees: a light one. */
  private shades(key: string): ShadeWish[] {
    const e = this.manifest.kinds[key], top = e.lods.length - 1, whole = (l: number, shrink: number): ShadeWish => ({ name: `shade ${key}.l${l}`, parts: [{ node: e.lods[l].node }], shrink });
    if (!this.shadows) return [];
    if (CARS.test(key)) return top > 1 && this.common(key) === key ? [whole(top - 1, top > 2 ? 0.01 : 0), whole(top, 0.03)] : [];
    return e.far && e.near ? [{ name: `shade ${key}`, tree: e.lods[1].node }] : [];
  }

  private prepare(key: string, prop: Prop): Kind {
    const [, range, near] = RANGE.find(([re]) => re.test(key.replace(/(\.v\d+)+$/, "")))!;
    const wishes = this.shades(key), shade = prop.shade.filter((m) => !!m);
    if (wishes.length ? shade.length === wishes.length : !!this.shadows && CARS.test(key) && prop.lods.length > 2) this.own.add(key); // before its other forms are made: those then throw none
    const top = prop.lods.length - 1, [coarse, rough] = steps(key, top + 1);
    const k: Kind = {
      key, prop, range, near, lods: prop.lods.map((meshes, l) => this.buckets(key, meshes, l)), shade: [], coarse: near * coarse, rough: near * rough,
      close: prop.entry.near ? "no" : "yes", fine: /^parked_car/.test(key) && prop.lods.length > 1 ? 1 : 0, used: 0 };
    for (const mesh of shade) {
      this.shadows!.addShadowCaster(mesh, false);
      k.shade.push({ mesh, slot: "shade", matrix: new Float32Array(16 * 16), color: null, glow: null, sign: null, n: 0, seen: 0, fine: 0 });
    }
    this.bands(k);
    return k;
  }

  /** Kinds that throw their shadow with a mesh made for that. */
  private readonly own = new Set<string>();
  /** Every mesh of a kind. */
  private *every(k: Kind): Generator<Bucket> {
    for (const l of k.lods) yield* l;
    yield* k.shade;
  }

  /** Trees: from where to where each form shows. While LOD0 is on its way, LOD1 stands in for it. */
  private bands(k: Kind): void {
    if (!k.prop.entry.far || !k.prop.entry.near) return;
    const [n0, n1] = TREE_LODS.near, [f0, f1] = TREE_LODS.far(k.prop.entry.height as number);
    for (const b of k.lods[0]) setBand(b.mesh, -2, -1, n0, n1);
    for (const b of k.lods[1]) k.close === "yes" ? setBand(b.mesh, n0, n1, f0, f1) : setBand(b.mesh, -2, -1, f0, f1);
  }

  private buckets(key: string, meshes: Mesh[], l: number): Bucket[] {
    return meshes.map((mesh): Bucket => {
        const mat = mesh.material as PBRMaterial | null;
        const slot = (mat?.name ?? "").replace(/\.\d+$/, "");
        const glows = slot in SLOTS;
        if (mat && glows && !mat.pluginManager?.getPlugin("InstanceGlow")) {
          mat.emissiveColor = Color3.Black();
          mat.emissiveTexture = null;
          new InstanceGlowPlugin(mat, SLOTS[slot], () => this.env.night);
        }
        const face = slot === "blade_face" || slot === "blade_text";
        if (mat && face && !mat.pluginManager?.getPlugin("SfBlade")) new BladePlugin(mat, this.names);
        if (mat) {
          mat.maxSimultaneousLights = 4;
          mat.zOffset = 0;
        }
        if (mat && /^(tree|palm)_/.test(key)) { // vertex colours are wind and shade data here
          const d = this.manifest.materials?.[slot] as { translucency?: { k: number }; tone?: number[] } | undefined;
          setupTree(mesh, true, d?.translucency, d?.tone);
        }
        mesh.isPickable = false;
        mesh.receiveShadows = true;
        mesh.alwaysSelectAsActiveMesh = true;
        mesh.doNotSyncBoundingInfo = true;
        if (l <= 1 && !glows && !this.own.has(key)) {
          this.shadows?.addShadowCaster(mesh, false); // reach() says into which maps
          if (/^tree_(bits|stake)/.test(slot)) this.shadows?.removeShadowCaster(mesh, false); // too small to tell
        }
        return { mesh, slot, matrix: new Float32Array(16 * 16), color: slot === "paint" ? new Float32Array(16 * 4) : null, glow: glows ? new Float32Array(16) : null, sign: face ? new Float32Array(16 * 4) : null, n: 0, seen: 0, fine: 0 };
    });
  }

  /** Fetches the close-up model of a kind that keeps it in a file of its own. */
  private approach(k: Kind): void {
    k.close = "loading";
    this.loads++;
    track("props", loadProps(this.scene, "assets/props/", this.manifest, [k.key], "near"))
      .then((map) => {
        k.lods[0] = this.buckets(k.key, map.get(k.key)!.lods[0], 0);
        k.close = "yes";
        this.bands(k);
      })
      .catch((e) => console.error(`props ${k.key} (near):`, e)) // stays "loading": not asked for again
      .finally(() => {
        this.loads--;
        this.dirty = true;
      });
  }

  /** Throws away close-up models nobody has been near for a while. */
  private leave(now: number): void {
    for (const k of this.kinds.values()) {
      if (typeof k !== "object" || !k.prop.entry.near || k.close !== "yes" || now - k.used < 20000) continue;
      for (const b of k.lods[0]) {
        this.shadows?.removeShadowCaster(b.mesh, false);
        b.mesh.dispose(false, false);
      }
      k.lods[0] = [];
      k.close = "no";
      this.bands(k);
    }
  }

  private async loadTile(id: string, i: number, j: number): Promise<void> {
    this.tiles.set(id, "loading");
    this.loads++;
    const out: Placed[] = [];
    try {
      const r = await fetch(`data/props/${id}.json`);
      if (r.ok && r.headers.get("content-type")?.includes("json")) {
        const rows = (await r.json()) as Rows;
        for (const [kind, list] of Object.entries(rows))
          for (const q of list) {
            const n = q as number[];
            const wx = n[0] + i * TILE, wz = n[2] + j * TILE;
            // looks of one variant (a car body, a post) go before looks of the whole kind
            const tree = /^(tree|palm)_/.test(kind) ? this.tree(kind, wx, wz, n[4], out) : null;
            const key = tree?.key ?? this.look(`${kind}.v${n[5] ?? 0}`, wx, wz, out) ?? this.look(kind, wx, wz, out) ?? this.resolve(kind, n[5] ?? 0);
            if (!key) continue;
            const car = kind === "parked_car" || kind === "scooter";
            // the list has trees in lawns and yards at the height of the road; the ground there lies a kerb higher
            const top = /^(tree|palm)_/.test(kind) && this.heights ? this.heights.walkAt(wx, wz) - n[1] : 0;
            const p = this.make(key, n[0] + i * TILE, n[1] + (top > 0 && top < 0.4 ? top : 0), n[2] + j * TILE, n[3], tree?.scale ?? n[4], car ? (n[7] ?? 0) : 0, car ? (n[8] ?? 0) : 0, car ? (kind === "parked_car" ? paintFor(key, n[6], wx, wz, out) : n[6]) : -1, kind.startsWith("lamp_") ? this.lampGlow : null);
            if (kind === "street_blade") {
              p.text = [String(q[6] ?? ""), Number(q[7] ?? 0), n[5] === 1];
              const long = BladeText.length(p.text[0], p.text[2]);
              for (let a = 0; a < 3; a++) p.m[a] *= long; // the model is 1 m long
            }
            out.push(p);
            const foot = /^(tree|palm)_/.test(kind) ? this.foot(key, p, out) : null;
            if (foot) out.push(foot);
          }
      }
    } catch (e) {
      console.error(`props tile ${id}:`, e);
    }
    this.tiles.set(id, out);
    this.loads--;
    this.dirty = true;
  }

  /** Shared by every street lamp. */
  readonly lampGlow = new Float32Array([0]);
  /** Call when a glow value changed. */
  touch(): void {
    this.dirty = true;
  }

  update(x: number, y: number, z: number, yaw: number, fov: number): void {
    // the usual breeze from the ocean, west to east
    wind.x = 0.09; wind.z = 0.03; wind.flutter = 0.022; wind.time = performance.now() / 1000; wind.motion = true;
    const lamp = Math.round(Math.min(1, Math.max(0, (this.env.night - 0.25) * 4)) * 20) / 20;
    if (lamp !== this.lampGlow[0]) {
      this.lampGlow[0] = lamp;
      this.dirty = true;
    }
    const moved = Math.hypot(x - this.lx, z - this.lz);
    let turn = Math.abs(yaw - this.lyaw) % (2 * Math.PI);
    if (turn > Math.PI) turn = 2 * Math.PI - turn;
    const v = this.scene.activeCamera?.getViewMatrix().m, pitch = v ? Math.asin(Math.min(1, Math.abs(v[6]))) : 0;
    if ((!this.dirty || view.speed > 16) && moved < Math.max(3, view.speed * 0.12) && turn < 0.12 && Math.abs(pitch - this.lpitch) < 0.1) return;
    const ti = Math.floor(x / TILE), tj = Math.floor(z / TILE), R = Math.ceil(this.radius / TILE);
    for (let j = tj - R; j <= tj + R; j++)
      for (let i = ti - R; i <= ti + R; i++) {
        if (!inside(i, j)) continue;
        const d = Math.hypot(Math.max(0, Math.abs(x - (i + 0.5) * TILE) - 128), Math.max(0, Math.abs(z - (j + 0.5) * TILE) - 128));
        const id = `${i}_${j}`;
        if (d < this.radius && !this.tiles.has(id)) void this.loadTile(id, i, j);
      }
    this.lx = x; this.lz = z; this.lyaw = yaw; this.lpitch = pitch;
    this.dirty = false;
    this.fill(x, y, z, yaw, fov);
  }

  /** One more instance for every mesh of a form. */
  private add(list: Bucket[], p: Placed): void {
    for (const b of list) {
      if (b.n * 16 >= b.matrix.length) this.grow(b);
      b.matrix.set(p.m, b.n * 16);
      if (b.color) {
        const c = p.tint < 0 ? 0xffffff : p.tint;
        b.color[b.n * 4] = Math.pow(((c >> 16) & 255) / 255, 2.2);
        b.color[b.n * 4 + 1] = Math.pow(((c >> 8) & 255) / 255, 2.2);
        b.color[b.n * 4 + 2] = Math.pow((c & 255) / 255, 2.2);
        b.color[b.n * 4 + 3] = 1;
      }
      if (b.glow) b.glow[b.n] = p.glow ? p.glow[Math.min(p.glow.length - 1, GLOW_INDEX[b.slot] ?? 0)] : b.slot === "lamp_glow" ? -1 : 0;
      if (b.sign && p.text) this.names.rect(p.text[0], p.text[1], p.text[2], b.sign, b.n * 4);
      b.n++;
    }
  }

  private fill(x: number, y: number, z: number, yaw: number, fov: number): void {
    for (const k of this.kinds.values()) if (typeof k === "object") for (const b of this.every(k)) b.n = 0;
    const fx = Math.sin(yaw), fz = Math.cos(yaw);
    // half the horizontal angle of a 2:1 view, plus room for turning between rebuilds
    const cut = Math.cos(Math.min(1.5, Math.atan(Math.tan(fov / 2) * 2.2) + 0.2));
    const now = performance.now();
    this.far.begin();
    let n = 0;
    const horizon = view.off ? null : view.horizon;
    // how far to the side the picture reaches, wider when looking up or down; the same room for turning
    const engine = this.scene.getEngine(), tv = Math.tan(fov / 2), down = Math.cos(this.lpitch + 0.1) - Math.sin(this.lpitch + 0.1) * tv;
    const half = down < 0.15 ? 4 : Math.atan((tv * engine.getRenderWidth()) / engine.getRenderHeight() / down) + 0.2;
    const inView = (dx: number, dz: number, wide: number): boolean => {
      const flat = Math.hypot(dx, dz);
      return half > 3 || flat < wide + 4 || Math.acos(Math.min(1, Math.max(-1, (dx * fx + dz * fz) / flat))) - Math.asin(wide / flat) < half;
    };
    const aside: [Bucket[], Placed][] = [], coarse: [Bucket[], Placed][] = [];
    const put = (p: Placed) => {
      const dx = p.x - x, dz = p.z - z, d = Math.sqrt(dx * dx + dz * dz + (p.y - y) * (p.y - y));
      const key = d > SHARED ? this.common(p.key) : p.key;
      const known = this.kinds.get(key);
      const range = typeof known === "object" ? known.range : 400;
      if (d > range) return;
      if (d > 70 && (dx * fx + dz * fz) / d < cut) return; // behind the camera, beyond the reach of its shadow
      const k = typeof known === "object" ? known : this.ensure(key);
      if (!k) return;
      if (d > 25 && horizon) {
        // Behind houses or a hill. What is tall may still throw its shadow around the corner, unless it's far away.
        const e = k.prop.entry, s = Math.hypot(p.m[4], p.m[5], p.m[6]), h = e.max[1] * s, r = 0.5 * Math.max(e.size[0], e.size[2]) * s;
        if ((h < 3 || d > 120) && horizon.hides(p.x - r, p.y, p.z - r, p.x + r, p.y + h, p.z + r, 3.5)) return;
      }
      const top = k.lods.length - 1, size = k.prop.entry.size as number[], s = Math.hypot(p.m[0], p.m[1], p.m[2]);
      const seen = inView(dx, dz, Math.max(size[0], size[2]) * 0.6 * s);
      // things out of the picture only matter for their shadow; LOD2 has none, and LOD0 only where the finest map wants it
      const own = this.own.has(key);
      if (own && !k.prop.entry.far && d < SHADE_FAR) {
        const c = this.common(key), q = this.kinds.get(c), s = typeof q === "object" ? q.shade : (q || this.ensure(c), []);
        if (s.length) {
          if (d < SHADE) (d < 25 ? aside : coarse).push([[s[0]], p]);
          coarse.push([[s[1]], p]);
        }
      }
      const form = (l: number) => (seen ? this.add(k.lods[l], p) : !own && l < 2 && (l === 1 || k.fine === 0 || top === 0) && void aside.push([k.lods[l], p]));
      let l = d < k.near || top === 0 ? 0 : d < k.coarse || top === 1 ? 1 : d < k.rough || top === 2 ? 2 : 3;
      if (k.prop.entry.near && d < k.near * (k.fine ? 1.9 : 1.6)) {
        k.used = now;
        if (k.close === "no" && view.speed < 20) this.approach(k);
        if (l === 0 && k.close !== "yes") l = 1;
      }
      if (k.prop.entry.near !== undefined && k.prop.entry.far !== undefined) {
        // trees: two forms round each limit, they dissolve into one another (trees.ts)
        const { near: [n0, n1], slack } = TREE_LODS, [f0, f1] = TREE_LODS.far(k.prop.entry.height as number);
        const close = k.close === "yes";
        if (close && d < n1 + slack) form(0);
        if ((!close || d > n0 - slack) && d < f1 + slack) form(1);
        else if (d < f1 && !own) coarse.push([k.lods[1], p]);
        if (own && d < f1 + slack) (d < TREE_SHADE ? aside : coarse).push([k.shade, p]);
        if (d > f0 - slack) this.far.put(p.key, p.m);
      } else {
        form(l);
        if (l === 0 && top > 0 && !own) (k.fine === 0 ? coarse : aside).push([k.lods[1], p]); // the shadow comes from LOD1: where LOD0 has its own in the finest map, only in the coarser ones
      }
      n++;
    };
    for (const t of this.tiles.values()) if (t !== "loading") for (const p of t) put(p);
    for (const p of this.fixed) put(p);
    this.leave(now); // after the round, or everything is thrown away and fetched again whenever somebody has stood still
    this.far.end();
    this.live = [];
    const mark = (what: "seen" | "fine") => {
      for (const k of this.kinds.values()) if (typeof k === "object") for (const b of this.every(k)) b[what] = b.n;
    };
    mark("seen");
    for (const [l, p] of aside) this.add(l, p);
    mark("fine");
    for (const [l, p] of coarse) this.add(l, p);
    for (const k of this.kinds.values()) if (typeof k === "object") { k.lods.forEach((l, i) => l.forEach((b) => this.reach(k, b, i))); k.shade.forEach((b, i) => this.reach(k, b, i, true)); }
    for (const k of this.kinds.values())
      if (typeof k === "object")
        for (const b of this.every(k)) {
          if (b.n === 0) {
            if (b.mesh.isEnabled(false)) b.mesh.setEnabled(false);
            continue;
          }
          const have = (b.mesh as unknown as { __cap?: number }).__cap;
          if (have !== b.matrix.length) {
            b.mesh.thinInstanceSetBuffer("matrix", b.matrix, 16, false);
            if (b.color) b.mesh.thinInstanceSetBuffer("color", b.color, 4, false);
            if (b.glow) b.mesh.thinInstanceSetBuffer("glow", b.glow, 1, false);
            if (b.sign) b.mesh.thinInstanceSetBuffer("sign", b.sign, 4, false);
            (b.mesh as unknown as { __cap?: number }).__cap = b.matrix.length;
            if (have === undefined) (b.mesh as unknown as { _markSubMeshesAsAttributesDirty(): void })._markSubMeshesAsAttributesDirty(); // see traffic.ts
          } else {
            b.mesh.thinInstancePartialBufferUpdate("matrix", b.matrix.subarray(0, b.n * 16), 0);
            if (b.color) b.mesh.thinInstancePartialBufferUpdate("color", b.color.subarray(0, b.n * 4), 0);
            if (b.glow) b.mesh.thinInstancePartialBufferUpdate("glow", b.glow.subarray(0, b.n), 0);
            if (b.sign) b.mesh.thinInstancePartialBufferUpdate("sign", b.sign.subarray(0, b.n * 4), 0);
          }
          b.mesh.thinInstanceCount = b.seen || b.n;
          if (!b.mesh.isEnabled(false)) b.mesh.setEnabled(true);
        }
    this.names.flush();
    this.count = n;
  }

  /** Where the things of a mesh stand, so that shadow maps they don't reach leave them out; and whether the picture and the finest map need them. */
  private reach(k: Kind, b: Bucket, l: number, shade = false): void {
    if (!b.n) return;
    const lo = new Vector3(1e9, 1e9, 1e9), hi = new Vector3(-1e9, -1e9, -1e9), size = k.prop.entry.size as number[], wide = Math.max(size[0], size[2]) * 0.75;
    for (let i = 0; i < b.n; i++) {
      const m = b.matrix, o = i * 16, s = Math.hypot(m[o], m[o + 1], m[o + 2]), x = m[o + 12], y = m[o + 13], z = m[o + 14];
      lo.minimizeInPlaceFromFloats(x - wide * s, y - 1, z - wide * s);
      hi.maximizeInPlaceFromFloats(x + wide * s, y + (size[1] + 1) * s, z + wide * s);
    }
    b.mesh.getBoundingInfo().reConstruct(lo, hi);
    this.live.push(b);
    if (shade) { casterLayers.set(b.mesh, l ? [false, false, true, false] : [b.fine > 0, true, k.shade.length === 1, false]); return; }
    b.mesh.alwaysSelectAsActiveMesh = b.seen > 0;
    b.mesh.isInFrustum = () => b.seen > 0;
    // Three maps to about 240 m. Beyond that a texel is over a metre wide: only trees count there, and far ones have FarTrees for it.
    const one = k.lods.length === 1;
    casterLayers.set(b.mesh, l === 0 ? [k.fine === 0, one, one, false] : [b.fine > 0, true, true, /^(tree|palm)_/.test(k.key) && !k.prop.entry.far]);
  }

  private grow(b: Bucket): void {
    const up = <T extends Float32Array>(a: T) => {
      const c = new Float32Array(a.length * 2);
      c.set(a);
      return c as T;
    };
    b.matrix = up(b.matrix);
    if (b.color) b.color = up(b.color);
    if (b.glow) b.glow = up(b.glow);
    if (b.sign) b.sign = up(b.sign);
  }
}

/** Where each slot finds its value in a `glow` array of a signal head. */
export const GLOW_INDEX: Record<string, number> = { lens_red: 0, lens_yellow: 1, lens_green: 2, ped_hand: 0, ped_walk: 1, ped_count: 2, lamp_glow: 0 };
