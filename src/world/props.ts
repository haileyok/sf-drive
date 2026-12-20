import "@babylonjs/core/Meshes/thinInstanceMesh";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import { inside, TILE } from "../core/extent";
import { type Manifest, loadManifest, loadProps, type Prop } from "../props-dev/loader";
import { setupTree, wind } from "../props-dev/trees";
import { track } from "../core/progress";
import { view } from "../core/view";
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
  [/^parked_car/, 420, 32],
  [/^bus_shelter|^subway|^ad_column|^street_toilet|^flagpole|^parklet/, 420, 45],
  [/^sign$|^street_blade|^sign_post/, 190, 22],
  [/./, 170, 18],
];

/** From here on all looks of a car or a pole share the form of the first: paint and place tell them apart, and every look less is a handful of draws less. */
const SHARED = 70;
const SHARES = /^(parked_car|lamp_|signal_|muni_pole|utility_pole)/;

interface Bucket {
  mesh: Mesh;
  slot: string;
  matrix: Float32Array;
  color: Float32Array | null;
  glow: Float32Array | null;
  sign: Float32Array | null;
  n: number;
}
interface Kind {
  key: string;
  prop: Prop;
  range: number;
  near: number;
  lods: Bucket[][];
  /** the LOD0 file: not asked for, on its way, there (or no such file) */
  close: "no" | "loading" | "yes";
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
  radius = 700;
  count = 0;

  constructor(private readonly scene: Scene, private readonly env: Env, private readonly shadows: CascadedShadowGenerator | null) {
    this.names = new BladeText(scene);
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

  /** The look that stands for all of them in the distance. */
  private common(key: string): string {
    let c = this.plain.get(key);
    if (c === undefined) {
      const own = this.manifest.kinds[key]?.lods.some((l) => l.slots.some((q) => q.startsWith("paint_"))); // a company's van keeps its colours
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
    track("props", loadProps(this.scene, "assets/props/", this.manifest, names))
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

  private prepare(key: string, prop: Prop): Kind {
    const [, range, near] = RANGE.find(([re]) => re.test(key.replace(/(\.v\d+)+$/, "")))!;
    return { key, prop, range, near, lods: prop.lods.map((meshes, l) => this.buckets(key, meshes, l)), close: prop.entry.near ? "no" : "yes", used: 0 };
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
        if (mat && /^(tree|palm)_/.test(key)) setupTree(mesh); // vertex colours are wind and shade data here
        mesh.isPickable = false;
        mesh.receiveShadows = true;
        mesh.alwaysSelectAsActiveMesh = true;
        mesh.doNotSyncBoundingInfo = true;
        if (l <= 1 && !glows) {
          this.shadows?.addShadowCaster(mesh, false);
          // LOD0 stands within 45 m, so the farthest map doesn't need it; LOD1 stands beyond, so the nearest doesn't
          casterLayers.set(mesh, l === 0 ? [true, true, true, false] : [false, true, true, true]);
        }
        return { mesh, slot, matrix: new Float32Array(16 * 16), color: slot === "paint" ? new Float32Array(16 * 4) : null, glow: glows ? new Float32Array(16) : null, sign: face ? new Float32Array(16 * 4) : null, n: 0 };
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
            const key = this.look(`${kind}.v${n[5] ?? 0}`, wx, wz, out) ?? this.look(kind, wx, wz, out) ?? this.resolve(kind, n[5] ?? 0);
            if (!key) continue;
            const car = kind === "parked_car" || kind === "scooter";
            const p = this.make(key, n[0] + i * TILE, n[1], n[2] + j * TILE, n[3], n[4], car ? (n[7] ?? 0) : 0, car ? (n[8] ?? 0) : 0, car ? n[6] : -1, kind.startsWith("lamp_") ? this.lampGlow : null);
            if (kind === "street_blade") {
              p.text = [String(q[6] ?? ""), Number(q[7] ?? 0), n[5] === 1];
              const long = BladeText.length(p.text[0], p.text[2]);
              for (let a = 0; a < 3; a++) p.m[a] *= long; // the model is 1 m long
            }
            out.push(p);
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
    if ((!this.dirty || view.speed > 16) && moved < Math.max(3, view.speed * 0.12) && turn < 0.12) return;
    const ti = Math.floor(x / TILE), tj = Math.floor(z / TILE), R = Math.ceil(this.radius / TILE);
    for (let j = tj - R; j <= tj + R; j++)
      for (let i = ti - R; i <= ti + R; i++) {
        if (!inside(i, j)) continue;
        const d = Math.hypot(Math.max(0, Math.abs(x - (i + 0.5) * TILE) - 128), Math.max(0, Math.abs(z - (j + 0.5) * TILE) - 128));
        const id = `${i}_${j}`;
        if (d < this.radius && !this.tiles.has(id)) void this.loadTile(id, i, j);
      }
    this.lx = x; this.lz = z; this.lyaw = yaw;
    this.dirty = false;
    this.fill(x, y, z, yaw, fov);
  }

  private fill(x: number, y: number, z: number, yaw: number, fov: number): void {
    for (const k of this.kinds.values()) if (typeof k === "object") for (const l of k.lods) for (const b of l) b.n = 0;
    const fx = Math.sin(yaw), fz = Math.cos(yaw);
    // half the horizontal angle of a 2:1 view, plus room for turning between rebuilds
    const cut = Math.cos(Math.min(1.5, Math.atan(Math.tan(fov / 2) * 2.2) + 0.2));
    const now = performance.now();
    let n = 0;
    const horizon = view.off ? null : view.horizon;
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
      const top = k.lods.length - 1;
      let l = d < k.near || top === 0 ? 0 : d < k.near * 5 || top === 1 ? 1 : 2;
      if (k.prop.entry.near && d < k.near * 1.6) {
        k.used = now;
        if (k.close === "no" && view.speed < 20) this.approach(k);
        if (l === 0 && k.close !== "yes") l = 1;
      }
      for (const b of k.lods[l]) {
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
      n++;
    };
    for (const t of this.tiles.values()) if (t !== "loading") for (const p of t) put(p);
    for (const p of this.fixed) put(p);
    this.leave(now); // after the round, or everything is thrown away and fetched again whenever somebody has stood still
    for (const k of this.kinds.values())
      if (typeof k === "object")
        for (const l of k.lods)
          for (const b of l) {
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
            } else {
              b.mesh.thinInstancePartialBufferUpdate("matrix", b.matrix.subarray(0, b.n * 16), 0);
              if (b.color) b.mesh.thinInstancePartialBufferUpdate("color", b.color.subarray(0, b.n * 4), 0);
              if (b.glow) b.mesh.thinInstancePartialBufferUpdate("glow", b.glow.subarray(0, b.n), 0);
              if (b.sign) b.mesh.thinInstancePartialBufferUpdate("sign", b.sign.subarray(0, b.n * 4), 0);
            }
            b.mesh.thinInstanceCount = b.n;
            if (!b.mesh.isEnabled(false)) b.mesh.setEnabled(true);
          }
    this.names.flush();
    this.count = n;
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
