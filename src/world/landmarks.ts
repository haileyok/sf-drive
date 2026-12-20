import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import { texture } from "../core/net";
import { casterLayers } from "../core/shadowCull";
import { loadManifest, loadProps, type Manifest, type ManifestEntry, type SharedMaterial } from "../props-dev/loader";

/** What the manifest says of a landmark besides the usual (blender/landmarks/lkit.py, publish). */
interface Entry extends ManifestEntry {
  x: number; z: number; heading: number; base_y: number;
  /** the finest form, in the file `near` */
  fine?: ManifestEntry["lods"][0];
}
/** `glow`: what a material gives off after dark, a map or "#rrggbb" */
type Sheets = Record<string, SharedMaterial & { glow?: { map?: string; color?: string; strength: number } }>;

interface Mark {
  name: string; entry: Entry; x: number; y: number; z: number;
  /** nearest form first; the last one is the hull */
  lods: Mesh[][];
  /** up to which distance each form but the last shows */
  to: number[];
  shown: number;
  /** the finest form has a file of its own: null = not asked for yet, false = on its way, true = there */
  near: boolean | null;
}

/** Single buildings with a model of their own (docs/LANDMARKS.md). The generated houses in their place are left out by src/buildings. */
export class Landmarks {
  private readonly all: Mark[] = [];
  /** what gives off light after dark, with its full strength */
  private readonly lit = new Map<PBRMaterial, number>();
  private night = -1;
  private asked = false;
  /** all of them are there, but for the finest forms, which come when the camera does */
  settled = false;
  private readonly one = new Map<string, PBRMaterial>();
  private sheets: Sheets = {};
  private base = "";

  constructor(private readonly scene: Scene, private readonly env: Env, private readonly shadows: CascadedShadowGenerator | null) {}

  /** Has them loaded, the first time it is called. */
  start(): void {
    if (this.asked) return;
    this.asked = true;
    this.init().catch((e) => console.error("no landmarks:", e)).finally(() => { this.settled = true; });
  }

  /** They come one after another; nobody has to wait for them. */
  private async init(base = "assets/landmarks/"): Promise<void> {
    const manifest = await loadManifest(base) as Manifest & { sheets?: Sheets };
    this.base = base;
    this.sheets = manifest.sheets ?? {};
    for (const [name, e] of Object.entries(manifest.kinds)) this.place(name, e as Entry, await this.load(name, e));
    this.night = -1;
  }

  /** The meshes of one file. With all of its materials in `sheets` a worker unpacks it, and the page makes every material once. */
  private async load(name: string, e: ManifestEntry): Promise<Mesh[][]> {
    return (await loadProps(this.scene, this.base, { kinds: { [name]: e }, materials: this.sheets }, [name])).get(name)?.lods ?? [];
  }

  /** Puts meshes where the building stands and gives them the sheets all buildings share. */
  private put(at: Entry, meshes: Mesh[]): void {
    /** Thrown away only when no mesh wears them any more: Babylon takes a disposed material off all of its meshes. */
    const twice = new Set<PBRMaterial>();
    for (const m of meshes) {
      m.position.set(at.x, at.base_y, at.z);
      m.rotation.y = at.heading;
      m.freezeWorldMatrix();
      m.receiveShadows = true;
      m.isPickable = false;
      const mat = m.material as PBRMaterial, slot = mat.name.replace(/\.\d+$/, "");
      // the sheets with these names are the same in every file
      if (/^lm_|^aviation_glow$|_lamp_glow$/.test(slot)) {
        const have = this.one.get(slot);
        if (have && have !== mat) { m.material = have; twice.add(mat); } else this.one.set(slot, mat);
      }
      const now = m.material as PBRMaterial;
      if (/_(windows|glow)$/.test(slot) && !this.lit.has(now)) {
        const g = this.sheets[slot]?.glow;
        if (g) {
          if (g.map) {
            const t = now.emissiveTexture = texture(this.base + g.map, this.scene, { invertY: false });
            t.anisotropicFilteringLevel = 8;
          }
          now.emissiveColor = g.color ? Color3.FromHexString(g.color).toLinearSpace() : Color3.White();
          now.emissiveIntensity = g.strength;
        }
        this.lit.set(now, now.emissiveIntensity);
        this.night = -1;
      }
    }
    for (const m of twice) m.dispose(false, false);
  }

  private place(name: string, e: Entry, lods: Mesh[][]): void {
    if (!lods.length) return;
    const to = e.lods.slice(0, -1).map((l) => l.to ?? 350);
    if (e.fine && e.near) {
      lods = [[], ...lods];
      to.unshift(e.fine.to ?? 100);
    } else e = { ...e, near: undefined };
    lods.forEach((meshes, l) => {
      this.put(e, meshes);
      if (!this.shadows || l !== lods.length - 1 && !(l === 1 && e.near)) return;
      for (const m of meshes) {
        this.shadows.addShadowCaster(m);
        m.layerMask = 0;
        m.setEnabled(true);
      }
    });
    this.all.push({ name, entry: e, x: e.x, y: e.base_y, z: e.z, to, lods, shown: -1, near: e.near ? null : true });
  }

  /** The finest form of one building, fetched as the camera comes near. */
  private async fetch(a: Mark): Promise<void> {
    a.near = false;
    const got = await this.load(a.name, { ...a.entry, glb: a.entry.near!, near: undefined, lods: [a.entry.fine!] });
    if (!got[0]?.length) return;
    a.lods[0] = got[0];
    this.put(a.entry, a.lods[0]);
    for (const m of a.lods[0]) m.setEnabled(false);
    a.near = true;
  }

  /**
   * Shows form `want`. The shadow maps take the plain hull, near and far. Buildings with a middle form throw its shadow into the first two maps as
   * long as the camera is near, so that columns and cornices shade the wall behind them.
   */
  private show(a: Mark, want: number): void {
    const last = a.lods.length - 1, mid = this.shadows && a.entry.near ? 1 : -1, close = mid > 0 && want < last;
    a.shown = want;
    a.lods.forEach((ms, l) => ms.forEach((m) => {
      if (l === last && this.shadows || l === mid) {
        m.layerMask = want === l ? 0x0fffffff : 0;
        if (l === mid) m.setEnabled(close);
        casterLayers.set(m, l === mid ? [true, true, false, false] : [!close, !close, true, true]);
      } else m.setEnabled(want === l);
    }));
  }

  update(x: number, y: number, z: number): void {
    for (const a of this.all) {
      const d = Math.hypot(x - a.x, Math.max(0, y - a.y - 200), z - a.z);
      if (a.near === null && d < a.to[0] + 250) this.fetch(a).catch((e) => console.error(`no near form of ${a.name}:`, e));
      let want = a.to.findIndex((t, l) => d < t * (a.shown === l ? 1.08 : 1));
      if (want < 0) want = a.lods.length - 1;
      if (want === 0 && a.near !== true) want = 1;
      if (want !== a.shown) this.show(a, want);
    }
    const n = this.env.night;
    if (Math.abs(n - this.night) < 0.004) return;
    this.night = n;
    for (const [m, full] of this.lit) m.emissiveIntensity = full * n * (/_windows/.test(m.name) ? 0.3 : 0.75); // no office is lit on all floors
  }
}
