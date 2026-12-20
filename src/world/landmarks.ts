import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import { casterLayers } from "../core/shadowCull";
import { loadManifest, loadProps, type ManifestEntry } from "../props-dev/loader";

interface Mark { x: number; y: number; z: number; to: number; lods: Mesh[][]; shown: number }

/** Single buildings with a model of their own (docs/LANDMARKS.md). The generated houses in their place are left out by src/buildings. */
export class Landmarks {
  private readonly all: Mark[] = [];
  /** what gives off light after dark, with its full strength */
  private readonly lit = new Map<PBRMaterial, number>();
  private night = -1;
  private asked = false;
  /** all of them are there */
  settled = false;

  constructor(private readonly scene: Scene, private readonly env: Env, private readonly shadows: CascadedShadowGenerator | null) {}

  /** Has them loaded, the first time it is called. */
  start(): void {
    if (this.asked) return;
    this.asked = true;
    this.init().catch((e) => console.error("no landmarks:", e)).finally(() => { this.settled = true; });
  }

  /** They come one after another; nobody has to wait for them. */
  private async init(base = "assets/landmarks/"): Promise<void> {
    const manifest = await loadManifest(base), one = new Map<string, PBRMaterial>();
    for (const name of Object.keys(manifest.kinds)) {
      const got = (await loadProps(this.scene, base, manifest, [name])).get(name);
      if (got) this.place(got.entry, got.lods, one);
    }
    this.night = -1;
  }

  private place(e: ManifestEntry, lods: Mesh[][], one: Map<string, PBRMaterial>): void {
    const at = e as unknown as { x: number; z: number; heading: number; base_y: number };
    /** Thrown away only when no mesh wears them any more: Babylon takes a disposed material off all of its meshes. */
    const twice = new Set<PBRMaterial>();
    lods.forEach((meshes, l) => {
      for (const m of meshes) {
        m.position.set(at.x, at.base_y, at.z);
        m.rotation.y = at.heading;
        m.freezeWorldMatrix();
        m.receiveShadows = true;
        m.isPickable = false;
        const mat = m.material as PBRMaterial, slot = mat.name.replace(/\.\d+$/, "");
        // the sheets with these names are the same in every file
        if (/^lm_|^aviation_glow$/.test(slot)) {
          const have = one.get(slot);
          if (have && have !== mat) { m.material = have; twice.add(mat); } else one.set(slot, mat);
        }
        if (/_(windows|glow)$/.test(slot) && !this.lit.has(m.material as PBRMaterial)) this.lit.set(m.material as PBRMaterial, (m.material as PBRMaterial).emissiveIntensity);
        if (l === lods.length - 1 && this.shadows) {
          // the shadow maps take the plain hull, near and far
          this.shadows.addShadowCaster(m);
          casterLayers.set(m, [true, true, true, true]);
          m.layerMask = 0;
          m.setEnabled(true);
        }
      }
    });
    for (const m of twice) m.dispose(false, false);
    this.all.push({ x: at.x, y: at.base_y, z: at.z, to: e.lods[0].to ?? 350, lods, shown: -1 });
  }

  update(x: number, y: number, z: number): void {
    for (const a of this.all) {
      const d = Math.hypot(x - a.x, Math.max(0, y - a.y - 200), z - a.z), last = a.lods.length - 1;
      const want = d < a.to * (a.shown === 0 ? 1.08 : 1) ? 0 : last;
      if (want === a.shown) continue;
      a.shown = want;
      a.lods.forEach((ms, l) => ms.forEach((m) => {
        if (l === last) m.layerMask = want === l ? 0x0fffffff : 0;
        else m.setEnabled(want === l);
      }));
    }
    const n = this.env.night;
    if (Math.abs(n - this.night) < 0.004) return;
    this.night = n;
    for (const [m, full] of this.lit) m.emissiveIntensity = full * n * (/_windows/.test(m.name) ? 0.3 : 0.75); // no office is lit on all floors
  }
}
