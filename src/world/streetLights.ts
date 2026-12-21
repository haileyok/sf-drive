import { ClusteredLightContainer } from "@babylonjs/core/Lights/Clustered/clusteredLightContainer";
import { SpotLight } from "@babylonjs/core/Lights/spotLight";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";

/** Counts as switched off while its intensity is 0: the container leaves it out of its grid, and no material hears of it. */
export const byIntensity = (l: SpotLight): void => { l.isEnabled = () => l.intensity > 0; };

/**
 * Highlights of the nearest street lamps on wet asphalt, car paint and glass. The lamps' diffuse light is baked in
 * the lamp map (see cityLight.ts), so these lights have a black diffuse colour and only add the reflection.
 */
export class StreetLights {
  private lamps = new Float32Array(0);
  /** the lamps around the camera, the nearest first; those at -1000 m are out */
  readonly pool: SpotLight[] = [];
  readonly container: ClusteredLightContainer;
  private lx = 1e9;
  private lz = 1e9;
  private readonly cells = new Map<number, number[]>();

  constructor(scene: Scene, private readonly env: Env, n = 64) {
    this.container = new ClusteredLightContainer("lamps", [], scene);
    this.container.maxRange = 34;
    for (let i = 0; i < n; i++) {
      const l = new SpotLight(`lamp${i}`, new Vector3(0, -1000, 0), new Vector3(0, -1, 0), 2.5, 1.2, scene, true);
      l.diffuse = Color3.Black();
      l.range = 34;
      l.intensity = 0;
      byIntensity(l);
      this.pool.push(l);
      this.container.addLight(l);
    }
  }

  async init(): Promise<number> {
    const r = await fetch("data/lamps.bin");
    if (!r.ok || r.headers.get("content-type")?.includes("html")) return 0;
    this.lamps = new Float32Array(await r.arrayBuffer());
    for (let i = 0; i * 4 < this.lamps.length; i++) {
      const k = this.key(this.lamps[i * 4], this.lamps[i * 4 + 2]);
      const c = this.cells.get(k);
      if (c) c.push(i);
      else this.cells.set(k, [i]);
    }
    this.lx = 1e9;     // frames have been drawn meanwhile, and found no lamps here
    return this.lamps.length / 4;
  }

  private key(x: number, z: number): number {
    return Math.floor((x + 8192) / 64) * 4096 + Math.floor((z + 8192) / 64);
  }

  update(x: number, z: number): void {
    // The container stays on by day, with no lamp in it that burns: that costs nothing, while switching it would have every program made anew at dusk.
    if (this.env.night <= 0.25) {
      if (this.lx < 1e9) for (const l of this.pool) l.intensity = 0;
      this.lx = 1e9;
      return;
    }
    if (Math.hypot(x - this.lx, z - this.lz) < 6) return;
    this.lx = x;
    this.lz = z;
    const near: [number, number][] = [];
    for (let a = -2; a <= 2; a++)
      for (let b = -2; b <= 2; b++)
        for (const i of this.cells.get(this.key(x + a * 64, z + b * 64)) ?? []) near.push([Math.hypot(this.lamps[i * 4] - x, this.lamps[i * 4 + 2] - z), i]);
    near.sort((p, q) => p[0] - q[0]);
    this.pool.forEach((l, k) => {
      const i = near[k]?.[1];
      if (i === undefined) { l.intensity = 0; l.position.y = -1000; return; }
      l.position.set(this.lamps[i * 4], this.lamps[i * 4 + 1] - 0.1, this.lamps[i * 4 + 2]);
      l.specular.set(1, 0.84, 0.64);
      l.intensity = 14;
    });
  }
}
