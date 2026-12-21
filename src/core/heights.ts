import { X0, Z1 } from "./extent";
import { firstMaps } from "./firstMaps";
import { mapTable } from "./maps";
import { troubles } from "./progress";

export interface HeightMeta {
  nx: number; nz: number; x0: number; z0: number; step: number;
  /** height = base + value * scale */
  base: number; scale: number;
}

/** Classes of the ground that lie a kerb's height above the road. */
const RAISED = [true, false, true, true, true, true, false, true, true];

/** The surface that wheels and feet stand on: road level; add the kerb where `surfaceAt` says sidewalk. */
export class Heights {
  /** the heights and the kinds of ground of the whole map are here as they are: at once, or some time after the first picture */
  whole: Promise<unknown> = Promise.resolve();
  /** until then only within this box: west, south, east, north */
  private box: readonly [number, number, number, number] | null = null;

  constructor(readonly meta: HeightMeta, private values: Uint16Array, private kinds: Uint8Array | null, readonly sw: number, readonly sh: number) {}
  get data(): Uint16Array { return this.values; }
  get surface(): Uint8Array | null { return this.kinds; }

  /** `seen`: the first picture can be seen; what it needn't wait for comes then. */
  static async load(seen: Promise<unknown> = Promise.resolve()): Promise<Heights> {
    const meta = (await (await fetch("data/height.json")).json()) as HeightMeta, first = await firstMaps();
    if (first) {
      const [{ data }, { data: kinds, w, h }] = await Promise.all([mapTable("heights", first), mapTable("surface", first)]), all = new Heights(meta, data, kinds, w, h);
      all.box = first.box;
      all.whole = seen.then(() => Promise.all([mapTable("heights"), mapTable("surface")])).then(([a, b]) => { all.values = a.data; all.kinds = b.data; all.box = null; })
        .catch((e) => { console.error("the maps themselves didn't come:", e); troubles.push("The exact heights of the city didn't come."); });
      return all;
    }
    const ask = mapTable("surface"), { data } = await mapTable("heights");
    let surface: Uint8Array | null = null, w = 0, h = 0;
    try { ({ data: surface, w, h } = await ask); } catch (e) { console.warn("no surface map", e); }
    return new Heights(meta, data, surface, w, h);
  }

  /** Whoever places something for good asks whether the heights of this box are the real ones, and waits for `whole` if not. */
  exact(x0: number, z0: number, x1: number, z1: number): boolean {
    const b = this.box;
    return !b || (x0 >= b[0] && z0 >= b[1] && x1 <= b[2] && z1 <= b[3]);
  }

  at(x: number, z: number): number {
    const { nx, nz, x0, z0, step, base, scale } = this.meta, d = this.values;
    const fx = Math.min(nx - 1.001, Math.max(0, (x - x0) / step)), fz = Math.min(nz - 1.001, Math.max(0, (z - z0) / step));
    const i = Math.floor(fx), k = Math.floor(fz), u = fx - i, v = fz - k, o = k * nx + i;
    return base + scale * ((d[o] * (1 - u) + d[o + 1] * u) * (1 - v) + (d[o + nx] * (1 - u) + d[o + nx + 1] * u) * v);
  }

  /** Ground class (docs/ARCHITECTURE.md), 0 outside the core. Row 0 of the image is the north edge. */
  surfaceAt(x: number, z: number): number {
    if (!this.kinds) return 0;
    const i = Math.floor(x - X0), k = Math.floor(Z1 - z);
    return i < 0 || k < 0 || i >= this.sw || k >= this.sh ? 0 : this.kinds[k * this.sw + i];
  }

  /** Height of what one stands on, kerb included. */
  walkAt(x: number, z: number): number {
    const s = this.surfaceAt(x, z);
    return this.at(x, z) + (RAISED[s] ? 0.15 : 0);
  }

  normalTo(x: number, z: number, out: { x: number; y: number; z: number }, e = 1.5): void {
    const dx = (this.at(x + e, z) - this.at(x - e, z)) / (2 * e), dz = (this.at(x, z + e) - this.at(x, z - e)) / (2 * e);
    const l = Math.hypot(dx, 1, dz);
    out.x = -dx / l; out.y = 1 / l; out.z = -dz / l;
  }
}
