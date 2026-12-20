import { X0, Z1 } from "./extent";

export interface HeightMeta {
  nx: number; nz: number; x0: number; z0: number; step: number;
  /** height = base + value * scale */
  base: number; scale: number;
}

/** Classes of the ground that lie a kerb's height above the road. */
const RAISED = [true, false, true, true, true, true, false, true, true];

/** The surface that wheels and feet stand on: road level; add the kerb where `surfaceAt` says sidewalk. */
export class Heights {
  constructor(readonly meta: HeightMeta, readonly data: Uint16Array, readonly surface: Uint8Array | null, readonly sw: number, readonly sh: number) {}

  static async load(): Promise<Heights> {
    const meta = (await (await fetch("data/height.json")).json()) as HeightMeta;
    const data = new Uint16Array(await (await fetch("data/height.bin")).arrayBuffer());
    let surface: Uint8Array | null = null, w = 0, h = 0;
    try {
      const bmp = await createImageBitmap(await (await fetch("data/surface.png")).blob(), { colorSpaceConversion: "none" });
      w = bmp.width; h = bmp.height;
      const c = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true })!;
      c.drawImage(bmp, 0, 0);
      const px = c.getImageData(0, 0, w, h).data;
      surface = new Uint8Array(w * h);
      for (let i = 0; i < surface.length; i++) surface[i] = px[i * 4];
    } catch (e) {
      console.warn("no surface map", e);
    }
    return new Heights(meta, data, surface, w, h);
  }

  at(x: number, z: number): number {
    const { nx, nz, x0, z0, step, base, scale } = this.meta, d = this.data;
    const fx = Math.min(nx - 1.001, Math.max(0, (x - x0) / step)), fz = Math.min(nz - 1.001, Math.max(0, (z - z0) / step));
    const i = Math.floor(fx), k = Math.floor(fz), u = fx - i, v = fz - k, o = k * nx + i;
    return base + scale * ((d[o] * (1 - u) + d[o + 1] * u) * (1 - v) + (d[o + nx] * (1 - u) + d[o + nx + 1] * u) * v);
  }

  /** Ground class (docs/ARCHITECTURE.md), 0 outside the core. Row 0 of the image is the north edge. */
  surfaceAt(x: number, z: number): number {
    if (!this.surface) return 0;
    const i = Math.floor(x - X0), k = Math.floor(Z1 - z);
    return i < 0 || k < 0 || i >= this.sw || k >= this.sh ? 0 : this.surface[k * this.sw + i];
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
