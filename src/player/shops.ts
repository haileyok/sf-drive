import { shopLight } from "../buildings/shopLight";
import { X0, X1, Z0 } from "../core/extent";

const CELL = 32, REACH = 9, MANY = 3;
/** how much of what a white surface in the shop sends back comes out of its glass: things, shadows and frames take the rest */
const SHARE = 0.38;

/** Numbers for the shader: for each of three fronts x0, z0, x1, z1 of its glass, then its light (rgb) and the glass's lower edge, then the three upper edges. All of light 0: none. */
export const SHOP_FLOATS = MANY * 8 + 4;

/** The lit shop windows around her (blender/player/shops.py). */
export class Shops {
  private readonly near: number[] = []; private readonly got = new Int32Array(MANY); private readonly e = new Float32Array(MANY);
  private x = 1e9; private z = 1e9;
  /** the table comes when she stands there already: its light fades in */
  private share = 0;
  private readonly rows: DataView; private readonly first: Uint16Array; private readonly n: number;

  private constructor(data: ArrayBuffer) {
    const v = new DataView(data); this.n = v.getUint32(0, true); this.rows = new DataView(data, 4, this.n * 12); this.first = new Uint16Array(data.slice(4 + this.n * 12));
  }
  static async load(url: string): Promise<Shops | null> {
    try { const r = await fetch(url); return r.ok ? new Shops(await r.arrayBuffer()) : null; } catch { return null; }
  }

  private look(x: number, z: number): void {
    const side = (X1 - X0) / CELL, { near, rows, first } = this;
    this.x = x; this.z = z; near.length = 0;
    const i = Math.floor((x - X0) / CELL), k = Math.floor((z - Z0) / CELL);
    for (let b = Math.max(0, k - 1); b <= Math.min(side - 1, k + 1); b++) for (let a = Math.max(0, i - 1); a <= Math.min(side - 1, i + 1); a++) {
      const c = b * side + a;
      for (let q = first[c]; q < first[c + 1]; q++) {
        const o = q * 12, u = (j: number) => rows.getUint16(o + j * 2, true) / 10, x0 = X0 + u(0), z0 = Z0 + u(1), x1 = X0 + u(2), z1 = Z0 + u(3), y0 = u(4) - 50;
        if (gap(x, z, x0, z0, x1, z1) < REACH + 3) near.push(x0, z0, x1, z1, y0, y0 + rows.getUint8(o + 10) / 10, rows.getUint8(o + 11));
      }
    }
  }

  /** Writes the three that light a place the most. */
  at(x: number, z: number, hours: number, night: number, out: Float32Array): void {
    out.fill(0);
    this.share = Math.min(1, this.share + 0.02);
    if (night < 0.02) return;
    if (Math.hypot(x - this.x, z - this.z) > 2.5) this.look(x, z);
    const { near, got, e } = this; got.fill(-1); e.fill(0);
    for (let k = 0; k < near.length; k += 7) {
      const d = gap(x, z, near[k], near[k + 1], near[k + 2], near[k + 3]); if (d > REACH) continue;
      const c = shopLight(near[k + 6], hours, night), w = (c[1] * Math.min(6, Math.hypot(near[k + 2] - near[k], near[k + 3] - near[k + 1]))) / (0.6 + d * d);
      for (let j = 0; j < MANY; j++) if (w > e[j]) { for (let q = MANY - 1; q > j; q--) { e[q] = e[q - 1]; got[q] = got[q - 1]; } e[j] = w; got[j] = k; break; }
    }
    for (let j = 0; j < MANY; j++) {
      const k = got[j], o = j * 8; if (k < 0 || e[j] < 1e-4) break;
      const c = shopLight(near[k + 6], hours, night), fade = this.share * night * SHARE * Math.min(1, Math.max(0, (REACH - gap(x, z, near[k], near[k + 1], near[k + 2], near[k + 3])) / 3));
      for (let q = 0; q < 4; q++) out[o + q] = near[k + q];
      for (let q = 0; q < 3; q++) out[o + 4 + q] = c[q] * fade;
      out[o + 7] = near[k + 4]; out[MANY * 8 + j] = near[k + 5];
    }
  }
}

function gap(x: number, z: number, x0: number, z0: number, x1: number, z1: number): number {
  const ex = x1 - x0, ez = z1 - z0, l = ex * ex + ez * ez, t = l > 0 ? Math.max(0, Math.min(1, ((x - x0) * ex + (z - z0) * ez) / l)) : 0;
  return Math.hypot(x - x0 - ex * t, z - z0 - ez * t);
}
