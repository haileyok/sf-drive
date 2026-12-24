/**
 * Where one stands, for whoever walks and drives, over the whole city: the tiles round a place (where.worker.ts fetches and opens them, one small file each: walk/<i>_<j>.bin,
 * engine/export/walk_tile.mjs), the rest forgotten. Answers at once, from what is there:
 *   where.grids    the tiles' ground as drive.ts reads it (Ground's grids), one grid each; drive.ts and her.ts hold this very array
 *   where.solid    one collision map of the tiles that are there (Solid); a tile that isn't there yet is a wall as high as anything, so she stops at its edge and the coupe
 *                  (moves/short.ts) slows before it; the water and the tiles of the bay are walls too (where_tiles.ts), but the camera looks out over them
 *   height(x, z), kind(x, z), open(x, z), loading(x, z), loadingAhead(x, z, ux, uz, most), settle(x, z)
 * The page: `await where.start(base)` once (false if the scene has no tiles' files: then the coupe's own data serves as before), `where.update(x, z, vx, vz)` in every frame
 * with where the one who plays is and how fast, so that more comes ahead of a fast car.
 */
import { Solid, type SolidArrays } from "./solid";
import type { Grid } from "./drive";
import { TILE, inCity, tileOf } from "./where_tiles";
import { EASE } from "./moves/short";

/** metres round one that must be there, and seconds ahead (or as far as the coupe would go slowing at EASE, and two seconds more; at most so many metres) */
const NEAR = 170, AHEAD = 3, MOST_AHEAD = 450;

const key = (i: number, j: number) => `${i}_${j}`;

interface Told { seq: number; tiles: { i: number; j: number; x0: number; z0: number; step: number; n: number; base: number; scale: number; h: Uint16Array; k: Uint8Array; low?: { base: number; h: Uint16Array; long?: boolean; axis?: number[] } }[]; drop: string[]; map: SolidArrays; have: [number, number][]; shut: [number, number][]; waiting: string[] }

export class Where {
  /** whether the scene has tiles' files */
  on = false;
  readonly grids: Grid[] = [];
  readonly solid = new Solid(null);
  private readonly byKey = new Map<string, Grid & { k: Uint8Array }>();
  private worker: Worker | null = null;
  private base = ""; private index: string[] | null = null;
  /** the tiles that have a file */
  private files = new Set<string>();
  /** the box of tiles asked for: i0, i1, j0, j1 */
  private box = [1, 0, 1, 0];
  private have = new Set<string>(); private waiting = new Set<string>();
  private wakers: (() => void)[] = [];
  /** asks sent, and the last one answered */
  private seq = 0; private answered = 0;

  /** Looks for the scene's tiles (walk/index.json: the tiles that have a file); false if there are none. */
  async start(base: string): Promise<boolean> {
    this.base = new URL(base, location.href).href.replace(/\/$/, "");
    const index = await fetch(`${this.base}/walk/index.json`).then((r) => (r.ok && !(r.headers.get("content-type") ?? "").includes("html") ? (r.json() as Promise<{ tiles: [number, number, number][] }>) : null)).catch(() => null);
    if (!index?.tiles?.length) return false;
    this.index = index.tiles.map(([i, j]) => key(i, j)); this.files = new Set(this.index); this.on = true;
    const w = (this.worker = new Worker(new URL("./where.worker.ts", import.meta.url), { type: "module" }));
    w.onmessage = (e: MessageEvent<Told>) => this.take(e.data);
    return true;
  }

  /** Where the one who plays is now (scene x, z) and how fast (m/s): asks for the tiles round them and ahead of them when that changes. */
  update(x: number, z: number, vx = 0, vz = 0): void {
    if (!this.worker) return;
    const v = Math.hypot(vx, vz), reach = Math.min(MOST_AHEAD, Math.max(AHEAD * v, (v * v) / (2 * EASE) + 2 * v)), k = v > 1e-3 ? reach / v : 0, ax = x + vx * k, az = z + vz * k;
    const i0 = Math.floor((Math.min(x, ax) - NEAR + TILE / 2) / TILE), i1 = Math.floor((Math.max(x, ax) + NEAR + TILE / 2) / TILE), j0 = Math.floor((Math.min(z, az) - NEAR + TILE / 2) / TILE), j1 = Math.floor((Math.max(z, az) + NEAR + TILE / 2) / TILE), b = this.box;
    // what is asked for stays while it holds what is needed and isn't much more
    if (i0 >= b[0] && i1 <= b[1] && j0 >= b[2] && j1 <= b[3] && b[1] - b[0] <= i1 - i0 + 1 && b[3] - b[2] <= j1 - j0 + 1) return;
    this.box = [i0, i1, j0, j1];
    const want: [number, number][] = [];
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) want.push([i, j]);
    this.worker.postMessage({ seq: ++this.seq, base: this.base, want, index: this.index });
    this.index = null;                                                                     // the worker keeps it
  }

  private take(t: Told): void {
    for (const k of t.drop) { const g = this.byKey.get(k); if (g) { this.byKey.delete(k); const at = this.grids.indexOf(g); if (at >= 0) this.grids.splice(at, 1); } }
    for (const q of t.tiles) {
      const g = { x0: q.x0, z0: q.z0, step: q.step, nx: q.n, nz: q.n, base: q.base, scale: q.scale, h: q.h, none: 65535, k: q.k, low: q.low };
      const old = this.byKey.get(key(q.i, q.j)); if (old) this.grids.splice(this.grids.indexOf(old), 1);
      this.byKey.set(key(q.i, q.j), g); this.grids.push(g);
    }
    this.solid.take(t.map);
    this.have = new Set(t.have.map(([i, j]) => key(i, j))); this.waiting = new Set(t.waiting); this.answered = t.seq;
    const w = this.wakers; this.wakers = []; for (const f of w) f();
  }

  /** The ground's height at (x, z), as drive.ts finds it in the grids; NaN where no tile that is there has ground. */
  height(x: number, z: number): number {
    const G = this.grids;
    for (let n = 0; n < G.length; n++) {
      const g = G[n], a = (x - g.x0) / g.step, b = (z - g.z0) / g.step, i = Math.floor(a), k = Math.floor(b);
      if (i < 0 || k < 0 || i >= g.nx - 1 || k >= g.nz - 1) continue;
      const H = g.h, o = k * g.nx + i, p = H[o], q = H[o + 1], r = H[o + g.nx], s = H[o + g.nx + 1];
      if (p === 65535 || q === 65535 || r === 65535 || s === 65535) continue;
      const u = a - i, w = b - k;
      return g.base + ((p * (1 - u) + q * u) * (1 - w) + (r * (1 - u) + s * u) * w) * g.scale;
    }
    return NaN;
  }

  /** Whether (x, y, z) is in a tunnel: over its floor, under the hill. */
  tunnel(x: number, y: number, z: number): boolean {
    for (const g of this.grids) {
      if (!g.low?.long) continue;
      const i = Math.round((x - g.x0) / g.step), k = Math.round((z - g.z0) / g.step), o = k * g.nx + i;
      if (i < 0 || k < 0 || i >= g.nx || k >= g.nz || g.low.h[o] === 65535) continue;
      const floor = g.low.base + g.low.h[o] * g.scale, over = g.h[o] === 65535 ? Infinity : g.base + g.h[o] * g.scale;
      return y > floor - 1 && y < floor + 6 && over > floor + 3;
    }
    return false;
  }

  /** The tunnel of the tiles round here, if there is one: x, y, z of one end of its road, half its width, and the other end. */
  axis(): number[] | null { for (const g of this.grids) if (g.low?.axis) return g.low.axis; return null; }

  /** What the ground is at (x, z): 0 other, 1 road, 2 kerb top, 3 walk, 255 none or not there. */
  kind(x: number, z: number): number {
    for (const g of this.grids) {
      const i = Math.round((x - g.x0) / g.step), k = Math.round((z - g.z0) / g.step);
      if (i >= 0 && k >= 0 && i < g.nx && k < g.nz) return (g as Grid & { k: Uint8Array }).k[k * g.nx + i];
    }
    return 255;
  }

  /** Whether the tile of (x, z) is there (not waited for, not the bay). */
  open(x: number, z: number): boolean { if (!this.on) return true; const [i, j] = tileOf(x, z); return this.have.has(key(i, j)); }

  /** Whether tile (i, j) is asked for and has a file that hasn't come yet: a street still on its way, not the bay. Those further out are not yet asked for, and one is
   *  never within NEAR of them: they come as one goes. */
  private coming(i: number, j: number): boolean { const b = this.box, k = key(i, j); return i >= b[0] && i <= b[1] && j >= b[2] && j <= b[3] && this.files.has(k) && !this.have.has(k); }
  /** Whether the tile of (x, z) is still on its way. */
  loading(x: number, z: number): boolean { if (!this.on) return false; const [i, j] = tileOf(x, z); return this.coming(i, j); }

  /** How far from (x, z) along (ux, uz) (a length of 1), within `most` metres, the first tile still on its way begins; Infinity if none. */
  loadingAhead(x: number, z: number, ux: number, uz: number, most: number): number {
    if (!this.on) return Infinity;
    let [i, j] = tileOf(x, z), d = 0;
    // from tile to tile along the line: the next border it crosses is the nearer of the next x border and the next z border
    for (let n = 0; n < 16 && d <= most; n++) {
      if (this.coming(i, j)) return d;
      const bx = ux > 1e-9 ? (i * TILE + TILE / 2 - x) / ux : ux < -1e-9 ? (i * TILE - TILE / 2 - x) / ux : Infinity;
      const bz = uz > 1e-9 ? (j * TILE + TILE / 2 - z) / uz : uz < -1e-9 ? (j * TILE - TILE / 2 - z) / uz : Infinity;
      if (bx < bz) { d = bx; i += ux > 0 ? 1 : -1; } else { d = bz; j += uz > 0 ? 1 : -1; }
    }
    return Infinity;
  }

  /** Waits until the tile of (x, z) and those round it within NEAR have come or are known to have nothing (after update() for that place). */
  async settle(x: number, z: number): Promise<void> {
    if (!this.on) return;
    const asked = this.seq;
    for (let k = 0; k < 600; k++) {
      let ready = this.answered >= asked;
      for (let j = Math.floor((z - NEAR + TILE / 2) / TILE); j <= Math.floor((z + NEAR + TILE / 2) / TILE) && ready; j++)
        for (let i = Math.floor((x - NEAR + TILE / 2) / TILE); i <= Math.floor((x + NEAR + TILE / 2) / TILE) && ready; i++) if (inCity(i, j) && this.waiting.has(key(i, j))) ready = false;
      const [ti, tj] = tileOf(x, z);
      if (ready && (this.have.has(key(ti, tj)) || !this.waiting.has(key(ti, tj)))) return;
      await new Promise<void>((r) => { this.wakers.push(r); setTimeout(r, 250); });
    }
  }
}

/** the page's one */
export const where = new Where();
