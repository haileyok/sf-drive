import type { Building, TileJson } from "../buildings/types";
import { outline } from "../buildings/outline";
import { inside, TILE } from "../core/extent";

const REACH = 12, AGAIN = 2.5, RISER = 0.178, HALF = 0.74, PORCH = 1.05;

/** A house as somebody on foot meets it: its walls at the height of a person, and the steps before its doors. */
interface House { x0: number; z0: number; x1: number; z1: number; b: Building; i: number; j: number; lines: number[] | null; flights: Flight[] }
/** Steps from the street up to a wall: middle at the wall, way out, way down, how many. */
interface Flight { x: number; z: number; nx: number; nz: number; run: number; foot: number; top: number; n: number; porch: number }

/** The real walls and front steps around one place, from the same files the houses are built from. */
export class Walls {
  /** four numbers each: from x, z to x, z */
  readonly lines = new Float32Array(4 * 400);
  count = 0;
  /** all houses around are known */
  ready = false;
  private readonly near: Flight[] = [];
  private readonly tiles = new Map<string, House[] | null>();
  private x = 1e9; private z = 1e9;

  constructor(private readonly ground: (x: number, z: number) => number) {}

  /** Looks up again what is near, if one has moved. */
  around(x: number, z: number): void {
    if (this.ready && Math.hypot(x - this.x, z - this.z) < AGAIN) return;
    this.x = x; this.z = z; this.count = 0; this.near.length = 0; this.ready = true;
    for (let i = Math.floor((x - 20) / TILE); i <= Math.floor((x + 20) / TILE); i++) for (let j = Math.floor((z - 20) / TILE); j <= Math.floor((z + 20) / TILE); j++) {
      if (!inside(i, j)) continue;
      const houses = this.tiles.get(`${i}_${j}`);
      if (houses === undefined) this.load(i, j);
      if (!houses) { this.ready = false; continue; }
      for (const h of houses) if (h.x0 < x + REACH && h.x1 > x - REACH && h.z0 < z + REACH && h.z1 > z - REACH) this.take(h);
    }
  }

  private load(i: number, j: number): void {
    const key = `${i}_${j}`;
    this.tiles.set(key, null);
    void fetch(`data/buildings/${key}.json`).then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json() as Promise<TileJson>; }).then((t) => {
      const list: House[] = [];
      for (const b of t.buildings) {
        let x0 = 1e9, z0 = 1e9, x1 = -1e9, z1 = -1e9;
        for (const p of b.parts) for (let k = 0; k < p.ring.length; k += 2) { const x = p.ring[k], z = p.ring[k + 1]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (z < z0) z0 = z; if (z > z1) z1 = z; }
        const o = 2 + (b.steps?.length ? 3 : 0);
        list.push({ x0: x0 + i * TILE - o, z0: z0 + j * TILE - o, x1: x1 + i * TILE + o, z1: z1 + j * TILE + o, b, i, j, lines: null, flights: [] });
      }
      if (this.tiles.size > 12) this.tiles.delete(this.tiles.keys().next().value!);
      this.tiles.set(key, list);
    }, () => { this.tiles.set(key, []); });
  }

  /** the walls of a house are worked out when somebody first comes near it */
  private take(h: House): void {
    if (!h.lines) {
      const L: number[] = (h.lines = []), ox = h.i * TILE, oz = h.j * TILE;
      for (const p of h.b.parts) {
        const w = outline(p, true);
        for (const a of w) { const g = this.ground((a.x0 + a.x1) / 2 + ox, (a.z0 + a.z1) / 2 + oz); if (p.y0 < g + 1.9 && a.lo < g + 1.9) L.push(a.x0 + ox, a.z0 + oz, a.x1 + ox, a.z1 + oz); }
      }
      for (const [sx, sz, out, foot, , porch] of h.b.steps ?? []) {
        // which wall is it before?
        let best = 0.6, nx = 0, nz = 0; const x = sx + ox, z = sz + oz;
        for (let k = 0; k < L.length; k += 4) {
          const ax = L[k], az = L[k + 1], dx = L[k + 2] - ax, dz = L[k + 3] - az, l = Math.hypot(dx, dz); if (l < 0.8) continue;
          const t = ((x - ax) * dx + (z - az) * dz) / l; if (t < 0 || t > l) continue;
          const d = Math.abs((x - ax) * dz - (z - az) * dx) / l; if (d < best) { best = d; nx = dz / l; nz = -dx / l; }
        }
        if (best > 0.55 || out < 0.2) continue;
        // out of the house: where the ground is not a house's own, the side on which the steps come down
        if (this.inHouse(h, x + nx * 0.5, z + nz * 0.5)) { nx = -nx; nz = -nz; }
        const rise = out / 1.52, n = Math.max(1, Math.round(rise / RISER));
        h.flights.push({ x, z, nx, nz, run: out, foot, top: foot + rise, n, porch: porch ? PORCH : 0 });
        // cheeks and rails on both sides
        const o = out + (porch ? PORCH : 0);
        for (const s of [-1, 1]) L.push(x - nz * s * (HALF + 0.05), z + nx * s * (HALF + 0.05), x - nz * s * (HALF + 0.05) + nx * o, z + nx * s * (HALF + 0.05) + nz * o);
      }
    }
    const L = h.lines, n = Math.min(L.length, this.lines.length - this.count * 4);
    for (let k = 0; k < n; k += 4) {
      if (Math.min(L[k], L[k + 2]) > this.x + REACH || Math.max(L[k], L[k + 2]) < this.x - REACH || Math.min(L[k + 1], L[k + 3]) > this.z + REACH || Math.max(L[k + 1], L[k + 3]) < this.z - REACH) continue;
      const o = this.count++ * 4; for (let q = 0; q < 4; q++) this.lines[o + q] = L[k + q];
    }
    for (const f of h.flights) if (Math.hypot(f.x - this.x, f.z - this.z) < REACH) this.near.push(f);
  }

  private inHouse(h: House, x: number, z: number): boolean {
    x -= h.i * TILE; z -= h.j * TILE; let c = false;
    for (const { ring: r } of h.b.parts) for (let a = 0, n = r.length, b = n - 2; a < n; b = a, a += 2) if (r[a + 1] > z !== r[b + 1] > z && x < ((r[b] - r[a]) * (z - r[a + 1])) / (r[b + 1] - r[a + 1]) + r[a]) c = !c;
    return c;
  }

  /** Height of the step at a place, or `low` where there is none. */
  step(x: number, z: number, low: number): number {
    for (const f of this.near) {
      const dx = x - f.x, dz = z - f.z, s = dx * f.nx + dz * f.nz - f.porch; if (s > f.run || s < -f.porch - 0.4) continue;
      if (Math.abs(dz * f.nx - dx * f.nz) > HALF) continue;
      const h = s <= 0 ? f.top : f.foot + Math.ceil(((f.run - s) / f.run) * f.n) * ((f.top - f.foot) / f.n);
      if (h > low) low = h;
    }
    return low;
  }

  /** on a flight of steps: there the treads are level */
  onSteps(x: number, z: number): boolean { return this.near.length > 0 && this.step(x, z, -1e9) > -1e8; }

  /** Pushes a round body out of the walls, so that it slides along them. */
  push(p: { x: number; z: number }, wide: number): void {
    const L = this.lines;
    for (let k = 0, n = this.count * 4; k < n; k += 4) {
      const ax = L[k], az = L[k + 1], ex = L[k + 2] - ax, ez = L[k + 3] - az, px = p.x - ax, pz = p.z - az, l = ex * ex + ez * ez;
      let t = l > 1e-6 ? (px * ex + pz * ez) / l : 0; t = t < 0 ? 0 : t > 1 ? 1 : t;
      const dx = px - ex * t, dz = pz - ez * t, d = dx * dx + dz * dz;
      if (d >= wide * wide || d < 1e-9) continue;
      const q = wide / Math.sqrt(d) - 1; p.x += dx * q; p.z += dz * q;
    }
  }

  /** How far one sees from a place in a direction (of length 1) before a wall comes, at most `far`. */
  free(x: number, z: number, dx: number, dz: number, far: number): number {
    const L = this.lines;
    for (let k = 0, n = this.count * 4; k < n; k += 4) {
      const ax = L[k] - x, az = L[k + 1] - z, ex = L[k + 2] - L[k], ez = L[k + 3] - L[k + 1], c = dx * ez - dz * ex; if (c > -1e-7 && c < 1e-7) continue;
      const t = (ax * ez - az * ex) / c, u = (ax * dz - az * dx) / c;
      if (t > 0 && t < far && u > -0.02 && u < 1.02) far = t;
    }
    return far;
  }
}
