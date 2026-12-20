import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { toMesh } from "../core/meshes";
import type { MeshData } from "../core/sfm";
import { casterLayers } from "../core/shadowCull";
import { TILE } from "../core/extent";
import type { World } from "../world/world";
import { nearFade } from "./material";
import { ROW } from "./types";

type Tile = World["tiles"][number];
interface Row {
  i: number;
  box: number[];
  /** start and count in the index of the walls and of the windows */
  at: [number, number][];
  dist: number;
  state: "plain" | "loading" | "in" | "fine" | "out";
  t: number;
  meshes: Mesh[];
}
interface Near {
  /** the two meshes of level 0 the numbers belong to */
  base: Mesh[];
  rows: Row[] | null;
}

/**
 * Next to the camera every front gets its joinery as geometry (relief.ts). Such a building replaces its triangles in the tile's mesh of
 * level 0: they are taken out of the index there, so no pixel is drawn twice. The change dissolves within half a second.
 */
export class NearFronts {
  /** where fronts become fine, and where they stop */
  radius = 27;
  keep = 38;
  private readonly tiles = new Map<Tile, Near>();
  private readonly arrived: { n: Near; t: Tile; r: Row; d: MeshData[] }[] = [];
  private busy = 0;
  private last = performance.now();

  constructor(private readonly scene: Scene, private readonly world: World, private readonly shadows: CascadedShadowGenerator | null) {}

  /** Buildings drawn with their joinery now. */
  get count(): number {
    let n = 0;
    for (const t of this.tiles.values()) for (const r of t.rows ?? []) if (r.meshes.length) n++;
    return n;
  }
  get settled(): boolean {
    if (this.busy || this.arrived.length) return false;
    for (const t of this.tiles.values()) for (const r of t.rows ?? []) if (r.state === "in" || r.state === "out" || (r.state === "plain" && r.dist < this.radius)) return false;
    return true;
  }

  update(x: number, y: number, z: number): void {
    const now = performance.now(), dt = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    for (const t of this.world.tiles) {
      const l = t.lod[0], n = this.tiles.get(t);
      const gone = l.state !== "ready" || !l.meshes.length || (n && l.meshes[0] !== n.base[0]);
      if (n && (gone || t.dist > this.keep + 60)) { this.forget(n, !gone); this.tiles.delete(t); continue; }
      if (gone || t.dist > this.keep) continue;
      if (!n) { void this.begin(t); continue; }
      if (n.rows) this.step(t, n, x - t.i * TILE, y, z - t.j * TILE, dt);
    }
    // one building per frame: its buffers have to go to the graphics card
    const a = this.arrived.shift();
    if (a && a.r.state === "loading") this.place(a.t, a.n, a.r, a.d);
  }

  private async begin(t: Tile): Promise<void> {
    const n: Near = { base: [...t.lod[0].meshes], rows: null };
    this.tiles.set(t, n);
    this.busy++;
    const d = await this.world.pool.request({ type: "buildings", url: `data/buildings/${t.id}.json`, lod: 0, near: "table" }, () => t.dist);
    this.busy--;
    const a = d?.[0]?.attributes.table.data;
    if (!a) return;
    const rows: Row[] = [], sum = [0, 0];
    for (let k = 0; k < a.length; k += ROW) {
      const at: [number, number][] = [[a[k + 7], a[k + 8]], [a[k + 9], a[k + 10]]];
      sum[0] += at[0][1]; sum[1] += at[1][1];
      if (Number.isFinite(a[k + 1])) rows.push({ i: a[k], box: [...a.subarray(k + 1, k + 7)], at, dist: Infinity, state: "plain", t: 0, meshes: [] });
    }
    // the file has changed since the tile was built
    if (n.base.some((m, i) => m.getTotalIndices() !== sum[i])) { console.warn("near fronts: tile", t.id, "does not match its table"); return; }
    n.rows = rows;
  }

  private step(t: Tile, n: Near, x: number, y: number, z: number, dt: number): void {
    const want: Row[] = [];
    for (const r of n.rows!) {
      const b = r.box;
      r.dist = Math.hypot(Math.max(b[0] - x, 0, x - b[3]), Math.max(b[1] - y, 0, y - b[4]), Math.max(b[2] - z, 0, z - b[5]));
      if (r.state === "plain") { if (r.dist < this.radius) want.push(r); continue; }
      if (r.state === "loading") { if (r.dist > this.keep) r.state = "plain"; continue; }
      if (r.state === "in") {
        // starts when the shader is there
        if (r.t === 0 && !r.meshes.every((m) => m.isReady(true))) continue;
        r.t = Math.min(1, r.t + dt / 0.45);
        for (const m of r.meshes) nearFade.set(m, r.t);
        if (r.t < 1) continue;
        r.state = "fine";
        for (const m of r.meshes) { nearFade.delete(m); m.resetDrawCache(); }
        this.cut(n, r, true);
      } else if (r.state === "fine") {
        if (r.dist < this.keep) continue;
        r.state = "out";
        this.cut(n, r, false);
        for (const m of r.meshes) { nearFade.set(m, 1); m.resetDrawCache(); }
      } else if ((r.t = Math.max(0, r.t - dt / 0.45)) > 0) for (const m of r.meshes) nearFade.set(m, r.t);
      else this.drop(r);
    }
    if (!want.length || this.busy > 2) return;
    want.sort((a, b) => a.dist - b.dist);
    const some = want.slice(0, 4);
    for (const r of some) r.state = "loading";
    this.busy++;
    void this.world.pool.request({ type: "buildings", url: `data/buildings/${t.id}.json`, lod: 0, near: some.map((r) => r.i) }, () => (this.tiles.get(t) === n ? some[0].dist : Infinity)).then((d) => {
      this.busy--;
      for (const r of some) {
        const mine = d?.filter((m) => m.name.endsWith(` ${r.i}`));
        if (this.tiles.get(t) !== n || r.state !== "loading") continue;
        if (mine?.length) this.arrived.push({ n, t, r, d: mine });
      }
    });
  }

  private place(t: Tile, n: Near, r: Row, d: MeshData[]): void {
    if (this.tiles.get(t) !== n) return;
    r.meshes = d.map((q) => {
      const m = toMesh(`fine ${q.name} ${t.id}`, q, this.scene);
      m.position.set(t.i * TILE, 0, t.j * TILE);
      m.freezeWorldMatrix();
      m.material = n.base[0].material;
      m.receiveShadows = true;
      casterLayers.set(m, [true, true, false, false]);
      this.shadows?.addShadowCaster(m);
      nearFade.set(m, 0);
      return m;
    });
    r.state = "in";
    r.t = 0;
  }

  /** Takes the building out of the tile's own meshes, or puts it back. */
  private cut(n: Near, r: Row, out: boolean): void {
    const gl = (this.scene.getEngine() as unknown as { _gl: WebGL2RenderingContext })._gl;
    n.base.forEach((m, i) => {
      const [start, count] = r.at[i] ?? [0, 0], all = m.getIndices(), buf = m.geometry?.getIndexBuffer();
      if (!count || !all || !buf) return;
      const Kind = buf.is32Bits ? Uint32Array : Uint16Array, part = new Kind(count);
      if (!out) for (let k = 0; k < count; k++) part[k] = all[start + k];
      // through this target the vertex array objects keep their index buffers
      gl.bindBuffer(gl.COPY_WRITE_BUFFER, buf.underlyingResource as WebGLBuffer);
      gl.bufferSubData(gl.COPY_WRITE_BUFFER, start * Kind.BYTES_PER_ELEMENT, part);
      gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
    });
  }

  private drop(r: Row): void {
    for (const m of r.meshes) { this.shadows?.removeShadowCaster(m); m.dispose(false, false); }
    r.meshes = [];
    r.state = "plain";
  }

  private forget(n: Near, restore: boolean): void {
    for (const r of n.rows ?? []) {
      if (restore && r.state === "fine") this.cut(n, r, false);
      if (r.meshes.length) this.drop(r);
      r.state = "plain";
    }
  }
}
