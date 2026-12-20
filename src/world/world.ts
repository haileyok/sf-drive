import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Material } from "@babylonjs/core/Materials/material";
import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { I0, I1, J0, J1, TILE } from "../core/extent";
import type { Heights } from "../core/heights";
import { enlist } from "../core/crew";
import { mapTable } from "../core/maps";
import { toMesh } from "../core/meshes";
import { byChoice, drawPieces, inPieces, view } from "../core/view";
import type { MeshData } from "../core/sfm";
import { GROUND } from "../props-dev/streetMirror";
import { FarLand } from "./farLand";
import { TilePool } from "./tilePool";

interface Level {
  meshes: Mesh[];
  state: "none" | "loading" | "ready";
}
interface Tile {
  i: number; j: number; id: string;
  cx: number; cz: number;
  dist: number;
  near: Level;
  /** the same streets with a tenth of the triangles (`{id}_far.sfm`) */
  mid: Level;
  marks: Level;
  /** cracks, patches, lane tracks and tree beds */
  wear: Level;
  wires: Level;
  /** what `refresh` last saw, as one number */
  seen: number;
}

export interface WorldMaterials {
  ground: Material;
  water: Material;
  wear: Material;
  wires: Material | null;
  rail: Material;
}

/** Streets and ground: keeps the tiles around the camera at the right level of detail. The houses have their own class (buildings/houses.ts). */
export class World {
  readonly tiles: Tile[] = [];
  readonly pool = new TilePool();
  nearRadius = 280;
  midRadius = 1500;
  /** paint and wires */
  groundRadius = 620;
  wearRadius = 340;
  private readonly hillMaterial: StandardMaterial;
  /** the ground with the aerial photo, all tiles in one mesh */
  private readonly farGround: FarLand;
  private camX = 0;
  private camZ = 0;

  constructor(private readonly scene: Scene, private readonly heights: Heights, private readonly mats: WorldMaterials, private readonly shadows: CascadedShadowGenerator | null) {
    this.hillMaterial = new StandardMaterial("hill casters", scene);
    this.hillMaterial.backFaceCulling = false;
    this.farGround = new FarLand(scene, mats.ground);
    const none = (): Level => ({ meshes: [], state: "none" });
    for (let j = J0; j < J1; j++)
      for (let i = I0; i < I1; i++) {
        const t: Tile = {
          i, j, id: `${i}_${j}`, cx: (i + 0.5) * TILE, cz: (j + 0.5) * TILE, dist: 0,
          near: none(), mid: none(), marks: none(), wear: none(), wires: none(), seen: -1,
        };
        this.tiles.push(t);
      }
    void mapTable("land").then((l) => {
      this.farGround.put(l.land);
      if (shadows) FarLand.hills(l.hills, scene, this.hillMaterial, (m) => this.onlyCast(m));
    }).catch((e) => { this.farGround.settled = true; console.error("no coarse ground:", e); });
  }

  /** A mesh of this tile at its place. */
  private stand(t: Tile, d: MeshData, material: Material | null, shaded: boolean): Mesh {
    const m = toMesh(`${d.name} ${t.id}`, d, this.scene);
    m.position.set(t.i * TILE, 0, t.j * TILE);
    m.freezeWorldMatrix();
    m.material = material;
    m.receiveShadows = shaded;
    m.setEnabled(false);
    inPieces(m, d.pieces);
    return m;
  }

  private place(t: Tile, d: MeshData, material: Material | null, shaded = true): Mesh {
    const m = this.stand(t, d, material, shaded);
    if (material && material !== this.mats.water) enlist(material === this.mats.ground ? "ground" : material.name, m, { mirror: material === this.mats.ground ? GROUND : 0 });
    return m;
  }

  /** Freeways, walls and kerbs once more, for the sun's maps alone. `pieces`: the freeways, freeways and walls, then the kerbs in squares; the first map covers some 20 m. */
  private cast(t: Tile, d: MeshData): Mesh {
    const T = d.pieces!, rows = T.length / 8, x = t.i * TILE, z = t.j * TILE, m = this.stand(t, { ...d, pieces: undefined }, this.hillMaterial, false);
    const start = new Int32Array(rows), count = new Int32Array(rows), NEAR = 30;
    let n = 0;
    const seen = (o: number) => T[o + 1] > 0 && view.sees(T[o + 2] + x, T[o + 3], T[o + 4] + z, T[o + 5] + x, T[o + 6], T[o + 7] + z);
    byChoice(m, {
      pick: () => {
        n = 0;
        if (view.pass !== "shadow") return false;
        const first = view.map < 2 ? 8 : 0;
        if (seen(first)) { start[n] = T[first]; count[n++] = T[first + 1]; }
        if (view.map === 0 && t.dist < NEAR) {
          const ex = this.camX - x, ez = this.camZ - z;
          for (let o = 16; o < T.length; o += 8) if (T[o + 2] - ex < NEAR && ex - T[o + 5] < NEAR && T[o + 4] - ez < NEAR && ez - T[o + 7] < NEAR && seen(o)) { start[n] = T[o]; count[n++] = T[o + 1]; }
        }
        return n > 0;
      },
      draw: (e) => drawPieces(e, start, count, n),
      drawn: 0,
    });
    enlist("tile casters", m, { shadows: this.shadows });
    return m;
  }

  /** For the sun's maps alone: taken out of the scene's own list, where every mesh costs time in every frame. */
  private onlyCast(m: Mesh): void {
    this.shadows!.addShadowCaster(m);
    this.scene.removeMesh(m);
  }

  private drop(l: Level): void {
    for (const m of l.meshes) m.dispose(false, false);
    l.meshes = [];
    l.state = "none";
  }

  private async load(t: Tile, l: Level, make: () => Promise<Mesh[]>): Promise<void> {
    l.state = "loading";
    const meshes = await make();
    if (l.state !== "loading") return;
    l.meshes = meshes;
    l.state = "ready";
    this.refresh(t);
  }

  update(x: number, y: number, z: number): void {
    this.camX = x;
    this.camZ = z;
    const up = Math.max(0, y - this.heights.at(x, z) - 60);
    for (const t of this.tiles) {
      const dx = Math.max(0, Math.abs(x - t.cx) - TILE / 2), dz = Math.max(0, Math.abs(z - t.cz) - TILE / 2);
      t.dist = Math.hypot(dx, dz, up);
      const ground = (l: Level, name: string, r: number) =>
        this.load(t, l, async () => {
          const d = await this.pool.request({ type: "ground", url: `data/ground/${name}.sfm` }, () => (t.dist < r ? t.dist : Infinity));
          return (d ?? []).filter((m) => m.material !== "shadow" || this.shadows).map((m) => (m.material === "shadow" ? this.cast(t, m) : this.place(t, m, m.material === "water" ? this.mats.water : this.mats.ground)));
        });
      const full = t.mid.state === "ready" && !t.mid.meshes.length ? this.groundRadius : this.nearRadius; // no coarse file yet: the fine one further out
      if (t.dist < full && t.near.state === "none") void ground(t.near, t.id, full);
      if (t.dist > full + 120 && t.near.state === "ready") this.drop(t.near);
      if (t.dist < this.midRadius && t.mid.state === "none") void ground(t.mid, `${t.id}_far`, this.midRadius);
      if (t.dist > this.midRadius + 300 && t.mid.state === "ready") this.drop(t.mid);
      if (t.dist < this.groundRadius) {
        if (t.marks.state === "none")
          void this.load(t, t.marks, async () => {
            const d = await this.pool.request({ type: "ground", url: `data/markings/${t.id}.sfm` }, () => (t.dist < this.groundRadius ? t.dist + 40 : Infinity));
            return (d ?? []).map((m) => this.place(t, m, m.material === "ground" ? this.mats.ground : this.mats.rail));
          });
        if (this.mats.wires && t.wires.state === "none")
          void this.load(t, t.wires, async () => {
            const d = await this.pool.request({ type: "sfm", url: `data/wires/${t.id}.sfm` }, () => (t.dist < this.groundRadius ? t.dist + 60 : Infinity));
            return (d ?? []).map((m) => this.place(t, m, this.mats.wires, false));
          });
        if (t.wear.state === "none" && t.dist < this.wearRadius)
          void this.load(t, t.wear, async () => {
            const d = await this.pool.request({ type: "ground", url: `data/wear/${t.id}.sfm` }, () => (t.dist < this.wearRadius ? t.dist + 20 : Infinity));
            return (d ?? []).map((m) => this.place(t, m, m.material === "wear" ? this.mats.wear : this.mats.ground));
          });
        if (t.wear.state === "ready" && t.dist > this.wearRadius + 120) this.drop(t.wear);
      } else if (t.dist > this.groundRadius + 200) {
        if (t.marks.state === "ready") this.drop(t.marks);
        if (t.wear.state === "ready") this.drop(t.wear);
        if (t.wires.state === "ready") this.drop(t.wires);
      }
      this.refresh(t);
    }
  }

  private refresh(t: Tile): void {
    // every tile asks in every frame: only a change is worth the rest
    let seen = 0;
    for (const l of [t.near, t.mid, t.marks, t.wear, t.wires]) seen = seen * 3 + (l.state === "ready" ? (l.meshes.length ? 2 : 1) : 0);
    if (seen === t.seen) return;
    t.seen = seen;
    const near = t.near.state === "ready" && t.near.meshes.length > 0, mid = t.mid.state === "ready" && t.mid.meshes.length > 0, any = near || mid;
    for (const m of t.near.meshes) m.setEnabled(near);
    for (const m of t.mid.meshes) m.setEnabled(mid && !near);
    for (const m of t.marks.meshes) m.setEnabled(any);
    for (const m of t.wear.meshes) m.setEnabled(near);
    for (const m of t.wires.meshes) m.setEnabled(any);
    this.farGround.show(t.i, t.j, !any);
  }

  /** True when the streets next to the camera are there. */
  get around(): boolean {
    return this.tiles.every((t) => t.dist >= 110 || t.near.state === "ready");
  }

  /** True when everything wanted around the camera is on screen. */
  get settled(): boolean {
    return this.pool.pending === 0 && this.farGround.settled && this.tiles.every((t) => t.dist >= this.nearRadius || t.near.state === "ready")
      && this.tiles.every((t) => t.dist >= this.wearRadius || t.wear.state === "ready");
  }

  get position(): [number, number] {
    return [this.camX, this.camZ];
  }
}
